"""Atualizacao V4 -> V5 por copia seletiva, sem tocar nos dados do usuario.

Uso: Python3.14 scripts/update_v4_to_v5.py "C:\\IronForge_V4"
Esta rotina deve ser rodada a partir do pacote V5 extraido separadamente.
"""
from __future__ import annotations

import argparse
import copy
import shutil
import sys
from datetime import datetime
from pathlib import Path

import yaml


REPLACE_DIRS = ("src", "tests", "docs", ".streamlit")
REPLACE_FILES = ("pyproject.toml", "README.md", "GUIA_RAPIDO.txt",
                 "ALTERACOES_V5.md", "ATUALIZACAO_V4_PARA_V5.md",
                 "CORRECOES_INTERFACE_E_ASSIMETRIA.md",
                 "GUIA_BARRA_FIXA_EXTENSAO_OPCIONAL.md",
                 "iniciar_interface.bat", "exemplo_analise.bat",
                 "instalar_windows.bat", "instalar_gpu_windows.bat",
                 "atualizar_v5_sobre_v4.bat")
PROTECTED = (".venv", "artifacts", "data", "models")


def merge_configs(new: dict, old: dict) -> dict:
    """Mantem configuracoes anteriores, acrescentando chaves novas da V5."""
    out = copy.deepcopy(new)
    for name, value in old.items():
        if isinstance(value, dict) and isinstance(out.get(name), dict):
            out[name] = merge_configs(out[name], value)
        elif name in out:
            out[name] = copy.deepcopy(value)
    return out


def migrate(source: Path, target: Path) -> Path:
    source, target = Path(source).resolve(), Path(target).resolve()
    if not (source / "src" / "ironforge" / "analyzers" / "push_up.py").is_file():
        raise ValueError("Origem nao corresponde ao pacote V5 com flexao.")
    if not (target / "src" / "ironforge" / "pipeline" / "service.py").is_file():
        raise ValueError("Destino nao contem uma instalacao V4 do IronForge.")
    if source == target or source in target.parents or target in source.parents:
        raise ValueError("Origem V5 e pasta V4 precisam ser separadas.")
    source_cfg = yaml.safe_load((source / "configs" / "default.yaml").read_text(encoding="utf-8"))
    original_cfg = target / "configs" / "default.yaml"
    if not original_cfg.is_file():
        raise ValueError("Destino nao contem configs/default.yaml original.")
    old_cfg = yaml.safe_load(original_cfg.read_text(encoding="utf-8"))
    merged = merge_configs(source_cfg, old_cfg)
    # Nao manter a chave da V4 removida ou ausente na nova versao.
    if "push_up" not in merged.get("analysis", {}):
        raise ValueError("Configuracao V5 nao possui parametros para flexoes.")
    sys.path.insert(0, str(source / "src"))  # usa validacao V5, nao modulo V4 instalado
    from ironforge.config import load_config
    backup = target / "backups" / ("v4_antes_v5_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    backup.mkdir(parents=True, exist_ok=False)
    try:
        for name in REPLACE_DIRS:
            if (target / name).exists():
                shutil.copytree(target / name, backup / name, dirs_exist_ok=True,
                                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
        for name in REPLACE_FILES:
            if (target / name).is_file():
                shutil.copy2(target / name, backup / name)
        shutil.copy2(original_cfg, backup / "default_v4.yaml")
        # Verificacao do YAML mesclado antes de trocar os arquivos originais.
        staging = backup / "config_merge_v5.yaml"
        staging.write_text(yaml.safe_dump(merged, sort_keys=False, allow_unicode=True),
                           encoding="utf-8")
        load_config(staging)
    except Exception:
        shutil.rmtree(backup, ignore_errors=True)
        raise
    # As pastas de dados, cache, modelos e ambiente virtual nao sao lidas nem copiadas.
    for directory in REPLACE_DIRS:
        shutil.copytree(source / directory, target / directory, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache"))
    for filename in REPLACE_FILES:
        if (source / filename).is_file():
            shutil.copy2(source / filename, target / filename)
    shutil.copytree(source / "scripts", target / "scripts", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    original_cfg.write_text(staging.read_text(encoding="utf-8"), encoding="utf-8")
    # Confirma que o merge faz sentido no layout de destino.
    load_config(original_cfg)
    print("IRONFORGE V5 instalado sobre a V4 sem excluir historico ou modelos.")
    print("Backup de arquivos modificados:", backup)
    print("Pastas intocadas:", ", ".join(PROTECTED))
    print("Inicie iniciar_interface.bat na pasta original e execute pytest.")
    return backup


def main() -> None:
    parser = argparse.ArgumentParser(description="Atualizar IronForge V4 sem apagar dados")
    parser.add_argument("target", type=Path, help="Pasta raiz da instalacao V4")
    args = parser.parse_args()
    try:
        migrate(Path(__file__).resolve().parents[1], args.target)
    except Exception as exc:
        parser.exit(1, f"ERRO: {exc}\nInstalacao anterior permanece recuperavel pelo backup, quando criado.\n")


if __name__ == "__main__":
    main()
