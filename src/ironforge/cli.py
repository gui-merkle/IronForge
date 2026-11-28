"""Comandos de diagnostico e execucao independente da interface."""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from ironforge.config import ROOT, ConfigError, load_config
from ironforge.persistence.database import SQLiteRepository
from ironforge.pipeline.service import reanalyze_from_result, run_analysis
from ironforge.video.reader import inspect_video


def doctor(device: str | None = None) -> int:
    """Confere compatibilidade de ambiente sem baixar pesos."""
    print("IronForge | Diagnostico do ambiente")
    print("Python:", sys.version.split()[0], "| SO:", platform.platform())
    errors = []
    if sys.version_info[:3] != (3, 14, 4):
        errors.append("Projeto preparado para Python 3.14.4; versao atual diferente.")
    for dependency in ("cv2", "numpy", "yaml", "rtmlib", "onnxruntime", "streamlit"):
        try:
            module = __import__(dependency)
            print("OK:", dependency, getattr(module, "__version__", "instalado"))
        except Exception as exc:
            print("FALTA:", dependency, str(exc))
            errors.append(dependency)
    print("CPU:", platform.processor() or platform.machine())
    total, used, free = shutil.disk_usage(ROOT)
    print("Espaco livre (GiB):", round(free / 1024**3, 2))
    print("FFmpeg no PATH:", shutil.which("ffmpeg") or "ausente (OpenCV pode bastar)")
    if shutil.which("nvidia-smi"):
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=5, check=False)
        print("NVIDIA:", gpu.stdout.strip() or gpu.stderr.strip() or "nao identificado")
        if device == "cuda" and gpu.stdout.strip():
            import re
            fields = gpu.stdout.splitlines()[0].split(",")
            if len(fields) >= 2:
                match = re.match(r"\s*(\d+)", fields[1])
                if match and int(match.group(1)) < 580:
                    errors.append(
                        "Driver NVIDIA antigo para ONNX Runtime 1.31 (CUDA 13): "
                        f"R{match.group(1)}. Atualize para R580 ou superior."
                    )
    else:
        print("NVIDIA: nvidia-smi nao encontrado (GPU/driver nao confirmado)")
    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        print("ONNX Runtime:", getattr(ort, "__version__", "desconhecida"))
        print("Provedores de inferencia:", ", ".join(providers))
        if "CUDAExecutionProvider" not in providers:
            print("CUDA: indisponivel no runtime atual (CPU funciona).")
            if device == "cuda":
                errors.append("CUDAExecutionProvider ausente. Execute instalar_gpu_windows.bat.")
        else:
            print("CUDA: provedor encontrado (ainda exige validacao com modelo real).")
            if device == "cuda" and callable(getattr(ort, "preload_dlls", None)):
                try:
                    ort.preload_dlls()
                    print("DLLs CUDA/cuDNN: preload solicitado. Confira a inferencia real.")
                except (OSError, RuntimeError) as exc:
                    errors.append(f"Falha ao carregar DLLs CUDA/cuDNN: {exc}")
    except ImportError:
        if device == "cuda":
            errors.append("ONNX Runtime nao instalado")
    try:
        cfg = load_config()
        print("Config:", cfg["pose"]["model_profile"], "| Pasta base:", ROOT)
    except Exception as exc:
        errors.append(str(exc))
    print("Diagnostico:", "OK" if not errors else "PENDENCIAS: " + "; ".join(errors))
    return 0 if not errors else 2


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada do comando ironforge."""
    parser = argparse.ArgumentParser(description="IronForge — TCC com estimativa real RTMPose")
    sub = parser.add_subparsers(dest="command", required=True)
    doctor_parser = sub.add_parser("doctor", help="Diagnosticar Python, bibliotecas, GPU e sistema")
    doctor_parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    inspect = sub.add_parser("inspect-video", help="Mostrar metadados e hash do video")
    inspect.add_argument("--video", required=True)
    analyze = sub.add_parser("analyze", help="Analisar um video com RTMPose real")
    analyze.add_argument("--video", required=True)
    analyze.add_argument("--exercise", required=True, choices=("squat", "pull_up", "push_up"))
    analyze.add_argument("--config", default=None)
    analyze.add_argument("--device", choices=("cpu", "cuda"))
    analyze.add_argument("--sample-fps", type=float)
    analyze.add_argument("--detector-threshold", type=float,
                         help="Confianca minima do detector YOLOX entre 0 e 1, ex: 0.85")
    analyze.add_argument("--output-dir", default=None)
    analyze.add_argument("--bar-y", type=float, help="Altura da barra, 0 a 1, no quadro; "
                         "obrigatorio para barra fixa com contagem pela passagem do queixo")
    analyze.add_argument("--bar-clearance", type=float,
                         help="Margem de ultrapassagem em fracao da altura, ex: 0.005")
    analyze.add_argument("--bar-rearm", type=float,
                         help="Margem abaixo da barra para rearme, ex: 0.025")
    analyze.add_argument("--bar-confirm-samples", type=int, choices=(1, 2, 3),
                         help="Quadros acima da linha para contar; padrao 1")
    again = sub.add_parser("reanalyze", help="Recalcular relatorio com keypoints salvos, sem GPU/IA")
    again.add_argument("--result", required=True, help="Caminho de um result.json anterior")
    again.add_argument("--config", default=None)
    again.add_argument("--min-confidence", type=float)
    again.add_argument("--ready-angle", type=float)
    again.add_argument("--flexion-angle", type=float)
    again.add_argument("--minimum-excursion", type=float)
    again.add_argument("--return-tolerance", type=float)
    again.add_argument("--output-dir", default=None)
    again.add_argument("--bar-y", type=float, help="Altura manual da barra entre 0 e 1")
    again.add_argument("--bar-clearance", type=float, help="Margem acima da barra entre 0 e 0.1")
    again.add_argument("--bar-rearm", type=float, help="Margem de rearme entre 0.005 e 0.2")
    again.add_argument("--bar-confirm-samples", type=int, choices=(1, 2, 3),
                       help="Quadros acima da linha para contar; padrao 1")
    args = parser.parse_args(argv)
    try:
        if args.command == "doctor":
            return doctor(args.device)
        cfg = load_config(getattr(args, "config", None))
        if args.command == "inspect-video":
            print(json.dumps(vars(inspect_video(args.video, cfg)), ensure_ascii=False, indent=2))
            return 0
        if args.command == "reanalyze":
            prior = json.loads(Path(args.result).read_text(encoding="utf-8"))
            exercise = prior["exercise"]
            params = cfg["analysis"][exercise]
            if exercise == "pull_up":
                # Permite recalcular videos gravados na versao angular, sem IA.
                params["count_mode"] = "bar_crossing"
                if args.bar_y is not None:
                    params["bar_y_fraction"] = args.bar_y
                if args.bar_clearance is not None:
                    params["clearance_margin_fraction"] = args.bar_clearance
                if args.bar_rearm is not None:
                    params["rearm_margin_fraction"] = args.bar_rearm
                if args.bar_confirm_samples is not None:
                    params["confirmation_above_samples"] = args.bar_confirm_samples
            if args.min_confidence is not None:
                if not 0 < args.min_confidence <= 1:
                    parser.error("--min-confidence deve estar entre 0 e 1")
                cfg["pose"]["min_confidence"] = args.min_confidence
            for argument, field in (("ready_angle", "ready_angle"),
                                    ("flexion_angle", "bottom_angle" if exercise in ("squat", "push_up")
                                     else "top_angle"),
                                    ("minimum_excursion", "minimum_observed_excursion"),
                                    ("return_tolerance", "return_tolerance")):
                value = getattr(args, argument)
                if value is not None:
                    params[field] = value
            if not (0 < params["bottom_angle" if exercise in ("squat", "push_up") else
                               "top_angle"] < params["ready_angle"] <= 180):
                parser.error("Angulos de inicio/flexao invalidos")
            if not 5 <= params["minimum_observed_excursion"] <= 110:
                parser.error("--minimum-excursion fora de 5 a 110")
            if not 3 <= params["return_tolerance"] <= 45:
                parser.error("--return-tolerance fora de 3 a 45")
            output = Path(args.output_dir or ROOT / "artifacts")
            db = SQLiteRepository(output / "history.sqlite")
            result = reanalyze_from_result(args.result, cfg, output, repository=db)
            print(json.dumps({"status": result["status"], "count": result["count"],
                              "partial_count": result["partial_count"],
                              "report": result["artifacts"]["report"]},
                             ensure_ascii=False, indent=2))
            return 0 if result["status"] == "completed" else 3
        if args.device:
            cfg["pose"]["device"] = args.device
        if args.exercise == "pull_up":
            rules = cfg["analysis"]["pull_up"]
            if args.bar_y is not None:
                rules["bar_y_fraction"] = args.bar_y
            if args.bar_clearance is not None:
                rules["clearance_margin_fraction"] = args.bar_clearance
            if args.bar_rearm is not None:
                rules["rearm_margin_fraction"] = args.bar_rearm
            if args.bar_confirm_samples is not None:
                rules["confirmation_above_samples"] = args.bar_confirm_samples
        if args.sample_fps is not None:
            if not 0 < args.sample_fps <= 60:
                parser.error("--sample-fps deve estar entre 0 e 60")
            cfg["video"]["sample_fps"] = args.sample_fps
        if args.detector_threshold is not None:
            if not 0 < args.detector_threshold < 1:
                parser.error("--detector-threshold deve estar entre 0 e 1 (exclusivo)")
            cfg["pose"]["detector_score_threshold"] = args.detector_threshold
        output = Path(args.output_dir or ROOT / "artifacts")
        db = SQLiteRepository(output / "history.sqlite")
        result = run_analysis(args.video, args.exercise, cfg, output, repository=db)
        print(json.dumps({
            "status": result["status"], "count": result["count"],
            "partial_count": result["partial_count"],
            "quality": result["quality"], "report": result["artifacts"]["report"],
        }, ensure_ascii=False, indent=2))
        return 0 if result["status"] == "completed" else 3
    except (ConfigError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
