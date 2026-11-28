"""Historico SQLite com tabela de sessoes e detalhes associados."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path, PureWindowsPath


class SQLiteRepository:
    """Persistencia do nucleo, sem dependencia de Streamlit."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY, created_at TEXT NOT NULL, exercise TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL, status TEXT NOT NULL,
                    count INTEGER, result_path TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS repetitions (
                    analysis_id TEXT NOT NULL, idx INTEGER NOT NULL, data_json TEXT NOT NULL,
                    PRIMARY KEY(analysis_id, idx)
                );
                CREATE TABLE IF NOT EXISTS detected_errors (
                    analysis_id TEXT NOT NULL, repetition_idx INTEGER NOT NULL,
                    code TEXT NOT NULL, frame INTEGER NOT NULL, data_json TEXT NOT NULL
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def save(self, result: dict) -> None:
        """Grava analise concluida e suas evidencias em transacao atomica."""
        with self._connect() as conn:
            conn.execute("INSERT INTO analyses VALUES (?, ?, ?, ?, ?, ?, ?)", (
                result["id"], result["created_at"], result["exercise"],
                result["video"]["sha256"], result["status"], result["count"],
                result["artifacts"]["result"],
            ))
            for r in result["repetitions"]:
                conn.execute("INSERT INTO repetitions VALUES (?, ?, ?)", (
                    result["id"], r["index"], json.dumps(r, ensure_ascii=False),
                ))
                for e in r["errors"]:
                    conn.execute("INSERT INTO detected_errors VALUES (?, ?, ?, ?, ?)", (
                        result["id"], r["index"], e["code"], e["frame"],
                        json.dumps(e, ensure_ascii=False),
                    ))

    def list(self, limit: int = 50) -> list[dict]:
        """Recupera resumo ordenado do historico."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            return [dict(row) for row in conn.execute(
                "SELECT * FROM analyses ORDER BY created_at DESC LIMIT ?", (limit,),
            ).fetchall()]

    def statistics(self) -> dict:
        """Agregados de todo o historico, sem carregar todos os relatórios."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            exercises = {row[0]: row[1] for row in conn.execute(
                "SELECT exercise, COUNT(*) FROM analyses GROUP BY exercise"
            )}
        return {"total": total, "exercises": exercises}

    def get(self, id_: str) -> dict | None:
        """Retorna o JSON original ou None se nao existir."""
        with self._connect() as conn:
            row = conn.execute("SELECT result_path FROM analyses WHERE id = ?", (id_,)).fetchone()
        if not row:
            return None
        original = Path(row[0])
        # Historicos copiados de outra pasta/PC guardam paths absolutos antigos.
        # Usar o diretorio local do SQLite permite recuperar as evidencias sem
        # alterar o banco e sem procurar arquivos de outra analise.
        saved_folder = PureWindowsPath(row[0]).parent.name
        candidates = [original, self.path.parent / saved_folder / "result.json"]
        candidates.extend(self.path.parent.glob(f"*_{id_}/result.json"))
        for path in candidates:
            if not path.is_file():
                continue
            try:
                result = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if result.get("id") != id_:
                continue
            names = {
                "result": "result.json", "report": "report.html",
                "annotated_video": "annotated.mp4", "signals": "signals.csv",
                "repetitions": "repetitions.csv", "inconclusive": "inconclusive.csv",
                "graph": "angle.png", "keypoints_raw": "keypoints_raw.jsonl",
            }
            result.setdefault("artifacts", {})
            for key, filename in names.items():
                local = path.parent / filename
                if local.is_file() or key == "result":
                    result["artifacts"][key] = str(local.resolve())
            return result
        return None
