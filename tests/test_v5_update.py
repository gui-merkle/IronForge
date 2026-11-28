"""Atualizacao seletiva: dados antigos precisam sobreviver byte a byte."""
from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

import yaml

from ironforge.config import ROOT


def test_update_old_layout_keeps_sqlite_videos_and_local_settings(tmp_path):
    target = tmp_path / "installed_v4"
    (target / "src" / "ironforge" / "pipeline").mkdir(parents=True)
    (target / "src" / "ironforge" / "pipeline" / "service.py").write_text("# v4\n")
    (target / "configs").mkdir()
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    cfg["analysis"].pop("push_up")  # Esquema V4
    cfg["analysis"]["squat"]["ready_angle"] = 161.0
    cfg["pose"]["detector_score_threshold"] = .90
    (target / "configs" / "default.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
    preserved = {"artifacts/history.sqlite":b"SQLite user private data",
                 "data/uploads/video.avi":b"user video bytes",
                 "models/local_weights.onnx":b"cached model bytes",
                 ".venv/marker.txt":b"existing python environment"}
    for name, contents in preserved.items():
        file = target / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(contents)
    spec = importlib.util.spec_from_file_location("update_script", ROOT / "scripts" / "update_v4_to_v5.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    backup = module.migrate(ROOT, target)
    new = yaml.safe_load((target / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert new["analysis"]["squat"]["ready_angle"] == 161.0
    assert new["pose"]["detector_score_threshold"] == .90
    assert "push_up" in new["analysis"]
    assert (target / "src" / "ironforge" / "analyzers" / "push_up.py").exists()
    assert (backup / "default_v4.yaml").exists()
    for name, contents in preserved.items():
        assert (target / name).read_bytes() == contents
