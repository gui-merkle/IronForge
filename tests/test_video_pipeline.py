"""Teste de integracao isolado com FakePoseEstimator e video sintetico.

Nunca e invocado na producao e nao e evidência de desempenho de IA real.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame
from ironforge.pipeline.service import run_analysis
from ironforge.video.reader import inspect_video, sampled_frames


class FakePoseEstimator:
    """Test double explicitamente restrito a testes automatizados."""
    model_info = {"backend": "fake TEST ONLY"}

    def estimate(self, image, frame, timestamp):
        # Ciclo para exercitar serializacao / IO, NAO eh uma estimativa de IA.
        val = 160 if (frame % 20) < 5 else (125 if (frame % 20) < 10 else 95 if (frame % 20) < 15 else 175)
        # Angulo de joelho com quadril=(0,0), joelho=(0,10), tornozelo numerico
        theta = np.deg2rad(val)
        knee = Point(120, 120, 1)
        hip = Point(120, 80, 1)
        ankle = Point(120 + 40 * np.sin(theta), 120 - 40 * np.cos(theta), 1)
        pts = {"left_hip": hip, "left_knee": knee, "left_ankle": ankle,
               "left_shoulder": Point(118, 50, 1)}
        return PoseFrame(frame, timestamp, [50, 40, 170, 180], pts, 1.0, 1)


def test_video_metadata_sampling_and_pipeline(tmp_path):
    video = tmp_path / "synthetic.avi"
    codec = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(video), codec, 20.0, (320, 320))
    assert writer.isOpened()
    for frame in range(60):
        img = np.zeros((320, 320, 3), dtype=np.uint8)
        cv2.putText(img, str(frame), (35, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        writer.write(img)
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    meta = inspect_video(video, cfg)
    assert meta.frame_count == 60
    frames = list(sampled_frames(meta, 10))
    assert 27 <= len(frames) <= 31
    assert frames[0].index == 0
    assert frames[-1].timestamp > 2.5
    result = run_analysis(video, "squat", cfg, tmp_path / "artifacts",
                          estimator=FakePoseEstimator())
    assert result["model"]["backend"] == "fake TEST ONLY"
    folder = Path(result["artifacts"]["result"]).parent
    for filename in ("result.json", "report.html", "signals.csv", "angle.png",
                     "annotated.mp4", "keypoints_raw.jsonl"):
        assert (folder / filename).is_file(), filename
    assert json.loads((folder / "result.json").read_text())["status"] == "completed"
