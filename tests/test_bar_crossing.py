"""Casos sintéticos de teste, NAO validacao de video real de atleta."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ironforge.analyzers.state_machine import BarCrossingAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.pipeline.service import AnalysisError, reanalyze_from_result, run_analysis
from ironforge.persistence.database import SQLiteRepository
from ironforge.signals.extract import build_signal


def analyze_chin(y_sequence, *, bar=0.30, angle=None):
    rules = dict(load_config()["analysis"]["pull_up"])
    rules["bar_y_fraction"] = bar
    algo = BarCrossingAnalyzer(rules, stable=2, max_gap=0.30)
    signals = [Signal(i, i / 12, angle, quality=0.95,
                      chin_y_fraction=y, chin_confidence=0.97 if y is not None else 0)
               for i, y in enumerate(y_sequence)]
    for signal in signals:
        algo.feed(signal)
    return algo.finish(), algo, signals


def test_two_passes_counted_without_full_cycle_or_elbow_angle():
    # A descida de 0.4 rearma a contagem, mesmo sem retorno angular/posicao inicial.
    one = [0.44] * 3 + [0.38, 0.31, 0.29, 0.28, 0.27, 0.26]
    two = [0.31, 0.34, 0.39, 0.38, 0.30, 0.29, 0.28, 0.26, 0.35]
    reps, algo, _ = analyze_chin(one + two, angle=None)
    assert len(reps) == 2
    assert reps[0].end == reps[0].transition
    assert reps[1].end > reps[0].end
    assert all(r.metrics["extension_time_s"] is None for r in reps)
    assert algo.inconclusive == 0


def test_one_frame_above_bar_is_counted_at_12_fps():
    reps, _, _ = analyze_chin([0.40] * 3 + [0.31, 0.27, 0.31, 0.40])
    assert len(reps) == 1


def test_hysteresis_prevents_duplicate_count_at_top():
    series = [0.40] * 3 + [0.28] * 5 + [0.300, 0.296, 0.31, 0.295] * 4
    reps, _, _ = analyze_chin(series)
    assert len(reps) == 1


def test_starts_above_bar_requires_observed_below_before_count():
    reps, _, _ = analyze_chin([0.20] * 5 + [0.34] * 3 + [0.28] * 3)
    assert len(reps) == 1
    assert reps[0].start > 0


def test_missing_face_and_gap_do_not_invent_event():
    reps, _, signals = analyze_chin([0.40] * 3 + [None] * 6 + [0.22] * 3)
    assert reps == []
    assert signals[3].state == "rosto_sem_dados"


def test_bar_height_control_changes_actual_event_count():
    series = [0.44] * 3 + [0.38, 0.32, 0.29, 0.28, 0.27]
    assert len(analyze_chin(series, bar=0.30)[0]) == 1
    assert len(analyze_chin(series, bar=0.20)[0]) == 0


def test_face_proxy_uses_real_keypoints_and_does_not_invent_missing_face():
    pts = {
        "nose": Point(100, 70, .9), "left_eye": Point(90, 58, .94),
        "right_eye": Point(110, 58, .93),
    }
    p = PoseFrame(0, 0, None, pts, .9, 1)
    s = build_signal(p, "pull_up", .45, image_width=240, image_height=240)
    assert s.chin_y_fraction == pytest.approx(85 / 240)
    assert s.angle is None  # falta cotovelo nao deve destruir a contagem do rosto
    p2 = PoseFrame(0, 0, None, {"nose": Point(100, 70, .9)}, .9, 1)
    assert build_signal(p2, "pull_up", .45, image_height=240).chin_y_fraction is None


class FaceOnlyFakeEstimator:
    """Test double explicito: geometria facial sintetica, jamais inferencia real."""
    model_info = {"backend": "synthetic TEST ONLY"}
    nose_y = ([115] * 4 + [106, 95, 80, 65, 51, 49, 48, 58,
              83, 105, 115, 110, 95, 78, 61, 50, 48, 48, 65, 100, 115] + [115] * 4)

    def estimate(self, image, frame, timestamp):
        nose_y = self.nose_y[min(frame, len(self.nose_y) - 1)]
        points = {
            "nose": Point(100, nose_y, 0.98),
            "left_eye": Point(90, nose_y - 12, 0.95),
            "right_eye": Point(110, nose_y - 12, 0.94),
        }
        return PoseFrame(frame, timestamp, [50, 15, 160, 180], points, 0.96, 1)


def test_full_reporting_and_reanalysis_without_inference(tmp_path):
    video = tmp_path / "synthetic_face.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             12.0, (240, 240))
    assert writer.isOpened()
    estimator = FaceOnlyFakeEstimator()
    for _ in estimator.nose_y:
        writer.write(np.zeros((240, 240, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 12
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = 0.30
    db = SQLiteRepository(tmp_path / "out" / "history.sqlite")
    old = run_analysis(video, "pull_up", cfg, tmp_path / "out", estimator=estimator,
                       repository=db)
    assert old["status"] == "completed"
    assert db.get(old["id"])["count"] == 2
    assert old["count"] == 2
    assert old["quality"]["usable_signal_kind"] == "queixo_estimado"
    assert old["repetitions"][0]["end"] == old["repetitions"][0]["transition"]
    report = Path(old["artifacts"]["report"]).read_text(encoding="utf-8")
    assert "Ultrapassagens confirmadas" in report
    assert "O COCO17 nao possui um keypoint do queixo" in report
    assert Path(old["artifacts"]["annotated_video"]).stat().st_size > 0
    new_cfg = load_config()
    new_cfg["analysis"]["pull_up"]["bar_y_fraction"] = 0.15
    newer = reanalyze_from_result(old["artifacts"]["result"], new_cfg,
                                  tmp_path / "out", repository=db)
    assert newer["count"] == 0
    assert newer["model"]["reused_from_analysis"] == old["id"]
    assert db.get(old["id"])["count"] == 2
    assert db.get(newer["id"])["count"] == 0


def test_user_must_mark_bar_position(tmp_path):
    cfg = load_config()
    with pytest.raises(AnalysisError, match="marque a altura da barra"):
        run_analysis(tmp_path / "fake.mp4", "pull_up", cfg, tmp_path / "results")
