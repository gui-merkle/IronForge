"""Cenarios sinteticos SOMENTE para validacao de logica, nao de precisao de IA."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ironforge.analyzers.state_machine import CycleAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.pipeline.service import reanalyze_from_result, run_analysis
from ironforge.signals.extract import build_signal, choose_squat_side, smooth_signals


def analyze(angles, exercise="squat", stable=2, max_gap=0.3):
    cfg = load_config()
    machine = CycleAnalyzer(exercise, cfg["analysis"][exercise], stable, max_gap)
    signals = [Signal(i, i / 12, a, quality=0.95) for i, a in enumerate(angles)]
    for signal in signals:
        machine.feed(signal)
    return machine.finish(), machine


def test_full_squat_and_tempo_metrics():
    seq = [170]*4 + [164, 156, 145, 130, 110, 90, 88, 93, 105, 126, 142, 155, 167, 171, 172]
    reps, tracker = analyze(seq)
    assert len(reps) == 1
    rep = reps[0]
    assert rep.status == "completa"
    assert rep.metrics["duration_s"] > 0.5
    assert rep.metrics["flexion_time_s"] > 0
    assert rep.metrics["extension_time_s"] > 0
    assert rep.metrics["amplitude_deg"] > 75
    assert tracker.inconclusive == 0


def test_shallow_squat_is_partial_instead_of_zero():
    seq = [170]*4 + [162, 152, 146, 143, 142, 145, 151, 158, 167, 171, 172]
    reps, _ = analyze(seq)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert any(e.code == "flexao_insuficiente" for e in reps[0].errors)


def test_pull_up_realistic_angle_pattern_and_asymmetry():
    seq = [165]*4 + [158, 148, 132, 112, 90, 80, 73, 75, 86, 104, 123, 145, 157, 164, 169]
    reps, _ = analyze(seq, "pull_up")
    assert len(reps) == 1
    assert reps[0].status == "completa"
    assert reps[0].metrics["amplitude_deg"] > 80


def test_insufficient_return_remains_inconclusive():
    seq = [170]*4 + [160, 140, 115, 90, 92, 100, 115, 130, 133, 129, 122]
    reps, tracker = analyze(seq)
    assert reps == []
    assert tracker.inconclusive >= 1


def test_small_noise_is_not_repetition():
    reps, _ = analyze([165, 167, 165, 167, 169, 166] * 5)
    assert reps == []


def test_short_gap_is_interpolated_but_real_coverage_can_be_tracked():
    series = [Signal(i, i/12, value, quality=1 if value is not None else 0)
              for i, value in enumerate((160, 140, None, 100, 80))]
    raw_valid = sum(s.angle is not None for s in series)
    smooth_signals(series, 1, 0.3)
    assert series[2].interpolated is True
    assert series[2].angle == pytest.approx(120)
    assert raw_valid == 4
    assert series[2].quality < 1


def test_long_gap_stays_missing():
    series = [Signal(i, i/12, value, quality=1) for i, value in enumerate(
        (160, None, None, None, None, 100))]
    smooth_signals(series, 3, 0.3)
    assert all(series[i].angle is None for i in range(1, 5))


def test_single_side_stable_over_frames():
    poses = []
    for i in range(5):
        pts = {
            "left_hip": Point(10, 5, 0.9), "left_knee": Point(10, 10, 0.9),
            "left_ankle": Point(12, 14, 0.9),
        }
        if i == 0:
            pts.update({
                "right_hip": Point(50, 5, 0.99), "right_knee": Point(50, 10, 0.99),
                "right_ankle": Point(48, 14, 0.99),
            })
        poses.append(PoseFrame(i, i/12, None, pts, 0.9, 1))
    assert choose_squat_side(poses, 0.5) == "left"
    assert build_signal(poses[1], "squat", 0.5, preferred_side="left").angle is not None
    assert build_signal(poses[1], "squat", 0.5, preferred_side="right").angle is None


class FakePoseEstimator:
    """Synthetic ONLY / test-double, never used in production."""
    model_info = {"backend": "fake TEST ONLY"}

    def estimate(self, image, frame, timestamp):
        # Uma repeticao em 36 frames, duas transicoes visiveis.
        sequence = [170]*5 + [160, 147, 132, 112, 94, 90, 91, 103, 126, 146, 160, 170]*2
        degrees = sequence[min(frame, len(sequence) - 1)]
        rad = np.deg2rad(degrees)
        knee = Point(80, 100, 1)
        hip = Point(80, 60, 1)
        ankle = Point(80 + 40*np.sin(rad), 100 - 40*np.cos(rad), 1)
        pts = {"left_hip": hip, "left_knee": knee, "left_ankle": ankle,
               "left_shoulder": Point(80, 40, 1)}
        return PoseFrame(frame, timestamp, [50, 20, 110, 170], pts, 1.0, 1)


def test_reanalysis_reuses_raw_keypoints_without_inference(tmp_path):
    video = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             12.0, (240, 240))
    assert writer.isOpened()
    for _ in range(38):
        writer.write(np.zeros((240, 240, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 12
    result = run_analysis(video, "squat", cfg, tmp_path / "results", estimator=FakePoseEstimator())
    assert result["count"] >= 1
    new_cfg = load_config()
    new_cfg["analysis"]["squat"]["ready_angle"] = 180
    rescored = reanalyze_from_result(result["artifacts"]["result"], new_cfg,
                                    tmp_path / "results")
    assert rescored["id"] != result["id"]
    assert rescored["model"]["reused_from_analysis"] == result["id"]
    assert rescored["summary"]["complete_reps_observed"] == 0
    assert rescored["partial_count"] >= 1
    assert Path(rescored["artifacts"]["report"]).exists()
    assert "Repeticoes completas" in Path(rescored["artifacts"]["report"]).read_text()


def test_shadow_like_second_detection_does_not_crash_reporting(tmp_path):
    video = tmp_path / "multi.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             12.0, (240, 240))
    assert writer.isOpened()
    for _ in range(12):
        writer.write(np.zeros((240, 240, 3), dtype=np.uint8))
    writer.release()

    class FakeMultiplePersons:
        model_info = {"backend": "fake TEST ONLY"}

        def estimate(self, image, frame, timestamp):
            return PoseFrame(frame, timestamp, None, {}, 0.0, 2)

    result = run_analysis(video, "squat", load_config(), tmp_path / "artifacts",
                          estimator=FakeMultiplePersons())
    assert result["status"] == "review"
    assert result["count"] is None
    assert result["quality"]["multiple_person_frames"] == 12
    assert any("multiplas pessoas" in line for line in result["warnings"])
    assert Path(result["artifacts"]["report"]).exists()


def test_pullup_small_amplitude_classified_partial_even_if_bent_enough():
    # Topo 112° e inicio 158° (amplitude < 55°), logo movimento observado,
    # mas nao pode ser classificado como repeticao completa.
    seq = [158]*4 + [151, 137, 120, 114, 112, 115, 127, 143, 152, 159, 160]
    reps, _ = analyze(seq, "pull_up")
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert any(e.code == "amplitude" for e in reps[0].errors)
