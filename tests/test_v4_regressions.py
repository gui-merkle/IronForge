"""Testes de regressao V4: sem alegar validacao biomecanica de pessoa real."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from ironforge.analyzers.state_machine import BarCrossingAnalyzer, CycleAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.pipeline.service import run_analysis
from ironforge.pose.keypoints import COCO17
from ironforge.pose.rtmpose_onnx import RTMPoseONNX
from ironforge.reporting.video_codec import (
    convert_legacy_video, validate_video,
)
from ironforge.signals.extract import build_signal, estimate_face_chin_offset


def make_sample(y):
    points = {key: Point(80 + (i % 4) * 9, 110 + i * 4, 0.98)
              for i, key in enumerate(COCO17)}
    points["nose"] = Point(112, y, 0.98)
    points["left_eye"] = Point(102, y - 10, 0.95)
    points["right_eye"] = Point(122, y - 10, 0.95)
    return points


class SyntheticPoseEstimator:
    """Somente para teste: gera pontos sintéticos previsíveis."""
    model_info = {"backend": "TEST_DOUBLE"}
    nose_ys = ([120] * 6 + [110, 95, 78, 62, 55, 55, 70, 98, 120] +
               [120] * 3 + [110, 95, 78, 62, 55, 55, 70, 98, 120] + [120] * 3)

    def estimate(self, image, frame, timestamp):
        y = self.nose_ys[min(frame, len(self.nose_ys) - 1)]
        return PoseFrame(frame, timestamp, [80, 25, 140, 215],
                         make_sample(y), .96, 1)


def test_export_h264_browser_playable_and_skeleton_is_drawn(tmp_path):
    video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             12.0, (240, 240))
    assert writer.isOpened()
    estimator = SyntheticPoseEstimator()
    for _ in estimator.nose_ys:
        writer.write(np.full((240, 240, 3), 12, np.uint8))
    writer.release()
    cfg = load_config()
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = 0.35
    cfg["video"]["sample_fps"] = 12
    result = run_analysis(video, "pull_up", cfg, tmp_path / "out", estimator=estimator)
    produced = Path(result["artifacts"]["annotated_video"])
    info = validate_video(produced, expected_frames=len(estimator.nose_ys))
    assert info["codec"] in ("h264", "avc1")
    capture = cv2.VideoCapture(str(produced))
    capture.set(cv2.CAP_PROP_POS_FRAMES, 5)
    ok, image = capture.read()
    capture.release()
    assert ok and image is not None
    # Fundo tem intensidade 12; linha e esqueleto produzem cores visiveis.
    assert image[120, 112].max() > 100
    # Em video 240x240 a linha (84 px) nao pode ficar escondida pelo painel.
    assert image[84, 200][1] > 110
    assert result["count"] == 2
    assert "<video controls" in Path(result["artifacts"]["report"]).read_text()


def test_legacy_mp4v_can_be_converted_without_ia(tmp_path):
    legacy = tmp_path / "annotated.mp4"
    w = cv2.VideoWriter(str(legacy), cv2.VideoWriter_fourcc(*"mp4v"),
                        15.0, (240, 240))
    assert w.isOpened()
    for i in range(12):
        frame = np.full((240, 240, 3), 70 + i * 3, np.uint8)
        w.write(frame)
    w.release()
    output = convert_legacy_video(legacy)
    assert output.name == "annotated_h264.mp4"
    assert validate_video(output, expected_frames=12)["codec"] in ("avc1", "h264")
    assert convert_legacy_video(legacy) == output
    assert legacy.exists()


def test_chin_offset_from_real_points_handles_lost_eyes():
    poses = [PoseFrame(i, i / 20, None, make_sample(95 + i), .95, 1)
             for i in range(5)]
    pose_without_eyes = PoseFrame(10, .5, None, {"nose": Point(112, 65, .93)}, .93, 1)
    offset = estimate_face_chin_offset(poses + [pose_without_eyes], .45, 240)
    assert offset == pytest.approx(12.5)
    signal = build_signal(pose_without_eyes, "pull_up", .45, image_height=240,
                          face_offset_px=offset)
    assert signal.chin_source == "calibrated_nose"
    assert signal.chin_y_fraction == pytest.approx(77.5 / 240)
    assert signal.chin_confidence < .93
    assert build_signal(pose_without_eyes, "pull_up", .45, image_height=240).chin_y_fraction is None


def test_count_two_bars_with_one_missing_face_frame_between_samples():
    cfg = load_config()["analysis"]["pull_up"]
    cfg["bar_y_fraction"] = 0.30
    algo = BarCrossingAnalyzer(cfg, stable=2, max_gap=.30)
    ys = ([.42] * 4 + [.35, .32, None, .27, .26, .25, .33, .42, .42, .42,
          .35, .32, .28, .27, .25, .35, .42])
    for i, y in enumerate(ys):
        algo.feed(Signal(i, i / 20, None, chin_y_fraction=y,
                         chin_confidence=.9 if y is not None else 0))
    assert len(algo.finish()) == 2


def test_min_ascent_control_really_changes_the_result():
    cfg = load_config()["analysis"]["pull_up"]
    cfg["bar_y_fraction"] = .30
    samples = [.313, .313, .313, .298, .293, .292, .29, .35]
    def count(ascent):
        rules = dict(cfg, min_ascent_fraction=ascent)
        algo = BarCrossingAnalyzer(rules, stable=2, max_gap=.30)
        for i, y in enumerate(samples):
            algo.feed(Signal(i, i / 20, None, chin_y_fraction=y, chin_confidence=.95))
        return len(algo.finish())
    assert count(.02) == 1
    assert count(.03) == 0


def test_squat_counts_return_when_70_percent_of_excursion_recovered():
    cfg = load_config()["analysis"]["squat"]
    phases = ([168] * 4 + [157, 142, 127, 111, 95, 84, 78] +
              [91, 105, 124, 136, 143, 146, 145, 144, 144])
    def observed(return_fraction):
        algo = CycleAnalyzer("squat", dict(cfg, return_fraction=return_fraction),
                             stable=2, max_gap=.3)
        for i, angle in enumerate(phases):
            algo.feed(Signal(i, i / 20, float(angle), quality=.98))
        return algo.finish()
    assert len(observed(.70)) == 1
    assert observed(.70)[0].status == "parcial"
    assert len(observed(.95)) == 0


class DummyDetector:
    def __call__(self, image):
        return np.array([[10, 20, 80, 210, .98], [140, 20, 220, 210, .95]])


class DummyPose:
    def __call__(self, image, bboxes):
        return np.full((1, 17, 2), 35.0), np.full((1, 17), .95)


def test_roi_rejects_shadow_outside_selected_area():
    pose = object.__new__(RTMPoseONNX)
    pose.detector = DummyDetector()
    pose.pose = DummyPose()
    pose.region = None
    frame = np.zeros((240, 240, 3), dtype=np.uint8)
    assert pose.estimate(frame, 0, 0).person_count == 2
    pose.region = [0, 0, .40, 1]
    selected = pose.estimate(frame, 0, 0)
    assert selected.person_count == 1
    assert len(selected.keypoints) == 17
