"""Testes sintéticos de caixas de deteccao; NAO validam pessoas em video real."""
from __future__ import annotations

import numpy as np

from ironforge.pose.rtmpose_onnx import RTMPoseONNX
from ironforge.pose.selection import select_primary_box


def box(x1, y1, x2, y2):
    return [x1, y1, x2, y2]


def test_secondary_small_box_does_not_suppress_main_athlete():
    major = box(15, 20, 210, 220)
    shadow = box(240, 50, 269, 80)
    result = select_primary_box(np.asarray([shadow, major]))
    assert result.box == major
    assert result.raw_count == 2
    assert result.method == "atleta_predominante"


def test_temporal_tracking_has_priority_over_similar_size_secondary():
    previous = box(12, 14, 112, 188)
    main = box(14, 16, 114, 190)
    other = box(185, 10, 285, 184)
    result = select_primary_box(np.asarray([other, main]), previous)
    assert result.box == main
    assert result.method == "rastreamento_temporal"


def test_no_arbitrary_choice_between_two_similar_untracked_people():
    boxes = np.asarray([box(0, 0, 110, 200), box(150, 0, 260, 200)])
    result = select_primary_box(boxes)
    assert result.box is None
    assert result.method == "multiplos_atletas_ambiguos"


def test_two_identical_detector_boxes_collapsed_as_duplicate():
    major = box(20, 30, 180, 220)
    duplicate = box(24, 32, 182, 222)
    result = select_primary_box(np.asarray([major, duplicate]))
    assert result.box == major
    assert result.method == "duplicata_suprimida"


def test_boxes_empty_and_invalid_are_not_fabricated():
    assert select_primary_box(np.empty((0, 5))).box is None
    assert select_primary_box(np.asarray([[3, 3, 2, 2]])).box is None


def test_estimator_runs_pose_on_main_when_yolox_reports_extra_box():
    # O adaptador nao instancia modelos reais: apenas exercita a integracao.
    est = object.__new__(RTMPoseONNX)
    est.region = None
    major = box(12, 10, 212, 225)
    extra = box(232, 12, 265, 65)
    est.detector = lambda image: np.asarray([major, extra], dtype=np.float32)
    called = []
    def stub_pose(image, *, bboxes):
        called.append(bboxes)
        return np.zeros((1, 17, 2), dtype=np.float32), np.full((1, 17), .98, dtype=np.float32)
    est.pose = stub_pose
    pose = est.estimate(np.zeros((240, 300, 3), np.uint8), 1, .05)
    assert len(called) == 1
    assert called[0] == [major]
    assert pose.person_count == 1
    assert pose.raw_person_count == 2
    assert len(pose.keypoints) == 17
    assert pose.selection_method == "atleta_predominante"


def test_estimator_keeps_pose_missing_if_two_subjects_indistinguishable():
    est = object.__new__(RTMPoseONNX)
    est.region = None
    est.detector = lambda image: np.asarray([
        box(2, 4, 108, 220), box(170, 4, 276, 220)], dtype=np.float32)
    est.pose = lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Nao inferir"))
    measured = est.estimate(np.zeros((240, 300, 3), np.uint8), 1, .05)
    assert measured.keypoints == {}
    assert measured.person_count == 2
    assert measured.selection_method == "multiplos_atletas_ambiguos"


def test_selected_secondary_detections_are_logged_and_do_not_force_review(tmp_path):
    import json
    import cv2
    from ironforge.config import load_config
    from ironforge.domain.models import Point, PoseFrame
    from ironforge.pipeline.service import run_analysis, reanalyze_from_result
    from ironforge.pose.keypoints import COCO17

    video = tmp_path / "input.avi"
    encoder = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                              12., (240, 240))
    assert encoder.isOpened()
    for _ in range(12):
        encoder.write(np.zeros((240, 240, 3), dtype=np.uint8))
    encoder.release()

    class TrackedPose:
        model_info = {"backend": "test-double ONLY"}
        def estimate(self, image, frame, timestamp):
            points = {name: Point(60 + index % 4 * 10, 60 + index * 4, 0.97)
                      for index, name in enumerate(COCO17)}
            return PoseFrame(frame, timestamp, [15, 20, 220, 230],
                             points, .97, 1, raw_person_count=2,
                             selection_method="rastreamento_temporal")

    cfg = load_config()
    cfg["video"]["sample_fps"] = 12
    original = run_analysis(video, "squat", cfg, tmp_path / "out", estimator=TrackedPose())
    assert original["status"] == "completed"
    assert original["quality"]["multiple_person_frames"] == 0
    assert original["quality"]["frames_primary_selected_amid_extra_detections"] == 12
    raw = open(original["artifacts"]["keypoints_raw"], encoding="utf-8").readline()
    assert json.loads(raw)["raw_person_count"] == 2
    rescored = reanalyze_from_result(original["artifacts"]["result"], cfg, tmp_path / "out")
    assert rescored["quality"]["frames_primary_selected_amid_extra_detections"] == 12
    assert rescored["model"]["reused_from_analysis"] == original["id"]
