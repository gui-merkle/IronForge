"""Testes sinteticos: nao representam validacao biomecanica de videos reais."""
from __future__ import annotations

from copy import deepcopy
from math import cos, radians, sin
from pathlib import Path

import cv2
import numpy as np

from ironforge.analyzers.pull_up_occluded import OccludedHeadPullUpAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.persistence.database import SQLiteRepository
from ironforge.pipeline.service import reanalyze_from_result, run_analysis


CYCLE = [(166, .65), (167, .65), (150, .62), (125, .57),
         (106, .52), (97, .48), (95, .47), (97, .47),
         (120, .53), (138, .57), (154, .60), (166, .64), (167, .65)]


def signals(rows):
    return [Signal(i, i * .1, angle, left_angle=angle, right_angle=angle,
                   shoulder_y_fraction=y, quality=.95, chin_y_fraction=None)
            for i, (angle, y) in enumerate(rows)]


def analyze(rows, *, strict=False, threshold=155):
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["require_arm_extension"] = strict
    rules["arm_extension_min_angle"] = threshold
    analyzer = OccludedHeadPullUpAnalyzer(rules, stable=2, max_gap=.3)
    for sample in signals(rows):
        analyzer.feed(sample)
    return analyzer.finish(), analyzer


def test_covered_face_can_still_count_observed_complete_body_cycle():
    reps, model = analyze(CYCLE)
    assert len(reps) == 1
    assert reps[0].status == "completa"
    assert reps[0].metrics["validation_reference"] == "ciclo_cotovelo_ombro_sem_rosto"
    assert reps[0].metrics["estimated_chin_y_percent_frame"] is None
    assert reps[0].metrics["shoulder_ascent_percent_frame"] > 10
    assert model.inconclusive == 0


def test_elbow_angle_only_without_shoulder_lift_is_not_counted():
    reps, model = analyze([(angle, .65) for angle, _ in CYCLE])
    assert reps == []
    assert model.inconclusive == 0


def test_shoulder_lift_only_without_elbow_flexion_is_not_counted():
    reps, _ = analyze([(165, y) for _, y in CYCLE])
    assert reps == []


def test_flexion_without_final_return_is_inconclusive():
    reps, model = analyze(CYCLE[:9])
    assert reps == []
    assert model.inconclusive == 1


def test_missing_real_shoulder_at_top_cannot_be_synthesized():
    seq = signals(CYCLE)
    for sample in seq[4:8]:
        sample.shoulder_y_fraction = None
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    model = OccludedHeadPullUpAnalyzer(rules, stable=2, max_gap=.3)
    for sample in seq:
        model.feed(sample)
    assert model.finish() == []


def test_two_independent_cycles_and_strict_bilateral_mode():
    reps, _ = analyze(CYCLE + CYCLE, strict=True)
    assert len(reps) == 2
    assert all(r.status == "completa" for r in reps)
    signal = signals(CYCLE)
    for sample in signal[-2:]:
        sample.right_angle = None
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["require_arm_extension"] = True
    model = OccludedHeadPullUpAnalyzer(rules, stable=2, max_gap=.3)
    for sample in signal:
        model.feed(sample)
    assert model.finish() == []
    assert model.inconclusive == 1


class FakeHeadOccludedPose:
    """Somente geometria sintetica para exercitar integração, sem YOLOX."""
    model_info = {"backend": "SYNTHETIC TEST ONLY"}

    def estimate(self, image, frame, timestamp):
        idx = min(frame, len(CYCLE) - 1)
        elbow_angle, y = CYCLE[idx]
        points = {}
        for side, x in (("left", 220), ("right", 420)):
            sy = 480 * y
            ey = sy + 35
            radius = radians(elbow_angle)
            points[f"{side}_shoulder"] = Point(x, sy, .98)
            points[f"{side}_elbow"] = Point(x, ey, .98)
            points[f"{side}_wrist"] = Point(x + 40 * sin(radius),
                                             ey - 40 * cos(radius), .98)
        return PoseFrame(frame, timestamp, [90, 30, 560, 465], points, .99, 1)


def test_real_pipeline_format_with_no_face_and_reanalysis(tmp_path):
    video = tmp_path / "synthetic_no_face.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10., (640, 480))
    assert writer.isOpened()
    for _ in CYCLE:
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = .30
    cfg["analysis"]["pull_up"]["enable_occluded_head_fallback"] = True
    database = SQLiteRepository(tmp_path / "results.db")
    result = run_analysis(video, "pull_up", cfg, tmp_path / "out",
                          estimator=FakeHeadOccludedPose(), repository=database)
    assert result["summary"]["head_occlusion_fallback_used"] is True
    assert result["quality"]["usable_signal_kind"] == "ciclo_ombro_cotovelo_sem_face"
    assert result["summary"]["complete_reps_observed"] == 1
    assert result["count"] == 1
    assert result["quality"]["frames_with_face_reference"] == 0
    assert all(r["metrics"]["clearance_percent_frame"] is None
               for r in result["repetitions"])
    assert "NAO confirma que o queixo ultrapassou" in ' '.join(result["warnings"])
    html = Path(result["artifacts"]["report"]).read_text(encoding="utf-8")
    assert "PROTOCOLO ALTERNATIVO" in html
    assert "Ciclos corporais 2D" in html
    assert Path(result["artifacts"]["annotated_video"]).is_file()
    changed = deepcopy(cfg)
    changed["analysis"]["pull_up"]["occluded_min_shoulder_ascent_fraction"] = .20
    updated = reanalyze_from_result(result["artifacts"]["result"],
                                    changed, tmp_path / "out", repository=database)
    assert updated["summary"]["head_occlusion_fallback_used"] is True
    assert updated["count"] == 0
    assert database.get(result["id"])["count"] == 1


def test_disable_alternative_does_not_claim_chin_crossing(tmp_path):
    video = tmp_path / "synthetic_no_face.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10., (640, 480))
    for _ in CYCLE:
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = .30
    cfg["analysis"]["pull_up"]["enable_occluded_head_fallback"] = False
    result = run_analysis(video, "pull_up", cfg, tmp_path / "out",
                          estimator=FakeHeadOccludedPose())
    assert result["summary"]["head_occlusion_fallback_used"] is False
    assert result["summary"]["complete_reps_observed"] == 0
    assert result["count"] is None  # sem cobertura facial, deve pedir revisao

class FakePartiallyCoveredHead(FakeHeadOccludedPose):
    def estimate(self, image, frame, timestamp):
        pose = super().estimate(image, frame, timestamp)
        # Rosto visivel nos momentos inferiores, mas encoberto na subida.
        if frame in (0, 1, 2, 10, 11, 12):
            pose.keypoints["nose"] = Point(320, 205, .99)
            pose.keypoints["left_eye"] = Point(310, 193, .99)
            pose.keypoints["right_eye"] = Point(330, 193, .99)
        return pose


def test_partial_face_visibility_only_at_bottom_selects_body_protocol(tmp_path):
    video = tmp_path / "partial_face.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10., (640, 480))
    for _ in CYCLE:
        writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = .30
    result = run_analysis(video, "pull_up", cfg, tmp_path / "out",
                          estimator=FakePartiallyCoveredHead())
    assert result["summary"]["head_occlusion_fallback_used"] is True
    assert result["summary"]["head_occlusion_fallback_reason"] == "topo_ocluso_sem_queixo"
    assert result["summary"]["bar_above_samples"] is None
    assert result["quality"]["frames_with_face_reference"] >= 3
    assert result["count"] == 1


def test_observed_return_without_full_extension_is_partial_not_complete():
    seq = CYCLE[:-2] + [(149, .64), (150, .65)]
    reps, model = analyze(seq)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert reps[0].errors[0].code == "extensao_final_insuficiente"
    assert model.inconclusive == 0
