"""Regressoes de ciclos 2D: cenarios sinteticos, nao validacao de videos reais."""
from copy import deepcopy

from ironforge.analyzers.pull_up_hybrid import HybridPullUpAnalyzer
from ironforge.analyzers.state_machine import CycleAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Signal


def squat(angles, *, rules=None):
    limits = deepcopy(rules or load_config()["analysis"]["squat"])
    tracker = CycleAnalyzer("squat", limits, stable=2, max_gap=.3)
    for i, angle in enumerate(angles):
        tracker.feed(Signal(i, i / 15.0, angle, quality=.99))
    return tracker.finish(), tracker


def test_shallow_squat_never_complete_just_because_130_bottom_limit_passed():
    # Antes: fundo 118 passa bottom_angle=130, e o aviso da meta 100
    # nao alterava status="completa". Agora fica parcial.
    angles = [170] * 4 + [162, 150, 139, 125, 118, 117, 120, 130, 145, 158, 170, 172]
    reps, _ = squat(angles)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert "profundidade_experimental" in {e.code for e in reps[0].errors}
    assert reps[0].metrics["required_depth_angle_deg"] == 100.0


def test_deep_squat_with_full_observed_start_and_return_is_complete():
    angles = ([170] * 4 + [162, 148, 130, 100, 75, 50, 45, 48, 66, 90, 125,
                           148, 164, 170, 173, 173])
    reps, tracker = squat(angles)
    assert len(reps) == 1
    assert reps[0].status == "completa"
    assert reps[0].min_angle <= 50
    assert tracker.inconclusive == 0


def test_deep_squat_without_final_extension_is_not_automatically_complete():
    angles = ([170] * 4 + [158, 135, 100, 60, 45, 50, 70, 100, 119,
                           135, 143, 141, 141, 142])
    reps, tracker = squat(angles)
    assert all(rep.status != "completa" for rep in reps)
    assert reps or tracker.inconclusive


def test_depth_threshold_changes_classification_with_identical_angles():
    angles = [170] * 4 + [162, 150, 139, 120, 108, 106, 108, 120, 145, 160, 170, 172]
    limits = deepcopy(load_config()["analysis"]["squat"])
    strict, _ = squat(angles, rules=limits)
    limits["minimum_depth_angle"] = 115
    permissive, _ = squat(angles, rules=limits)
    assert len(strict) == len(permissive) == 1
    assert strict[0].status == "parcial"
    assert permissive[0].status == "completa"


CYCLE = [(166, .65), (167, .65), (150, .62), (125, .57),
         (106, .52), (97, .48), (95, .47), (97, .47),
         (120, .53), (138, .57), (154, .60), (166, .64), (167, .65)]


def hybrid(rows, face):
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["bar_y_fraction"] = 0.30
    tracker = HybridPullUpAnalyzer(rules, stable=2, max_gap=.3, preferred_side="left")
    for i, ((angle, y), cy) in enumerate(zip(rows, face)):
        tracker.feed(Signal(i, i / 10, angle, left_angle=angle,
                            right_angle=angle, shoulder_y_fraction=y,
                            chin_y_fraction=cy, chin_confidence=.97,
                            quality=.95))
    return tracker.finish(), tracker


def test_face_visible_first_cycle_hidden_second_does_not_lose_second_repetition():
    rows = CYCLE + CYCLE
    first = [.42 if angle >= 120 else .20 for angle, _ in CYCLE]
    second = [.42 if angle >= 130 else None for angle, _ in CYCLE]
    reps, tracker = hybrid(rows, first + second)
    assert len(reps) == 2
    assert tracker.face_repetitions == 1
    assert tracker.body_repetitions == 1
    assert reps[0].metrics["validation_reference"] == "passagem_queixo_estimado"
    assert reps[1].metrics["validation_reference"] == "ciclo_cotovelo_ombro_sem_rosto"


def test_one_event_visible_to_both_methods_counts_once():
    face = [.42 if a >= 120 else .20 for a, _ in CYCLE]
    # Um trecho facial no topo pode faltar; ha ainda uma ultrapassagem observada.
    face[6] = None
    reps, tracker = hybrid(CYCLE, face)
    assert len(reps) == 1
    assert tracker.face_repetitions == 1
    assert tracker.body_repetitions == 0


def test_face_visible_but_chin_stays_below_line_does_not_trigger_body_fallback():
    reps, tracker = hybrid(CYCLE, [.42] * len(CYCLE))
    assert reps == []
    assert tracker.body_repetitions == 0


def test_missing_face_and_missing_body_at_top_does_not_invent_repetition():
    rows = [(a, y) for a, y in CYCLE]
    face = [None] * len(rows)
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["bar_y_fraction"] = .30
    tracker = HybridPullUpAnalyzer(rules, 2, .3, "left")
    for i, ((a, y), cy) in enumerate(zip(rows, face)):
        if 4 <= i <= 7:
            a = None
            y = None
        tracker.feed(Signal(i, i * .1, a, left_angle=a,
                            right_angle=a, shoulder_y_fraction=y,
                            chin_y_fraction=cy, quality=.95))
    assert tracker.finish() == []


def test_pipeline_report_counts_face_and_occluded_cycles_without_duplication(tmp_path):
    """Verifica exportacao/fluxo completo sem RTMPose verdadeiro."""
    from math import sin, cos, radians
    import cv2
    import numpy as np
    from ironforge.domain.models import Point, PoseFrame
    from ironforge.pipeline.service import run_analysis

    class SyntheticAlternatingFace:
        model_info = {"backend": "SYNTHETIC TEST ONLY"}
        def estimate(self, image, frame, timestamp):
            angle, y = (CYCLE + CYCLE)[frame]
            points = {}
            for side, x in (("left", 220), ("right", 420)):
                sy, ey = 480 * y, 480 * y + 35
                a = radians(angle)
                points[f"{side}_shoulder"] = Point(x, sy, .98)
                points[f"{side}_elbow"] = Point(x, ey, .98)
                points[f"{side}_wrist"] = Point(x + 40 * sin(a), ey - 40 * cos(a), .98)
            # Primeira repeticao: rosto observavel; segunda: rosto some no topo.
            if frame < len(CYCLE) or angle >= 130:
                nose_y = 480 * (.40 if angle >= 120 else .19)
                points["nose"] = Point(320, nose_y, .99)
                points["left_eye"] = Point(310, nose_y - 12, .99)
                points["right_eye"] = Point(330, nose_y - 12, .99)
            return PoseFrame(frame, timestamp, [80, 25, 560, 465], points, .99, 1)

    video = tmp_path / "alternating_face.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10.0, (640, 480))
    assert writer.isOpened()
    for _ in CYCLE + CYCLE:
        writer.write(np.full((480, 640, 3), 22, np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = .30
    result = run_analysis(video, "pull_up", cfg, tmp_path / "out",
                          estimator=SyntheticAlternatingFace())
    assert result["count"] == 2
    assert result["summary"]["face_crossings_counted"] == 1
    assert result["summary"]["body_cycles_counted"] == 1
    assert result["summary"]["head_occlusion_fallback_used"] is True
    assert result["quality"]["usable_signal_kind"] == "queixo_ou_ciclo_corporal_oclusao"
    html = open(result["artifacts"]["report"], encoding="utf-8").read()
    assert "Ciclo corporal sem verificacao do queixo" in html
    assert "Passagem pela linha estimada" in html
