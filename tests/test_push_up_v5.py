"""V5: testes de logica e exportacao com sinais/poses SINTETICOS.

Nao validam RTMPose, precisao biomecanica em pessoas ou CUDA/Python 3.14.4.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from ironforge.analyzers.push_up import PushUpAnalyzer
from ironforge.config import load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.persistence.database import SQLiteRepository
from ironforge.pipeline.service import reanalyze_from_result, run_analysis
from ironforge.reporting.video_codec import validate_video
from ironforge.signals.extract import (build_signal, choose_push_up_side, smooth_signals)


FULL = ([172] * 5 + [165, 152, 140, 125, 102, 89, 82, 82, 93, 108,
        122, 138, 152, 164, 171, 172, 172])
SHALLOW = ([172] * 5 + [163, 152, 145, 137, 132, 130, 132, 142,
           158, 169, 172, 172])


def signal_track(seq, *, confidence=.98, gap_indices=(), body_deviation=8., shoulder=True):
    readings = []
    for i, degree in enumerate(seq):
        valid = i not in gap_indices
        readings.append(Signal(
            i, i / 12, float(degree) if valid else None,
            quality=confidence if valid else 0,
            left_angle=float(degree) if valid else None,
            shoulder_y_fraction=(.41 + (172 - degree) / 600 if valid and shoulder else None),
            body_alignment_deviation=body_deviation if valid else None,
        ))
    return readings


def process(seq, **kwargs):
    rules = load_config()["analysis"]["push_up"]
    algo = PushUpAnalyzer(rules, stable=2, max_gap=.30)
    for s in signal_track(seq, **kwargs):
        algo.feed(s)
    return algo.finish(), algo


def test_pushup_complete_and_measurable():
    reps, algo = process(FULL)
    assert len(reps) == 1
    rep = reps[0]
    assert rep.status == "completa"
    assert rep.metrics["amplitude_deg"] > 80
    assert rep.metrics["shoulder_descent_percent_frame"] > 3
    assert rep.metrics["body_alignment_deviation_deg"] == 8
    assert rep.metrics["flexion_time_s"] > 0
    assert rep.metrics["extension_time_s"] > 0
    assert algo.inconclusive == 0


def test_shallow_return_is_partial_with_reason():
    reps, _ = process(SHALLOW)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert "flexao_insuficiente" in {e.code for e in reps[0].errors}
    assert "amplitude_insuficiente" in {e.code for e in reps[0].errors}


def test_only_oscillations_not_counted():
    reps, algo = process([169,171,168,172,170,171,169,170] * 5)
    assert reps == []
    assert algo.inconclusive == 0


def test_consecutive_repetitions_separated_by_return():
    reps, _ = process(FULL + FULL)
    assert len(reps) == 2
    assert all(rep.status == "completa" for rep in reps)
    assert reps[0].end_frame < reps[1].start_frame


def test_lost_keypoints_do_not_create_measurements():
    signals = signal_track(FULL, gap_indices=(7,))
    smooth_signals(signals, window=3, max_gap=.3, interpolate=False)
    assert signals[7].angle is None
    assert not signals[7].interpolated
    algo = PushUpAnalyzer(load_config()["analysis"]["push_up"], 2, .3)
    for s in signals:
        algo.feed(s)
    assert len(algo.finish()) == 1  # Uma lacuna curta nao inventa angulo
    assert algo.missing_samples == 1


def test_long_occlusion_is_inconclusive_with_traceable_reason():
    signals = signal_track(FULL, gap_indices=range(10, 17))
    algo = PushUpAnalyzer(load_config()["analysis"]["push_up"], 2, .3)
    for s in signals:
        algo.feed(s)
    assert algo.finish() == []
    assert algo.inconclusive >= 1
    assert algo.inconclusive_details[0]["reason"] == "perda_prolongada_de_keypoints"


def test_cut_video_during_descent_yields_inconclusive():
    reps, algo = process(FULL[:11])
    assert reps == []
    assert algo.inconclusive == 1
    assert algo.inconclusive_details[0]["reason"] == "fim_do_video_sem_retorno"


def test_misalignment_and_missing_descent_cannot_be_complete():
    reps, _ = process(FULL, body_deviation=38, shoulder=False)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    codes = {e.code for e in reps[0].errors}
    assert "alinhamento_inadequado" in codes
    assert "descida_ombro_insuficiente" in codes
    assert reps[0].metrics["shoulder_descent_percent_frame"] is None


def mock_pose(frame, timestamp, degree):
    rad = math.radians(degree)
    elbow = Point(112, 110, .99)
    wrist = Point(152, 110, .99)
    shoulder = Point(112 + 45*math.cos(rad), 110 + 45*math.sin(rad), .99)
    ankle = Point(50, 196, .99)
    hip = Point((shoulder.x + ankle.x)/2, (shoulder.y+ankle.y)/2, .99)
    return PoseFrame(frame, timestamp, [35, 50, 165, 205], {
        "left_shoulder": shoulder, "left_elbow": elbow, "left_wrist": wrist,
        "left_hip": hip, "left_ankle": ankle,
    }, .99, 1)


def test_pushup_signal_from_coco_points_with_confidence():
    pose = mock_pose(3, .25, 86)
    assert choose_push_up_side([pose], .45) == "left"
    s = build_signal(pose, "push_up", .45, preferred_side="left", image_height=240)
    assert s.angle == pytest.approx(86)
    assert s.body_alignment_deviation == pytest.approx(0, abs=1e-5)
    assert s.shoulder_y_fraction is not None
    assert s.quality == pytest.approx(.99)
    pose.keypoints["left_elbow"] = Point(112, 110, .15)
    assert build_signal(pose, "push_up", .45, preferred_side="left").angle is None


class SyntheticPushEstimator:
    model_info = {"backend": "TEST_DOUBLE / SYNTHETIC / NOT PRODUCTION"}

    def estimate(self, image, frame, timestamp):
        return mock_pose(frame, timestamp, (FULL + FULL)[frame])


def make_video(file: Path, count: int) -> None:
    writer = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"MJPG"), 12., (240,240))
    assert writer.isOpened()
    for _ in range(count):
        writer.write(np.full((240,240,3), 18, np.uint8))
    writer.release()


def test_pushup_pipeline_h264_report_csv_history_and_reanalysis(tmp_path):
    video=tmp_path/"real_video_structure_synthetic_pose.avi"
    make_video(video, len(FULL+FULL))
    cfg=load_config()
    cfg["video"]["sample_fps"]=12
    output=tmp_path/"artifacts"
    db=SQLiteRepository(output/"history.sqlite")
    result=run_analysis(video,"push_up",cfg,output,estimator=SyntheticPushEstimator(),repository=db)
    assert result["status"]=="completed"
    assert result["count"]==2
    assert result["partial_count"]==0
    assert result["quality"]["interpolated_samples"]==0
    assert db.statistics()["exercises"]["push_up"]==1
    folder=Path(result["artifacts"]["result"]).parent
    assert validate_video(folder/"annotated.mp4",expected_frames=len(FULL+FULL))["codec"] in ("h264","avc1")
    report=(folder/"report.html").read_text(encoding="utf-8")
    assert "Flexao de bracos" in report
    assert "inconclusive.csv" in report
    assert (folder/"angle.png").exists()
    assert (folder/"evidence").is_dir()
    with (folder/"signals.csv").open(encoding="utf-8-sig") as f:
        assert "body_alignment_deviation" in csv.DictReader(f).fieldnames
    assert (folder/"repetitions.csv").exists()
    changed=load_config()
    changed["analysis"]["push_up"]["minimum_range_angle"]=115
    repeated=reanalyze_from_result(result["artifacts"]["result"],changed,output,repository=db)
    assert repeated["model"]["reused_from_analysis"]==result["id"]
    assert repeated["count"]==0
    assert repeated["partial_count"]==2
    assert db.statistics()["total"]==2


def test_asymmetry_limit_can_change_partial_to_complete_with_identical_keypoints():
    """Um único limite altera classificação, sem fabricar nem recomputar poses."""
    from copy import deepcopy

    observed = signal_track(FULL)
    # Uma observacao bilateral discrepante no mesmo ciclo, com qualidade preservada.
    for index in range(8, 14):
        observed[index].right_angle = observed[index].left_angle + 39.01
    values = load_config()["analysis"]["push_up"]

    strict = PushUpAnalyzer({**values, "maximum_asymmetry": 30.,
                             "strict_asymmetry": True}, 2, .30)
    for signal in deepcopy(observed):
        strict.feed(signal)
    strict_reps = strict.finish()
    assert len(strict_reps) == 1
    assert strict_reps[0].status == "parcial"
    assert [e.code for e in strict_reps[0].errors] == ["assimetria_cotovelos"]

    permissive = PushUpAnalyzer({**values, "maximum_asymmetry": 45.,
                                 "strict_asymmetry": True}, 2, .30)
    for signal in deepcopy(observed):
        permissive.feed(signal)
    permitted_reps = permissive.finish()
    assert len(permitted_reps) == 1
    assert permitted_reps[0].status == "completa"
    assert permitted_reps[0].errors == []
    assert permitted_reps[0].metrics["max_asymmetry_deg"] == pytest.approx(39.01)
    assert strict_reps[0].metrics["amplitude_deg"] == permitted_reps[0].metrics["amplitude_deg"]


def test_isolated_bilateral_angle_spike_is_warning_not_partial():
    readings = signal_track(FULL)
    for sample in readings:
        sample.right_angle = sample.left_angle
    readings[12].right_angle = readings[12].left_angle + 48.
    rules = dict(load_config()["analysis"]["push_up"],
                 strict_asymmetry=True, maximum_asymmetry=30.)
    algo = PushUpAnalyzer(rules, stable=2, max_gap=.30)
    for value in readings:
        algo.feed(value)
    reps = algo.finish()
    assert len(reps) == 1
    assert reps[0].status == "completa"
    assert reps[0].errors[0].code == "assimetria_cotovelos"
    assert reps[0].errors[0].severity == "atencao"


def test_asymmetry_advisory_by_default_even_when_sustained():
    readings = signal_track(FULL)
    for idx in range(8, 14):
        readings[idx].right_angle = readings[idx].left_angle + 43.
    algo = PushUpAnalyzer(load_config()["analysis"]["push_up"], 2, .30)
    for value in readings:
        algo.feed(value)
    rep = algo.finish()[0]
    assert rep.status == "completa"
    assert rep.metrics["asymmetry_sustained"] is True
    assert rep.errors[0].severity == "atencao"


def test_strict_mode_needs_bilateral_observations():
    rules = dict(load_config()["analysis"]["push_up"], strict_asymmetry=True)
    algo = PushUpAnalyzer(rules, 2, .30)
    for value in signal_track(FULL):
        algo.feed(value)
    rep = algo.finish()[0]
    assert rep.status == "parcial"
    assert "assimetria_nao_avaliavel" in {err.code for err in rep.errors}


def test_single_bad_posture_frame_does_not_override_nearby_real_readings():
    readings = signal_track(FULL)
    readings[11].body_alignment_deviation = 42.0
    readings[11].shoulder_y_fraction = .20  # um unico outlier, sem preencher lacunas
    algo = PushUpAnalyzer(load_config()["analysis"]["push_up"], 2, .30)
    for value in readings:
        algo.feed(value)
    rep = algo.finish()[0]
    assert rep.status == "completa"
    assert rep.metrics["body_alignment_deviation_deg"] == 8.0
    assert rep.metrics["shoulder_descent_percent_frame"] > 1.5
