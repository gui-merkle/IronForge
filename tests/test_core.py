"""Testes de unidade: dados sinteticos nunca acessam o fluxo de producao."""
from __future__ import annotations

import pytest

from ironforge.analyzers.state_machine import CycleAnalyzer
from ironforge.config import ConfigError, load_config
from ironforge.domain.models import Point, Signal
from ironforge.signals.geometry import angle, lean_from_vertical


def test_angle_known_geometry():
    p = lambda x, y: Point(x, y, 1.0)
    assert angle(p(1, 0), p(0, 0), p(0, 1)) == pytest.approx(90)
    assert angle(p(1, 0), p(0, 0), p(-1, 0)) == pytest.approx(180)
    assert angle(p(1, 0), p(0, 0), p(1, 0)) == pytest.approx(0)
    assert angle(p(1, 0), p(0, 0), p(1, 1)) == pytest.approx(45)
    assert angle(None, p(0, 0), p(1, 1)) is None
    assert angle(p(0, 0), p(0, 0), p(1, 1)) is None
    assert lean_from_vertical(p(0, 2), p(0, 0)) == pytest.approx(0)


def make_sequence(angles):
    return [Signal(i, i * 0.1, a, quality=1.0) for i, a in enumerate(angles)]


def test_squat_cycle_full_and_partial():
    cfg = load_config()
    angles = [175] * 4 + [155, 144, 142, 132, 125, 110, 99, 100, 111, 140, 158, 164]
    angles += [172] * 3
    state = CycleAnalyzer("squat", cfg["analysis"]["squat"], 2, 0.3)
    for s in make_sequence(angles):
        state.feed(s)
    reps = state.finish()
    assert len(reps) == 1
    assert reps[0].min_angle == pytest.approx(99)
    assert reps[0].end > reps[0].transition > reps[0].start
    state2 = CycleAnalyzer("squat", cfg["analysis"]["squat"], 2, 0.3)
    for s in make_sequence(angles[:10]):
        state2.feed(s)
    assert state2.finish() == []


def test_pull_up_cycle_and_hysteresis():
    cfg = load_config()
    angles = [175] * 4 + [150, 145, 140, 118, 109, 103, 98, 98, 125, 151, 161, 169, 172]
    state = CycleAnalyzer("pull_up", cfg["analysis"]["pull_up"], 2, 0.3)
    for s in make_sequence(angles):
        state.feed(s)
    assert len(state.finish()) == 1
    assert state.finish()[0].metrics["amplitude_deg"] > 55


def test_low_quality_cancels_cycle():
    cfg = load_config()["analysis"]["squat"]
    state = CycleAnalyzer("squat", cfg, 2, 0.3)
    for s in make_sequence([170, 171, 145, 140, 120, None, 95, 99, 160, 170]):
        state.feed(s)
    assert state.finish() == []


def test_config_validation(tmp_path):
    cfg = load_config()
    assert cfg["video"]["sample_fps"] > 0
    assert cfg["pose"]["detector_score_threshold"] == pytest.approx(0.85)
    path = tmp_path / "bad.yaml"
    path.write_text("video: {sample_fps: -1}", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)


def test_detector_confidence_can_be_overridden(monkeypatch):
    monkeypatch.setenv("IRONFORGE_DETECTOR_THRESHOLD", "0.90")
    assert load_config()["pose"]["detector_score_threshold"] == pytest.approx(0.90)


def test_sqlite_repository_review_count_nullable(tmp_path):
    """Analises com baixa qualidade nao ganham contagem inventada."""
    import json
    from ironforge.persistence.database import SQLiteRepository

    db = SQLiteRepository(tmp_path / "history.sqlite")
    result_file = tmp_path / "result.json"
    payload = {
        "id": "abc123", "created_at": "2026-10-22T01:00:00+00:00",
        "exercise": "squat", "status": "review", "count": None,
        "video": {"sha256": "test-only"}, "repetitions": [],
        "artifacts": {"result": str(result_file)},
    }
    result_file.write_text(json.dumps(payload), encoding="utf-8")
    db.save(payload)
    assert db.list()[0]["count"] is None
    assert db.get("abc123")["status"] == "review"
