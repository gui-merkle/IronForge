"""Cobertura do painel operacional simplificado (sem Streamlit real)."""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

from ironforge.config import ROOT, load_config
from test_ui_v5_smoke import StubStreamlit


class TrackingUI(StubStreamlit):
    def __init__(self, page="Início", *, use_roi=False):
        super().__init__(page)
        self.labels = []
        self.use_roi = use_roi
        self.session_state["chosen_exercise"] = "squat"

    def slider(self, label, min_value, max_value, value, *args, **kwargs):
        self.labels.append(label)
        return value

    def checkbox(self, *args, **kwargs):
        return self.use_roi if "área do atleta" in args[0] else kwargs.get("value", False)


def _namespace(monkeypatch, ui):
    monkeypatch.setitem(sys.modules, "streamlit", ui)
    return runpy.run_path(str(ROOT / "src" / "ironforge" / "ui" / "app.py"))


@pytest.mark.parametrize("exercise,expected", [
    ("squat", {"ready_angle", "minimum_depth_angle", "minimum_observed_excursion"}),
    ("pull_up", {"count_mode", "bar_y_fraction", "require_arm_extension", "enable_occluded_head_fallback"}),
    ("push_up", {"ready_angle", "bottom_angle", "minimum_range_angle", "maximum_asymmetry", "strict_asymmetry"}),
])
def test_compact_controls_change_only_useful_fields(monkeypatch, exercise, expected):
    ui = TrackingUI()
    ns = _namespace(monkeypatch, ui)
    baseline = load_config()["analysis"][exercise]
    updates = ns["exercise_controls"](exercise, baseline, "new_", compact=True)
    assert set(updates) == expected
    assert set(baseline) - set(updates), "Other original rules should remain in config"
    merged = dict(baseline, **updates)
    assert ns["rules_error"](exercise, merged) is None
    assert "Confiança dos keypoints" not in ui.labels
    assert "Amostragem (FPS)" not in ui.labels


@pytest.mark.parametrize("exercise", ["squat", "pull_up", "push_up"])
def test_new_analysis_hides_diagnostic_sliders(monkeypatch, exercise):
    ui = TrackingUI("Nova análise")
    ui.session_state["chosen_exercise"] = exercise
    _namespace(monkeypatch, ui)
    forbidden = {"Confiança YOLOX", "Confiança dos keypoints", "Amostragem (FPS)",
                 "Região horizontal (%)", "Região vertical (%)",
                 "Confiança mínima dos keypoints"}
    assert not forbidden.intersection(ui.labels)
    assert "Recorte horizontal (%)" not in ui.labels  # only when ROI is enabled
    assert "Recorte vertical (%)" not in ui.labels


def test_roi_fields_appear_only_when_focusing_athlete(monkeypatch):
    ui = TrackingUI("Nova análise", use_roi=True)
    _namespace(monkeypatch, ui)
    assert "Recorte horizontal (%)" in ui.labels
    assert "Recorte vertical (%)" in ui.labels


def test_settings_still_expose_experimental_parameters(monkeypatch):
    ui = TrackingUI()
    ns = _namespace(monkeypatch, ui)
    cfg = load_config()["analysis"]["push_up"]
    advanced = ns["exercise_controls"]("push_up", cfg, "settings_", compact=False)
    compact = ns["exercise_controls"]("push_up", cfg, "new_", compact=True)
    assert set(compact) < set(advanced)
    assert "maximum_asymmetry" in compact
    assert "minimum_shoulder_descent_fraction" in advanced


def test_reanalysis_no_longer_changes_keypoint_confidence(monkeypatch):
    """Os keypoints salvos nao sao submetidos a filtros surpresa pelo painel reduzido."""
    source=(ROOT / "src" / "ironforge" / "ui" / "app.py").read_text(encoding="utf-8")
    history=source.split("def history_page() -> None:",1)[1].split("def settings_page() -> None:",1)[0]
    assert 'compact=True' in history
    assert 'updated["pose"]["min_confidence"]=' not in history
    assert 'confidence=st.slider(' not in history
