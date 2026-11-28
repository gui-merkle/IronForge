"""Testes SINTETICOS de unidade/integracao; nao substituem video real."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import runpy
import sys

import cv2
import numpy as np
import pytest

from ironforge.analyzers.state_machine import (BarCrossingAnalyzer,
                                               BarCrossingWithArmExtensionAnalyzer)
from ironforge.config import ConfigError, ROOT, load_config
from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.persistence.database import SQLiteRepository
from ironforge.pipeline.service import reanalyze_from_result, run_analysis
from test_ui_v5_smoke import StubStreamlit


def _cycle():
    # 10 pontos/1 s: extensão bilateral no inicio, subida e retorno estendido.
    return [(0.40, 170, 168), (0.41, 170, 168), (0.40, 170, 168),
            (0.37, 145, 145), (0.32, 110, 110), (0.27, 90, 92),
            (0.28, 100, 102), (0.34, 130, 130), (0.40, 168, 169),
            (0.42, 168, 169)]


def _signals(values):
    return [Signal(i, i / 10, (left + right) / 2 if left is not None and right is not None else None,
                   left_angle=left, right_angle=right,
                   quality=.93, chin_y_fraction=y, chin_confidence=.95)
            for i, (y, left, right) in enumerate(values)]


def _process(values, *, threshold=155., strict=True, stable=2):
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["bar_y_fraction"] = .30
    rules["arm_extension_min_angle"] = threshold
    rules["require_arm_extension"] = strict
    analyzer = (BarCrossingWithArmExtensionAnalyzer if strict else BarCrossingAnalyzer)(
        rules, stable=stable, max_gap=.3)
    for signal in _signals(values):
        analyzer.feed(signal)
    return analyzer.finish(), analyzer


def test_strict_cycle_only_confirmed_after_return_below_and_extension():
    cycle = _cycle()
    strict, alg = _process(cycle)
    assert len(strict) == 1
    rep = strict[0]
    assert rep.status == "completa"
    assert rep.start < rep.transition < rep.end
    assert rep.metrics["start_angle_deg"] == 168
    assert rep.metrics["end_angle_deg"] == 168
    assert rep.metrics["return_verified"] is True
    assert alg.inconclusive == 0

    before_return, interrupted = _process(cycle[:7])
    assert before_return == []
    assert interrupted.inconclusive == 1
    old, _ = _process(cycle[:7], strict=False)
    assert len(old) == 1  # protocolo antigo: passage imediata


def test_strict_rejects_return_without_bilateral_extension():
    seq = _cycle()
    seq[-2:] = [(0.40, 130, 135), (0.42, 130, 135)]
    reps, _ = _process(seq)
    assert len(reps) == 1
    assert reps[0].status == "parcial"
    assert reps[0].errors[0].code == "retorno_sem_extensao"


def test_strict_rejects_missing_arm_and_does_not_guess_angles():
    cycle = _cycle()
    # Um membro invisivel ao fim: nao validar extensao.
    cycle[-2:] = [(0.4, 169, None), (0.4, 169, None)]
    reps, analyzer = _process(cycle)
    assert reps == []
    assert analyzer.inconclusive == 1

    # Um membro invisivel no inicio: nao armar.
    seq = [(y, left if i >= 3 else None, right) for i, (y, left, right) in enumerate(_cycle())]
    reps, _ = _process(seq)
    assert reps == []


def test_two_consecutive_cycles_hysteresis_and_no_double_count():
    reps, analyzer = _process(_cycle() + _cycle())
    assert len(reps) == 2
    assert all(rep.status == "completa" for rep in reps)
    assert reps[1].start >= reps[0].end
    assert analyzer.inconclusive == 0


def test_threshold_changes_classification_from_same_signals():
    seq = _cycle()
    assert _process(seq, threshold=155)[0][0].status == "completa"
    assert _process(seq, threshold=175)[0] == []  # nao arma com 168°


def test_gap_in_chin_data_does_not_invent_return():
    seq = _cycle()[:7] + [(None, 160, 160)] * 5 + _cycle()[-2:]
    reps, analyzer = _process(seq)
    assert reps == []
    assert analyzer.inconclusive == 1


def test_strict_required_both_sides_even_if_mean_is_high():
    seq = _cycle()
    seq[-2:] = [(0.4, 180, 150), (0.42, 180, 150)]
    # Media = 165, mas um cotovelo abaixo de 155.
    reps, _ = _process(seq)
    assert len(reps) == 1 and reps[0].status == "parcial"


def test_interpolated_joint_angles_do_not_prove_extension():
    seq = _cycle()
    signal_objects = _signals(seq)
    for signal in signal_objects[-2:]:
        signal.interpolated = True
    rules = deepcopy(load_config()["analysis"]["pull_up"])
    rules["bar_y_fraction"] = .30
    rules["require_arm_extension"] = True
    analyzer = BarCrossingWithArmExtensionAnalyzer(rules, stable=2, max_gap=.3)
    for signal in signal_objects:
        analyzer.feed(signal)
    assert analyzer.finish() == []
    assert analyzer.inconclusive == 1


def test_old_bar_mode_defaults_stay_unchanged_and_existing_yaml_works(tmp_path):
    cfg = load_config()
    assert cfg["analysis"]["pull_up"].get("require_arm_extension", False) is False
    assert cfg["analysis"]["pull_up"].get("arm_extension_min_angle", 155) == 155
    import yaml
    cfg["analysis"]["pull_up"].pop("require_arm_extension", None)
    cfg["analysis"]["pull_up"].pop("arm_extension_min_angle", None)
    legacy = tmp_path / "legacy.yaml"
    legacy.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert load_config(legacy)["analysis"]["pull_up"].get("require_arm_extension", False) is False
    cfg["analysis"]["pull_up"]["arm_extension_min_angle"] = 200
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(invalid)


class ToggleUI(StubStreamlit):
    def __init__(self, active):
        super().__init__("Início")
        self.active = active
        self.sliders = []

    def checkbox(self, label, *args, **kwargs):
        if "Exigir extensão dos braços" in label:
            return self.active
        return super().checkbox(label, *args, **kwargs)

    def slider(self, label, *args, **kwargs):
        self.sliders.append(label)
        return super().slider(label, *args, **kwargs)


def test_ui_exposes_optional_extension_in_new_analysis_settings_and_reanalysis(monkeypatch):
    baseline = load_config()["analysis"]["pull_up"]
    for active in (False, True):
        ui = ToggleUI(active)
        monkeypatch.setitem(sys.modules, "streamlit", ui)
        ns = runpy.run_path(str(ROOT / "src/ironforge/ui/app.py"))
        for compact in (True, False):
            changes = ns["bar_controls"](baseline, "bar_new_", compact=compact)
            assert changes["require_arm_extension"] is active
            if active:
                assert changes["arm_extension_min_angle"] == 155
                assert "Extensão mínima dos cotovelos (°)" in ui.sliders
            else:
                assert "arm_extension_min_angle" not in changes


def test_infographic_is_the_exact_uploaded_file_and_precedes_latest_analyses():
    app = (ROOT / "src/ironforge/ui/app.py").read_text(encoding="utf-8")
    dashboard = app.split("def home_page()", 1)[-1]
    assert dashboard.index('st.image(str(CRITERIA_IMAGE_PATH)') < dashboard.index('heading("Últimas análises")')
    import hashlib
    image = (ROOT / "src/ironforge/ui/assets/ironforge_criterios_exercicios.png").read_bytes()
    assert hashlib.sha256(image).hexdigest() == ("be27962d4a31f341a92c0941355bb9bc"
                                              "30a14fa2cd6cd2bf61c9bf433042d6c5")


class SyntheticElbowFaceEstimator:
    """Pose explicitamente artificial, apenas para teste do pipeline."""
    model_info = {"backend": "SYNTHETIC TEST ONLY"}
    noses = [115, 115, 115, 102, 90, 66, 49, 48, 65, 90, 110, 115, 115,
             102, 90, 66, 49, 48, 65, 90, 110, 115, 115]

    def estimate(self, image, frame, timestamp):
        i = min(frame, len(self.noses)-1)
        nose_y = self.noses[i]
        extended = i in (0, 1, 2, 10, 11, 12, 21, 22)
        pose = {
            "nose": Point(100, nose_y, .99),
            "left_eye": Point(90, nose_y - 12, .99),
            "right_eye": Point(110, nose_y - 12, .99),
        }
        for side, x in (("left", 75), ("right", 125)):
            pose[f"{side}_shoulder"] = Point(x, 90, .98)
            pose[f"{side}_elbow"] = Point(x, 120, .98)
            pose[f"{side}_wrist"] = Point(x+4 if extended else x+25, 150 if extended else 120, .98)
        return PoseFrame(frame, timestamp, [35, 15, 170, 235], pose, .96, 1)


def test_full_pipeline_reanalysis_with_synthetic_realistic_raw_keypoints(tmp_path):
    video = tmp_path / "only_test_synthetic.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"),
                             10.0, (240, 240))
    assert writer.isOpened()
    estimator = SyntheticElbowFaceEstimator()
    for _ in estimator.noses:
        writer.write(np.zeros((240, 240, 3), dtype=np.uint8))
    writer.release()
    cfg = load_config()
    cfg["video"]["sample_fps"] = 10
    cfg["analysis"]["pull_up"]["bar_y_fraction"] = .30
    cfg["analysis"]["pull_up"]["require_arm_extension"] = True
    out = tmp_path / "out"
    db = SQLiteRepository(out / "history.sqlite")
    result = run_analysis(video, "pull_up", cfg, out, estimator=estimator, repository=db)
    assert result["summary"]["counting_method"] == "passagem_queixo_e_extensao_bilateral_com_retorno_2d"
    assert result["summary"]["complete_reps_observed"] >= 1
    assert "queixo_e_cotovelos_bilaterais" == result["quality"]["usable_signal_kind"]
    assert Path(result["artifacts"]["annotated_video"]).stat().st_size > 100
    html = Path(result["artifacts"]["report"]).read_text(encoding="utf-8")
    assert "Ciclos completos com retorno" in html
    assert "extensao" in html.lower()
    updated = deepcopy(cfg)
    updated["analysis"]["pull_up"]["arm_extension_min_angle"] = 175.0
    # Reanalise com o mesmo video e keypoints, mas outro limiar permitido.
    revised = reanalyze_from_result(result["artifacts"]["result"], updated, out, repository=db)
    assert revised["count"] == 0
    assert revised["model"]["reused_from_analysis"] == result["id"]
    assert db.get(result["id"])["count"] == result["count"]
