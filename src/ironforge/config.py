"""Configuracao e validacao do projeto."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"


class ConfigError(ValueError):
    """Erro de configuracao documentavel."""


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Carrega YAML, aplica substituicoes de ambiente e valida limites."""
    source = Path(path) if path else DEFAULT_CONFIG
    if not source.is_file():
        raise ConfigError(f"Configuracao nao encontrada: {source}")
    try:
        raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML invalido em {source}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("A configuracao deve ser um objeto YAML.")
    cfg = copy.deepcopy(raw)
    mapping = {
        "IRONFORGE_DEVICE": ("pose", "device", str),
        "IRONFORGE_SAMPLE_FPS": ("video", "sample_fps", float),
        "IRONFORGE_MIN_CONFIDENCE": ("pose", "min_confidence", float),
        "IRONFORGE_DETECTOR_THRESHOLD": ("pose", "detector_score_threshold", float),
    }
    try:
        for var, (section, name, cast) in mapping.items():
            if var in os.environ:
                cfg[section][name] = cast(os.environ[var])
        assert 0 < float(cfg["video"]["sample_fps"]) <= 60
        assert 0 < float(cfg["video"]["max_duration_seconds"])
        assert 0 < float(cfg["pose"]["min_confidence"]) <= 1
        assert 0 < float(cfg["pose"]["detector_score_threshold"]) < 1
        assert cfg["pose"]["device"] in ("cpu", "cuda")
        assert cfg["pose"]["model_profile"] in ("lightweight", "balanced", "performance")
        assert 0 < float(cfg["quality"]["minimum_valid_fraction"]) <= 1
        assert float(cfg["quality"]["maximum_gap_seconds"]) > 0
        assert int(cfg["quality"]["smoothing_window"]) >= 1
        assert int(cfg["analysis"]["min_stable_samples"]) >= 1
        region = cfg["pose"].get("region")
        if region is not None:
            assert len(region) == 4 and all(0 <= float(v) <= 1 for v in region)
            assert region[0] < region[2] and region[1] < region[3]
        for name in ("squat", "pull_up"):
            vals = cfg["analysis"][name]
            assert 5 <= float(vals["minimum_observed_excursion"]) <= 110
            assert 3 <= float(vals["return_tolerance"]) <= 45
            if name == "squat":
                assert 0.5 <= float(vals.get("return_fraction", 0.70)) <= 0.95
            assert 3 <= float(vals["reversal_delta"]) <= 45
            assert 0 < vals["minimum_duration"] < vals["maximum_duration"]
            assert 0 < vals["bottom_angle" if name == "squat" else "top_angle"] < vals["ready_angle"] <= 180
        push = cfg["analysis"]["push_up"]
        assert 90 <= float(push["ready_angle"]) <= 180
        assert 20 <= float(push["bottom_angle"]) < float(push["ready_angle"])
        assert 8 <= float(push["minimum_observed_excursion"]) <= 110
        assert 15 <= float(push["minimum_range_angle"]) <= 120
        assert 3 <= float(push["reversal_delta"]) <= 45
        assert 0.5 <= float(push["return_fraction"]) <= 0.95
        assert 3 <= float(push["return_tolerance"]) <= 45
        assert 0.0 <= float(push["minimum_shoulder_descent_fraction"]) <= 0.15
        assert 5 <= float(push["maximum_body_deviation"]) <= 60
        assert 5 <= float(push["maximum_asymmetry"]) <= 90
        assert isinstance(push.get("strict_asymmetry", False), bool)
        assert 0 < float(push["minimum_duration"]) < float(push["maximum_duration"])
        pull = cfg["analysis"]["pull_up"]
        assert pull.get("count_mode", "angle_cycle") in ("bar_crossing", "angle_cycle")
        assert isinstance(pull.get("require_arm_extension", False), bool)
        assert isinstance(pull.get("enable_occluded_head_fallback", True), bool)
        assert 0.02 <= float(pull.get("occluded_min_shoulder_ascent_fraction", 0.035)) <= 0.20
        assert 0.01 <= float(pull.get("occluded_shoulder_return_tolerance_fraction", 0.03)) <= 0.10
        assert 120 <= float(pull.get("arm_extension_min_angle", 155.0)) <= 180
        if pull.get("count_mode") == "bar_crossing":
            pos = pull.get("bar_y_fraction")
            assert pos is None or 0.02 <= float(pos) <= 0.98
            assert 0 <= float(pull["clearance_margin_fraction"]) < 0.1
            assert 0.005 <= float(pull["rearm_margin_fraction"]) < 0.20
            assert float(pull["min_between_crossings_seconds"]) >= 0.20
            assert 0 <= float(pull.get("min_ascent_fraction", 0.012)) <= 0.1
            assert 1 <= int(pull.get("confirmation_above_samples", 1)) <= 4
    except (KeyError, TypeError, ValueError, AssertionError) as exc:
        raise ConfigError(f"Parametro de configuracao ausente ou invalido: {exc}") from exc
    return cfg
