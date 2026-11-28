"""Testes isolados do adaptador CUDA, sem baixar checkpoints reais."""
from __future__ import annotations

import sys
import types

import pytest

from ironforge.pose import rtmpose_onnx


def fake_runtime(monkeypatch, *, providers, detector_providers=None, pose_providers=None):
    calls: list[str] = []
    thresholds: list[float] = []

    ort = types.ModuleType("onnxruntime")
    ort.__version__ = "1.31.0"
    ort.get_available_providers = lambda: providers
    ort.preload_dlls = lambda: calls.append("preloaded")

    class DummyEstimator:
        def __init__(self, *, onnx_model, model_input_size, backend, device, score_thr=None):
            if score_thr is not None:
                thresholds.append(score_thr)
            self.session = types.SimpleNamespace(
                get_providers=lambda: (
                    detector_providers if model_input_size[0] in (416, 640)
                    else pose_providers
                ) or providers
            )

    rtmlib = types.ModuleType("rtmlib")
    rtmlib.YOLOX = DummyEstimator
    rtmlib.RTMPose = DummyEstimator
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "rtmlib", rtmlib)
    monkeypatch.setattr(rtmpose_onnx, "version", lambda _: "0.0.16")
    return calls, thresholds


def test_cuda_available_uses_gpu_and_preloads(monkeypatch):
    calls, _ = fake_runtime(
        monkeypatch, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    model = rtmpose_onnx.RTMPoseONNX("lightweight", "cuda")
    assert calls == ["preloaded"]
    assert model.model_info["onnxruntime"] == "1.31.0"
    assert model.model_info["device"] == "cuda"


def test_cuda_provider_missing_returns_actionable_error(monkeypatch):
    fake_runtime(monkeypatch, providers=["CPUExecutionProvider"])
    with pytest.raises(rtmpose_onnx.PoseRuntimeError, match="instalar_gpu_windows"):
        rtmpose_onnx.RTMPoseONNX("lightweight", "cuda")


def test_cuda_session_fallback_to_cpu_rejected(monkeypatch):
    fake_runtime(
        monkeypatch,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        pose_providers=["CPUExecutionProvider"],
    )
    with pytest.raises(rtmpose_onnx.PoseRuntimeError, match="nao inicializou em CUDA"):
        rtmpose_onnx.RTMPoseONNX("lightweight", "cuda")


def test_cpu_runtime_does_not_preload_cuda(monkeypatch):
    calls, _ = fake_runtime(monkeypatch, providers=["CPUExecutionProvider"])
    model = rtmpose_onnx.RTMPoseONNX("lightweight", "cpu")
    assert calls == []
    assert model.model_info["device"] == "cpu"


def test_detector_threshold_passed_to_yolox(monkeypatch):
    _, thresholds = fake_runtime(monkeypatch, providers=["CPUExecutionProvider"])
    model = rtmpose_onnx.RTMPoseONNX("lightweight", "cpu", detector_score_threshold=0.90)
    assert thresholds == [0.90]
    assert model.model_info["detector_score_threshold"] == 0.90


def test_detector_threshold_rejects_invalid_value():
    with pytest.raises(rtmpose_onnx.PoseRuntimeError, match="Confianca do detector"):
        rtmpose_onnx.RTMPoseONNX("lightweight", "cpu", detector_score_threshold=1.10)
