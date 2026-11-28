"""Inferencia REAL, com detector e RTMPose exportados oficialmente para ONNX.

Usa rtmlib como adaptador leve do ecossistema RTMPose. Nenhum fake em producao.
Os checkpoints serao baixados no primeiro uso; por padrao ~/.cache/rtmlib.
"""
from __future__ import annotations

from importlib.metadata import version

import numpy as np

from ironforge.domain.models import Point, PoseFrame
from ironforge.pose.keypoints import COCO17
from ironforge.pose.selection import select_primary_box

# Enderecos do catalogo rtmlib/OpenMMLab, deliberadamente fixos e rastreaveis.
MODELS = {
    "lightweight": {
        "det": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        "det_size": (416, 416),
        "pose": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "pose_size": (192, 256),
    },
    "balanced": {
        "det": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        "det_size": (640, 640),
        "pose": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "pose_size": (192, 256),
    },
    "performance": {
        "det": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_x_8xb8-300e_humanart-a39d44ed.zip",
        "det_size": (640, 640),
        "pose": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/rtmpose-x_simcc-body7_pt-body7_700e-384x288-71d7b7e9_20230629.zip",
        "pose_size": (288, 384),
    },
}


class PoseRuntimeError(RuntimeError):
    """Falha de modelo ou dispositivo ao estimar pose."""


class RTMPoseONNX:
    """Detector YOLOX necessario para localizar pessoas + RTMPose COCO17.

    YOLOX e o detector preintegrado do catalogo RTMPose, nao um modelo
    de pose YOLO, e evita a instalacao de MMCV/MMDetection no Python 3.14.
    """

    def __init__(self, profile: str, device: str, detector_score_threshold: float = 0.85,
                 region: list[float] | None = None):
        if region is not None and (len(region) != 4 or
                                   not 0 <= region[0] < region[2] <= 1 or
                                   not 0 <= region[1] < region[3] <= 1):
            raise PoseRuntimeError("Regiao do atleta deve conter [x1, y1, x2, y2] entre 0 e 1.")
        self.region = region
        self._last_box = None  # rastreio local de atleta, sem dados extrapolados
        self._lost_frames = 0
        if not 0 < detector_score_threshold < 1:
            raise PoseRuntimeError("Confianca do detector deve estar entre 0 e 1 (exclusivo).")
        try:
            import onnxruntime as ort
            from rtmlib import RTMPose, YOLOX
        except ImportError as exc:
            raise PoseRuntimeError(
                "Falta rtmlib ou onnxruntime. Execute instalar_windows.bat."
            ) from exc
        if device == "cuda":
            # O runtime encontra DLLs instaladas via pip em pacotes NVIDIA.
            # Sem este preload, ter CUDAExecutionProvider na lista pode nao bastar.
            preload = getattr(ort, "preload_dlls", None)
            if callable(preload):
                try:
                    preload()
                except (OSError, RuntimeError) as exc:
                    raise PoseRuntimeError(
                        "Nao foi possivel carregar as bibliotecas CUDA/cuDNN. "
                        "Execute instalar_gpu_windows.bat, atualize o driver NVIDIA "
                        "e execute ironforge doctor --device cuda. "
                        f"Detalhes: {exc}"
                    ) from exc
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise PoseRuntimeError(
                "CUDA solicitado, mas CUDAExecutionProvider nao existe. "
                "Execute instalar_gpu_windows.bat e verifique o resultado do doctor. "
                "Alternativamente, selecione CPU."
            )
        if profile not in MODELS:
            raise PoseRuntimeError(f"Perfil de modelo desconhecido: {profile}")
        entry = MODELS[profile]
        try:
            self.detector = YOLOX(
                onnx_model=entry["det"], model_input_size=entry["det_size"],
                backend="onnxruntime", device=device,
                score_thr=float(detector_score_threshold),
            )
            self.pose = RTMPose(
                onnx_model=entry["pose"], model_input_size=entry["pose_size"],
                backend="onnxruntime", device=device,
            )
        except Exception as exc:
            raise PoseRuntimeError(
                f"Nao foi possivel preparar os pesos oficiais: {exc}. "
                "Confirme acesso a internet no primeiro uso e espaco para o cache."
            ) from exc
        if device == "cuda":
            # O ONNX Runtime pode recuar para CPU caso falte uma DLL, embora
            # CUDAExecutionProvider apareca na lista global de provedores.
            for label, estimator in (("detector", self.detector), ("pose", self.pose)):
                session = getattr(estimator, "session", None)
                actual = session.get_providers() if session is not None else []
                if "CUDAExecutionProvider" not in actual:
                    raise PoseRuntimeError(
                        f"{label.capitalize()} nao inicializou em CUDA (provedores: {actual}). "
                        "Confira o driver, CUDA/cuDNN e execute instalar_gpu_windows.bat. "
                        "Nao foi feita substituicao silenciosa por CPU."
                    )
        self.model_info = {
            "detector": entry["det"], "pose": entry["pose"],
            "profile": profile, "device": device,
            "detector_score_threshold": float(detector_score_threshold),
            "region": region,
            "athlete_selection": "unique_or_temporal_or_dominant; ambiguous_is_missing",
            "onnxruntime": ort.__version__, "rtmlib": version("rtmlib"),
        }

    def estimate(self, image: np.ndarray, frame: int, timestamp: float) -> PoseFrame:
        """Executa detector antes da estimativa: nao inventa corpo no quadro vazio."""
        boxes = np.asarray(self.detector(image))
        if boxes.size == 0:
            self._lost_frames = getattr(self, "_lost_frames", 0) + 1
            if self._lost_frames > 6:
                self._last_box = None
            return PoseFrame(frame, timestamp, None, {}, 0.0, 0,
                             raw_person_count=0, selection_method="sem_deteccao")
        boxes = boxes.reshape(-1, boxes.shape[-1])
        if self.region is not None:
            height, width = image.shape[:2]
            x1, y1, x2, y2 = self.region
            # Retem apenas deteccoes cujo centro esteja na area marcada.
            center_x = (boxes[:, 0] + boxes[:, 2]) * 0.5 / width
            center_y = (boxes[:, 1] + boxes[:, 3]) * 0.5 / height
            inside = ((center_x >= x1) & (center_x <= x2) &
                      (center_y >= y1) & (center_y <= y2))
            boxes = boxes[inside]
            if not len(boxes):
                self._lost_frames = getattr(self, "_lost_frames", 0) + 1
                if self._lost_frames > 6:
                    self._last_box = None
                return PoseFrame(frame, timestamp, None, {}, 0.0, 0,
                                 raw_person_count=0, selection_method="fora_da_regiao")
        selection = select_primary_box(boxes, getattr(self, "_last_box", None))
        if selection.box is None:
            self._lost_frames = getattr(self, "_lost_frames", 0) + 1
            if self._lost_frames > 6:
                self._last_box = None
            # Em ambiguidades reais, nao escolhe outra pessoa nem fabrica pose.
            return PoseFrame(frame, timestamp, None, {}, 0.0,
                             max(2, selection.raw_count),
                             raw_person_count=selection.raw_count,
                             selection_method=selection.method)
        box = selection.box
        coords, scores = self.pose(image, bboxes=[box])
        coords = np.asarray(coords)
        scores = np.asarray(scores)
        if coords.ndim != 3 or coords.shape[0] != 1 or coords.shape[1] != 17:
            raise PoseRuntimeError("Saida inesperada de RTMPose (esperado COCO17).")
        pointmap = {
            name: Point(float(coords[0, i, 0]), float(coords[0, i, 1]),
                        float(scores.reshape(1, -1)[0, i]))
            for i, name in enumerate(COCO17)
        }
        confidence = float(np.mean([p.score for p in pointmap.values()]))
        self._last_box = box
        self._lost_frames = 0
        return PoseFrame(frame, timestamp, box, pointmap, confidence, 1,
                         raw_person_count=selection.raw_count,
                         selection_method=selection.method)
