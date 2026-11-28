"""Selecao conservadora de um unico atleta entre caixas reais do YOLOX.

Nao cria deteccoes, nao interpola pose e nao infere que uma caixa secundária
seja necessariamente uma segunda pessoa. Ambiguidade real permanece sem pose.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Selection:
    box: list[float] | None
    raw_count: int
    method: str


def _area(box: np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0., x2 - x1) * max(0., y2 - y1)
    union = _area(a) + _area(b) - inter
    return inter / union if union > 0 else 0.


def select_primary_box(boxes: np.ndarray, previous: list[float] | None = None) -> Selection:
    """Preserva o atleta anterior; sem pista confiavel, seleciona apenas dominio claro.

    * Mesma caixa repetida (IoU >= 0.80): suprime duplicata do detector.
    * Detecções concorrentes: escolhe pelo rastreio temporal se inequívoco;
      caso contrario requer area >= 1.8x da segunda.
    * Duas pessoas similares sem historico -> nenhuma pose, para nao trocar atleta.
    Nao usa probabilidade inventada nem descarta frames com pose confiavel.
    """
    array = np.asarray(boxes, dtype=np.float64)
    if array.size == 0:
        return Selection(None, 0, "sem_deteccao")
    if array.ndim != 2 or array.shape[1] < 4:
        raise ValueError("Caixas do detector devem ter coordenadas XYXY.")
    array = array[:, :4]
    array = array[np.array([np.isfinite(b).all() and _area(b) > 0 for b in array])]
    raw_count = len(array)
    if not raw_count:
        return Selection(None, 0, "caixas_invalidas")

    # NMS do YOLOX normalmente já elimina duplicatas; defesa suplementar para
    # caixas quase identicas. Nao fundir pessoas parcialmente sobrepostas.
    unique = []
    for b in sorted(array, key=_area, reverse=True):
        if not any(_iou(b, prior) >= 0.80 for prior in unique):
            unique.append(b)

    if len(unique) == 1:
        return Selection(unique[0].tolist(), raw_count,
                         "duplicata_suprimida" if raw_count > 1 else "deteccao_unica")

    if previous is not None:
        prior = np.asarray(previous, dtype=np.float64)
        overlaps = [_iou(prior, candidate) for candidate in unique]
        ranked = sorted(range(len(unique)), key=lambda i: overlaps[i], reverse=True)
        best, runner_up = ranked[0], ranked[1]
        # Uma correspondencia temporal nitida e suficiente para ignorar caixas
        # concorrentes. Uma sobreposicao fraca nao e considerada rastreio.
        if overlaps[best] >= 0.25 and overlaps[best] - overlaps[runner_up] >= 0.15:
            return Selection(unique[best].tolist(), raw_count, "rastreamento_temporal")

    sizes = sorted(range(len(unique)), key=lambda i: _area(unique[i]), reverse=True)
    biggest, second = sizes[0], sizes[1]
    if _area(unique[biggest]) >= 1.8 * _area(unique[second]):
        return Selection(unique[biggest].tolist(), raw_count, "atleta_predominante")
    return Selection(None, raw_count, "multiplos_atletas_ambiguos")
