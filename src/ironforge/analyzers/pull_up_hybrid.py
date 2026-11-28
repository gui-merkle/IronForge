"""Protocolo hibrido para barra fixa com oclusao facial intermitente.

Dois analisadores independentes recebem APENAS pontos medidos: (a) passagem do
queixo estimado e (b) ciclo de cotovelo/ombro. Na consolidacao por repeticao,
a passagem facial tem prioridade e nao e duplicada pelo protocolo corporal.
O protocolo corporal so e aceito quando a face estiver indisponivel no topo.
O segundo protocolo NAO comprova a ultrapassagem fisica da barra.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

from ironforge.analyzers.pull_up_occluded import OccludedHeadPullUpAnalyzer
from ironforge.analyzers.state_machine import (
    BarCrossingAnalyzer, BarCrossingWithArmExtensionAnalyzer,
)
from ironforge.domain.models import Repetition, Signal


@dataclass
class HybridPullUpAnalyzer:
    rules: dict
    stable: int
    max_gap: float
    preferred_side: str
    repetitions: list[Repetition] = field(default_factory=list)
    signals: list[Signal] = field(default_factory=list)
    inconclusive: int = 0
    ignored_short_movements: int = 0
    missing_samples: int = 0
    fallback_used: bool = False
    face_repetitions: int = 0
    body_repetitions: int = 0

    def __post_init__(self) -> None:
        self.face = (BarCrossingWithArmExtensionAnalyzer(self.rules, self.stable, self.max_gap)
                     if self.rules.get("require_arm_extension", False)
                     else BarCrossingAnalyzer(self.rules, self.stable, self.max_gap))
        self.body = OccludedHeadPullUpAnalyzer(self.rules, self.stable, self.max_gap)

    def feed(self, signal: Signal) -> None:
        self.signals.append(signal)
        self.face.feed(signal)
        face_state = signal.state
        body_signal = copy(signal)
        # Nunca misturar angulos esquerdo/direito na mesma repeticao corporal.
        body_signal.angle = (body_signal.left_angle if self.preferred_side == "left"
                             else body_signal.right_angle)
        self.body.feed(body_signal)
        if signal.chin_y_fraction is None and body_signal.angle is not None:
            signal.state = "corpo_" + body_signal.state
        else:
            signal.state = face_state

    def _head_occluded_at_top(self, rep: Repetition) -> bool:
        # A alternativa so e admitida se os pontos faciais estao ausentes
        # NO TOPO daquela repeticao, mesmo que aparecam noutros trechos.
        near_top = [s for s in self.signals
                    if abs(s.timestamp - rep.transition) <= 0.16
                    and s.angle is not None]
        if not near_top:
            return False
        missing = sum(s.chin_y_fraction is None for s in near_top)
        return missing >= max(1, (len(near_top) + 1) // 2)

    @staticmethod
    def _overlaps(face: Repetition, body: Repetition) -> bool:
        # Eventos de face sao marcados na passagem (na subida), enquanto os
        # corporais sao marcados no fim do retorno.
        return (body.start - 0.20 <= face.transition <= body.end + 0.20 or
                face.start - 0.20 <= body.transition <= face.end + 0.20)

    def finish(self) -> list[Repetition]:
        face_reps = self.face.finish()
        body_reps = self.body.finish()
        for rep in face_reps:
            rep.metrics.setdefault("validation_reference", "passagem_queixo_estimado")
        accepted_body = [rep for rep in body_reps
                         if self._head_occluded_at_top(rep)
                         and not any(self._overlaps(face, rep) for face in face_reps)]
        self.repetitions = sorted([*face_reps, *accepted_body],
                                  key=lambda rep: (rep.end, rep.start))
        for index, rep in enumerate(self.repetitions, start=1):
            rep.index = index
        self.face_repetitions = len(face_reps)
        self.body_repetitions = len(accepted_body)
        self.fallback_used = bool(accepted_body)
        self.ignored_short_movements = (self.face.ignored_short_movements +
                                        self.body.ignored_short_movements)
        self.missing_samples = self.face.missing_samples
        self.inconclusive = self.face.inconclusive + (
            self.body.inconclusive if self._has_occluded_top() else 0)
        return self.repetitions

    def _has_occluded_top(self) -> bool:
        # Um topo corporal candidato sem rosto pode acabar inconclusivo.
        # Nao descartar esses casos das estatisticas.
        return any(s.angle is not None and s.chin_y_fraction is None and
                   s.angle <= float(self.rules.get("top_angle", 115)) + 10
                   for s in self.signals)
