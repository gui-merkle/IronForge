"""Protocolo alternativo para barra fixa com rosto ocluso.

O COCO17 nao mede o queixo. Quando nao se observa a referencia facial, este
analisador confirma apenas o ciclo *corporal* (cotovelo+ombro) e exige
retorno. Ele NAO afirma que o queixo cruzou a barra real.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from ironforge.domain.models import DetectedError, Repetition, Signal


@dataclass
class OccludedHeadPullUpAnalyzer:
    rules: dict
    stable: int
    max_gap: float
    state: str = "aguardando_extensao"
    repetitions: list[Repetition] = field(default_factory=list)
    inconclusive: int = 0
    ignored_short_movements: int = 0
    missing_samples: int = 0
    start: Signal | None = None
    top: Signal | None = None
    initial_y: float | None = None
    lowest_shoulder_y: float | None = None
    observations: list[Signal] = field(default_factory=list)
    previous: Signal | None = None
    ready_run: int = 0
    top_run: int = 0
    return_run: int = 0
    last_count_time: float = float("-inf")

    @property
    def min_ascent(self) -> float:
        return float(self.rules.get("occluded_min_shoulder_ascent_fraction", 0.035))

    def _ready(self, s: Signal) -> bool:
        if s.interpolated or s.angle is None or s.shoulder_y_fraction is None:
            return False
        if self.rules.get("require_arm_extension", False):
            threshold = float(self.rules.get("arm_extension_min_angle", 155.0))
            return (s.left_angle is not None and s.right_angle is not None
                    and min(s.left_angle, s.right_angle) >= threshold)
        return s.angle >= float(self.rules["ready_angle"])

    def _valid(self, s: Signal) -> bool:
        return (not s.interpolated and s.angle is not None
                and s.shoulder_y_fraction is not None)

    def _reset(self) -> None:
        self.state = "aguardando_extensao"
        self.start = None
        self.top = None
        self.initial_y = None
        self.lowest_shoulder_y = None
        self.observations = []
        self.ready_run = 0
        self.top_run = 0
        self.return_run = 0

    def _interrupt(self) -> None:
        if self.top is not None:
            self.inconclusive += 1
        self._reset()

    def _record(self, end: Signal, complete: bool) -> None:
        start, top = self.start, self.top
        if (start is None or top is None or self.initial_y is None or
                not start.timestamp < top.timestamp < end.timestamp):
            self.inconclusive += 1
            return
        duration = end.timestamp - start.timestamp
        if duration < float(self.rules.get("minimum_duration", 0.8)):
            self.ignored_short_movements += 1
            return
        angles = [s.angle for s in self.observations if self._valid(s)]
        if not angles:
            self.inconclusive += 1
            return
        ascent = (self.initial_y - min(s.shoulder_y_fraction
                                      for s in self.observations if self._valid(s)))
        errors = []
        if not complete:
            errors.append(DetectedError(
                code="extensao_final_insuficiente", title="Retorno sem extensao confirmada",
                description="Ombros retornaram, mas os cotovelos nao atingiram o limiar observado.",
                value=round(end.angle, 2) if end.angle is not None else None,
                operator="<", threshold=float(self.rules.get(
                    "arm_extension_min_angle", 155.0) if self.rules.get("require_arm_extension", False)
                    else self.rules["ready_angle"]),
                unit="graus", timestamp=end.timestamp, frame=end.frame,
                severity="reprovacao",
            ))
        self.repetitions.append(Repetition(
            index=len(self.repetitions) + 1,
            start_frame=start.frame, transition_frame=top.frame, end_frame=end.frame,
            start=start.timestamp, transition=top.timestamp, end=end.timestamp,
            min_angle=min(angles), max_angle=max(angles),
            quality=round(mean(s.quality for s in self.observations if self._valid(s)), 3),
            status="completa" if complete else "parcial", errors=errors,
            metrics={
                "duration_s": round(duration, 3),
                "flexion_time_s": round(top.timestamp - start.timestamp, 3),
                "extension_time_s": round(end.timestamp - top.timestamp, 3),
                "amplitude_deg": round(max(angles) - min(angles), 2),
                "start_angle_deg": round(start.angle, 2),
                "bottom_angle_deg": round(top.angle, 2),
                "end_angle_deg": round(end.angle, 2),
                "shoulder_ascent_percent_frame": round(ascent * 100, 2),
                "estimated_chin_y_percent_frame": None,
                "clearance_percent_frame": None,
                "chin_reference": "nao_observavel",
                "validation_reference": "ciclo_cotovelo_ombro_sem_rosto",
                "initial_extension_verified": True,
                "final_extension_verified": bool(complete),
            },
        ))

    def feed(self, s: Signal) -> None:
        if not self._valid(s):
            self.missing_samples += 1
            if self.previous is not None and s.timestamp - self.previous.timestamp > self.max_gap:
                self._interrupt()
            s.state = "articulacoes_sem_dados"
            return
        if self.previous is not None and s.timestamp - self.previous.timestamp > self.max_gap:
            self._interrupt()
        self.previous = s
        y = s.shoulder_y_fraction
        if self.state == "aguardando_extensao":
            if self._ready(s):
                self.ready_run += 1
                if self.ready_run == 1:
                    self.start = s
                    self.initial_y = y
                if self.ready_run >= self.stable:
                    # Usa o ponto inferior observado, nao extrapolacao de posicao.
                    self.initial_y = max(self.initial_y, y)
                    self.state = "aguardando_topo"
                    self.observations = [self.start, s] if self.start is not s else [s]
            else:
                self.ready_run = 0
                self.start = None
                self.initial_y = None
        elif self.state == "aguardando_topo":
            self.observations.append(s)
            self.initial_y = max(self.initial_y, y) if self._ready(s) else self.initial_y
            ascent = self.initial_y - y
            if (s.angle <= float(self.rules["top_angle"])
                    and ascent >= self.min_ascent
                    and s.timestamp - self.last_count_time >= float(
                        self.rules.get("min_between_crossings_seconds", 0.3))):
                self.top_run += 1
                if self.top is None or s.angle < self.top.angle:
                    self.top = s
                if self.top_run >= self.stable:
                    self.state = "aguardando_retorno"
            else:
                self.top_run = 0
                self.top = None
        elif self.state == "aguardando_retorno":
            self.observations.append(s)
            returned = y >= self.initial_y - float(
                self.rules.get("occluded_shoulder_return_tolerance_fraction", 0.03))
            if returned and self._ready(s):
                self.return_run += 1
                if self.return_run >= self.stable:
                    self._record(s, complete=True)
                    self.last_count_time = s.timestamp
                    self._reset()
                    # O mesmo quadro pode ser a posicao inicial de uma nova repeticao.
                    self.ready_run = 1
                    self.start = s
                    self.initial_y = y
            else:
                self.return_run = 0
        if (self.start is not None and
                s.timestamp - self.start.timestamp > float(self.rules["maximum_duration"])):
            self._interrupt()
        s.state = self.state

    def finish(self) -> list[Repetition]:
        if self.top is not None:
            # Retorno corporal comprovado, mas extensao final insuficiente:
            # parcial. Se faltaram ombros/cotovelos, permanece inconclusivo.
            samples = self.observations[-self.stable:]
            tolerance = float(self.rules.get(
                "occluded_shoulder_return_tolerance_fraction", 0.03))
            recovered = (len(samples) == self.stable and self.initial_y is not None
                         and all(self._valid(s) and
                                 s.shoulder_y_fraction >= self.initial_y - tolerance and
                                 s.angle >= float(self.rules["top_angle"]) +
                                 float(self.rules["minimum_observed_excursion"]) and
                                 (not self.rules.get("require_arm_extension", False) or
                                  (s.left_angle is not None and s.right_angle is not None))
                                 for s in samples))
            if recovered and self.previous is not None:
                self._record(self.previous, complete=False)
            else:
                self.inconclusive += 1
        self._reset()
        return self.repetitions
