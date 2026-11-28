"""Segmentacao experimental de repeticoes por excursion angular e retorno.

Uma repeticao OBSERVADA (retorno apos flexao) pode ser classificada como
completa ou parcial. Amplitude e limiares sao parametros, nao referencia clinica.
Nao completa movimentos interrompidos por falta de dados.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from ironforge.domain.models import DetectedError, Repetition, Signal


@dataclass
class CycleAnalyzer:
    """Contador com histerese e fases de flexao/extensao de articulacoes."""

    exercise: str
    rules: dict
    stable: int
    max_gap: float
    state: str = "aguardando"
    pending: int = 0
    current: list[Signal] = field(default_factory=list)
    transition: Signal | None = None
    repetitions: list[Repetition] = field(default_factory=list)
    previous: Signal | None = None
    peak: Signal | None = None
    return_peak: Signal | None = None
    return_reversal_run: int = 0
    inconclusive: int = 0
    ignored_short_movements: int = 0
    missing_samples: int = 0

    @property
    def minimum_excursion(self) -> float:
        return float(self.rules.get("minimum_observed_excursion", 25.0))

    @property
    def return_tolerance(self) -> float:
        return float(self.rules.get("return_tolerance", 18.0))

    @property
    def reversal_delta(self) -> float:
        return float(self.rules.get("reversal_delta", 12.0))

    @property
    def return_fraction(self) -> float:
        """Fracao do movimento recuperada para identificar uma ida e volta.

        Qualidade/validade sao classificadas APOS reconhecer o retorno.
        """
        return float(self.rules.get("return_fraction", 0.70))

    def _reset(self) -> None:
        self.state = "aguardando"
        self.pending = 0
        self.current = []
        self.transition = None
        self.peak = None
        self.return_peak = None
        self.return_reversal_run = 0

    def _interrupt(self) -> None:
        if self.current and self.transition is not None:
            self.inconclusive += 1
        self._reset()

    def feed(self, s: Signal) -> None:
        """Processa um sinal cronologico e registra repeticoes observaveis."""
        if s.angle is None:
            self.missing_samples += 1
            self._interrupt()
            self.previous = s
            s.state = "sem_dados"
            return
        if self.previous is not None and s.timestamp - self.previous.timestamp > self.max_gap:
            self._interrupt()
        self.previous = s
        if self.state == "aguardando":
            if self.peak is None or s.angle >= self.peak.angle:
                self.peak = s
                self.pending = 0
            elif self.peak.angle - s.angle >= self.minimum_excursion * 0.48:
                self.pending += 1
                if self.pending >= self.stable:
                    self.state = "flexionando"
                    self.current = [self.peak, s]
                    self.transition = s
                    self.pending = 0
            else:
                self.pending = 0
        elif self.state == "flexionando":
            self.current.append(s)
            if self.transition is None or s.angle < self.transition.angle:
                self.transition = s
                self.pending = 0
            else:
                self.pending = (self.pending + 1 if
                                s.angle >= self.transition.angle + self.reversal_delta else 0)
                if self.pending >= self.stable:
                    if self.peak is not None and (
                        self.peak.angle - self.transition.angle < self.minimum_excursion
                    ):
                        self.ignored_short_movements += 1
                        self._reset()
                        self.peak = s
                    else:
                        self.state = "estendendo"
                        self.pending = 0
                        self.return_peak = s
                        self.return_reversal_run = 0
        else:  # estendendo
            self.current.append(s)
            # Novo minimo claro: movimento nao chegou ao topo; ainda e a mesma tentativa.
            if self.transition is not None and s.angle < self.transition.angle - 2:
                self.transition = s
                self.state = "flexionando"
                self.pending = 0
            elif self.peak is not None:
                amplitude = self.peak.angle - self.transition.angle
                recovered = self.transition.angle + amplitude * self.return_fraction
                target = min(self.peak.angle - self.return_tolerance, recovered)
                if self.exercise == "squat":
                    # A recuperação parcial identifica subida, mas NAO encerra um
                    # agachamento antes do limite real de extensao. Isso evitava
                    # erroneamente classificar como parcial aos ~141 graus mesmo
                    # com o atleta continuando a subir ate 175 graus.
                    target = max(target, float(self.rules["ready_angle"]) - 8.0)
                    if self.return_peak is None or s.angle > self.return_peak.angle:
                        self.return_peak = s
                        self.return_reversal_run = 0
                    self.pending = self.pending + 1 if s.angle >= target else 0
                    if self.pending >= self.stable:
                        self._complete(s)
                        self._reset()
                        self.peak = s
                    else:
                        # Se o atleta desce novamente sem estender, a tentativa
                        # anterior permanece parcial. So fecha apos reversao
                        # estavel, impedindo que os dois agachamentos se fundam.
                        change = (self.return_peak.angle - s.angle
                                  if self.return_peak is not None else 0.0)
                        if change >= self.reversal_delta:
                            self.return_reversal_run += 1
                        else:
                            self.return_reversal_run = 0
                        if self.return_reversal_run >= self.stable:
                            best = self.return_peak
                            if best is not None and best.angle >= recovered:
                                self._complete(best)
                            else:
                                self.inconclusive += 1
                            self._reset()
                            self.peak = best
                            if best is not None and (
                                best.angle - s.angle >= self.minimum_excursion * 0.48
                            ):
                                self.pending = 1
                else:
                    self.pending = (self.pending + 1 if s.angle >= target else 0)
                    if self.pending >= self.stable:
                        self._complete(s)
                        self._reset()
                        self.peak = s  # retorno observado; pode iniciar proxima repeticao
        if self.current and self.peak is not None and (
            s.timestamp - self.peak.timestamp > float(self.rules["maximum_duration"]) * 2
        ):
            self._interrupt()
        s.state = self.state

    @staticmethod
    def _error(code: str, title: str, value: float, operator: str,
               limit: float, source: Signal, unit: str) -> DetectedError:
        return DetectedError(
            code, title, "Comparacao com limiar experimental configuravel; nao e diagnostico.",
            round(value, 3), operator, limit, unit, source.timestamp, source.frame,
        )

    def _complete(self, end: Signal) -> None:
        if not self.current or self.peak is None or self.transition is None:
            return
        start = self.peak
        trough = self.transition
        samples = [v for v in self.current if v.angle is not None and v.timestamp <= end.timestamp]
        if not samples or trough.timestamp <= start.timestamp or end.timestamp <= trough.timestamp:
            self.inconclusive += 1
            return
        minimum, maximum = min(v.angle for v in samples), max(v.angle for v in samples)
        amp = start.angle - trough.angle
        depth_limit = float(self.rules["bottom_angle" if self.exercise == "squat" else "top_angle"])
        ready = float(self.rules["ready_angle"])
        # Inicio/fim precisam ficar proximos da posicao estendida esperada.
        initial_extended = start.angle >= ready - 8
        final_extended = end.angle >= ready - 8
        # No agachamento, a profundidade ajustada na INTERFACE era somente
        # um aviso, embora fosse apresentada como requisito de validacao.
        # A profundidade minima e agora uma condicao obrigatoria de contagem.
        # O limite legado bottom_angle continua valendo para compatibilidade.
        experimental_depth = (float(self.rules["minimum_depth_angle"])
                              if self.exercise == "squat" else depth_limit)
        deep_enough = trough.angle <= depth_limit
        depth_goal_met = trough.angle <= experimental_depth
        sufficient_range = (amp >= float(self.rules.get("minimum_range_angle",
                         self.minimum_excursion)))
        complete = (initial_extended and final_extended and deep_enough
                    and depth_goal_met and sufficient_range)
        duration = end.timestamp - start.timestamp
        metrics = {
            "duration_s": round(duration, 3),
            "flexion_time_s": round(trough.timestamp - start.timestamp, 3),
            "extension_time_s": round(end.timestamp - trough.timestamp, 3),
            "amplitude_deg": round(amp, 2),
            "start_angle_deg": round(start.angle, 2),
            "end_angle_deg": round(end.angle, 2),
            "return_deficit_deg": round(max(0.0, start.angle - end.angle), 2),
            "required_depth_angle_deg": round(min(depth_limit, experimental_depth), 2),
            "required_amplitude_deg": round(float(self.rules.get(
                "minimum_range_angle", self.minimum_excursion)), 2),
        }
        rep = Repetition(
            index=len(self.repetitions) + 1, start_frame=start.frame,
            transition_frame=trough.frame, end_frame=end.frame,
            start=start.timestamp, transition=trough.timestamp, end=end.timestamp,
            min_angle=minimum, max_angle=maximum,
            quality=round(mean(s.quality for s in samples), 3),
            metrics=metrics, status="completa" if complete else "parcial",
        )
        if not initial_extended:
            rep.errors.append(self._error(
                "inicio_sem_extensao", "Inicio com pouca extensao observavel",
                start.angle, "<", ready - 8, start, "graus"))
        if not final_extended:
            rep.errors.append(self._error(
                "fim_sem_extensao", "Retorno com pouca extensao observavel",
                end.angle, "<", ready - 8, end, "graus"))
        if not deep_enough:
            rep.errors.append(self._error(
                "flexao_insuficiente", "Flexao menor que o criterio de ciclo completo",
                trough.angle, ">", depth_limit, trough, "graus"))
        if self.exercise == "squat":
            lean = [(v.trunk_lean, v) for v in samples if v.trunk_lean is not None]
            if lean:
                most, evidence = max(lean, key=lambda pair: pair[0])
                rep.metrics["max_trunk_lean_deg"] = round(most, 2)
                if most > self.rules["maximum_trunk_lean"]:
                    rep.errors.append(self._error(
                        "inclinacao_tronco", "Tronco inclinado acima da referencia",
                        most, ">", self.rules["maximum_trunk_lean"], evidence, "graus"))
            if not depth_goal_met:
                rep.errors.append(self._error(
                    "profundidade_experimental", "Profundidade angular abaixo da meta",
                    trough.angle, ">", self.rules["minimum_depth_angle"], trough, "graus"))
            if not sufficient_range:
                rep.errors.append(self._error(
                    "amplitude", "Excursao angular insuficiente",
                    amp, "<", float(self.rules.get("minimum_range_angle",
                          self.minimum_excursion)), trough, "graus"))
        else:
            paired = [v for v in samples if v.left_angle is not None and v.right_angle is not None]
            if paired:
                evidence = max(paired, key=lambda v: abs(v.left_angle - v.right_angle))
                asym = abs(evidence.left_angle - evidence.right_angle)
                rep.metrics["max_asymmetry_deg"] = round(asym, 2)
                if asym > self.rules["maximum_asymmetry"]:
                    rep.errors.append(self._error(
                        "assimetria", "Assimetria angular observada",
                        asym, ">", self.rules["maximum_asymmetry"], evidence, "graus"))
            if amp < self.rules["minimum_range_angle"]:
                rep.errors.append(self._error(
                    "amplitude", "Amplitude angular abaixo da meta",
                    amp, "<", self.rules["minimum_range_angle"], trough, "graus"))
            centers = [s.horizontal_position for s in samples if s.horizontal_position is not None]
            if len(centers) > 1:
                rep.metrics["horizontal_sway_percent_frame"] = round(
                    (max(centers) - min(centers)) * 100, 2,
                )
        if duration < self.rules["minimum_duration"]:
            rep.errors.append(self._error(
                "rapida", "Duracao inferior ao intervalo de referencia",
                duration, "<", self.rules["minimum_duration"], end, "s"))
        if duration > self.rules["maximum_duration"]:
            rep.errors.append(self._error(
                "lenta", "Duracao superior ao intervalo de referencia",
                duration, ">", self.rules["maximum_duration"], end, "s"))
        self.repetitions.append(rep)

    def finish(self) -> list[Repetition]:
        """Reporta tentativas sem retorno como inconclusivas, sem inventar repeticao."""
        if self.current:
            self._interrupt()
        return self.repetitions


@dataclass
class BarCrossingAnalyzer:
    """Conta uma subida ao cruzar uma linha de barra marcada manualmente.

    Um evento corresponde ao estimador 2D do queixo chegar acima da linha;
    nao exige descer ou estender cotovelos para registrar o evento. So rearma
    apos observar a pessoa abaixo da linha novamente (com histerese).
    """

    rules: dict
    stable: int
    max_gap: float
    state: str = "aguardando_abaixo"
    repetitions: list[Repetition] = field(default_factory=list)
    below_run: int = 0
    above_run: int = 0
    start: Signal | None = None
    above_first: Signal | None = None
    observations: list[Signal] = field(default_factory=list)
    previous_visible: Signal | None = None
    last_count_time: float = float("-inf")
    missing_samples: int = 0
    inconclusive: int = 0
    ignored_short_movements: int = 0

    @property
    def bar(self) -> float:
        return float(self.rules["bar_y_fraction"])

    def feed(self, s: Signal) -> None:
        """Processa observacoes cronologicas; nao interpola rosto ausente."""
        if s.chin_y_fraction is None:
            self.missing_samples += 1
            s.state = "rosto_sem_dados"
            return
        if (self.previous_visible is not None
                and s.timestamp - self.previous_visible.timestamp > self.max_gap):
            # Sem amostras durante a passagem: nao infere evento inexistente.
            if self.state == "armado" and self.observations:
                initial = max(t.chin_y_fraction for t in self.observations)
                final = min(t.chin_y_fraction for t in self.observations)
                if initial - final >= float(self.rules.get("min_ascent_fraction", 0.01)):
                    self.inconclusive += 1
            self.below_run = 0
            self.above_run = 0
            self.start = None
            self.above_first = None
            self.observations = []
            self.state = "aguardando_abaixo"
        self.previous_visible = s
        reset = float(self.rules["rearm_margin_fraction"])
        clear = float(self.rules["clearance_margin_fraction"])
        if s.chin_y_fraction >= self.bar + reset:
            self.below_run += 1
            self.above_run = 0
            self.above_first = None
            if self.below_run >= self.stable:
                if self.state != "armado":
                    self.start = s
                    self.observations = [s]
                self.state = "armado"
        elif s.chin_y_fraction <= self.bar - clear:
            self.below_run = 0
            if self.state == "armado":
                self.above_run += 1
                if self.above_first is None:
                    self.above_first = s
                self.observations.append(s)
                # A passagem em um unico quadro pode ser real em movimentos rapidos;
                # o rearme ainda exige estabilidade e histerese.
                if self.above_run >= int(self.rules.get("confirmation_above_samples", 1)):
                    event = self.above_first
                    min_seconds = float(self.rules["min_between_crossings_seconds"])
                    rise = (max(x.chin_y_fraction for x in self.observations
                                if x.chin_y_fraction is not None) - event.chin_y_fraction)
                    if (event.timestamp - self.last_count_time >= min_seconds
                            and rise >= float(self.rules.get("min_ascent_fraction", 0.01))):
                        self._count(event)
                        self.last_count_time = event.timestamp
                    else:
                        self.ignored_short_movements += 1
                    self.state = "contado_aguardando_descida"
                    self.start = None
                    self.above_first = None
                    self.observations = []
            else:
                self.above_run = 0
        else:
            self.below_run = 0
            self.above_run = 0
            self.above_first = None
        if self.state == "armado" and (not self.observations
                                         or self.observations[-1] is not s):
            self.observations.append(s)
        s.state = self.state

    def _count(self, event: Signal) -> None:
        if self.start is None or event.timestamp <= self.start.timestamp:
            return
        samples = self.observations
        elbows = [x.angle for x in samples if x.angle is not None]
        clearance = (self.bar - event.chin_y_fraction) * 100
        duration = event.timestamp - self.start.timestamp
        metrics = {
            "duration_s": round(duration, 3),
            "flexion_time_s": round(duration, 3),
            "extension_time_s": None,  # nao foi exigida/medida descida
            "amplitude_deg": round(max(elbows) - min(elbows), 2) if elbows else None,
            "bar_y_percent_frame": round(self.bar * 100, 2),
            "estimated_chin_y_percent_frame": round(event.chin_y_fraction * 100, 2),
            "clearance_percent_frame": round(clearance, 2),
            "ascent_percent_frame": round(
                100 * (max(x.chin_y_fraction for x in samples
                           if x.chin_y_fraction is not None) - event.chin_y_fraction), 2,
            ),
            "chin_reference": event.chin_source,
        }
        self.repetitions.append(Repetition(
            index=len(self.repetitions) + 1,
            start_frame=self.start.frame,
            transition_frame=event.frame,
            end_frame=event.frame,
            start=self.start.timestamp,
            transition=event.timestamp,
            end=event.timestamp,
            min_angle=min(elbows) if elbows else None,
            max_angle=max(elbows) if elbows else None,
            quality=round(mean(x.chin_confidence for x in samples
                               if x.chin_y_fraction is not None), 3),
            metrics=metrics,
            status="completa",  # criterio de LINHA atingido, nao ciclo fechado
        ))

    def finish(self) -> list[Repetition]:
        """Nao inventa eventos quando o video acaba abaixo da linha."""
        if self.state == "armado" and self.start is not None:
            visible = [v.chin_y_fraction for v in self.observations
                       if v.chin_y_fraction is not None]
            if visible and self.start.chin_y_fraction - min(visible) >= 0.04:
                self.inconclusive += 1
        return self.repetitions


@dataclass
class BarCrossingWithArmExtensionAnalyzer:
    """Modo opcional: queixo acima da barra + extensao bilateral antes/depois.

    Conta apenas depois de observar o retorno ABAIXO da linha com ambos os
    cotovelos estendidos. Um angulo ausente nao pode comprovar extensao.
    O modo original BarCrossingAnalyzer permanece intocado.
    """

    rules: dict
    stable: int
    max_gap: float
    state: str = "aguardando_extensao_inicial"
    repetitions: list[Repetition] = field(default_factory=list)
    start: Signal | None = None
    top: Signal | None = None
    above_first: Signal | None = None
    observations: list[Signal] = field(default_factory=list)
    previous_visible: Signal | None = None
    last_count_time: float = float("-inf")
    initial_run: int = 0
    above_run: int = 0
    below_run: int = 0
    extended_return_run: int = 0
    confirmed_below: Signal | None = None
    last_observed_below: Signal | None = None
    missing_samples: int = 0
    inconclusive: int = 0
    ignored_short_movements: int = 0

    @property
    def bar(self) -> float:
        return float(self.rules["bar_y_fraction"])

    @property
    def minimum_extension(self) -> float:
        return float(self.rules.get("arm_extension_min_angle", 155.0))

    def _below(self, s: Signal) -> bool:
        return s.chin_y_fraction is not None and (s.chin_y_fraction >=
            self.bar + float(self.rules["rearm_margin_fraction"]))

    def _above(self, s: Signal) -> bool:
        return s.chin_y_fraction is not None and (s.chin_y_fraction <=
            self.bar - float(self.rules["clearance_margin_fraction"]))

    def _extended(self, s: Signal) -> bool:
        # Os dois angulos devem ter sido realmente observados no mesmo quadro.
        # Nao usar a media angular ou valores interpolados como prova bilateral.
        return (not s.interpolated and s.left_angle is not None
                and s.right_angle is not None
                and min(s.left_angle, s.right_angle) >= self.minimum_extension)

    def _reset(self) -> None:
        self.state = "aguardando_extensao_inicial"
        self.start = None
        self.top = None
        self.above_first = None
        self.observations = []
        self.initial_run = 0
        self.above_run = 0
        self.below_run = 0
        self.extended_return_run = 0
        self.confirmed_below = None
        self.last_observed_below = None

    def _record(self, end: Signal, complete: bool) -> None:
        if self.start is None or self.top is None:
            return
        start, top = self.start, self.top
        if not (start.timestamp < top.timestamp < end.timestamp):
            self.inconclusive += 1
            return
        samples = [v for v in self.observations if v.angle is not None
                   and not v.interpolated]
        elbows = [v.angle for v in samples]
        start_angle = min(start.left_angle, start.right_angle)
        end_angle = (min(end.left_angle, end.right_angle)
                     if end.left_angle is not None and end.right_angle is not None else None)
        duration = end.timestamp - start.timestamp
        # Um retorno muito rapido nao valida uma repeticao completa.
        valid_duration = duration >= float(self.rules.get("minimum_duration", 0.8))
        complete = complete and valid_duration
        metrics = {
            "duration_s": round(duration, 3),
            "flexion_time_s": round(top.timestamp - start.timestamp, 3),
            "extension_time_s": round(end.timestamp - top.timestamp, 3),
            "amplitude_deg": round(max(elbows) - min(elbows), 2) if elbows else None,
            "start_angle_deg": round(start_angle, 2),
            "end_angle_deg": round(end_angle, 2) if end_angle is not None else None,
            "arm_extension_min_angle_deg": self.minimum_extension,
            "bar_y_percent_frame": round(self.bar * 100, 2),
            "estimated_chin_y_percent_frame": round(top.chin_y_fraction * 100, 2),
            "clearance_percent_frame": round((self.bar-top.chin_y_fraction)*100, 2),
            "chin_reference": top.chin_source,
            "return_verified": bool(self._below(end)),
            "initial_extension_verified": True,
            "final_extension_verified": bool(self._extended(end)),
        }
        errors = []
        if not complete and not self._extended(end):
            errors.append(DetectedError(
                code="retorno_sem_extensao", title="Retorno sem extensao bilateral suficiente",
                description="Ambos os cotovelos precisam atingir o limiar abaixo da barra.",
                value=round(end_angle, 2) if end_angle is not None else None,
                operator="<", threshold=self.minimum_extension,
                unit="graus", timestamp=end.timestamp, frame=end.frame,
                severity="reprovacao",
            ))
        if not valid_duration:
            errors.append(DetectedError(
                code="duracao_insuficiente", title="Movimento muito rapido",
                description="O ciclo completo foi mais curto que o limite configurado.",
                value=round(duration, 3), operator="<",
                threshold=float(self.rules.get("minimum_duration", 0.8)),
                unit="s", timestamp=end.timestamp, frame=end.frame,
                severity="reprovacao",
            ))
        self.repetitions.append(Repetition(
            index=len(self.repetitions)+1, start_frame=start.frame,
            transition_frame=top.frame, end_frame=end.frame,
            start=start.timestamp, transition=top.timestamp, end=end.timestamp,
            min_angle=min(elbows) if elbows else None,
            max_angle=max(elbows) if elbows else None,
            quality=round(mean(v.chin_confidence for v in self.observations
                               if v.chin_y_fraction is not None), 3),
            metrics=metrics, errors=errors,
            status="completa" if complete else "parcial",
        ))

    def _interrupt(self) -> None:
        # Movimento com cruzamento, mas sem retorno comprovado: inconclusivo.
        if self.top is not None:
            self.inconclusive += 1
        self._reset()

    def feed(self, s: Signal) -> None:
        if s.chin_y_fraction is None:
            self.missing_samples += 1
            s.state = "rosto_sem_dados"
            return
        if (self.previous_visible is not None and
                s.timestamp - self.previous_visible.timestamp > self.max_gap):
            self._interrupt()
        self.previous_visible = s
        below = self._below(s)
        above = self._above(s)
        extended = self._extended(s)

        if self.state == "aguardando_extensao_inicial":
            if below and extended:
                self.initial_run += 1
                if self.initial_run == 1:
                    self.start = s
                if self.initial_run >= self.stable:
                    self.state = "armado"
                    self.observations = [self.start, s] if self.start is not s else [s]
            else:
                self.initial_run = 0
                self.start = None

        elif self.state == "armado":
            self.observations.append(s)
            if above:
                self.above_run += 1
                if self.above_first is None:
                    self.above_first = s
                if self.above_run >= int(self.rules.get("confirmation_above_samples", 1)):
                    event = self.above_first
                    rise = (max(t.chin_y_fraction for t in self.observations
                                if t.chin_y_fraction is not None) - event.chin_y_fraction)
                    min_between = float(self.rules["min_between_crossings_seconds"])
                    if (event.timestamp - self.last_count_time >= min_between and
                            rise >= float(self.rules.get("min_ascent_fraction", .01))):
                        self.top = event
                        self.state = "aguardando_retorno"
                        self.below_run = 0
                    else:
                        self.ignored_short_movements += 1
                        self._reset()
            elif below:
                self.above_run = 0
                self.above_first = None
                # Mantem o primeiro inicio estendido observado. Nao deslocar
                # artificialmente o inicio a cada quadro de espera inferior.
            else:
                self.above_run = 0
                self.above_first = None

        elif self.state == "aguardando_retorno":
            self.observations.append(s)
            if below:
                self.below_run += 1
                if s.left_angle is not None and s.right_angle is not None and not s.interpolated:
                    self.last_observed_below = s
                self.extended_return_run = self.extended_return_run + 1 if extended else 0
                if self.below_run >= self.stable:
                    self.confirmed_below = s
                if (self.below_run >= self.stable and
                        self.extended_return_run >= self.stable):
                    self._record(s, complete=True)
                    self.last_count_time = self.top.timestamp
                    self._reset()
                    # Fim de uma repeticao e inicio observavel da proxima.
                    self.state = "armado"
                    self.start = s
                    self.observations = [s]
            else:
                # Caso observe uma segunda subida sem extensao final, o ciclo
                # anterior nao pode absorver os dois movimentos.
                if above and self.confirmed_below is not None:
                    if self.last_observed_below is not None:
                        self._record(self.last_observed_below, complete=False)
                    else:
                        self.inconclusive += 1
                    self._reset()
                else:
                    self.below_run = 0
                    self.extended_return_run = 0
            if (self.start is not None and
                    s.timestamp - self.start.timestamp > float(self.rules["maximum_duration"])):
                if self.confirmed_below is not None and self.last_observed_below is not None:
                    self._record(self.last_observed_below, complete=False)
                else:
                    self.inconclusive += 1
                self._reset()

        if (self.state == "armado" and self.start is not None and
                s.timestamp - self.start.timestamp > float(self.rules["maximum_duration"])):
            self._reset()
        s.state = self.state

    def finish(self) -> list[Repetition]:
        if self.top is not None:
            if (self.confirmed_below is not None
                    and self.last_observed_below is not None
                    and self.observations[-1] is self.last_observed_below):
                # A ultima observacao realmente viu o retorno sem extensao.
                self._record(self.last_observed_below, complete=False)
            else:
                # Perda do cotovelo no fim nao comprova uma falha tecnica.
                self.inconclusive += 1
        self._reset()
        return self.repetitions
