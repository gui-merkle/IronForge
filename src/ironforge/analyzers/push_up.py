"""Contador de flexoes 2D baseado em cotovelo, deslocamento e retorno.

Experimental: os limiares nao sao recomendacoes clinicas. Nenhum valor e
estimado entre keypoints ausentes; lacunas longas tornam a tentativa inconclusiva.
O inicio precisa ser observado em extensao antes de armar o contador.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean, median

from ironforge.domain.models import DetectedError, Repetition, Signal


@dataclass
class PushUpAnalyzer:
    rules: dict
    stable: int
    max_gap: float
    state: str = "aguardando_inicio"
    repetitions: list[Repetition] = field(default_factory=list)
    inconclusive: int = 0
    inconclusive_details: list[dict] = field(default_factory=list)
    ignored_short_movements: int = 0
    missing_samples: int = 0
    anchor: Signal | None = None
    trough: Signal | None = None
    last_valid: Signal | None = None
    current: list[Signal] = field(default_factory=list)
    ready_run: int = 0
    down_run: int = 0
    up_run: int = 0
    return_run: int = 0

    @property
    def minimum_excursion(self) -> float:
        return float(self.rules["minimum_observed_excursion"])

    def _reset(self, ready: Signal | None = None) -> None:
        self.state = "pronto" if ready is not None else "aguardando_inicio"
        self.anchor = ready
        self.trough = None
        self.current = []
        self.ready_run = self.stable if ready else 0
        self.down_run = self.up_run = self.return_run = 0

    def _interrupt(self, reason: str, end: Signal | None = None) -> None:
        if self.current and self.anchor is not None:
            self.inconclusive += 1
            self.inconclusive_details.append({
                "reason": reason,
                "start_frame": self.anchor.frame,
                "end_frame": end.frame if end is not None else self.current[-1].frame,
                "start_s": round(self.anchor.timestamp, 3),
                "end_s": round(end.timestamp if end is not None else self.current[-1].timestamp, 3),
            })
        self._reset()

    @staticmethod
    def _error(code: str, title: str, value: float | None, operator: str,
               threshold: float, source: Signal, unit: str,
               severity: str = "reprovacao") -> DetectedError:
        return DetectedError(
            code=code, title=title,
            description="Limiar experimental 2D configuravel; verificar a imagem original.",
            value=round(float(value), 3) if value is not None else None,
            operator=operator, threshold=threshold, unit=unit,
            timestamp=source.timestamp, frame=source.frame, severity=severity,
        )

    def feed(self, s: Signal) -> None:
        if s.angle is None or s.interpolated:
            self.missing_samples += 1
            if self.last_valid is not None and s.timestamp - self.last_valid.timestamp > self.max_gap:
                self._interrupt("perda_prolongada_de_keypoints", s)
            s.state = "sem_dados"
            return
        if self.last_valid is not None and s.timestamp - self.last_valid.timestamp > self.max_gap:
            self._interrupt("intervalo_sem_medicoes_confiaveis", s)
        self.last_valid = s
        ready = float(self.rules["ready_angle"])
        display_state = None
        start_delta = self.minimum_excursion * 0.48

        if self.state == "aguardando_inicio":
            self.ready_run = self.ready_run + 1 if s.angle >= ready else 0
            if self.ready_run >= self.stable:
                self.anchor = s
                self.state = "pronto"
        elif self.state == "pronto":
            if self.anchor is None:
                self._reset()
            elif s.angle >= ready:
                if s.angle >= self.anchor.angle:
                    self.anchor = s
                self.down_run = 0
            elif self.anchor.angle - s.angle >= start_delta:
                self.down_run += 1
                if self.down_run >= self.stable:
                    self.current = [self.anchor, s]
                    self.trough = s
                    self.state = "descida"
                    self.up_run = 0
            else:
                self.down_run = 0
        elif self.state == "descida":
            self.current.append(s)
            if self.trough is None or s.angle < self.trough.angle:
                self.trough = s
                self.up_run = 0
            elif s.angle >= self.trough.angle + float(self.rules["reversal_delta"]):
                self.up_run += 1
                if self.up_run >= self.stable:
                    if self.anchor is not None and (
                        self.anchor.angle - self.trough.angle < self.minimum_excursion
                    ):
                        self.ignored_short_movements += 1
                        self._reset(s if s.angle >= ready else None)
                    else:
                        self.trough.state = "ponto_de_maior_flexao"
                        self.state = "subida"
                        self.return_run = 0
            else:
                self.up_run = 0
        elif self.state == "subida":
            self.current.append(s)
            if self.trough is not None and s.angle < self.trough.angle - 2:
                self.trough = s
                self.state = "descida"
                self.up_run = self.return_run = 0
            elif self.anchor is not None and self.trough is not None:
                excursion = self.anchor.angle - self.trough.angle
                target = min(self.anchor.angle - float(self.rules["return_tolerance"]),
                             self.trough.angle + excursion * float(self.rules["return_fraction"]))
                self.return_run = self.return_run + 1 if s.angle >= target else 0
                if self.return_run >= self.stable:
                    self._complete(s)
                    display_state = "repeticao_confirmada"
                    self._reset(s if s.angle >= ready else None)
                elif self.return_run > 0:
                    display_state = "retorno_em_confirmacao"
        if self.current and self.anchor is not None and (
            s.timestamp - self.anchor.timestamp > 2 * float(self.rules["maximum_duration"])
        ):
            self._interrupt("duracao_maxima_excedida", s)
        s.state = display_state or self.state

    def _complete(self, end: Signal) -> None:
        if self.anchor is None or self.trough is None or not self.current:
            return
        start, bottom = self.anchor, self.trough
        if not start.timestamp < bottom.timestamp < end.timestamp:
            self._interrupt("ordem_temporal_invalida", end)
            return
        samples = [v for v in self.current if v.angle is not None and not v.interpolated]
        if not samples:
            self._interrupt("amostras_insuficientes", end)
            return
        amp = start.angle - bottom.angle
        duration = end.timestamp - start.timestamp
        # Mediana LOCAL de observacoes reais, sem interpolar pontos ausentes:
        # uma unica leitura defeituosa exatamente no minimo angular nao deve
        # invalidar a postura ou o deslocamento de todo o ciclo.
        def local_measure(moment: Signal, attr: str) -> float | None:
            measurements = [getattr(v, attr) for v in samples
                            if abs(v.timestamp - moment.timestamp) <= 0.16
                            and getattr(v, attr) is not None]
            return float(median(measurements)) if measurements else None

        shoulder_start = local_measure(start, "shoulder_y_fraction")
        shoulder_bottom = local_measure(bottom, "shoulder_y_fraction")
        descent = (shoulder_bottom - shoulder_start
                   if shoulder_start is not None and shoulder_bottom is not None else None)
        alignment = local_measure(bottom, "body_alignment_deviation")
        deviations = [v.body_alignment_deviation for v in samples
                      if v.body_alignment_deviation is not None]
        ready = float(self.rules["ready_angle"])
        deviation_limit = float(self.rules["maximum_body_deviation"])
        errors = []

        def fail(condition: bool, code: str, label: str, value: float | None,
                 operator: str, limit: float, evidence: Signal, unit: str) -> None:
            if condition:
                errors.append(self._error(code, label, value, operator, limit, evidence, unit))

        fail(start.angle < ready, "inicio_sem_extensao", "Inicio sem extensao suficiente",
             start.angle, "<", ready, start, "graus")
        fail(end.angle < ready - float(self.rules["return_tolerance"]),
             "retorno_incompleto", "Nao retornou a extensao esperada",
             end.angle, "<", ready - float(self.rules["return_tolerance"]), end, "graus")
        fail(bottom.angle > float(self.rules["bottom_angle"]), "flexao_insuficiente",
             "Cotovelo nao atingiu a flexao-alvo", bottom.angle, ">",
             float(self.rules["bottom_angle"]), bottom, "graus")
        fail(amp < float(self.rules["minimum_range_angle"]), "amplitude_insuficiente",
             "Amplitude angular abaixo do minimo", amp, "<",
             float(self.rules["minimum_range_angle"]), bottom, "graus")
        fail(descent is None or descent < float(self.rules["minimum_shoulder_descent_fraction"]),
             "descida_ombro_insuficiente", "Deslocamento vertical do ombro nao confirmado",
             descent, "<", float(self.rules["minimum_shoulder_descent_fraction"]), bottom,
             "fracao_altura")
        fail(alignment is None or alignment > deviation_limit, "alinhamento_inadequado",
             "Alinhamento ombro-quadril-tornozelo ausente ou fora do limite 2D",
             alignment, ">", deviation_limit, bottom, "graus")
        fail(duration < float(self.rules["minimum_duration"]), "duracao_curta",
             "Duracao inferior ao minimo", duration, "<",
             float(self.rules["minimum_duration"]), end, "s")
        fail(duration > float(self.rules["maximum_duration"]), "duracao_longa",
             "Duracao superior ao maximo", duration, ">",
             float(self.rules["maximum_duration"]), end, "s")
        paired = [v for v in samples if v.left_angle is not None and v.right_angle is not None]
        max_asymmetry = (max(abs(v.left_angle - v.right_angle) for v in paired) if paired else None)
        asymmetry_limit = float(self.rules["maximum_asymmetry"])
        # Uma assimetria isolada e uma pista de revisao, nao prova de uma
        # execucao incorreta. Persiste apenas quando multiplas amostras
        # consecutivas demonstram a mesma diferenca angular.
        longest_run = run = 0
        for v in samples:
            if (v.left_angle is not None and v.right_angle is not None
                    and abs(v.left_angle - v.right_angle) > asymmetry_limit):
                run += 1
                longest_run = max(longest_run, run)
            else:
                run = 0
        high_count = sum(abs(v.left_angle - v.right_angle) > asymmetry_limit for v in paired)
        sustained = (longest_run >= max(3, self.stable)
                     and len(paired) >= 3
                     and high_count / len(paired) >= 0.20)
        strict_asymmetry = bool(self.rules.get("strict_asymmetry", False))
        if strict_asymmetry and len(paired) < max(3, self.stable):
            errors.append(self._error("assimetria_nao_avaliavel",
                                      "Poucas observacoes dos dois cotovelos para criterio estrito",
                                      float(len(paired)), "<", float(max(3, self.stable)),
                                      bottom, "amostras"))
        if max_asymmetry is not None and max_asymmetry > asymmetry_limit:
            evidence = max(paired, key=lambda v: abs(v.left_angle - v.right_angle))
            errors.append(self._error("assimetria_cotovelos", "Assimetria entre cotovelos observados",
                                      max_asymmetry, ">", asymmetry_limit,
                                      evidence, "graus",
                                      severity=("reprovacao" if strict_asymmetry and sustained
                                                else "atencao")))
        metrics = {
            "duration_s": round(duration, 3),
            "flexion_time_s": round(bottom.timestamp - start.timestamp, 3),
            "extension_time_s": round(end.timestamp - bottom.timestamp, 3),
            "amplitude_deg": round(amp, 2),
            "start_angle_deg": round(start.angle, 2),
            "end_angle_deg": round(end.angle, 2),
            "bottom_angle_deg": round(bottom.angle, 2),
            "shoulder_descent_percent_frame": round(100 * descent, 2) if descent is not None else None,
            "body_alignment_deviation_deg": round(alignment, 2) if alignment is not None else None,
            "max_body_deviation_deg": round(max(deviations), 2) if deviations else None,
            "max_asymmetry_deg": round(max_asymmetry, 2) if max_asymmetry is not None else None,
            "asymmetry_sustained": sustained,
            "bilateral_angle_samples": len(paired),
            "asymmetry_reproves_cycle": strict_asymmetry,
            "mean_keypoint_confidence": round(mean(v.quality for v in samples), 3),
        }
        self.repetitions.append(Repetition(
            index=len(self.repetitions) + 1,
            start_frame=start.frame, transition_frame=bottom.frame, end_frame=end.frame,
            start=start.timestamp, transition=bottom.timestamp, end=end.timestamp,
            min_angle=min(v.angle for v in samples),
            max_angle=max(v.angle for v in samples),
            quality=round(mean(v.quality for v in samples), 3),
            metrics=metrics, errors=errors,
            status=("parcial" if any(e.severity == "reprovacao" for e in errors)
                    else "completa"),
        ))

    def finish(self) -> list[Repetition]:
        if self.current:
            self._interrupt("fim_do_video_sem_retorno")
        return self.repetitions
