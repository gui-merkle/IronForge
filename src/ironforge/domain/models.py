"""Contratos de dados independentes da interface e do framework de IA."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class VideoMetadata:
    path: str
    name: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    sha256: str
    codec: str


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    score: float


@dataclass
class PoseFrame:
    frame: int
    timestamp: float
    bbox: list[float] | None
    keypoints: dict[str, Point]
    quality: float
    person_count: int
    # Telemetria de detecções YOLOX antes da selecao. Campos opcionais:
    # arquivos antigos continuam legiveis e testes que criam PoseFrame persistem.
    raw_person_count: int | None = None
    selection_method: str = "legado"


@dataclass
class Signal:
    frame: int
    timestamp: float
    angle: float | None
    left_angle: float | None = None
    right_angle: float | None = None
    trunk_lean: float | None = None
    quality: float = 0.0
    state: str = "indefinido"
    side: str | None = None
    interpolated: bool = False
    horizontal_position: float | None = None
    chin_y_fraction: float | None = None
    chin_confidence: float = 0.0
    chin_source: str = "absent"
    shoulder_y_fraction: float | None = None
    body_alignment_deviation: float | None = None


@dataclass
class DetectedError:
    code: str
    title: str
    description: str
    value: float | None
    operator: str
    threshold: float
    unit: str
    timestamp: float
    frame: int
    severity: str = "atencao"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Repetition:
    index: int
    start_frame: int
    transition_frame: int
    end_frame: int
    start: float
    transition: float
    end: float
    min_angle: float | None
    max_angle: float | None
    quality: float
    metrics: dict[str, float | None] = field(default_factory=dict)
    errors: list[DetectedError] = field(default_factory=list)
    status: str = "completa"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PoseEstimator(Protocol):
    """Interface para um estimador real de pose."""

    def estimate(self, image: Any, frame: int, timestamp: float) -> PoseFrame: ...


class ExerciseAnalyzer(Protocol):
    """Interface para analisadores especificos do exercicio."""

    def feed(self, signal: Signal) -> None: ...
    def finish(self) -> list[Repetition]: ...


class AnalysisRepository(Protocol):
    """Interface da persistencia local."""

    def save(self, result: dict[str, Any]) -> None: ...


class ReportGenerator(Protocol):
    """Interface de geracao de relatorios."""

    def generate(self, result: dict[str, Any], directory: Any) -> None: ...
