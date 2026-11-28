"""Geometria 2D com operacoes robustas e sem inferencia de profundidade."""
from __future__ import annotations

import math
from ironforge.domain.models import Point


def angle(a: Point | None, b: Point | None, c: Point | None) -> float | None:
    """Angulo ABC em graus, inclusive 0, 90 ou 180; None para degeneracao."""
    if a is None or b is None or c is None:
        return None
    ux, uy = a.x - b.x, a.y - b.y
    vx, vy = c.x - b.x, c.y - b.y
    norms = math.hypot(ux, uy) * math.hypot(vx, vy)
    if norms < 1e-10:
        return None
    dot = (ux * vx + uy * vy) / norms
    return math.degrees(math.acos(max(-1.0, min(1.0, dot))))


def lean_from_vertical(shoulder: Point | None, hip: Point | None) -> float | None:
    """Inclinacao ABSOLUTA do segmento ombro-quadril a partir da vertical."""
    if not shoulder or not hip:
        return None
    if math.hypot(shoulder.x - hip.x, shoulder.y - hip.y) < 1e-10:
        return None
    return math.degrees(math.atan2(abs(shoulder.x - hip.x), abs(shoulder.y - hip.y)))
