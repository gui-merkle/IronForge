"""Extracao de sinais 2D com lado estavel, qualidade e lacunas limitadas."""
from __future__ import annotations

from statistics import median

from ironforge.domain.models import Point, PoseFrame, Signal
from ironforge.signals.geometry import angle, lean_from_vertical


def choose_squat_side(poses: list[PoseFrame], min_confidence: float) -> str:
    """Escolhe UM lado para todo o agachamento; evita troca de perna a cada frame."""
    evidence = {"left": [0, 0.0], "right": [0, 0.0]}
    for pose in poses:
        for side in evidence:
            points = [pose.keypoints.get(f"{side}_{joint}")
                      for joint in ("hip", "knee", "ankle")]
            if all(p is not None and p.score >= min_confidence for p in points):
                evidence[side][0] += 1
                evidence[side][1] += min(p.score for p in points)
    return max(evidence, key=lambda side: (evidence[side][0], evidence[side][1]))


def choose_push_up_side(poses: list[PoseFrame], min_confidence: float) -> str:
    """Seleciona o lado mais visivel durante o video, sem saltar entre lados."""
    evidence = {"left": [0, 0.0], "right": [0, 0.0]}
    for pose in poses:
        if pose.person_count != 1:
            continue
        for side in evidence:
            points = [pose.keypoints.get(f"{side}_{joint}")
                      for joint in ("shoulder", "elbow", "wrist")]
            if all(p is not None and p.score >= min_confidence for p in points):
                evidence[side][0] += 1
                evidence[side][1] += min(p.score for p in points)
    return max(evidence, key=lambda side: tuple(evidence[side]))


def choose_pull_up_side(poses: list[PoseFrame], min_confidence: float) -> str:
    """Mantem um lado fixo para cotovelo e ombro em vistas com oclusao da face."""
    evidence = {"left": [0, 0.0], "right": [0, 0.0]}
    for pose in poses:
        if pose.person_count != 1:
            continue
        for side in evidence:
            joints = [pose.keypoints.get(f"{side}_{key}")
                      for key in ("shoulder", "elbow", "wrist")]
            if all(j is not None and j.score >= min_confidence for j in joints):
                evidence[side][0] += 1
                evidence[side][1] += min(j.score for j in joints)
    return max(evidence, key=lambda side: tuple(evidence[side]))


def estimate_face_chin_offset(poses: list[PoseFrame], confidence: float,
                              image_height: int) -> float | None:
    """Calibra distancia nariz-queixo proxy a partir de faces detectadas no MESMO video.

    Utiliza geometria nariz/olhos para a mediana. Nao inventa trajetorias temporais
    nem fornece dados se a face nunca estiver suficientemente visivel.
    """
    gaps = []
    for pose in poses:
        if pose.person_count != 1:
            continue
        nose = pose.keypoints.get("nose")
        if nose is None or nose.score < confidence:
            continue
        eyes = [pt for name in ("left_eye", "right_eye", "left_ear", "right_ear")
                if (pt := pose.keypoints.get(name)) is not None
                and pt.score >= confidence and pt.y < nose.y]
        if eyes:
            gap = nose.y - median(pt.y for pt in eyes)
            if 0.005 <= gap / image_height <= 0.10:
                gaps.append(1.25 * gap)
    return float(median(gaps)) if len(gaps) >= 3 else None


def build_signal(pose: PoseFrame, exercise: str, min_confidence: float,
                 preferred_side: str | None = None, image_width: int | None = None,
                 image_height: int | None = None,
                 face_offset_px: float | None = None) -> Signal:
    """Usa somente articulacoes observadas; angulos nao sao interpolados aqui."""
    p = pose.keypoints

    def get(name: str) -> Point | None:
        pt = p.get(name)
        return pt if pt and pt.score >= min_confidence else None

    if exercise == "squat":
        sides = []
        for side in ((preferred_side,) if preferred_side else ("left", "right")):
            hip, knee, ankle = (get(f"{side}_{joint}")
                                for joint in ("hip", "knee", "ankle"))
            a = angle(hip, knee, ankle)
            if a is not None:
                confidence = min(hip.score, knee.score, ankle.score)
                trunk = lean_from_vertical(get(f"{side}_shoulder"), hip)
                sides.append((confidence, a, trunk, side))
        if not sides:
            return Signal(pose.frame, pose.timestamp, None, quality=0, side=preferred_side)
        confidence, value, trunk, side = max(sides, key=lambda x: x[0])
        return Signal(pose.frame, pose.timestamp, value, trunk_lean=trunk,
                      quality=confidence, side=side)
    if exercise == "pull_up":
        angles = {}
        scores = []
        for side in ("left", "right"):
            shoulder, elbow, wrist = (get(f"{side}_{joint}")
                                     for joint in ("shoulder", "elbow", "wrist"))
            value = angle(shoulder, elbow, wrist)
            angles[side] = value
            if value is not None:
                scores.append(min(shoulder.score, elbow.score, wrist.score))
        # COCO17 nao possui ponto anatomico "queixo". Estimativa explicita a partir
        # do nariz e da altura dos olhos/orelhas. Se nao observavel, nao inventar.
        chin_fraction, face_conf, chin_source = None, 0.0, "absent"
        nose = get("nose")
        eyes = [v for key in ("left_eye", "right_eye", "left_ear", "right_ear")
                if (v := get(key)) is not None]
        if nose is not None and eyes and image_height and image_height > 0:
            eyes_above = [v for v in eyes if v.y < nose.y]
            if eyes_above:
                reference = median(v.y for v in eyes_above)
                gap = nose.y - reference
                # Evita extrapolacao facial a partir de geometria degenerada.
                if 0.005 <= gap / image_height <= 0.10:
                    chin_fraction = min(1.0, max(0.0,
                        (nose.y + 1.25 * gap) / image_height))
                    face_conf = min([nose.score, *(v.score for v in eyes_above)])
                    chin_source = "face_landmarks"
        if (chin_fraction is None and nose is not None and face_offset_px is not None
                and image_height and image_height > 0):
            chin_fraction = min(1.0, max(0.0, (nose.y + face_offset_px) / image_height))
            face_conf = nose.score * 0.7
            chin_source = "calibrated_nose"
        values = [value for value in angles.values() if value is not None]
        shoulders = [get(f"{side}_shoulder") for side in ("left", "right")]
        center = None
        if all(shoulders) and image_width and image_width > 0:
            center = (shoulders[0].x + shoulders[1].x) / (2 * image_width)
        # Observacao corporal real usada SOMENTE no protocolo alternativo de
        # cabeca oclusa. A mesma articulacao e acompanhada durante todo o video
        # (lado escolhido previamente), evitando saltos entre ombros.
        reference_shoulder = get(f"{preferred_side}_shoulder") if preferred_side else None
        shoulder_fraction = (reference_shoulder.y / image_height
                             if reference_shoulder is not None and image_height else None)
        return Signal(pose.frame, pose.timestamp,
                      sum(values) / len(values) if values else None,
                      angles["left"], angles["right"],
                      quality=sum(scores) / len(scores) if scores else face_conf,
                      horizontal_position=center,
                      chin_y_fraction=chin_fraction, chin_confidence=face_conf,
                      chin_source=chin_source,
                      shoulder_y_fraction=shoulder_fraction)
    if exercise == "push_up":
        measured = {}
        confidences = {}
        for side in ("left", "right"):
            shoulder, elbow, wrist = (get(f"{side}_{joint}")
                                      for joint in ("shoulder", "elbow", "wrist"))
            measured[side] = angle(shoulder, elbow, wrist)
            if measured[side] is not None:
                confidences[side] = min(shoulder.score, elbow.score, wrist.score)
        # Uma unica articulacao-base acompanha o ciclo, evitando troca de lado
        # no meio da flexao quando algum membro fica ocluso.
        side = preferred_side or max(confidences, key=confidences.get, default=None)
        selected = measured.get(side) if side else None
        shoulder = get(f"{side}_shoulder") if side else None
        hip = get(f"{side}_hip") if side else None
        ankle = get(f"{side}_ankle") if side else None
        axis = angle(shoulder, hip, ankle)
        deviation = abs(180.0 - axis) if axis is not None else None
        return Signal(pose.frame, pose.timestamp, selected,
                      left_angle=measured["left"], right_angle=measured["right"],
                      quality=confidences.get(side, 0.0), side=side,
                      shoulder_y_fraction=(shoulder.y / image_height if shoulder is not None
                                           and image_height and image_height > 0 else None),
                      body_alignment_deviation=deviation)
    raise ValueError(f"Exercicio nao suportado: {exercise}")


def smooth_signals(signals: list[Signal], window: int, max_gap: float,
                   interpolate: bool = True) -> list[Signal]:
    """Interpola somente lacunas breves entre duas observacoes e aplica mediana centrada.

    Dados interpolados ficam marcados e nao contam na cobertura real de keypoints.
    Sem extrapolacao de inicio/fim e sem cruzar lacunas longas.
    """
    for i, s in enumerate(signals):
        if not interpolate or s.angle is not None:
            continue
        left = i - 1
        while left >= 0 and signals[left].angle is None:
            left -= 1
        right = i + 1
        while right < len(signals) and signals[right].angle is None:
            right += 1
        if left < 0 or right >= len(signals):
            continue
        a, b = signals[left], signals[right]
        if b.timestamp - a.timestamp > max_gap or b.timestamp <= a.timestamp:
            continue
        factor = (s.timestamp - a.timestamp) / (b.timestamp - a.timestamp)
        s.angle = a.angle + (b.angle - a.angle) * factor
        s.quality = min(a.quality, b.quality) * 0.5
        s.interpolated = True
        s.side = a.side if a.side == b.side else None
    if window <= 1:
        return signals
    before = [s.angle for s in signals]
    radius = window // 2
    for i, signal in enumerate(signals):
        if before[i] is None:
            continue
        neighborhood = []
        for j in range(max(0, i - radius), min(len(signals), i + radius + 1)):
            if before[j] is None or abs(signals[j].timestamp - signal.timestamp) > max_gap:
                continue
            # Nao suavizar atravessando uma sequencia com lacuna longa.
            if any(before[k] is None for k in range(min(i, j), max(i, j) + 1)):
                continue
            neighborhood.append(before[j])
        if neighborhood:
            signal.angle = float(median(neighborhood))
    return signals
