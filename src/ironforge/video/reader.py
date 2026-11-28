"""Metadados e leitura sem remapeamento artificial dos instantes."""
from __future__ import annotations

import hashlib
from pathlib import Path
from collections.abc import Iterator
from dataclasses import dataclass

import cv2

from ironforge.domain.models import VideoMetadata


class VideoError(ValueError):
    """Arquivo de video invalido."""


@dataclass
class VideoFrame:
    index: int
    timestamp: float
    image: object


def inspect_video(path: str | Path, cfg: dict | None = None) -> VideoMetadata:
    """Inspeciona video existente e extrai metadados e hash SHA256."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        raise VideoError(f"Arquivo nao encontrado ou vazio: {path}")
    if path.suffix.lower() not in (".mp4", ".mov", ".avi", ".mkv"):
        raise VideoError("Formato nao aceito; use MP4, MOV, AVI ou MKV.")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoError("Video nao pode ser aberto (arquivo/codec ausente ou danificado).")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or not 0 < fps <= 240 or count < 1:
            raise VideoError("Metadados invalidos: FPS, resolucao ou frames.")
        ok, _ = cap.read()
        if not ok:
            raise VideoError("Nenhum frame pode ser lido.")
        if cfg:
            rules = cfg["video"]
            if width < rules["min_width"] or height < rules["min_height"]:
                raise VideoError("Resolucao inferior ao minimo configurado.")
            if count / fps > rules["max_duration_seconds"]:
                raise VideoError("Video excede o limite de duracao configurado.")
        fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc >> (8 * i)) & 255) for i in range(4))
    finally:
        cap.release()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return VideoMetadata(
        str(path.resolve()), path.name, width, height, fps, count,
        count / fps, digest.hexdigest(), codec,
    )


def sampled_frames(meta: VideoMetadata, sample_fps: float) -> Iterator[VideoFrame]:
    """Amostra com o tempo original do video. POS_MSEC prevalece se valido.

    Em arquivo de FPS constante, index/fps e uma aproximacao reproducivel.
    Em FPS variavel com timestamps entregues pelo OpenCV, usa POS_MSEC.
    """
    cap = cv2.VideoCapture(meta.path)
    next_sample_at = 0.0
    index = 0
    last_ts = -1.0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            raw_ms = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            nominal = index / meta.fps
            ts = raw_ms if raw_ms > last_ts and (index == 0 or raw_ms > 0) else nominal
            last_ts = max(last_ts, ts)
            if ts + 1e-8 >= next_sample_at:
                yield VideoFrame(index, ts, img)
                while next_sample_at <= ts + 1e-8:
                    next_sample_at += 1.0 / min(sample_fps, meta.fps)
            index += 1
    finally:
        cap.release()
