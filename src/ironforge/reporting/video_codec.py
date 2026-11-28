"""Exporta video H.264 verificavel no navegador usando FFmpeg empacotado.

OpenCV/MP4V normalmente produz video que nao toca no Streamlit.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np


class VideoEncodingError(RuntimeError):
    """A exportacao do video anotado nao foi concluida corretamente."""


class H264VideoWriter:
    """Grava frames BGR como H.264/yuv420p em arquivo atomico."""

    def __init__(self, path: Path, width: int, height: int, fps: float) -> None:
        self.path = Path(path)
        self.width = width
        self.height = height
        self.fps = fps
        self.size = (width + width % 2, height + height % 2)
        self.staging = self.path.with_name(self.path.stem + ".writing.mp4")
        self.gen = None
        self.count = 0

    def __enter__(self) -> "H264VideoWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.staging.unlink(missing_ok=True)
        try:
            self.gen = imageio_ffmpeg.write_frames(
                str(self.staging), self.size, fps=self.fps, codec="libx264",
                pix_fmt_in="bgr24", pix_fmt_out="yuv420p", quality=7,
                macro_block_size=1, ffmpeg_log_level="error",
                output_params=["-movflags", "+faststart"],
            )
            self.gen.send(None)
        except Exception as exc:
            self.staging.unlink(missing_ok=True)
            raise VideoEncodingError(
                "Falha ao inicializar FFmpeg H.264. Reinstale imageio-ffmpeg no .venv. "
                f"Detalhes: {exc}"
            ) from exc
        return self

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[:2] != (self.height, self.width):
            raise VideoEncodingError("Resolucao de frame diferente do video original.")
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise VideoEncodingError("Esperado frame BGR uint8.")
        if self.size != (self.width, self.height):
            frame = cv2.copyMakeBorder(
                frame, 0, self.size[1] - self.height,
                0, self.size[0] - self.width, cv2.BORDER_REPLICATE,
            )
        try:
            self.gen.send(np.ascontiguousarray(frame).tobytes())
        except (OSError, RuntimeError) as exc:
            raise VideoEncodingError(f"FFmpeg encerrou antes de terminar o video: {exc}") from exc
        self.count += 1

    def __exit__(self, error_type, error, traceback) -> None:
        try:
            if self.gen is not None:
                self.gen.close()
            if error_type is None:
                validate_video(self.staging, expected_frames=self.count, require_h264=True)
                os.replace(self.staging, self.path)
        except Exception as exc:
            if error_type is None:
                raise VideoEncodingError(f"Video nao passou na validacao H.264: {exc}") from exc
        finally:
            if error_type is not None or self.staging.exists():
                self.staging.unlink(missing_ok=True)


def validate_video(path: Path, *, expected_frames: int | None = None,
                   require_h264: bool = True) -> dict:
    """Verifica codec, abertura, duracao aproximada e arquivo nao vazio."""
    if not path.is_file() or path.stat().st_size < 256:
        raise VideoEncodingError("Arquivo de video inexistente ou vazio.")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise VideoEncodingError("OpenCV nao conseguiu reabrir o video gerado.")
    try:
        tag = int(capture.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((tag >> (8 * i)) & 0xff) for i in range(4)).strip().lower()
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, _ = capture.read()
    finally:
        capture.release()
    if require_h264 and codec not in ("avc1", "h264", "x264"):
        raise VideoEncodingError(f"Codec {codec or 'desconhecido'} nao e H.264.")
    if not ok or count <= 0:
        raise VideoEncodingError("Video exportado nao possui quadros legiveis.")
    if expected_frames is not None and abs(count - expected_frames) > 1:
        raise VideoEncodingError(
            f"Video exportado tem {count} quadros; esperados {expected_frames}."
        )
    return {"codec": codec, "frames": count, "bytes": path.stat().st_size}


def convert_legacy_video(source: Path) -> Path:
    """Converte anotacoes MP4V antigas sem precisar executar a IA novamente."""
    import subprocess

    source = Path(source)
    if not source.is_file():
        raise VideoEncodingError("Video antigo nao encontrado.")
    output = source.with_name(source.stem + "_h264.mp4")
    if output.exists():
        try:
            validate_video(output)
            return output
        except VideoEncodingError:
            output.unlink(missing_ok=True)
    temp = output.with_name(output.stem + ".writing.mp4")
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-y", "-hide_banner", "-loglevel",
        "error", "-i", str(source), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-movflags", "+faststart", str(temp),
    ]
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=600,
                                 check=False)
        if process.returncode:
            raise VideoEncodingError(process.stderr[-1200:] or "Falha na conversao FFmpeg")
        validate_video(temp)
        os.replace(temp, output)
        return output
    finally:
        temp.unlink(missing_ok=True)
