"""Exportacoes portateis: HTML independente e pacote completo de evidencias.

O report.html tradicional referencia arquivos relativos. Quando ele e baixado
isoladamente, essas referencias deixam de existir; este modulo evita isso sem
modificar registros, keypoints ou resultados das analises antigas.
"""
from __future__ import annotations

import base64
import html
import io
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from ironforge.reporting.video_codec import VideoEncodingError, validate_video


# HTML individual com videos excessivamente grandes causa consumo elevado de RAM.
# O ZIP acompanha o MP4 H.264 original, sem esse limite.
MAX_EMBEDDED_VIDEO_BYTES = 24 * 1024 * 1024
MAX_EMBEDDED_DATA_BYTES = 3 * 1024 * 1024
EXPORT_FILES = ("result.json", "signals.csv", "repetitions.csv", "inconclusive.csv",
                "keypoints_raw.jsonl")


def _base64_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def _playable_video(folder: Path) -> Path | None:
    for candidate in (folder / "annotated_h264.mp4", folder / "annotated.mp4"):
        if candidate.is_file():
            try:
                validate_video(candidate)
                return candidate
            except VideoEncodingError:
                continue
    return None


def _replace_media(html_source: str, name: str, uri: str) -> str:
    """Somente referencias exatas geradas pelo IronForge; sem HTML arbitrario."""
    escaped = re.escape(name)
    return re.sub(r'(?P<attribute>src|href)=(?P<q>["\'])' + escaped + r'(?P=q)',
                  lambda m: f'{m.group("attribute")}={m.group("q")}{html.escape(uri, quote=True)}{m.group("q")}',
                  html_source)


def build_standalone_html(folder: Path) -> bytes:
    """Imagens/CSV/JSON incorporados; MP4 pequeno embutido, grande via ZIP."""
    folder = Path(folder)
    source = (folder / "report.html").read_text(encoding="utf-8")
    chart = folder / "angle.png"
    if chart.is_file():
        source = _replace_media(source, "angle.png", _base64_uri(chart, "image/png"))
    for frame in sorted((folder / "evidence").glob("frame_*.png")) if (folder / "evidence").is_dir() else ():
        source = _replace_media(source, f"evidence/{frame.name}", _base64_uri(frame, "image/png"))
    for name in EXPORT_FILES:
        path = folder / name
        if not path.is_file():
            continue
        if path.stat().st_size > MAX_EMBEDDED_DATA_BYTES:
            source = re.sub(r'<a href=["\']' + re.escape(name) + r'["\']>[^<]+</a>',
                            f'{html.escape(name)} (incluido no ZIP completo)', source)
            continue
        mime = ("application/json" if name.endswith((".json", ".jsonl"))
                else "text/csv")
        source = _replace_media(source, name, _base64_uri(path, mime))
    video = _playable_video(folder)
    if video is not None and video.stat().st_size <= MAX_EMBEDDED_VIDEO_BYTES:
        source = _replace_media(source, "annotated.mp4", _base64_uri(video, "video/mp4"))
    else:
        reason = ("O video H.264 esta disponivel no relatorio completo ZIP. "
                  "Extraia o ZIP antes de abrir report.html."
                  if video is not None else
                  "Video anotado H.264 nao disponivel nesta analise; consulte o pacote e os diagnosticos.")
        source = re.sub(r'<video\b[^>]*>.*?</video>',
                        f'<p class="muted">{html.escape(reason)}</p>', source,
                        flags=re.DOTALL)
        source = re.sub(r'<a href="annotated\.mp4">[^<]+</a>',
                        html.escape(reason), source)
    source = source.replace(
        '</body></html>',
        '<p class="muted">HTML individual: arquivos incorporados quando possivel. '
        'Para o video original e todos os dados, utilize o relatorio completo ZIP.</p>'
        '</body></html>',
    )
    return source.encode("utf-8")


def build_report_zip(folder: Path) -> bytes:
    """Pacote auto-contido; links relativos do HTML funcionam apos extracao."""
    folder = Path(folder)
    names = ["report.html", "angle.png", *EXPORT_FILES]
    video = _playable_video(folder)
    data = io.BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED, compresslevel=5) as archive:
        for name in names:
            path = folder / name
            if path.is_file():
                archive.write(path, arcname=name)
        if video is not None:
            archive.write(video, arcname="annotated.mp4", compress_type=ZIP_STORED)
        evidence = folder / "evidence"
        if evidence.is_dir():
            for image in sorted(evidence.glob("frame_*.png")):
                archive.write(image, arcname=f"evidence/{image.name}")
        archive.writestr("LEIA-ME.txt", (
            "IRONFORGE - RELATORIO COMPLETO\n\n"
            "1. Extraia TODO o ZIP para uma pasta local.\n"
            "2. Abra report.html no navegador.\n"
            "3. Nao mova report.html isoladamente: video, grafico, evidencias e "
            "links de dados sao arquivos relativos a ele.\n"
            "4. MP4: H.264 quando disponivel. Se nao houver video valido, "
            "o grafico e os dados continuam disponiveis.\n"
            "5. Os arquivos representam as medicoes originais sem novo processamento.\n"
        ))
    return data.getvalue()
