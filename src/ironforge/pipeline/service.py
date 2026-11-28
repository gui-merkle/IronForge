"""Pipeline real e reanalise de keypoints existentes sem executar IA outra vez."""
from __future__ import annotations

import json
import platform
import shutil
import sys
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Callable

import cv2

from ironforge.analyzers.state_machine import (
    BarCrossingAnalyzer, BarCrossingWithArmExtensionAnalyzer, CycleAnalyzer,
)
from ironforge.analyzers.push_up import PushUpAnalyzer
from ironforge.analyzers.pull_up_occluded import OccludedHeadPullUpAnalyzer
from ironforge.analyzers.pull_up_hybrid import HybridPullUpAnalyzer
from ironforge.domain.models import Point, PoseEstimator, PoseFrame, VideoMetadata
from ironforge.persistence.database import SQLiteRepository
from ironforge.pose.rtmpose_onnx import RTMPoseONNX
from ironforge.reporting.output import draw_graph, draw_pose, make_html, save_csv
from ironforge.reporting.video_codec import H264VideoWriter
from ironforge.signals.extract import (
    build_signal, choose_squat_side, choose_push_up_side, choose_pull_up_side,
    estimate_face_chin_offset, smooth_signals,
)
from ironforge.video.reader import inspect_video, sampled_frames


class AnalysisError(RuntimeError):
    """Erro com explicacao adequada para a interface."""


def _new_folder(output_dir: Path) -> tuple[str, str, Path]:
    analysis_id = uuid.uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat()
    folder = Path(output_dir) / f"{timestamp[:10]}_{analysis_id}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "status.json").write_text('{"status":"running"}', encoding="utf-8")
    return analysis_id, timestamp, folder


def _write_pose(raw, pose: PoseFrame) -> None:
    raw.write(json.dumps({
        "frame": pose.frame, "timestamp": pose.timestamp, "bbox": pose.bbox,
        "person_count": pose.person_count, "quality": pose.quality,
        "raw_person_count": pose.raw_person_count,
        "selection_method": pose.selection_method,
        "keypoints": {name: asdict(point) for name, point in pose.keypoints.items()},
    }, ensure_ascii=False) + "\n")


def run_analysis(
    video: str | Path, exercise: str, cfg: dict, output_dir: Path,
    estimator: PoseEstimator | None = None, progress: Callable[[float], None] | None = None,
    repository: SQLiteRepository | None = None,
) -> dict:
    """Executa inferencia RTMPose real; test doubles somente nos testes."""
    if exercise not in ("squat", "pull_up", "push_up"):
        raise AnalysisError("Exercicio deve ser squat, pull_up ou push_up.")
    _check_bar_mode(exercise, cfg)
    meta = inspect_video(video, cfg)
    start = time.perf_counter()
    analysis_id, timestamp, folder = _new_folder(output_dir)
    try:
        if estimator is None:
            estimator = RTMPoseONNX(
                cfg["pose"]["model_profile"], cfg["pose"]["device"],
                cfg["pose"]["detector_score_threshold"],
                region=cfg["pose"].get("region"),
            )
        model_info = getattr(estimator, "model_info", {"backend": "fake - TEST ONLY"})
        poses = {}
        with (folder / "keypoints_raw.jsonl").open("w", encoding="utf-8") as raw:
            for item in sampled_frames(meta, cfg["video"]["sample_fps"]):
                pose = estimator.estimate(item.image, item.index, item.timestamp)
                poses[pose.frame] = pose
                _write_pose(raw, pose)
                if progress:
                    progress(min(0.75, item.index / max(1, meta.frame_count - 1) * 0.75))
        if not poses:
            raise AnalysisError("Nao foi possivel amostrar nenhum frame do video.")
        return _finalize(meta, exercise, cfg, poses, model_info, folder,
                         analysis_id, timestamp, start, progress, repository)
    except Exception as exc:
        (folder / "status.json").write_text(
            json.dumps({"status": "failed", "reason": str(exc)}, ensure_ascii=False),
            encoding="utf-8",
        )
        raise


def reanalyze_from_result(
    result_path: str | Path, cfg: dict, output_dir: Path,
    progress: Callable[[float], None] | None = None,
    repository: SQLiteRepository | None = None,
) -> dict:
    """Recalcula sinais/relatorio a partir de keypoints JA medidos (sem GPU/IA).

    Alterar score do detector YOLOX requer inferencia novamente; alterar limite de
    confianca ARTICULAR, histerese, limites de angulos e regras nao requer.
    """
    path = Path(result_path).resolve()
    old = json.loads(path.read_text(encoding="utf-8"))
    if old.get("exercise") not in ("squat", "pull_up", "push_up"):
        raise AnalysisError("Arquivo nao contem exercicio valido.")
    _check_bar_mode(old["exercise"], cfg)
    # Somente arquivo explicitamente informado; nenhum nome de caminho do upload e usado.
    raw_path = Path(old["artifacts"]["keypoints_raw"]).resolve()
    if not raw_path.is_file():
        # Em instalacoes movidas, o JSON ainda pode guardar o caminho
        # absoluto do computador anterior. Os keypoints acompanham o
        # result.json na mesma pasta de analise, sem nova inferencia.
        relocated = path.parent / "keypoints_raw.jsonl"
        if relocated.is_file():
            raw_path = relocated
        else:
            raise AnalysisError("Keypoints brutos ausentes. Necessario executar nova inferencia.")
    meta = inspect_video(old["video"]["path"], cfg)
    if meta.sha256 != old["video"]["sha256"]:
        raise AnalysisError("Arquivo de video alterado: SHA256 diferente. Reanalise cancelada.")
    poses = {}
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        points = {name: Point(**value) for name, value in item["keypoints"].items()}
        pose = PoseFrame(item["frame"], item["timestamp"], item["bbox"],
                         points, item["quality"], item["person_count"],
                         item.get("raw_person_count"),
                         item.get("selection_method", "legado"))
        poses[pose.frame] = pose
    if not poses:
        raise AnalysisError("Nao existem keypoints salvos para reanalisar.")
    start = time.perf_counter()
    analysis_id, timestamp, folder = _new_folder(output_dir)
    try:
        shutil.copyfile(raw_path, folder / "keypoints_raw.jsonl")
        model_info = dict(old.get("model", {}))
        model_info["reused_from_analysis"] = old["id"]
        # Registra configuracao original da IA; editar detector nao muda keypoints em cache.
        model_info["original_detector_threshold"] = old.get("config", {}).get("pose", {}).get(
            "detector_score_threshold",
        )
        if progress:
            progress(0.75)
        return _finalize(meta, old["exercise"], cfg, poses, model_info, folder,
                         analysis_id, timestamp, start, progress, repository)
    except Exception as exc:
        (folder / "status.json").write_text(
            json.dumps({"status": "failed", "reason": str(exc)}, ensure_ascii=False),
            encoding="utf-8",
        )
        raise


def _check_bar_mode(exercise: str, cfg: dict) -> None:
    """Nao deixa contar passagem da barra sem referencia fisica observada."""
    if exercise != "pull_up":
        return
    rules = cfg["analysis"]["pull_up"]
    if rules.get("count_mode") == "bar_crossing":
        y = rules.get("bar_y_fraction")
        if y is None or not 0.02 <= float(y) <= 0.98:
            raise AnalysisError(
                "Para contar a passagem do queixo, marque a altura da barra na "
                "interface (ou defina analysis.pull_up.bar_y_fraction no YAML)."
            )


def _diagnostics(signals, analyzer, exercise: str, rules: dict, valid_fraction: float,
                 multi_person_frames: int, allowed_multi: int,
                 head_fallback: bool = False) -> list[str]:
    warnings = []
    if exercise == "pull_up" and rules.get("count_mode") == "bar_crossing":
        if head_fallback:
            if getattr(analyzer, "face_repetitions", 0):
                warnings.append("PROTOCOLO MISTO: passagens do queixo estimado e ciclos "
                                "corporais em trechos com cabeca oclusa. Confira o tipo "
                                "de validacao de CADA evento no relatorio: ciclos corporais "
                                "NAO provam ultrapassagem do queixo.")
            else:
                warnings.append("PROTOCOLO ALTERNATIVO: cabeca/queixo sem referencia confiavel. "
                                "Ciclos identificados pelo angulo do cotovelo e subida/retorno "
                                "do ombro. Isto NAO confirma que o queixo ultrapassou a barra. "
                                "Confira o video original antes de aceitar o resultado.")
            if multi_person_frames > allowed_multi:
                warnings.append("Deteccoes ambiguas de pessoas: revisar o video anotado.")
            if not analyzer.repetitions:
                warnings.append("Sem ciclo corporal completo com extensao e deslocamento "
                                "do ombro confirmados; verifique punho, cotovelo e ombro.")
            return warnings
        face = [s for s in signals if s.chin_y_fraction is not None]
        if not face:
            warnings.append("Rosto nao rastreavel: necessario nariz e pelo menos um olho/orelha "
                            "confiavel. Nao ha contagem por estimativa sem evidencias.")
        if valid_fraction < 0.6:
            warnings.append("Poucos frames com referencia facial confiavel; posicione a "
                            "camera e ajuste a confianca de pontos com cautela.")
        if multi_person_frames > allowed_multi:
            warnings.append(f"Multiplas pessoas em {multi_person_frames} frames; "
                            "confira sombras e falso positivo.")
        if not analyzer.repetitions:
            warnings.append("Nenhum ciclo completo ou passagem confirmada. Confira "
                            "a linha da barra e, no modo estrito, os cotovelos "
                            "no inicio e no retorno.")
        warnings.append("Estimativa facial 2D, nao deteccao anatomica do queixo: nariz e "
                        "olhos/orelhas aproximam a posicao do queixo; verifique o frame de evidência.")
        if rules.get("require_arm_extension", False):
            warnings.append("Modo estrito: ultrapassagem do queixo e extensao observada "
                            "em AMBOS os cotovelos antes da subida e abaixo da barra no retorno. "
                            "Pontos ausentes nao comprovam extensao.")
        else:
            warnings.append("Cada passagem conta uma vez; nova repeticao exige voltar abaixo "
                            "da linha. A descida completa nao e exigida para a contagem.")
        warnings.append("Analise 2D experimental; nao e avaliacao profissional ou clinica.")
        return warnings
    angles = [s.angle for s in signals if s.angle is not None and not s.interpolated]
    if not angles:
        warnings.append("Nenhum angulo corporal confiavel. Verifique se todas as articulacoes "
                        "necessarias aparecem e reduza o limite de keypoints apenas se justificavel.")
    else:
        max_angle, min_angle = max(angles), min(angles)
        if max_angle < rules["ready_angle"] - 8:
            warnings.append(
                f"Nao foi observada extensao proxima do inicio esperado: maximo {max_angle:.1f}° "
                f"(referencia {rules['ready_angle']:.1f}°). Verifique enquadramento e calibracao.")
        flex = rules["bottom_angle" if exercise in ("squat", "push_up") else "top_angle"]
        if min_angle > flex:
            warnings.append(
                f"Flexao maxima insuficiente pelo criterio configurado: minimo observado "
                f"{min_angle:.1f}° (referencia {flex:.1f}°).")
        if max_angle - min_angle < analyzer.minimum_excursion:
            warnings.append(
                f"Variacao angular pequena: {max_angle-min_angle:.1f}°; "
                f"minimo configurado para reconhecer movimento: {analyzer.minimum_excursion:.1f}°.")
    if valid_fraction < 0.6:
        warnings.append("Muitos frames sem keypoints confiaveis; confira iluminacao, distancia "
                        "e enquadramento do corpo inteiro.")
    if multi_person_frames > allowed_multi:
        warnings.append(f"Detector encontrou multiplas pessoas em {multi_person_frames} frames; "
                        "contagem nao validada. Sombras podem gerar falsos positivos.")
    if analyzer.inconclusive:
        warnings.append(f"{analyzer.inconclusive} tentativa(s) interrompida(s) sem retorno "
                        "observavel, incluindo perda de keypoints ou fim do video.")
    if not analyzer.repetitions:
        warnings.append("Nenhuma repeticao de ida e volta foi reconhecida. "
                        "Observe o grafico e os limites de angulo antes de interpretar como zero.")
    if exercise == "push_up":
        warnings.append("Assimetria bilateral na vista lateral: alerta por padrao; "
                        "so reprova quando o modo rigoroso estiver ligado e o desvio "
                        "for persistente. Os demais criterios de movimento permanecem obrigatorios.")
        warnings.append("Flexao avaliada em projecao 2D. Verifique vista lateral, "
                        "deslocamento do ombro e alinhamento do corpo; nao mede distancia do peito ao solo.")
        warnings.append("Pontos perdidos nao sao interpolados na flexao. "
                        "Tentativas sem retorno confirmavel sao inconclusivas.")
    if exercise == "pull_up":
        warnings.append("Barra nao detectada: nao e possivel afirmar se queixo passou da barra.")
    elif exercise == "squat":
        warnings.append("Vista lateral: nao e possivel avaliar valgo dinamico dos joelhos.")
    warnings.append("Analise 2D experimental: regras nao constituem avaliacao clinica.")
    return warnings


def _finalize(meta: VideoMetadata, exercise: str, cfg: dict,
              poses: dict[int, PoseFrame], model_info: dict, folder: Path,
              analysis_id: str, timestamp: str, start: float,
              progress: Callable[[float], None] | None,
              repository: SQLiteRepository | None) -> dict:
    ordered = [poses[i] for i in sorted(poses)]
    side = (choose_squat_side(ordered, cfg["pose"]["min_confidence"])
            if exercise == "squat" else
            choose_push_up_side(ordered, cfg["pose"]["min_confidence"])
            if exercise == "push_up" else
            choose_pull_up_side(ordered, cfg["pose"]["min_confidence"])
            if exercise == "pull_up" else None)
    chin_offset = (estimate_face_chin_offset(ordered, cfg["pose"]["min_confidence"], meta.height)
                   if exercise == "pull_up" else None)
    signals = [build_signal(
        p, exercise, cfg["pose"]["min_confidence"], preferred_side=side,
        image_width=meta.width, image_height=meta.height,
        face_offset_px=chin_offset,
    ) for p in ordered]
    # Cobertura REAL, antes de interpolar e suavizar.
    bar_mode = exercise == "pull_up" and cfg["analysis"][exercise].get("count_mode") == "bar_crossing"
    extension_mode = bar_mode and bool(cfg["analysis"]["pull_up"].get("require_arm_extension", False))
    bar_rules = cfg["analysis"].get("pull_up", {})
    observed_above = sum(s.chin_y_fraction is not None and
                         s.chin_y_fraction <= float(bar_rules.get("bar_y_fraction") or 0)
                         - float(bar_rules.get("clearance_margin_fraction", 0.005))
                         for s in signals) if bar_mode else 0
    hidden_top = sum(s.chin_y_fraction is None and s.angle is not None and
                     s.angle <= float(bar_rules.get("top_angle", 115)) + 10 and
                     s.shoulder_y_fraction is not None for s in signals) if bar_mode else 0
    face_coverage = sum(s.chin_y_fraction is not None for s in signals) / max(1, len(signals))
    body_coverage = sum(s.angle is not None and s.shoulder_y_fraction is not None
                        for s in signals) / max(1, len(signals))
    # Os quadros de rosto visivel e ocluso podem alternar DENTRO do mesmo
    # video. Nunca escolher o protocolo para o video inteiro: os dois operam
    # em paralelo e a consolidacao evita contar uma subida duas vezes.
    hybrid_available = (bar_mode and bool(bar_rules.get("enable_occluded_head_fallback", True))
                        and body_coverage >= 0.35)
    real_usable = sum((
        (s.chin_y_fraction is not None or
         (s.angle is not None and s.shoulder_y_fraction is not None))
        if hybrid_available else
        (s.chin_y_fraction is not None and s.left_angle is not None
         and s.right_angle is not None) if extension_mode else
        (s.chin_y_fraction is not None if bar_mode else s.angle is not None)
    ) for s in signals)
    detected = sum(p.person_count == 1 and
                   (p.raw_person_count is None or p.raw_person_count <= 1)
                   for p in ordered)
    selected_frames = sum(p.person_count == 1 and bool(p.keypoints) for p in ordered)
    multi = sum(p.person_count > 1 for p in ordered)
    selected_amid_extra = sum(p.person_count == 1 and p.raw_person_count is not None
                             and p.raw_person_count > 1 for p in ordered)
    with (folder / "signals_raw.csv").open("w", encoding="utf-8") as f:
        f.write("frame,timestamp,angle,quality,side,chin_y_fraction,chin_confidence,chin_source,shoulder_y_fraction,body_alignment_deviation\n")
        for s in signals:
            f.write(f"{s.frame},{s.timestamp},{'' if s.angle is None else s.angle},"
                    f"{s.quality},{s.side or ''},"
                    f"{'' if s.chin_y_fraction is None else s.chin_y_fraction},"
                    f"{s.chin_confidence},{s.chin_source},"
                    f"{'' if s.shoulder_y_fraction is None else s.shoulder_y_fraction},"
                    f"{'' if s.body_alignment_deviation is None else s.body_alignment_deviation}\n")
    smooth_signals(signals, cfg["quality"]["smoothing_window"],
                   cfg["quality"]["maximum_gap_seconds"],
                   interpolate=exercise != "push_up")
    rules = cfg["analysis"][exercise]
    if exercise == "push_up":
        analyzer = PushUpAnalyzer(rules, cfg["analysis"]["min_stable_samples"],
                                  cfg["quality"]["maximum_gap_seconds"])
    elif hybrid_available:
        analyzer = HybridPullUpAnalyzer(
            rules, cfg["analysis"]["min_stable_samples"],
            cfg["quality"]["maximum_gap_seconds"], side)
    elif extension_mode:
        analyzer = BarCrossingWithArmExtensionAnalyzer(
            rules, cfg["analysis"]["min_stable_samples"],
            cfg["quality"]["maximum_gap_seconds"])
    elif bar_mode:
        analyzer = BarCrossingAnalyzer(rules, cfg["analysis"]["min_stable_samples"],
                                       cfg["quality"]["maximum_gap_seconds"])
    else:
        analyzer = CycleAnalyzer(exercise, rules, cfg["analysis"]["min_stable_samples"],
                                 cfg["quality"]["maximum_gap_seconds"])
    for signal in signals:
        analyzer.feed(signal)
    rep_objects = analyzer.finish()
    # O protocolo alternativo so deve constar como UTILIZADO quando existiu
    # evento corporal aceito ou a face permaneceu integralmente nao observavel.
    head_fallback = bool(getattr(analyzer, "fallback_used", False)) or (
        hybrid_available and face_coverage < 0.20 and body_coverage >= 0.35)
    reps = [r.to_dict() for r in rep_objects]
    valid_fraction = real_usable / max(1, len(signals))
    multi_limit = cfg["quality"]["max_multiple_person_frames"]
    status = "completed" if (valid_fraction >= cfg["quality"]["minimum_valid_fraction"]
                             and multi <= multi_limit) else "review"
    complete = sum(r["status"] == "completa" for r in reps)
    partial = sum(r["status"] == "parcial" for r in reps)
    valid_reps = [r for r in reps if r["status"] == "completa"]
    all_durations = [r["metrics"]["duration_s"] for r in reps]
    all_amplitudes = [r["metrics"]["amplitude_deg"] for r in reps if r["metrics"]["amplitude_deg"] is not None]

    def average(seq):
        return round(mean(seq), 2) if seq else None

    summary = {
        "complete_reps_observed": complete,
        "partial_reps_observed": partial,
        "inconclusive_attempts": analyzer.inconclusive,
        "observed_movements": len(reps),
        "average_duration_s": average([r["metrics"]["duration_s"] for r in valid_reps]),
        "average_amplitude_deg": average([r["metrics"]["amplitude_deg"] for r in valid_reps
                                           if r["metrics"]["amplitude_deg"] is not None]),
        "average_flexion_time_s": average([r["metrics"]["flexion_time_s"] for r in valid_reps]),
        "average_extension_time_s": average([r["metrics"]["extension_time_s"] for r in valid_reps
                                             if r["metrics"]["extension_time_s"] is not None]),
        "all_movements_avg_duration_s": average(all_durations),
        "all_movements_avg_amplitude_deg": average(all_amplitudes),
        "total_movement_duration_s": round(sum(all_durations), 2),
        "warnings_on_observed_movements": sum(bool(r["errors"]) for r in reps),
        "chosen_body_side": side,
        "counting_method": ("hibrido_queixo_e_ciclo_corporal_sem_comprovar_queixo"
                            if getattr(analyzer, "face_repetitions", 0) and
                               getattr(analyzer, "body_repetitions", 0) else
                            "ciclo_cotovelo_ombro_sem_confirmacao_do_queixo_2d"
                            if head_fallback else
                            "passagem_queixo_e_extensao_bilateral_com_retorno_2d"
                            if extension_mode else "passagem_queixo_estimado" if bar_mode else
                            "ciclo_cotovelo_ombro_alinhamento_2d" if exercise == "push_up"
                            else "ciclo_angular"),
        "head_occlusion_fallback_used": bool(head_fallback),
        "face_crossings_counted": getattr(analyzer, "face_repetitions", None),
        "body_cycles_counted": getattr(analyzer, "body_repetitions", None),
        "head_occlusion_fallback_reason": (
            "rosto_pouco_observado" if face_coverage < 0.20 else "topo_ocluso_sem_queixo"
        ) if head_fallback else None,
        "face_offset_calibrated_px": round(chin_offset, 2) if chin_offset else None,
        "face_fallback_samples": sum(s.chin_source == "calibrated_nose" for s in signals),
        "bar_above_samples": sum(
            s.chin_y_fraction is not None and
            s.chin_y_fraction <= rules.get("bar_y_fraction", 0) -
            rules.get("clearance_margin_fraction", 0) for s in signals
        ) if bar_mode and (not head_fallback or
                           getattr(analyzer, "face_repetitions", 0)) else None,
        "bar_below_samples": sum(
            s.chin_y_fraction is not None and
            s.chin_y_fraction >= rules.get("bar_y_fraction", 0) +
            rules.get("rearm_margin_fraction", 0) for s in signals
        ) if bar_mode and (not head_fallback or
                           getattr(analyzer, "face_repetitions", 0)) else None,
        "ignored_short_movements": analyzer.ignored_short_movements,
        "squat_return_fraction": rules.get("return_fraction") if exercise == "squat" else None,
        "mean_shoulder_descent_percent": average([
            r["metrics"].get("shoulder_descent_percent_frame") for r in valid_reps
            if r["metrics"].get("shoulder_descent_percent_frame") is not None
        ]) if exercise == "push_up" else None,
    }
    warnings = _diagnostics(signals, analyzer, exercise, rules, valid_fraction,
                            multi, multi_limit, head_fallback=head_fallback)
    if selected_amid_extra:
        warnings.append(
            f"{selected_amid_extra} quadro(s) tiveram deteccoes adicionais; "
            "o atleta principal foi selecionado por continuidade/area. "
            "Verifique o esqueleto no video anotado para descartar troca de pessoa."
        )
    if status == "review":
        warnings.insert(0, "CONFERENCIA NECESSARIA: contagem automatica nao validada "
                              "pela qualidade da captura.")
    if partial:
        warnings.insert(0, f"{partial} movimento(s) de ida e volta nao cumpriram "
                              "todos os criterios experimentais de repeticao completa.")
    save_csv(signals, reps, folder, getattr(analyzer, "inconclusive_details", []))
    plot_rules = dict(rules)
    if head_fallback and not getattr(analyzer, "face_repetitions", 0):
        plot_rules["count_mode"] = "angle_cycle"  # sem falsa linha do queixo
    draw_graph(signals, folder / "angle.png", plot_rules, exercise, reps)
    render_cfg = dict(cfg)
    render_cfg["_exercise"] = exercise
    render_cfg["_head_occlusion_fallback"] = head_fallback
    render_cfg["_mixed_pull_up_protocol"] = bool(
        getattr(analyzer, "face_repetitions", 0) and
        getattr(analyzer, "body_repetitions", 0))
    _render_video(meta, poses, signals, reps, render_cfg, folder / "annotated.mp4", progress)
    _save_evidence(meta, poses, reps, render_cfg, folder)
    raw_angles = [s.angle for s in signals if s.angle is not None and not s.interpolated]
    result = {
        "id": analysis_id, "created_at": timestamp, "status": status,
        "exercise": exercise, "video": asdict(meta), "config": cfg,
        "model": model_info, "python": sys.version.split()[0], "os": platform.platform(),
        "sampled_frames": len(signals),
        "fps_analyzed_effective": round(len(signals) / max(meta.duration, 1e-9), 3),
        "quality": {
            "usable_signal_kind": ("queixo_ou_ciclo_corporal_oclusao" if
                                   getattr(analyzer, "face_repetitions", 0) and
                                   getattr(analyzer, "body_repetitions", 0) else
                                   "ciclo_ombro_cotovelo_sem_face") if head_fallback else
                                  "queixo_e_cotovelos_bilaterais" if extension_mode else
                                  "queixo_estimado" if bar_mode else "angulo",
            "valid_fraction": round(valid_fraction, 4),
            "frames_with_usable_signal": real_usable,
            "interpolated_samples": sum(s.interpolated for s in signals),
            "single_person_frames": detected,
            "frames_with_selected_athlete_pose": selected_frames,
            "multiple_person_frames": multi,
            "frames_primary_selected_amid_extra_detections": selected_amid_extra,
            "total_samples": len(signals),
            "frames_with_face_reference": sum(s.chin_y_fraction is not None for s in signals),
            "frames_with_no_selected_pose": sum(p.person_count != 1 or not p.keypoints
                                                for p in ordered),
            "frames_with_body_missing_and_face_missing": sum(
                s.chin_y_fraction is None and (s.angle is None or
                s.shoulder_y_fraction is None) for s in signals) if bar_mode else None,
            "frames_with_body_reference": sum(s.angle is not None and
                                              s.shoulder_y_fraction is not None
                                              for s in signals) if bar_mode else None,
            "min_observed_angle": round(min(raw_angles), 2) if raw_angles else None,
            "max_observed_angle": round(max(raw_angles), 2) if raw_angles else None,
        },
        "summary": summary,
        "count": complete if status == "completed" else None,
        "partial_count": partial if status == "completed" else None,
        "inconclusive_count": analyzer.inconclusive,
        "inconclusive_details": getattr(analyzer, "inconclusive_details", []),
        "repetitions": reps, "warnings": warnings,
        "elapsed_seconds": round(time.perf_counter() - start, 3),
        "artifacts": {
            "result": str((folder / "result.json").resolve()),
            "report": str((folder / "report.html").resolve()),
            "annotated_video": str((folder / "annotated.mp4").resolve()),
            "signals": str((folder / "signals.csv").resolve()),
            "repetitions": str((folder / "repetitions.csv").resolve()),
            "inconclusive": str((folder / "inconclusive.csv").resolve()),
            "graph": str((folder / "angle.png").resolve()),
            "keypoints_raw": str((folder / "keypoints_raw.jsonl").resolve()),
        },
    }
    (folder / "result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8",
    )
    make_html(result, folder)
    if repository:
        repository.save(result)
    (folder / "status.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    if progress:
        progress(1.0)
    return result


def _render_video(meta, poses, signals, repetitions, cfg, path, progress):
    """Renderiza esqueleto real em H.264/yuv420p reproduzivel no navegador.

    Somente keypoints medidos nos frames amostrados. Nao exibe pose antiga
    quando o rastreio for perdido; status de ausencia fica visivel no video.
    """
    cap = cv2.VideoCapture(meta.path)
    if not cap.isOpened():
        raise AnalysisError("Nao foi possivel abrir o video original para anotacao.")
    last_pose = None
    last_signal = None
    last_observation_at = float("-inf")
    max_age = min(0.25, 1.5 / max(1.0, float(cfg["video"]["sample_fps"])))
    by_frame = {s.frame: s for s in signals}
    reps_sorted = sorted(repetitions, key=lambda r: r["end_frame"])
    reached, complete, partial, idx = 0, 0, 0, 0
    encoder = H264VideoWriter(path, meta.width, meta.height, meta.fps)
    try:
        with encoder:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                now = idx / meta.fps
                if idx in poses:
                    last_pose = poses[idx]
                    last_signal = by_frame.get(idx)
                    last_observation_at = now
                fresh = now - last_observation_at <= max_age
                visible_pose = last_pose if fresh and last_pose and last_pose.person_count == 1 else None
                visible_signal = last_signal if fresh else None
                while reached < len(reps_sorted) and idx >= reps_sorted[reached]["end_frame"]:
                    if reps_sorted[reached].get("status") == "parcial":
                        partial += 1
                    else:
                        complete += 1
                    reached += 1
                img = draw_pose(image, visible_pose, cfg["pose"]["min_confidence"])
                bar_rules = cfg["analysis"].get("pull_up", {})
                head_fallback = bool(cfg.get("_head_occlusion_fallback", False))
                bar_mode = (bar_rules.get("count_mode") == "bar_crossing"
                            and bar_rules.get("bar_y_fraction") is not None
                            and cfg.get("_exercise") == "pull_up")
                if bar_mode:
                    y = round(float(bar_rules["bar_y_fraction"]) * meta.height)
                    cv2.line(img, (0, y), (meta.width - 1, y), (0, 225, 255), 2)
                    if visible_signal and visible_signal.chin_y_fraction is not None:
                        cy = round(visible_signal.chin_y_fraction * meta.height)
                        cx = round(meta.width / 2)
                        if visible_pose and "nose" in visible_pose.keypoints:
                            cx = round(visible_pose.keypoints["nose"].x)
                        cv2.circle(img, (cx, cy), 8, (255, 180, 30), -1)
                # Painel proporcional: nao esconder a barra/rosto em videos pequenos.
                panel_h = min(88, max(36, round(meta.height * 0.14)))
                # Caso a linha marcada esteja no topo, move o painel para baixo.
                panel_y = (meta.height - panel_h if bar_mode and
                           round(float(bar_rules["bar_y_fraction"]) * meta.height) < panel_h + 15
                           else 0)
                panel = img.copy()
                cv2.rectangle(panel, (0, panel_y), (meta.width, panel_y + panel_h),
                              (10, 11, 8), -1)
                cv2.addWeighted(panel, 0.68, img, 0.32, 0, dst=img)
                scale = 0.32 if meta.height < 360 else (0.42 if meta.height < 700 else 0.55)
                thickness = 1 if meta.height < 700 else 2
                label = (f"IronForge | Validacoes 2D: {complete} | Parciais: {partial}"
                         if cfg.get("_mixed_pull_up_protocol", False) else
                         f"IronForge | Ciclos 2D: {complete} | Parciais: {partial}"
                         if head_fallback else
                         f"IronForge | Passagens: {complete} | Revisar: {partial}"
                         if bar_mode else
                         f"IronForge | Completas: {complete} | Parciais: {partial}")
                if visible_pose is None:
                    subtitle = ("Mais de uma pessoa detectada" if fresh and last_pose and
                                last_pose.person_count > 1 else "Pose indisponivel neste trecho")
                    subtitle_color = (70, 180, 255)
                else:
                    state = visible_signal.state if visible_signal else "sem sinal"
                    angle = (f"{visible_signal.angle:.0f}" if visible_signal and
                             visible_signal.angle is not None else "--")
                    joint = ("Cotovelo" if cfg.get("_exercise") in ("pull_up", "push_up") else "Joelho")
                    subtitle = (f"Oclusao: {state} | Cotovelo: {angle} graus"
                                if head_fallback else f"Face: {state}" if bar_mode
                                else f"Estado: {state} | {joint}: {angle} graus")
                    subtitle_color = (130, 222, 190)
                lines = (label, subtitle, f"Tempo: {now:.2f}s | Frames: {len(poses)}")
                colors = ((245, 247, 245), subtitle_color, (220, 220, 220))
                for line_idx, (line, color) in enumerate(zip(lines, colors)):
                    cv2.putText(img, line, (6, panel_y + round((line_idx + 0.82) * panel_h / 3)),
                                cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                                thickness, cv2.LINE_AA)
                encoder.write(img)
                idx += 1
                if progress and idx % 40 == 0:
                    progress(0.78 + min(0.20, idx / max(1, meta.frame_count) * 0.20))
        if idx == 0:
            raise AnalysisError("Video de entrada sem frames para exportacao anotada.")
    except Exception as exc:
        if isinstance(exc, AnalysisError):
            raise
        raise AnalysisError(f"Nao foi possivel gerar video H.264: {exc}") from exc
    finally:
        cap.release()


def _save_evidence(meta, poses, repetitions, cfg, folder):
    """Frames reais, sem inventar articulacoes ausentes."""
    desired = {e["frame"] for rep in repetitions for e in rep["errors"]}
    for rep in repetitions:
        desired.update((rep["start_frame"], rep["transition_frame"], rep["end_frame"]))
    if not desired:
        return
    evidence = folder / "evidence"
    evidence.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(meta.path)
    try:
        for index in sorted(desired):
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if ok:
                img = draw_pose(image, poses.get(index), cfg["pose"]["min_confidence"])
                bar_rules = cfg["analysis"].get("pull_up", {})
                if (cfg.get("_exercise") == "pull_up"
                        and bar_rules.get("count_mode") == "bar_crossing"
                        and bar_rules.get("bar_y_fraction") is not None):
                    y = round(float(bar_rules["bar_y_fraction"]) * meta.height)
                    cv2.line(img, (0, y), (meta.width - 1, y), (0, 225, 255), 2)
                cv2.imwrite(str(evidence / f"frame_{index:06}.png"), img)
    finally:
        cap.release()
