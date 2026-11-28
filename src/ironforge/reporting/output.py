"""Relatorios interpretaveis com evidencia, graficos e medidas rastreaveis."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import cv2
import numpy as np

from ironforge.domain.models import PoseFrame, Signal
from ironforge.pose.keypoints import COCO17, EDGES


def draw_pose(image: np.ndarray, pose: PoseFrame | None, confidence: float) -> np.ndarray:
    """Desenha somente articulacoes identificadas acima da confianca minima."""
    img = image.copy()
    if pose is None or pose.person_count != 1:
        return img
    points = pose.keypoints
    for a, b in EDGES:
        p, q = points.get(COCO17[a]), points.get(COCO17[b])
        if p and q and min(p.score, q.score) >= confidence:
            cv2.line(img, (round(p.x), round(p.y)), (round(q.x), round(q.y)),
                     (20, 255, 57), 2, cv2.LINE_AA)
    for p in points.values():
        if p.score >= confidence:
            cv2.circle(img, (round(p.x), round(p.y)), 3, (118, 230, 0), -1, cv2.LINE_AA)
    return img


def draw_graph(signals: list[Signal], output: Path, rules: dict,
               exercise: str, repetitions: list[dict] | None = None) -> None:
    """Graficos de angulo com intervalos/instantes das repeticoes detectadas."""
    w, h, pad = 1100, 410, 56
    img = np.full((h, w, 3), (10, 11, 8), dtype=np.uint8)
    bar_mode = exercise == "pull_up" and rules.get("count_mode") == "bar_crossing"
    valid = [s for s in signals if (s.chin_y_fraction is not None if bar_mode else s.angle is not None)]
    cv2.putText(img, ("IronForge | altura estimada do queixo x barra" if bar_mode
                     else "IronForge | cotovelo 2D (graus)" if exercise == "push_up"
                     else "IronForge | angulo 2D medido (graus)"), (pad, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (235, 235, 235), 2, cv2.LINE_AA)
    if valid:
        t0, t1 = signals[0].timestamp, max(signals[-1].timestamp, signals[0].timestamp + 0.5)

        def xx(t):
            return int(pad + (w - 2 * pad) * (t - t0) / (t1 - t0))

        if bar_mode:
            values = [(float(rules["bar_y_fraction"]) - s.chin_y_fraction) * 100
                      for s in valid]
            ceiling = max(4.0, max(abs(v) for v in values) + 2.0)
            def yy(a):
                return int((h / 2) - (h - 2 * pad) * float(a) / (2 * ceiling))
            cv2.line(img, (pad, yy(0)), (w - pad, yy(0)), (55, 88, 72), 2)
            cv2.putText(img, "linha da barra (0%)", (pad + 5, yy(0) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (162, 202, 174), 1)
        else:
            def yy(a):
                return int(h - pad - (h - 2 * pad) * float(a) / 180)
            references = ["ready_angle", "bottom_angle" if exercise in ("squat", "push_up") else "top_angle"]
            if exercise == "squat":
                references.append("minimum_depth_angle")
            for key in references:
                v = rules[key]
                cv2.line(img, (pad, yy(v)), (w - pad, yy(v)), (55, 88, 72), 1)
                caption = ("profundidade exigida" if key == "minimum_depth_angle" else key)
                cv2.putText(img, f"{caption}: {v:g}", (pad + 5, yy(v) - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.39, (162, 202, 174), 1)
        for rep in repetitions or []:
            x1, x2 = xx(rep["start"]), xx(rep["end"])
            color = (20, 220, 65) if rep.get("status") == "completa" else (40, 145, 255)
            cv2.rectangle(img, (x1, h - pad + 4), (x2, h - pad + 11), color, -1)
            event_y = (rep["metrics"].get("clearance_percent_frame") if bar_mode
                       else rep["min_angle"])
            if event_y is None:
                continue
            cv2.circle(img, (xx(rep["transition"]), yy(event_y)),
                       5, color, -1, cv2.LINE_AA)
            cv2.putText(img, str(rep["index"]), (xx(rep["transition"]),
                        max(55, yy(event_y) - 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
        for prev, cur in zip(signals, signals[1:]):
            v1 = ((float(rules["bar_y_fraction"]) - prev.chin_y_fraction) * 100
                  if bar_mode and prev.chin_y_fraction is not None else prev.angle)
            v2 = ((float(rules["bar_y_fraction"]) - cur.chin_y_fraction) * 100
                  if bar_mode and cur.chin_y_fraction is not None else cur.angle)
            if bar_mode and (prev.chin_y_fraction is None or cur.chin_y_fraction is None):
                continue
            if v1 is None or v2 is None:
                continue
            if cur.timestamp - prev.timestamp <= 0.35:
                cv2.line(img, (xx(prev.timestamp), yy(v1)),
                         (xx(cur.timestamp), yy(v2)), (20, 255, 57), 2, cv2.LINE_AA)
        cv2.putText(img, f"{t0:.1f} s", (pad, h - 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
        cv2.putText(img, f"{t1:.1f} s", (w - 130, h - 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)
    cv2.imwrite(str(output), img)


def save_csv(signals: list[Signal], reps: list[dict], directory: Path,
             inconclusive: list[dict] | None = None) -> None:
    """CSV com series brutas/suavizadas, fase e classificacao da repeticao."""
    with (directory / "signals.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ("frame", "timestamp", "angle", "left_angle", "right_angle",
                  "trunk_lean", "quality", "state", "side", "interpolated",
                  "horizontal_position", "chin_y_fraction", "chin_confidence",
                  "chin_source", "shoulder_y_fraction", "body_alignment_deviation")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in signals:
            writer.writerow({key: getattr(s, key) for key in fields})
    with (directory / "repetitions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ("index", "status", "start", "transition", "end", "start_frame",
                  "transition_frame", "end_frame", "min_angle", "max_angle",
                  "quality", "errors", "metrics")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in reps:
            writer.writerow({key: json.dumps(r.get(key), ensure_ascii=False)
                             if key in ("errors", "metrics") else r.get(key)
                             for key in fields})
    # Tentativas sem retorno tambem precisam ser exportaveis e rastreaveis.
    with (directory / "inconclusive.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ("reason", "start_frame", "end_frame", "start_s", "end_s")
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in inconclusive or []:
            writer.writerow({key: item.get(key) for key in fields})


def make_html(result: dict, directory: Path) -> None:
    """HTML offline legivel, com medidas, justificativas e frames de evidencia."""
    esc = lambda value: html.escape(str(value), quote=True)

    def numeric(value, suffix="", digits=1):
        return "—" if value is None else f"{value:.{digits}f}{suffix}"

    summary = result.get("summary", {})
    quality = result["quality"]
    valid = result["status"] == "completed"
    head_fallback = bool(summary.get("head_occlusion_fallback_used", False))
    bar_mode = (result["exercise"] == "pull_up" and not head_fallback and
                result["config"]["analysis"]["pull_up"].get("count_mode") == "bar_crossing")
    strict_bar = bar_mode and bool(result["config"]["analysis"]["pull_up"].get(
        "require_arm_extension", False))
    count_label = str(result["count"]) if valid else (
        f"{summary.get('complete_reps_observed', 0)}*"
    )
    partial_label = str(result.get("partial_count")) if valid else (
        f"{summary.get('partial_reps_observed', 0)}*"
    )
    push_mode = result["exercise"] == "push_up"
    def format_error(error: dict) -> str:
        unit = error["unit"]
        factor = 100 if unit == "fracao_altura" else 1
        suffix = "% da altura" if unit == "fracao_altura" else (
            "°" if unit == "graus" else " s" if unit == "s" else "")
        value = error["value"]
        return (f"{esc(error['title'])} ({numeric(value * factor if value is not None else None, suffix)} "
                f"{esc(error['operator'])} {numeric(error['threshold'] * factor, suffix)}; "
                f"{error['timestamp']:.2f}s)")

    rows = []
    for r in result["repetitions"]:
        metrics = r["metrics"]
        evidence = "; ".join(format_error(e) for e in r["errors"]) or "Sem alerta pelas regras configuradas"
        if result["exercise"] == "pull_up":
            source = metrics.get("validation_reference", "passagem_queixo_estimado")
            kind = ("Ciclo corporal sem verificacao do queixo" if
                    source == "ciclo_cotovelo_ombro_sem_rosto" else
                    "Passagem pela linha estimada")
            evidence = f"{kind}. {evidence}"
        picture = f"evidence/frame_{r['transition_frame']:06}.png"
        cells = [
            esc(r["index"]), ("Passagem registrada" if bar_mode and not strict_bar else
                              esc(r.get("status", "completa").capitalize())),
            f"{r['start']:.2f}–{r['end']:.2f}",
            numeric(metrics["duration_s"], " s"),
            numeric(metrics["flexion_time_s"], " s"),
            numeric(metrics["extension_time_s"], " s"),
            numeric(metrics["amplitude_deg"], "°"),
            numeric(r["metrics"].get("clearance_percent_frame"), "% da altura")
            if bar_mode else numeric(r["min_angle"], "°"),
            numeric(r.get("quality"), "", 2),
            (f"<a href='{esc(picture)}' title='Abrir evidencia'>"
             f"<img src='{esc(picture)}' alt='Quadro {r['transition_frame']}' "
             "loading='lazy' width='160' style='border-radius:8px'>"
             "</a>" if (directory / picture).is_file()
             else "Quadro de evidencia indisponivel"),
            evidence,
        ]
        if push_mode:
            cells[9:9] = [numeric(metrics.get("shoulder_descent_percent_frame"), "%"),
                          numeric(metrics.get("body_alignment_deviation_deg"), "°")]
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    empty_label = ("Nenhum ciclo com passagem da barra e retorno estendido foi validado."
                   if strict_bar else "Nenhuma passagem do queixo estimado pela linha foi detectada."
                   if bar_mode else "Nenhum movimento de ida e volta detectado.")
    rows_html = "".join(rows) or (
        f"<tr><td colspan='{13 if push_mode else 11}'>{esc(empty_label)}</td></tr>")
    warnings = "".join(f"<li>{esc(w)}</li>" for w in result["warnings"])
    incomplete = "".join(
        f"<li>{esc(item['reason'])}: {item['start_s']}–{item['end_s']} s "
        f"(quadros {item['start_frame']}–{item['end_frame']})</li>"
        for item in result.get("inconclusive_details", [])
    ) or "<li>Sem tentativas inconclusivas registradas.</li>"
    diagnosis = (
        f"Frames analisados: {quality['total_samples']}; "
        f"frames com angulo confiavel: {quality['frames_with_usable_signal']}; "
        f"interpolados por lacuna curta: {quality.get('interpolated_samples', 0)}; "
        f"frames com multiplas pessoas: {quality.get('multiple_person_frames', 0)}. "
        f"Variacao observada: {numeric(quality.get('min_observed_angle'), '°')} ate "
        f"{numeric(quality.get('max_observed_angle'), '°')}."
    )
    exercise = {"squat": "Agachamento (visao lateral)", "pull_up": "Barra fixa",
                "push_up": "Flexao de bracos (visao lateral)"}.get(result["exercise"], result["exercise"])
    notes = (
        "Flexao de bracos: flexao do cotovelo = descida, extensao = subida. "
        "Verifique a camera lateral e o alinhamento ombro-quadril-tornozelo. "
        "O deslocamento dos ombros e normalizado pela altura da imagem, nao em cm."
        if result["exercise"] == "push_up" else
        "Tempo de flexao = descida; extensao = subida. A profundidade exigida "
        "configurada deve ser atingida no angulo do joelho; o grafico apresenta "
        "tambem o limite de seguranca legado. A execucao completa ainda exige "
        "inicio e retorno estendidos. A altura da pelve nao e medida." if result["exercise"] == "squat"
        else ("PROTOCOLO ALTERNATIVO PARA CABECA OCLUSA: registra apenas ciclos "
              "de subida e retorno dos ombros com flexao/extensao dos cotovelos. "
              "Nao comprova queixo acima da barra; requer conferencia no video."
              if head_fallback else
              "O evento conta quando o queixo ESTIMADO (nariz e olhos/orelha, COCO17) "
              "ultrapassa a linha que o operador marcou na barra. "
              "A IA nao identifica diretamente a barra nem o ponto anatomico do queixo; "
              "o retorno abaixo da linha e a extensao bilateral confirmada sao exigidos "
              "no modo opcional habilitado."
              if strict_bar else
              "O evento conta quando o queixo ESTIMADO (nariz e olhos/orelha, COCO17) "
              "ultrapassa a linha que o operador marcou na barra. "
              "A IA nao identifica diretamente a barra nem o ponto anatomico do queixo; "
              "o retorno completo nao e exigido para registrar a passagem."
              if bar_mode else
              "Tempo de flexao = subida; extensao = descida. "
              "Sem detector da barra, a altura do queixo nao foi aferida.")
    )
    heading_count = ("Ciclos corporais 2D (nao confirmam queixo)" if head_fallback else
                     "Ciclos completos com retorno" if strict_bar else
                     "Ultrapassagens confirmadas" if bar_mode else "Repeticoes completas")
    heading_partial = ("Repeticoes parciais" if strict_bar else
                       "Linha marcada (altura)" if bar_mode else "Repeticoes parciais")
    partial_value = (partial_label if strict_bar or not bar_mode else
                     f"{result['config']['analysis']['pull_up']['bar_y_fraction'] * 100:.1f}%")
    push_columns = ("<th>Descida do ombro (% quadro)</th><th>Desvio corporal (°)</th>"
                    if push_mode else "")
    chart_description = ("Angulo do cotovelo e eventos do protocolo corporal alternativo" if head_fallback
                         else "Altura 2D do queixo estimado relativa a barra" if bar_mode
                         else "Angulo de cotovelo 2D" if result["exercise"] == "push_up"
                         else "Angulo 2D")
    interpretation = (
        "Uma repeticao de flexao exige extensao inicial observada, descida do cotovelo, "
        "inversao, subida e retorno. Amplitude, tempo, deslocamento do ombro e alinhamento "
        "2D determinam a classe completa/parcial; lacunas de keypoints nao sao preenchidas. "
        "As medidas sao experimentais e dependem do enquadramento."
        if result["exercise"] == "push_up" else
        "O operador informou manualmente a altura da barra. Uma subida e registrada "
        "quando a estimativa 2D do queixo passa acima da linha pelo numero de quadros "
        "configurado (padrao: 1), apos "
        "ter sido observada abaixo dela. Para contar novamente, deve descer abaixo "
        "da linha de rearme. Isto NAO confirma extensao completa ou execucao tecnica. "
        "O COCO17 nao possui um keypoint do queixo: e uma aproximacao de face."
        if bar_mode else
        "Uma repeticao exige flexao seguida do retorno angular observado; "
        "pode ser completa ou parcial segundo limiares experimentais."
    )
    if head_fallback:
        interpretation = (
            "Protocolo alternativo: detecta posicao inicial com cotovelos estendidos, "
            "subida de ombro juntamente com flexao do cotovelo e retorno observado. "
            "A cabeca nao e usada para a contagem, portanto NAO e possivel afirmar "
            "ultrapassagem do queixo pela barra. O resultado exige revisao visual. "
            "Pontos ausentes nao sao substituidos por estimativas ficticias."
        )
    if strict_bar:
        interpretation = (
            "Modo opcional estrito: uma repeticao exige extensao observada nos dois "
            "cotovelos abaixo da barra no inicio, passagem do queixo ESTIMADO "
            "acima da linha marcada, retorno abaixo da linha e nova extensao bilateral. "
            "Sem os pontos de ombro, cotovelo e punho de ambos os lados, a "
            "extensao nao e confirmada. Falta de retorno resulta em tentativa "
            "inconclusiva; retorno observado sem extensao pode gerar parcial. "
            "E uma medida 2D experimental, sujeita a perspectiva e oclusao."
        )
    body = f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>IronForge | Relatorio {esc(result['id'][:8])}</title><style>
body{{background:#080B0A;color:#F5F7F5;font:16px/1.55 system-ui,Segoe UI,sans-serif;max-width:1250px;margin:20px auto;padding:20px}}
h1,h2{{color:#39FF14}}.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px}}
.tile{{background:#151A17;border:1px solid #303a32;padding:16px;border-radius:12px}}.value{{font-size:30px;font-weight:bold}}
small,.muted{{color:#AAB7AE}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{padding:9px;border-bottom:1px solid #35443b;text-align:left;vertical-align:top}}
a{{color:#00E676}}img{{max-width:100%;height:auto}}.scroll{{overflow-x:auto}}
</style></head><body><h1>IronForge — relatorio de movimentos</h1>
<p><b>Exercicio:</b> {esc(exercise)} | <b>Status:</b> {esc(result['status'])} |
<b>Video:</b> {esc(result['video']['name'])}</p>
<div class="stats"><div class="tile"><small>{esc(heading_count)}</small><div class="value">{esc(count_label)}</div></div>
<div class="tile"><small>{esc(heading_partial)}</small><div class="value">{esc(partial_value)}</div></div>
<div class="tile"><small>{"Tentativas inconclusivas" if strict_bar or not bar_mode else "Subidas sem passagem confirmada"}</small><div class="value">{esc(summary.get('inconclusive_attempts', 0))}</div></div>
<div class="tile"><small>Frames com medidas confiaveis</small><div class="value">{quality['valid_fraction']:.0%}</div></div>
<div class="tile"><small>{"Duracao media dos ciclos" if strict_bar else "Tempo medio ate passagem" if bar_mode else "Duracao media das completas"}</small><div class="value">{numeric(summary.get('average_duration_s'), ' s')}</div></div>
<div class="tile"><small>Amplitude angular observada</small><div class="value">{numeric(summary.get('average_amplitude_deg'), '°')}</div></div></div>
<p>{'(*) Resultados preliminares por cobertura insuficiente; nao validar contagem.' if not valid else ''}</p>
<h2>Como interpretar</h2><p>{esc(interpretation)}</p>
<p>{esc(notes)}</p><p><b>{"Media de subida/retorno nas completas" if strict_bar else "Tempo ate passagem / descida nao exigida" if bar_mode else "Media de flexao/extensao nas completas"}:</b>
{numeric(summary.get('average_flexion_time_s'), ' s')} /
{numeric(summary.get('average_extension_time_s'), ' s')}
| <b>Tempo total medido em movimentos:</b>
{numeric(summary.get('total_movement_duration_s'), ' s')}.
| <b>Lado analisado:</b> {esc(summary.get('chosen_body_side') or 'bilateral quando visivel')}.</p>
<h2>{esc(chart_description)} e eventos detectados</h2><img src="angle.png" alt="Grafico do sinal medido">
<h2>Detalhes de cada repeticao</h2><div class="scroll"><table><thead><tr>
<th>Nº</th><th>Resultado</th><th>Intervalo (s)</th><th>Duracao</th><th>Flexao</th>
<th>Extensao</th><th>Amplitude</th><th>{"Margem acima da barra" if bar_mode else "Menor angulo"}</th><th>Confianca (0-1)</th>{push_columns}<th>Evidencia</th><th>Observacoes</th>
</tr></thead><tbody>{rows_html}</tbody></table></div>
<h2>Video com esqueleto e anotacoes</h2>
<video controls playsinline preload="metadata" style="width:100%;max-height:650px;background:#000">
<source src="annotated.mp4" type="video/mp4">Seu navegador nao suporta o player.
</video><p><a href="annotated.mp4" download="ironforge_anotado.mp4">Salvar o video anotado (H.264)</a></p>
<h2>Tentativas inconclusivas</h2><ul>{incomplete}</ul>
<h2>Confiabilidade dos dados</h2><p>{esc(diagnosis)}</p>
<p>Estimativas faciais a partir de calibracao do proprio video:
{esc(summary.get('face_fallback_samples', 0))} amostras.
Protocolo corporal alternativo (sem verificacao do queixo):
{'SIM' if head_fallback else 'NAO'}.
Mudancas de confianca ou de area de captura exigem nova inferencia.
Os eventos de contagem sao rastreaveis em signals.csv e repetitions.csv.
Quadros acima do limite: {esc(summary.get('bar_above_samples'))};
quadros abaixo do limite de rearme: {esc(summary.get('bar_below_samples'))};
movimentos recusados por criterios temporais/amplitude:
{esc(summary.get('ignored_short_movements', 0))}.</p><p>Video: {result['video']['fps']:.1f}
FPS; amostragem solicitada: {result['config']['video']['sample_fps']:.1f} FPS;
processamento: {numeric(result['elapsed_seconds'], ' s')}.</p>
<h2>Limites e alertas</h2><ul>{warnings}</ul><p><b>Uso experimental:</b> a camera monocular nao
reconstrói profundidade 3D e as medidas nao equivalem a uma avaliacao clinica ou profissional.
A marcacao manual da barra e o proxy do queixo aplicam-se a barra fixa apenas no protocolo facial;
na flexao a imagem 2D nao permite confirmar contato do torax com o solo.</p><p><a href="annotated.mp4" download="ironforge_anotado.mp4">Video anotado</a> ·
<a href="result.json" download="result.json">JSON</a> · <a href="signals.csv" download="signals.csv">Sinais CSV</a> ·
<a href="repetitions.csv" download="repetitions.csv">Repeticoes CSV</a> ·
<a href="inconclusive.csv" download="inconclusive.csv">Inconclusivas CSV</a> ·
<a href="keypoints_raw.jsonl" download="keypoints_raw.jsonl">Pontos brutos</a></p></body></html>"""
    (directory / "report.html").write_text(body, encoding="utf-8")
