"""IRONFORGE V5 — interface Streamlit sobre o pipeline e SQLite originais."""
from __future__ import annotations

import copy
import html
import json
import platform
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import streamlit as st
import yaml

from ironforge.config import DEFAULT_CONFIG, ROOT, load_config
from ironforge.persistence.database import SQLiteRepository
from ironforge.pipeline.service import reanalyze_from_result, run_analysis
from ironforge.reporting.video_codec import VideoEncodingError, convert_legacy_video, validate_video
from ironforge.reporting.portable import build_report_zip, build_standalone_html

LABELS = {"squat": "Agachamento", "pull_up": "Barra fixa", "push_up": "Flexão de braços"}
CAMERAS = {"squat": "Câmera lateral, joelhos e tornozelos visíveis.",
           "pull_up": "Marque a barra real; rosto e tronco visíveis.",
           "push_up": "Câmera lateral fixa, ombro, quadril, tornozelo e cotovelos visíveis."}
LOGO_PATH = Path(__file__).resolve().parent / "assets" / "ironforge_logo.png"
CRITERIA_IMAGE_PATH = Path(__file__).resolve().parent / "assets" / "ironforge_criterios_exercicios.png"
NAV_ICONS = {"Início": "⌂", "Nova análise": "⊕", "Histórico": "◷",
             "Configurações e diagnóstico": "⚙"}
OUTPUT = ROOT / "artifacts"
OUTPUT.mkdir(parents=True, exist_ok=True)
repo = SQLiteRepository(OUTPUT / "history.sqlite")

st.set_page_config(page_title="IRONFORGE | Motion Lab",
                   page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else "⚡",
                   layout="wide")
st.markdown('''<style>
html,body,[data-testid="stAppViewContainer"],.stApp{background:#080B0A;color:#F5F7F5}
[data-testid="stHeader"]{background:rgba(8,11,10,.90)}
[data-testid="stSidebar"]{background:#111612;border-right:1px solid #304035}
.block-container{padding-top:1.7rem;max-width:1450px}
html,body{font-family:"Segoe UI",system-ui,sans-serif}
h1,h2,h3{letter-spacing:-.03em!important}
[data-testid="stMetric"]{background:#151A17;border:1px solid #304335;border-radius:13px;padding:17px 19px}
[data-testid="stMetricLabel"]{color:#A9B8AD}
[data-testid="stMetricValue"]{color:#F5F7F5;font-weight:750}
.stButton button[kind="primary"],.stFormSubmitButton button[kind="primary"]
{background:#39FF14;color:#080B0A;border-color:#39FF14;font-weight:800;border-radius:9px}
.stButton button[kind="primary"]:hover,.stFormSubmitButton button[kind="primary"]:hover
{background:#00E676;color:#080B0A;border-color:#00E676}
.stButton button[kind="secondary"],.stDownloadButton button
{background:#172119;color:#F5F7F5;border:1px solid #36523c;border-radius:9px}
.stButton button[kind="secondary"]:hover,.stDownloadButton button:hover
{color:#39FF14;border-color:#39FF14}
[data-testid="stFileUploader"]{background:#111813;border:1px dashed #45674a;border-radius:12px;padding:10px}
[data-testid="stExpander"]{background:#121713;border:1px solid #2b3e2f;border-radius:12px}
/* O icone do expander depende da fonte nativa Material Symbols do Streamlit.
   Evite redefinir font-family em classes geradas (st-...), que transforma
   a ligatura keyboard_arrow_right em texto sobre o titulo. */
[data-testid="stExpander"] summary{min-height:44px;align-items:center}
[data-testid="stExpander"] summary p{line-height:1.45;margin:0;overflow-wrap:anywhere}
[data-testid="stExpander"] summary svg{flex-shrink:0}
[data-testid="stTabs"] button[aria-selected="true"]{color:#39FF14!important}
.if-brand{font-weight:900;letter-spacing:.12em;font-size:1.5rem;color:#F5F7F5}
.if-brand b{color:#39FF14}
.if-caption{color:#8DA695;font-size:.76rem;letter-spacing:.14em}
.if-hero{background:linear-gradient(115deg,#18291b,#0b110d 68%,#111f14);border:1px solid #35583a;
 border-left:4px solid #39FF14;padding:24px 27px;border-radius:15px;margin-bottom:20px}
.if-hero small{color:#39FF14;font-weight:800;letter-spacing:.16em}
.if-hero h1{font-size:2.1rem;font-weight:850;color:#F5F7F5;margin:9px 0}
.if-hero p{color:#b2c7b8;margin:0;font-size:.96rem}
.if-card{min-height:125px;background:linear-gradient(130deg,#18211a,#111613);border:1px solid #304738;
 border-radius:13px;padding:18px;margin:4px 0 8px}
.if-card.on{border:1px solid #39FF14;box-shadow:inset 0 0 0 1px #173b1d}
.if-card small{color:#39FF14;font-weight:800;letter-spacing:.12em}
.if-card h3{font-size:1.14rem;margin:10px 0 6px;color:#F5F7F5}
.if-card p{font-size:.82rem;color:#a3b8a8;margin:0}
.if-kicker{font-size:.78rem;color:#98b89f;font-weight:750;text-transform:uppercase;
 letter-spacing:.13em;margin:21px 0 10px}
.if-welcome-kicker{font-size:.79rem;color:#39FF14;font-weight:800;letter-spacing:.15em}
.if-welcome-title{font-size:clamp(1.65rem,2.6vw,2.8rem);line-height:1.14;
 font-weight:850;letter-spacing:-.035em;color:#F5F7F5;margin:12px 0 14px}
.if-welcome-subtitle{font-size:1rem;color:#b2c7b8;line-height:1.65;max-width:650px}
.if-welcome-tagline{font-size:.76rem;color:#8DA695;letter-spacing:.11em;margin-top:18px}
/* Navegação mantém as opções originais; apenas os rótulos recebem ícones. */
[data-testid="stSidebar"] [data-testid="stRadio"] label{line-height:1.6}
.if-footer{border-top:1px solid #2a3e2e;padding:15px 0;color:#889f8e;font-size:.79rem;margin-top:36px}
@media(max-width:780px){.if-hero{padding:17px}.if-hero h1{font-size:1.55rem}}
</style>''', unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def hero(kicker: str, title: str, subtitle: str) -> None:
    st.markdown(f'<div class="if-hero"><small>{esc(kicker)}</small><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def heading(title: str) -> None:
    st.markdown(f'<div class="if-kicker">{esc(title)}</div>', unsafe_allow_html=True)


def providers() -> list[str]:
    try:
        import onnxruntime as ort
        return ort.get_available_providers()
    except (ImportError, OSError, RuntimeError):
        return []


def squat_controls(defaults: dict, prefix: str, compact: bool = False) -> dict:
    if compact:
        # A meta de profundidade efetiva era escondida: bottom_angle=130 e
        # minimum_depth_angle=100 sao ambas validadas pelo analisador.
        a, b, c = st.columns(3)
        ready = a.slider(
            "Extensão inicial do joelho (°)", 125, 180,
            int(defaults["ready_angle"]), key=prefix + "ready_simple",
            help="Menor valor aceita inicio/retorno com joelho mais flexionado. "
                 "Evite reduzir sem conferir o video.",
        )
        depth = b.slider(
            "Profundidade exigida (°)", 60, 130,
            int(defaults["minimum_depth_angle"]), key=prefix + "depth_simple",
            help="Angulo no fundo do agachamento: menor = mais profundo. "
                 "O limite geral de flexao continua sendo aplicado.",
        )
        excursion = c.slider(
            "Excursão mínima (°)", 10, 80,
            int(defaults["minimum_observed_excursion"]), key=prefix + "exc_simple",
            help="Quanto maior, mais movimento angular e necessario antes de "
                 "reconhecer um ciclo. Ajuda a descartar oscilacoes.",
        )
        st.caption("O sistema ainda exige retorno, histerese e qualidade "
                   "suficiente. Os demais limites seguem a configuração salva.")
        return {"ready_angle": float(ready),
                "minimum_depth_angle": float(depth),
                "minimum_observed_excursion": float(excursion)}
    a, b, c = st.columns(3)
    ready = a.slider("Extensão inicial (°)", 120, 180, int(defaults["ready_angle"]), key=prefix+"ready")
    bottom = b.slider("Flexão-alvo (°)", 50, 150, int(defaults["bottom_angle"]), key=prefix+"bottom")
    excursion = c.slider("Excursão mínima (°)", 10, 80, int(defaults["minimum_observed_excursion"]), key=prefix+"exc")
    d, e = st.columns(2)
    tolerance = d.slider("Tolerância de retorno (°)", 5, 35, int(defaults["return_tolerance"]), key=prefix+"tol")
    fraction = e.slider("Retorno do trajeto (%)", 50, 95,
                        int(defaults.get("return_fraction", .70)*100), 5, key=prefix+"fraction")
    depth = st.slider("Profundidade exigida no agachamento (°)", 60, 130,
                      int(defaults["minimum_depth_angle"]), key=prefix+"depth_full",
                      help="Segundo limite de profundidade. Quanto menor, mais profundo "
                           "deve ser o agachamento para classificá-lo como completo.")
    return {"ready_angle":float(ready), "bottom_angle":float(bottom),
            "minimum_depth_angle":float(depth),
            "minimum_observed_excursion":float(excursion),
            "return_tolerance":float(tolerance), "return_fraction":fraction/100}


def bar_controls(defaults: dict, prefix: str, compact: bool = False) -> dict:
    """Dois protocolos rastreaveis: linha (padrao) ou linha + extensao.

    O controle de extensao fica oculto se o modo opcional nao estiver ativo.
    """
    bar = st.slider(
        "Altura da barra na imagem (%)" if compact else "Linha da barra — altura da imagem (%)",
        5, 95, int((defaults.get("bar_y_fraction") or .30) * 100),
        key=prefix + ("bar_simple" if compact else "bar"),
        help="0% corresponde ao topo. Alinhe a linha amarela com a barra real no video.",
    )
    require_extension = st.checkbox(
        "Exigir extensão dos braços no início e no retorno (opcional)",
        value=bool(defaults.get("require_arm_extension", False)),
        key=prefix + "bar_extension_enabled",
        help="Quando ativado, somente conta o ciclo após observar ambos os cotovelos "
             "estendidos abaixo da barra no início e no retorno. É preciso que as "
             "duas articulações estejam visíveis.",
    )
    allow_occluded = st.checkbox(
        "Permitir validação alternativa quando o rosto estiver encoberto",
        value=bool(defaults.get("enable_occluded_head_fallback", True)),
        key=prefix + "bar_occluded_fallback",
        help="Se o queixo nao for observavel na subida, utiliza um protocolo de "
             "angulo dos cotovelos e deslocamento/retorno dos ombros. Nao comprova "
             "queixo acima da barra. A alternativa exige movimento completo e "
             "keypoints reais, sem estimar rosto ausente.",
    )
    if allow_occluded:
        st.caption("Rosto encoberto: o sistema pode contar ciclos completos de braços "
                   "e ombros, identificados como protocolo alternativo no relatório. "
                   "A passagem do queixo precisará ser conferida no vídeo.")
    changes = {"count_mode": "bar_crossing", "bar_y_fraction": bar / 100,
               "require_arm_extension": require_extension,
               "enable_occluded_head_fallback": allow_occluded}
    if require_extension:
        minimum = st.slider(
            "Extensão mínima dos cotovelos (°)", 120, 180,
            int(defaults.get("arm_extension_min_angle", 155.0)),
            key=prefix + "bar_extension_angle",
            help="Os DOIS cotovelos precisam atingir este ângulo na posição "
                 "inferior inicial e novamente após descer abaixo da barra.",
        )
        changes["arm_extension_min_angle"] = float(minimum)
        st.caption("Modo rigoroso: requer linha ultrapassada e retorno abaixo da barra "
                   "com extensão bilateral confirmada. Se um braço ficar oculto, "
                   "o sistema não inventará a medição.")
    else:
        st.caption("Modo padrão: registra a passagem do queixo estimado pela linha "
                   "da barra, sem exigir extensão dos cotovelos.")
    if compact:
        return changes
    a, b, c = st.columns(3)
    clear = a.slider("Margem de ultrapassagem (%)", 0., 3.,
                     float(defaults.get("clearance_margin_fraction", .005)*100),
                     .25, key=prefix + "clear")
    rearm = b.slider("Margem para rearme (%)", .5, 10.,
                     max(.5, float(defaults.get("rearm_margin_fraction", .01)*100)),
                     .5, key=prefix + "rearm")
    ascent = c.slider("Subida mínima (%)", .5, 5.,
                      float(defaults.get("min_ascent_fraction", .02)*100),
                      .1, key=prefix + "ascent")
    d, e = st.columns(2)
    between = d.slider("Tempo entre passagens (s)", .2, 1.,
                       float(defaults.get("min_between_crossings_seconds", .3)),
                       .05, key=prefix + "between")
    samples = e.slider("Amostras acima da linha", 1, 3,
                       int(defaults.get("confirmation_above_samples", 1)),
                       key=prefix + "samples")
    changes.update({
        "clearance_margin_fraction": clear / 100,
        "rearm_margin_fraction": rearm / 100,
        "min_ascent_fraction": ascent / 100,
        "min_between_crossings_seconds": between,
        "confirmation_above_samples": samples,
    })
    return changes


def push_controls(defaults: dict, prefix: str, compact: bool = False) -> dict:
    if compact:
        a, b = st.columns(2)
        ready = a.slider(
            "Extensão inicial do cotovelo (°)", 140, 180,
            int(defaults["ready_angle"]), key=prefix + "ready_simple",
            help="Ângulo mínimo para iniciar uma tentativa de flexão.",
        )
        bottom = b.slider(
            "Flexão exigida do cotovelo (°)", 45, 145,
            int(defaults["bottom_angle"]), key=prefix + "bottom_simple",
            help="Maior valor tolera flexão mais rasa; não elimina as outras "
                 "exigências biomecânicas.",
        )
        c, d = st.columns(2)
        amplitude = c.slider(
            "Amplitude mínima (°)", 15, 120,
            int(defaults["minimum_range_angle"]), key=prefix + "amp_simple",
            help="Variação angular mínima para uma repetição completa.",
        )
        asymmetry = d.slider(
            "Assimetria máxima dos cotovelos (°)", 5, 90,
            int(defaults["maximum_asymmetry"]), key=prefix + "asymmetry",
            help="Diferença máxima entre os dois cotovelos observáveis. "
                 "Valor maior é mais permissivo e pode gerar falso positivo.",
        )
        strict = st.checkbox(
            "Reprovar por assimetria persistente (opcional)",
            value=bool(defaults.get("strict_asymmetry", False)),
            key=prefix + "strict_asymmetry",
            help="Desativado: assimetria é aviso visual 2D, não reprovação. "
                 "Ativado: exige diferença persistente acima do limite para reprovar; "
                 "não penaliza um único frame com leitura irregular.",
        )
        st.caption("A visão lateral pode ocultar um braço. No modo padrão a "
                   "assimetria é registrada como alerta, sem invalidar o ciclo. "
                   "Ative a reprovação rigorosa apenas com os dois braços visíveis. "
                   "Mantenha a câmera estável e reanalise os mesmos keypoints para comparar.")
        return {"ready_angle": float(ready), "bottom_angle": float(bottom),
                "minimum_range_angle": float(amplitude),
                "maximum_asymmetry": float(asymmetry),
                "strict_asymmetry": bool(strict)}
    a, b, c = st.columns(3)
    ready = a.slider("Extensão do cotovelo (°)", 140, 180,
                     int(defaults["ready_angle"]), key=prefix+"ready")
    bottom = b.slider("Cotovelo no fundo (°)", 45, 145,
                      int(defaults["bottom_angle"]), key=prefix+"bottom")
    amplitude = c.slider("Amplitude mínima (°)", 15, 120,
                         int(defaults["minimum_range_angle"]), key=prefix+"amp")
    d, e, f = st.columns(3)
    excursion = d.slider("Excursão detectável (°)", 8, 80,
                         int(defaults["minimum_observed_excursion"]), key=prefix+"exc")
    tolerance = e.slider("Tolerância do retorno (°)", 3, 35,
                         int(defaults["return_tolerance"]), key=prefix+"tol")
    fraction = f.slider("Recuperação mínima (%)", 50, 95,
                        int(defaults["return_fraction"]*100), 1, key=prefix+"fraction")
    with st.expander("Parâmetros de postura e duração"):
        a, b, c = st.columns(3)
        shoulder = a.slider("Descida do ombro (% da altura)", 0., 8.,
                            round(defaults["minimum_shoulder_descent_fraction"]*100,2), .25,
                            key=prefix+"shoulder")
        deviation = b.slider("Desvio corporal máximo (°)", 10, 45,
                             int(defaults["maximum_body_deviation"]), key=prefix+"align")
        duration = c.slider("Duração mínima (s)", .3, 3.,
                            float(defaults["minimum_duration"]), .1, key=prefix+"duration")
        asymmetry = st.slider(
            "Assimetria máxima entre cotovelos (°)", 5, 90,
            int(defaults["maximum_asymmetry"]), 1, key=prefix+"asymmetry",
            help="Diferença máxima entre os ângulos observados dos cotovelos. "
                 "Só reprova quando a opção rigorosa estiver habilitada e a "
                 "diferença for persistente. Em outros casos, gera alerta.",
        )
        strict = st.checkbox(
            "Reprovar por assimetria persistente (opcional)",
            value=bool(defaults.get("strict_asymmetry", False)),
            key=prefix+"strict_asymmetry",
            help="Use somente se os dois cotovelos forem visíveis de forma confiável. "
                 "Sem essa opção, o limite serve apenas como alerta de revisão.",
        )
        st.caption("Em vista lateral, o braço oposto pode ser estimado incorretamente. "
                   "Com o modo rigoroso desligado, a assimetria é um aviso; "
                   "o sistema continua exigindo amplitude, descida, alinhamento e retorno.")
    return {"ready_angle":float(ready), "bottom_angle":float(bottom),
            "minimum_range_angle":float(amplitude),
            "minimum_observed_excursion":float(excursion),
            "return_tolerance":float(tolerance), "return_fraction":fraction/100,
            "minimum_shoulder_descent_fraction":shoulder/100,
            "maximum_body_deviation":float(deviation),
            "maximum_asymmetry":float(asymmetry),
            "strict_asymmetry":bool(strict),
            "minimum_duration":float(duration)}


def exercise_controls(exercise: str, defaults: dict, prefix: str,
                      compact: bool = False) -> dict:
    """Compacto nas telas operacionais; completo apenas em Configurações."""
    if exercise == "squat":
        return squat_controls(defaults, prefix, compact=compact)
    if exercise == "pull_up":
        return bar_controls(defaults, prefix, compact=compact)
    return push_controls(defaults, prefix, compact=compact)


def rules_error(exercise: str, rules: dict) -> str | None:
    if exercise in ("squat", "push_up") and rules["bottom_angle"] >= rules["ready_angle"]:
        return "O ângulo inferior deve ser menor que a extensão inicial."
    return None


def save_defaults(section: str, changes: dict) -> None:
    """Atualiza apenas o grupo desejado, com backup e validação antes da substituição."""
    cfg = load_config()
    target = cfg["analysis"][section] if section in LABELS else cfg[section]
    target.update(changes)
    temp = DEFAULT_CONFIG.with_suffix(".v5tmp.yaml")
    try:
        temp.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                        encoding="utf-8")
        load_config(temp)
        backup = DEFAULT_CONFIG.with_suffix(".backup_v4.yaml")
        if not backup.exists():
            shutil.copy2(DEFAULT_CONFIG, backup)
        temp.replace(DEFAULT_CONFIG)
    finally:
        temp.unlink(missing_ok=True)


def video_preview(upload, bar_percent: float | None,
                  region: list[float] | None) -> None:
    """Mostra a linha de barra (quando aplicavel) e a ROI no mesmo frame real."""
    if upload.size > 200*1024*1024:
        st.warning("Prévia de frame desativada para arquivo superior a 200 MiB.")
        return
    extension = "." + upload.name.rsplit(".", 1)[-1].lower()
    with tempfile.NamedTemporaryFile(suffix=extension, delete=False) as tmp:
        temp = Path(tmp.name)
        tmp.write(upload.getbuffer())
    try:
        cap = cv2.VideoCapture(str(temp))
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = max(1., cap.get(cv2.CAP_PROP_FPS))
        last = max(0., (total-1)/fps)
        second = st.slider("Instante do quadro de referência (s)", 0., float(last), 0., .1,
                           key="preview_second") if last >= .1 else 0.
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(second*fps))
        okay, frame = cap.read()
        cap.release()
        if not okay:
            st.warning("Não foi possível extrair o quadro de prévia.")
            return
        h,w = frame.shape[:2]
        if bar_percent is not None:
            cv2.line(frame, (0,round(h*bar_percent)), (w-1,round(h*bar_percent)),
                     (0,225,255), max(1, round(min(h, w) * .006)))
        if region:
            cv2.rectangle(frame, (round(w*region[0]),round(h*region[1])),
                          (round(w*region[2]),round(h*region[3])), (20,255,57),
                          max(1, round(min(h, w) * .006)))
        description = []
        if bar_percent is not None:
            description.append("linha amarela = barra real")
        if region:
            description.append("retângulo verde = região do atleta")
        st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),
                 caption="Prévia do enquadramento · " + " · ".join(description))
    finally:
        temp.unlink(missing_ok=True)


def show_video(folder: Path, result_id: str) -> None:
    video = folder / "annotated.mp4"
    converted = folder / "annotated_h264.mp4"
    playable = None
    for candidate in (converted, video):
        if candidate.is_file():
            try:
                validate_video(candidate)
                playable = candidate
                break
            except VideoEncodingError:
                continue
    if playable:
        content = playable.read_bytes()
        try:
            # Bytes sao servidos pelo Streamlit e nao dependem de caminhos
            # absolutos de um Windows/instalacao anterior.
            st.video(content, format="video/mp4")
        except Exception as exc:
            st.warning("O player nao conseguiu abrir o video. "
                       f"Use o download H.264 para conferir no VLC. Detalhe: {exc}")
        st.download_button("↓ Baixar vídeo anotado H.264", content,
                           file_name=f"ironforge_{result_id[:8]}_h264.mp4", mime="video/mp4",
                           key=result_id + "video", use_container_width=True)
    elif video.exists():
        st.warning("O vídeo antigo não usa H.264 compatível com navegadores.")
        if st.button("Converter vídeo legado sem executar a IA", key=result_id + "convert"):
            try:
                with st.spinner("Convertendo o vídeo existente..."):
                    convert_legacy_video(video)
                st.rerun()
            except Exception as exc:
                st.error(f"Falha de conversão: {exc}")
    else:
        st.error("Vídeo anotado indisponível. Se os keypoints estiverem salvos, reanalise pelo Histórico.")


def show_results(result: dict) -> None:
    """Lê resultados atuais ou legados sem alterar os arquivos da análise."""
    exercise = result.get("exercise", "squat")
    summary = result.get("summary", {})
    quality = result.get("quality", {})
    valid = result.get("status") == "completed"
    bar_mode = (exercise == "pull_up" and result.get("config", {}).get(
        "analysis", {}).get("pull_up", {}).get("count_mode") == "bar_crossing")
    folder = Path(result["artifacts"]["result"]).parent
    if not (folder / "result.json").is_file():
        # Versoes antigas do historico podem guardar paths absolutos de
        # instalacoes anteriores; o SQLiteRepository.get faz a busca local.
        candidates = list(OUTPUT.glob(f"*_{result['id']}/result.json"))
        if candidates:
            folder = candidates[0].parent
    hero("ANÁLISE / " + result["id"][:8].upper(), LABELS.get(exercise, exercise),
         f"{result.get('video', {}).get('name', '—')} · "
         f"{'Concluída' if valid else 'Qualidade insuficiente — revisão necessária'}")
    if not valid:
        st.warning("Cobertura ou qualidade abaixo do limite. Contagens observadas são "
                   "preliminares; este resultado precisa de conferência.")
    complete = (result.get("count") if valid else summary.get("complete_reps_observed", 0))
    partial = (result.get("partial_count") if valid else summary.get("partial_reps_observed", 0))
    a,b,c,d = st.columns(4)
    head_fallback = bool(summary.get("head_occlusion_fallback_used", False))
    strict_bar = bar_mode and bool(result.get("config", {}).get("analysis", {}).get(
        "pull_up", {}).get("require_arm_extension", False))
    a.metric("Ciclos por ombros/cotovelos (2D)" if head_fallback else
             "Ciclos com retorno validado" if strict_bar else
             "Passagens confirmadas" if bar_mode else "Repetições completas",
             complete if complete is not None else "—")
    b.metric("Movimentos parciais" if head_fallback or strict_bar or not bar_mode else "Movimentos registrados",
             partial if head_fallback or strict_bar or not bar_mode else summary.get("observed_movements", 0))
    c.metric("Tentativas inconclusivas", summary.get("inconclusive_attempts", result.get("inconclusive_count", 0)))
    d.metric("Cobertura de medições", f"{quality.get('valid_fraction', 0):.0%}")
    heading("Vídeo anotado em destaque")
    main, detail = st.columns([1.9,1], gap="large")
    with main:
        show_video(folder, result["id"])
    with detail:
        duration = summary.get("average_duration_s")
        amplitude = summary.get("average_amplitude_deg")
        st.metric("Duração média válida", f"{duration:.2f} s" if duration is not None else "—")
        st.metric("Amplitude angular média", f"{amplitude:.1f}°" if amplitude is not None else "—")
        st.metric("Frames interpolados", quality.get("interpolated_samples", 0))
        if exercise == "push_up":
            shoulder = summary.get("mean_shoulder_descent_percent")
            st.metric("Deslocamento médio de ombro", f"{shoulder:.2f}%" if shoulder is not None else "—")
            st.caption("Flexão: o retorno e a postura são verificados em 2D, sem "
                       "inventar pontos quando há perda de rastreamento.")
        elif head_fallback:
            st.warning("Cabeça oclusa: contagem corporal experimental por ombros e "
                       "cotovelos. NÃO comprova que o queixo ultrapassou a barra. "
                       "Confira o vídeo antes de validar a execução.")
        elif bar_mode:
            st.caption("Barra fixa: a linha é marcada pelo operador. "
                       "A posição do queixo é uma estimativa, não uma medição anatômica direta. "
                       + ("Modo de retorno: ambos os cotovelos precisam estar visíveis e estendidos."
                          if strict_bar else "Modo padrão: passagem da linha."))
        else:
            st.caption("Ângulos experimentais, com critérios configuráveis e rastreáveis.")
    chart = folder / "angle.png"
    if chart.is_file():
        heading("Gráfico de sinais e eventos")
        try:
            st.image(chart.read_bytes(), use_container_width=True)
        except (OSError, ValueError) as exc:
            st.warning(f"Grafico indisponivel: {exc}")
    else:
        st.warning("O grafico angle.png nao foi encontrado nesta analise. "
                   "Um relatorio antigo pode estar incompleto; use os CSVs se disponiveis.")
    if exercise == "push_up" and partial:
        from collections import Counter
        reasons = Counter(e.get("title", e.get("code", "critério"))
                          for rep in result.get("repetitions", [])
                          if rep.get("status") == "parcial"
                          for e in rep.get("errors", [])
                          if e.get("severity", "reprovacao") == "reprovacao")
        if reasons:
            st.warning("Principais motivos das flexões parciais: " + "; ".join(
                f"{title} ({count})" for title, count in reasons.most_common(4)))
        else:
            st.warning("Há flexões parciais sem motivo estruturado. Consulte o CSV de repetições.")
    if exercise == "push_up" and quality.get("frames_primary_selected_amid_extra_detections", 0):
        st.caption("O detector encontrou caixas adicionais em "
                   f"{quality['frames_primary_selected_amid_extra_detections']} amostras; "
                   "o atleta principal foi acompanhado, e convém revisar o vídeo anotado.")
    heading("Detalhes das repetições")
    if result.get("repetitions"):
        rows=[]
        for rep in result["repetitions"]:
            metrics=rep.get("metrics", {})
            rows.append({
                "Nº":rep["index"],"Classificação":"Passagem" if bar_mode else rep.get("status","completa"),
                "Início (s)":round(rep["start"],2),"Fim (s)":round(rep["end"],2),
                "Duração (s)":metrics.get("duration_s"),"Descida (s)":metrics.get("flexion_time_s"),
                "Subida (s)":metrics.get("extension_time_s"),"Amplitude (°)":metrics.get("amplitude_deg"),
                "Ângulo mínimo (°)":rep.get("min_angle"),
                "Desloc. ombro (%)":metrics.get("shoulder_descent_percent_frame"),
                "Alinhamento (°)":metrics.get("body_alignment_deviation_deg"),
                "Alertas":"; ".join(
                    ("[Reprovação] " if e.get("severity", "reprovacao") == "reprovacao"
                     else "[Atenção] ") + e["title"]
                    for e in rep.get("errors", [])) or "—"})
        st.dataframe(rows,hide_index=True,use_container_width=True)
        with st.expander("Ver quadros de evidência por repetição"):
            for rep in result["repetitions"]:
                image=folder / "evidence" / f"frame_{rep['transition_frame']:06}.png"
                if image.is_file():
                    try:
                        st.image(image.read_bytes(),
                                 caption=f"Repetição {rep['index']} · ponto de maior flexão")
                    except (OSError, ValueError) as exc:
                        st.warning(f"Não foi possível abrir o quadro {rep['transition_frame']}: {exc}")
                else:
                    st.caption(f"Quadro {rep['transition_frame']} não foi exportado nesta análise.")
    else:
        st.info("Nenhum ciclo reconhecido. Consulte os critérios e a cobertura de keypoints.")
    if result.get("inconclusive_details"):
        with st.expander("Tentativas inconclusivas e respectivos motivos"):
            st.dataframe(result["inconclusive_details"],hide_index=True,use_container_width=True)
    with st.expander("Diagnóstico e limites metodológicos",expanded=not valid):
        for msg in result.get("warnings", []):
            st.write("• "+msg)
    heading("Baixar evidências e relatórios")
    st.caption("O HTML antigo dependia de arquivos separados. Baixe o ZIP completo "
               "e extraia tudo antes de abrir report.html. A versão HTML autônoma "
               "incorpora gráficos, evidências e dados; vídeos grandes ficam no ZIP.")
    report = folder / "report.html"
    if report.is_file():
        primary, secondary = st.columns(2)
        try:
            primary.download_button(
                "↓ Relatório completo com vídeo e evidências (ZIP)",
                build_report_zip(folder),
                file_name=f"ironforge_{result['id'][:8]}_relatorio_completo.zip",
                mime="application/zip", key=result["id"]+"bundle",
                use_container_width=True)
        except Exception as exc:
            primary.error(f"Não foi possível montar o pacote ZIP: {exc}")
        try:
            secondary.download_button(
                "↓ Relatório HTML autônomo", build_standalone_html(folder),
                file_name=f"ironforge_{result['id'][:8]}_relatorio.html",
                mime="text/html", key=result["id"]+"standalone",
                use_container_width=True)
        except Exception as exc:
            secondary.error(f"Não foi possível montar o HTML: {exc}")
    else:
        st.warning("report.html não foi encontrado. Confira os arquivos da análise.")
    exports=(("result.json","Dados JSON","application/json"),
             ("repetitions.csv","Repetições CSV","text/csv"),
             ("signals.csv","Sinais CSV","text/csv"),
             ("inconclusive.csv","Tentativas inconclusivas CSV","text/csv"))
    cols = st.columns(4)
    for col, (filename, label, mime) in zip(cols, exports):
        file = folder / filename
        if file.is_file():
            col.download_button(label, file.read_bytes(), file_name=filename, mime=mime,
                                key=result["id"] + filename, use_container_width=True)
        else:
            col.caption(f"{filename} indisponível")


def dashboard() -> None:
    # A tela de apresentação usa a marca fornecida pelo usuário. O PNG é
    # transparente para não exibir o xadrez do JPEG original no tema escuro.
    with st.container(border=True):
        emblem, introduction = st.columns([1, 2.5], gap="large", vertical_alignment="center")
        with emblem:
            if LOGO_PATH.is_file():
                st.image(str(LOGO_PATH), use_container_width=True)
            else:
                st.markdown('<div class="if-brand">IRON<b>FORGE</b></div>',
                            unsafe_allow_html=True)
        with introduction:
            st.markdown(
                '<div class="if-welcome-kicker">IRONFORGE / MOTION LAB / V5</div>'
                '<h1 class="if-welcome-title">Precisão em cada movimento.</h1>'
                '<p class="if-welcome-subtitle">Análise experimental por visão computacional, '
                'evidências visuais e histórico rastreável.</p>'
                '<div class="if-welcome-tagline">AGACHAMENTO · BARRA FIXA · FLEXÃO DE BRAÇOS</div>',
                unsafe_allow_html=True,
            )
    stats=repo.statistics()
    by=stats["exercises"]
    a,b,c,d=st.columns(4)
    a.metric("Análises no banco",stats["total"])
    b.metric("Agachamentos",by.get("squat",0))
    c.metric("Barras fixas",by.get("pull_up",0))
    d.metric("Flexões de braços",by.get("push_up",0))
    primary,secondary=st.columns([1.5,1],gap="large")
    with primary:
        heading("Distribuição de exercícios")
        if stats["total"]:
            data=[{"Exercício":LABELS[k],"Análises":by.get(k,0)} for k in LABELS]
            st.bar_chart(data,x="Exercício",y="Análises",color="#39FF14",use_container_width=True)
        else:
            st.info("O gráfico será preenchido com análises reais, assim que houver registros.")
    with secondary:
        heading("Acesso rápido")
        st.write("**RTMPose** · **SQLite local** · **Vídeos H.264**")
        st.write("Analise um exercício, veja a execução e exporte evidências sem recorrer a dados simulados.")
        st.button("＋ Iniciar nova análise",type="primary",use_container_width=True,
                  on_click=lambda:st.session_state.update(navigation="Nova análise"))
    if CRITERIA_IMAGE_PATH.is_file():
        heading("Critérios de avaliação dos exercícios")
        st.image(str(CRITERIA_IMAGE_PATH), use_container_width=True)
        st.caption("Quadro informativo: na barra fixa, a extensão dos braços é opcional "
                   "e deve ser habilitada nas configurações da análise.")
    heading("Últimas análises")
    history=repo.list(8)
    if history:
        st.dataframe([{"Data UTC":r["created_at"][:19],"Exercício":LABELS.get(r["exercise"],r["exercise"]),
                       "Status":r["status"],"Repetições":r["count"],"ID":r["id"][:8]}
                      for r in history],hide_index=True,use_container_width=True)
        st.button("Abrir histórico",
                  on_click=lambda:st.session_state.update(navigation="Histórico"))
    else:
        st.caption("Análises anteriores da V4 serão exibidas aqui ao preservar artifacts/history.sqlite.")


def new_analysis() -> None:
    hero("NOVA ANÁLISE / REAL-TIME PIPELINE", "Prepare sua captura.",
         "Selecione o movimento, confira o enquadramento e ajuste os critérios antes de executar o RTMPose.")
    if "chosen_exercise" not in st.session_state:
        st.session_state["chosen_exercise"]="squat"
    heading("01 · Selecione o movimento")
    cards=st.columns(3,gap="medium")
    descriptions={"squat":("01","Ângulo do joelho e profundidade"),
                  "pull_up":("02","Passagem do queixo estimado pela linha"),
                  "push_up":("03","Cotovelos, postura e deslocamento do ombro")}
    for column,exercise in zip(cards,LABELS):
        number,desc=descriptions[exercise]
        selected=st.session_state["chosen_exercise"]==exercise
        with column:
            cls="if-card on" if selected else "if-card"
            st.markdown(f'<div class="{cls}"><small>{number} / EXERCÍCIO</small>'
                        f'<h3>{LABELS[exercise]}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
            if st.button("✓ Selecionado" if selected else "Selecionar exercício",
                         key="choose_"+exercise,use_container_width=True,disabled=selected):
                st.session_state["chosen_exercise"]=exercise
                st.rerun()
    exercise=st.session_state["chosen_exercise"]
    cfg_default=load_config()
    heading("02 · Vídeo e enquadramento")
    st.info(CAMERAS[exercise]+" Prefira um atleta por vídeo e mantenha câmera e iluminação estáveis. "
            "Detecções secundárias só são ignoradas quando a seleção do atleta é confiável.")
    upload=st.file_uploader("Envie um vídeo original (MP4, MOV, AVI, MKV)",
                            type=["mp4","mov","avi","mkv"],key="incoming_video")
    if upload:
        st.caption(f"Arquivo: {upload.name} · {upload.size/(1024*1024):.1f} MiB")
        if upload.size < 200*1024*1024:
            try:
                st.video(upload)
            except Exception:
                st.caption("Prévia no navegador indisponível para este codec; a análise aceita outros formatos.")
    heading("03 · Ajustes relevantes para a contagem")
    updates=exercise_controls(exercise,cfg_default["analysis"][exercise],
                              "new_"+exercise+"_",compact=True)
    heading("04 · Foco do atleta")
    current_region=cfg_default["pose"].get("region")
    use_roi=st.checkbox(
        "Limitar detecção à área do atleta",value=current_region is not None,
        help="Útil quando há outras pessoas ou reflexos no vídeo. Uma região "
             "muito estreita pode cortar articulações necessárias à análise.",
    )
    region=None
    if use_roi:
        initial_h=(round(current_region[0]*100),round(current_region[2]*100)) if current_region else (0,100)
        initial_v=(round(current_region[1]*100),round(current_region[3]*100)) if current_region else (0,100)
        horizontal=st.slider("Recorte horizontal (%)",0,100,initial_h,1)
        vertical=st.slider("Recorte vertical (%)",0,100,initial_v,1)
        if horizontal[0] < horizontal[1] and vertical[0] < vertical[1]:
            region=[horizontal[0]/100,vertical[0]/100,
                    horizontal[1]/100,vertical[1]/100]
        else:
            st.error("A região precisa ter largura e altura maiores que zero.")
        st.caption("A seleção considera o centro da pessoa detectada. "
                   "Mantenha o atleta e suas articulações dentro do quadro; "
                   "mudar essa área exige nova inferência.")
    if upload and (exercise=="pull_up" or region is not None):
        with st.expander("Conferir linha da barra e/ou área do atleta",expanded=True):
            video_preview(upload,updates.get("bar_y_fraction") if exercise=="pull_up" else None,
                          region)
    heading("05 · Processamento")
    a,b=st.columns(2)
    device=a.selectbox("Dispositivo de inferência",("cpu","cuda"),
                       index=0 if cfg_default["pose"]["device"]=="cpu" else 1,
                       help="CUDA usa a GPU quando o provedor ONNX estiver instalado; "
                            "CPU funciona sem esse provedor.")
    profile=b.selectbox("Qualidade / velocidade do RTMPose",("lightweight","balanced","performance"),
                        index=("lightweight","balanced","performance").index(cfg_default["pose"]["model_profile"]),
                        help="Muda o modelo de estimativa: lightweight tende a ser mais "
                             "leve; performance pode ser mais custoso. Resultados variam por vídeo.")
    available=providers()
    cuda_unavailable=(device=="cuda" and "CUDAExecutionProvider" not in available)
    if cuda_unavailable:
        st.error("CUDAExecutionProvider indisponível. Para usar a RTX 3050 configure "
                 "o ONNX Runtime GPU; ou selecione CPU.")
    elif device=="cuda":
        st.caption("CUDAExecutionProvider detectado. A inicialização real do modelo ainda será verificada.")
    else:
        st.caption("Inferência real por CPU; não requer ambiente CUDA.")
    detector=float(cfg_default["pose"]["detector_score_threshold"])
    keypoint=float(cfg_default["pose"]["min_confidence"])
    samplefps=float(cfg_default["video"]["sample_fps"])
    st.caption("Confiança do detector, confiança dos pontos e FPS usam os valores "
               "salvos em Configurações → Processamento. Não foram alterados.")
    authorized=st.checkbox("Confirmo que tenho autorização para processar este vídeo.")
    invalid=rules_error(exercise,{**cfg_default["analysis"][exercise],**updates})
    if invalid:
        st.error(invalid)
    st.caption("Os resultados gerados serão gravados localmente. Na primeira execução, "
               "o carregamento dos pesos do modelo pode exigir conexão de rede.")
    enabled=(upload is not None and authorized and not cuda_unavailable
             and invalid is None and not (use_roi and region is None))
    if st.button("▶ EXECUTAR ANÁLISE REAL",type="primary",disabled=not enabled,
                 use_container_width=True):
        if upload.size > 1024**3:
            st.error("O arquivo excede o limite de 1 GiB estabelecido pela interface.")
            return
        suffix="."+upload.name.rsplit(".",1)[-1].lower()
        if suffix not in (".mp4",".mov",".avi",".mkv"):
            st.error("Extensão de arquivo não permitida.")
            return
        cfg=load_config()
        cfg["pose"].update({"device":device,"model_profile":profile,
                            "detector_score_threshold":float(detector),
                            "min_confidence":float(keypoint),"region":region})
        cfg["video"]["sample_fps"]=float(samplefps)
        cfg["analysis"][exercise].update(updates)
        uploads=ROOT/"data"/"uploads"
        uploads.mkdir(parents=True,exist_ok=True)
        source=uploads/f"{uuid.uuid4().hex}{suffix}"
        source.write_bytes(upload.getbuffer())
        st.info(f"Dispositivo selecionado: {device.upper()} · Modelo: {profile}. "
                "O processamento será realizado com dados reais.")
        bar=st.progress(0,"Preparando amostragem...")
        stage=st.empty()
        def progress(value: float) -> None:
            if value < .76:
                description="Detectando pessoa e estimando keypoints"
            elif value < .99:
                description="Renderizando vídeo e evidências H.264"
            else:
                description="Finalizando arquivos e histórico"
            stage.caption(description)
            bar.progress(max(0,min(100,int(value*100))),f"{description} · {value:.0%}")
        try:
            result=run_analysis(source,exercise,cfg,OUTPUT,repository=repo,progress=progress)
            if result["status"]=="completed":
                st.success("Análise concluída e registrada no histórico.")
            else:
                st.warning("Processamento concluído com necessidade de revisão da captura.")
            show_results(result)
        except Exception as exc:
            st.error(f"Falha na análise: {exc}")
            st.caption("Confira status.json na pasta da execução e use 'ironforge doctor' "
                       "para diagnosticar o ambiente.")


def history_page() -> None:
    hero("BANCO LOCAL / SQLITE", "Histórico de análises.",
         "Consulte as execuções anteriores, recupere os relatórios e reanalise keypoints sem nova IA.")
    history=repo.list(10000)
    if not history:
        st.info("Nenhuma análise registrada ainda.")
        return
    a,b=st.columns(2)
    category=a.selectbox("Filtrar por exercício",("Todos",*LABELS.values()))
    state=b.selectbox("Filtrar por resultado",("Todos","completed","review"))
    filtered=[r for r in history if (category=="Todos" or LABELS.get(r["exercise"])==category)
              and (state=="Todos" or r["status"]==state)]
    st.caption(f"Exibindo {len(filtered)} de {len(history)} análises armazenadas.")
    if not filtered:
        st.info("Nenhum registro corresponde aos filtros selecionados.")
        return
    st.dataframe([{"Data UTC":r["created_at"][:19],"Exercício":LABELS.get(r["exercise"],r["exercise"]),
                   "Status":r["status"],"Contagem":r["count"],"ID":r["id"][:8]}
                  for r in filtered],hide_index=True,use_container_width=True)
    options={f"{r['created_at'][:19]} · {LABELS.get(r['exercise'],r['exercise'])} · {r['id'][:8]}":r["id"]
             for r in filtered}
    chosen=st.selectbox("Abrir uma análise",list(options),key="history_choice")
    result=repo.get(options[chosen])
    if not result:
        st.error("O registro existe, mas o arquivo result.json correspondente não está acessível.")
        return
    show_results(result)
    with st.expander("Reanalisar usando keypoints armazenados (sem GPU/IA)"):
        st.caption("Reaproveita pontos do vídeo original. O vídeo deve continuar acessível "
                   "e ter SHA256 idêntico. Alterações no detector exigem nova inferência.")
        exercise=result["exercise"]
        old=result.get("config") or load_config()
        baseline=copy.deepcopy(load_config()["analysis"][exercise])
        baseline.update(old.get("analysis",{}).get(exercise,{}))
        with st.form("reanalyze_"+result["id"]):
            if exercise=="pull_up":
                st.caption("O método de linha pode ser reanalisado em modo padrão ou "
                           "com extensão opcional usando os keypoints já armazenados. "
                           "Caso os cotovelos não tenham sido detectados, a extensão "
                           "não poderá ser confirmada.")
            changes=exercise_controls(exercise,baseline,"again_"+result["id"]+"_",
                                      compact=True)
            st.caption("A região do atleta, o modelo e a confiança da detecção "
                       "permanecem como na inferência original. Ajustes dessa "
                       "natureza exigem uma nova análise do vídeo.")
            submitted=st.form_submit_button("Recalcular sinais, gráfico e relatórios",type="primary")
        if submitted:
            issue=rules_error(exercise,{**baseline,**changes})
            if issue:
                st.error(issue)
                return
            updated=copy.deepcopy(load_config())
            for section in ("pose","video","quality"):
                updated[section].update(old.get(section,{}))
            updated["analysis"][exercise].update(baseline)
            updated["analysis"][exercise].update(changes)
            try:
                with st.spinner("Reutilizando keypoints observados, sem inferência..."):
                    again=reanalyze_from_result(result["artifacts"]["result"],updated,OUTPUT,
                                                repository=repo)
                st.success("Nova análise registrada sem executar RTMPose.")
                show_results(again)
            except Exception as exc:
                st.error(f"Não foi possível reanalisar: {exc}")


def settings_page() -> None:
    hero("CALIBRAÇÃO / V5", "Configurações e diagnóstico.",
         "Parâmetros experimentais por exercício, persistidos no YAML original e auditáveis em cada resultado.")
    st.info("A operação diária usa apenas os controles prioritários em Nova análise e "
            "Histórico. Aqui permanecem os ajustes técnicos avançados para estudos de "
            "sensibilidade e validação; alterá-los pode modificar a contagem.")
    cfg=load_config()
    tabs=st.tabs(["Agachamento","Barra fixa","Flexões","Processamento","Ambiente"])
    for tab,exercise in zip(tabs[:3],LABELS):
        with tab:
            st.caption(CAMERAS[exercise])
            with st.form("settings_"+exercise):
                changes=exercise_controls(exercise,cfg["analysis"][exercise],"settings_"+exercise+"_")
                save=st.form_submit_button("Salvar parâmetros padrão",type="primary")
            if save:
                error=rules_error(exercise,changes)
                if error:
                    st.error(error)
                else:
                    try:
                        save_defaults(exercise,changes)
                        st.success("Novos valores padrão gravados em configs/default.yaml. "
                                   "Uma cópia anterior foi mantida na pasta configs.")
                    except Exception as exc:
                        st.error(f"Não foi possível salvar: {exc}")
    with tabs[3]:
        with st.form("settings_pipeline"):
            a,b,c=st.columns(3)
            sample=a.number_input("FPS de análise",min_value=1.,max_value=60.,
                                  value=float(cfg["video"]["sample_fps"]),step=1.)
            confidence=b.number_input("Confiança dos pontos",min_value=.10,max_value=1.,
                                      value=float(cfg["pose"]["min_confidence"]),step=.05)
            detector=c.number_input("Confiança do detector",min_value=.10,max_value=.99,
                                    value=float(cfg["pose"]["detector_score_threshold"]),step=.05)
            save=st.form_submit_button("Salvar parâmetros de processamento",type="primary")
        if save:
            try:
                save_defaults("video",{"sample_fps":float(sample)})
                save_defaults("pose",{"min_confidence":float(confidence),
                                      "detector_score_threshold":float(detector)})
                st.success("Configurações salvas, mantendo o histórico anterior.")
            except Exception as exc:
                st.error(f"Erro ao salvar: {exc}")
    with tabs[4]:
        p=providers()
        a,b,c=st.columns(3)
        a.metric("Python no processo",sys.version.split()[0])
        b.metric("Sistema",platform.system())
        c.metric("CUDA disponível", "Sim" if "CUDAExecutionProvider" in p else "Não")
        st.write("**Provedores ONNX Runtime disponíveis:** "+(", ".join(p) if p else "não identificado"))
        st.caption("Detectar CUDAExecutionProvider não garante que um modelo RTMPose "
                   "executará corretamente na GPU. Confira a inferência no Windows.")
        st.code(".venv\\Scripts\\python.exe -m ironforge.cli doctor --device cuda",language="powershell")
        st.markdown("**Configuração ativa (YAML)**")
        st.code(json.dumps(load_config(),indent=2,ensure_ascii=False),language="json")
    st.caption("As análises antigas não são atualizadas ao salvar novos parâmetros. "
               "Para experimentar novos limites em keypoints já medidos, use Histórico > Reanalisar.")


st.sidebar.markdown('<div class="if-brand">IRON<b>FORGE</b></div>'
                    '<div class="if-caption">MOTION LAB / VERSION 5</div>',
                    unsafe_allow_html=True)
st.sidebar.divider()
page=st.sidebar.radio("NAVEGAÇÃO",("Início","Nova análise","Histórico","Configurações e diagnóstico"),
                      key="navigation", format_func=lambda name: f"{NAV_ICONS[name]}  {name}")
st.sidebar.divider()
st.sidebar.caption("ANÁLISE MONOCULAR 2D · USO EXPERIMENTAL")
if page=="Início":
    dashboard()
elif page=="Nova análise":
    new_analysis()
elif page=="Histórico":
    history_page()
else:
    settings_page()
st.markdown('<div class="if-footer">IRONFORGE · VISÃO COMPUTACIONAL / RTMPOSE · '
            'EVIDÊNCIAS REAIS · INTERFACE LOCAL</div>',unsafe_allow_html=True)
