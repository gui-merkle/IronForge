# Barra fixa V3 — contagem por passagem da linha

## Causa do erro da V2

Na V2, `CycleAnalyzer.feed` so chamava `_complete` depois de o angulo de
cotovelo se aproximar do valor maximo inicial (`return_tolerance`).
Alterar `top_angle` alterava apenas a classificacao da repeticao ja segmentada,
nao o gatilho de contagem. Em um video com 2 subidas e retornos angulares
incompletos, podia contar somente 1.

## Regra da V3

- Posicao vertical da barra `bar_y_fraction` e marcada pelo usuario, nao detectada.
- O COCO17 nao tem queixo como ponto rastreado. Aproximamos a altura pelo nariz
  e pelo centro vertical de olhos/orelhas confiaveis: queixo_y = nariz_y +
  1.25 * (nariz_y - referencia_y). Esta e uma aproximacao geometrica 2D.
- O marcador do queixo deve estar abaixo da linha + margem de rearme por
  `min_stable_samples` quadros (padrao 2) antes de armar a proxima subida.
- Contamos **uma** passagem quando o marcador cruza acima da linha menos
  a margem de ultrapassagem por `confirmation_above_samples` quadros
  (padrao: **1**, para nao perder a fase superior curta em 12 FPS).
- A descida completa nao e exigida. O sistema so exige que o marcador volte
  abaixo da margem de rearme antes de contar novamente. Oscilacoes no topo
  nao geram novas contagens.
- Perda de rosto nao e interpolada para criar um cruzamento ficticio.
- Os angulos dos cotovelos continuam dados auxiliares, mas nao interferem na
  contagem deste modo.

## Onde configurar

Pela interface **Nova analise**, defina `Altura da barra na imagem (%)`
com a linha amarela visual sobre a barra fisica. O ponto acima da linha e
estimativa do queixo, nao um landmark anatomico exato.

Arquivo: `configs/default.yaml`, secoes `analysis.pull_up`:

```yaml
count_mode: bar_crossing
bar_y_fraction: null # informe valor de 0.02 a 0.98 antes de usar a CLI
clearance_margin_fraction: 0.005
rearm_margin_fraction: 0.025
min_between_crossings_seconds: 0.4
confirmation_above_samples: 1
```

CLI (a pasta e a instalacao atual):

```powershell
.\.venv\Scripts\python.exe -m ironforge.cli analyze --video "C:\videos\barra.mp4" --exercise pull_up --device cuda --bar-y 0.30
.\.venv\Scripts\python.exe -m ironforge.cli reanalyze --result "artifacts\ID\result.json" --bar-y 0.30
```

A reanalise exige video original intacto e `keypoints_raw.jsonl` existente.
Ela nao executa a inferencia novamente; o novo `result.json` e criado em outra
pasta. Alterar score do detector YOLOX, porem, continua exigindo nova inferencia.

## Relatorio e limites

`count` representa quantas **passagens pela linha** foram detectadas,
nao uma certificacao de amplitude, extensao final, tecnica ou repeticao de
competicao. `transition` e `end` marcam o evento de cruzamento no video;
`extension_time_s` e nulo, pois nao foi exigido medir a descida. `duration_s`
e o intervalo observado desde que a pessoa estava abaixo da barra ate a
passagem, nao duracao de um ciclo completo. Se o rosto estiver ausente ou
baixo score, a contagem pode subestimar a verdade.

A camera deve permanecer fixa, barra e rosto visiveis e enquadrados.
Valide a contagem com video real e referencia humana antes de usar no TCC.
