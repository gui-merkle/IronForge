# Reconhecimento experimental de flexão de braços — V5

## Aquisição

Use câmera monocular **lateral e fixa**, preferencialmente em altura que
permita enxergar do ombro ao tornozelo. Um participante por vez, iluminação
regular e pelo menos um braço completo visível. Pose RTMPose/COCO17 é apenas
uma **projeção 2D**; a câmera de frente reduz a observabilidade de deslocamento
e alinhamento. Não há avaliação clínica, força real, profundidade 3D ou contato
medido do tórax com o solo.

## Sinais

| Medida | Definição operacional | Unidade |
|---|---|---|
| Ângulo do cotovelo | Ângulo interno `ombro–cotovelo–punho` do lado mais observável no vídeo inteiro | graus |
| Bilateralidade | Ângulos esquerdo/direito quando ambos têm confiança suficiente | graus |
| Qualidade | Menor score dos três keypoints do cotovelo escolhido | score 0–1 |
| Descida do ombro | Medianas locais de `y_ombro` observado no início/fundo, diferença normalizada pela altura | % do quadro |
| Desvio corporal | Mediana local de `abs(180° – ângulo(ombro, quadril, tornozelo))` próximo ao fundo | graus, projeção 2D |
| Amplitude | `ângulo no início – ângulo mínimo no fundo` | graus |
| Tempo de descida/subida | `t_fundo–t_início` e `t_fim–t_fundo` | segundos |

O lado do braço é selecionado **uma única vez para o vídeo** usando quantidade
e confiança de frames válidos. Evita saltos artificiais entre cotovelos quando
um deles sofre oclusão. Se esse lado some, o sinal desse frame permanece
ausente. A mediana curta suaviza ângulos presentes, mas o método **não
interpola o ângulo perdido da flexão**, mesmo se a lacuna for breve.

## Estados e critérios

1. `aguardando_inicio`: observar extensão de cotovelo acima de `ready_angle`
   por `min_stable_samples` observações confiáveis.
2. `pronto`: ancora o maior ângulo inicial e espera redução angular persistente
   de pelo menos `0,48 × minimum_observed_excursion`.
3. `descida`: acompanha o menor ângulo de cotovelo. Pequenas oscilações abaixo
   de `minimum_observed_excursion` não viram repetição.
4. `subida`: é preciso inverter o movimento e exceder `reversal_delta` por
   amostras estáveis. Reinversões retornam para `descida`.
5. `retorno`: confirmar recuperação de ao menos a fração configurada ou
   retorno à vizinhança angular inicial, por amostras estáveis.
6. `classificação`: **completa** se também cumprem ângulos de início/final,
   amplitude mínima, cotovelo no fundo, deslocamento do ombro, alinhamento
   observável e intervalo de duração. Caso um movimento de ida e volta seja
   reconhecido, mas falhe algum limite, é **parcial**, com causa registrada.
   Sem retorno observável, com perda prolongada de pontos ou vídeo encerrado
   no meio da tentativa, é **inconclusivo** e não integra a contagem.

**Lacuna temporal:** quando os frames válidos ficam separados por mais que
`quality.maximum_gap_seconds` (padrão 0,30 s), o ciclo corrente é interrompido.
Lacunas curtas não são preenchidas e jamais se atribui pose a um frame vazio.

## Parâmetros iniciais — apenas hipóteses experimentais

| Parâmetro | Padrão | Significado |
|---|---:|---|
| `ready_angle` | 155° | extensão inicial |
| `bottom_angle` | 105° | máximo no fundo |
| `minimum_range_angle` | 45° | amplitude mínima completa |
| `minimum_observed_excursion` | 20° | limiar de movimento |
| `reversal_delta` | 9° | histerese da inversão |
| `return_fraction` | 0,78 | fração angular recuperada |
| `return_tolerance` | 12° | tolerância angular de retorno |
| `minimum_shoulder_descent_fraction` | 0,015 | 1,5% da altura do quadro |
| `maximum_body_deviation` | 22° | desvio máximo 2D no ponto inferior |
| `maximum_asymmetry` | 30° | diferença entre cotovelos observados; aviso por padrão |
| `strict_asymmetry` | `false` | se ativado, desvio bilateral persistente passa a reprovar |
| `minimum_duration` | 0,70 s | duração mínima da repetição |
| `maximum_duration` | 12 s | duração máxima da repetição |

Esses valores são configuráveis em Nova análise e Configurações, inclusive a assimetria máxima, e salvos no
`result.json` para reprodutibilidade. Não são normas de movimento ou evidência
validada em população humana. Validar com vídeos rotulados e análise estatística
é etapa necessária antes de alegar desempenho físico confiável.

## Relatórios e rastreabilidade

A pasta de cada análise possui `keypoints_raw.jsonl`, `signals_raw.csv`,
`signals.csv`, `repetitions.csv`, `inconclusive.csv`, `result.json`,
`report.html`, `angle.png`, `annotated.mp4` H.264 e frames de evidência.
O campo `inconclusive_details` inclui motivo, início/fim e índices de frames.
O mesmo algoritmo pode ser reaplicado com novos limiares aos keypoints salvos,
sem invocar RTMPose; para gerar novo MP4 é preciso reabrir o vídeo original.

## Controle de assimetria — nova política de qualidade

- **Padrão (`strict_asymmetry: false`)**: a diferença bilateral observada
  acima de `maximum_asymmetry` gera um aviso `assimetria_cotovelos`, com
  severidade `atencao`, sem invalidar automaticamente uma repetição. Isso é
  relevante em vistas laterais, nas quais o braço oposto pode ser ocultado.
- **Modo rigoroso opcional (`true`)**: exige ao menos três amostras bilaterais
  reais. Reprova se o excesso durar ao menos três amostras consecutivas e
  representar pelo menos 20% das observações bilaterais do ciclo. Caso não
  existam observações suficientes para o modo estrito, o ciclo é parcial
  (`assimetria_nao_avaliavel`), nunca validado com keypoints fictícios.
- **Leituras isoladas**: diferença detectada num único quadro gera apenas
  alerta, mesmo no modo estrito. Uma leitura isolada não comprova assimetria.
- **Critérios essenciais preservados**: amplitude mínima, profundidade do
  cotovelo, extensão inicial, retorno, duração, deslocamento do ombro e
  alinhamento corporal continuam podendo reprovar a repetição.
- **Medições de postura**: utiliza a mediana das medições *efetivamente
  observadas* até 0,16 segundo do início/fundo. Não interpola keypoints
  perdidos; se não houver medição, o critério permanece não confirmado.

O controle opcional aparece em **Nova análise**, **Histórico > Reanalisar** e
**Configurações > Flexões**. Os parâmetros escolhidos ficam em `result.json`.
Mudanças no detector exigem nova inferência, mas o critério de assimetria pode
ser recalculado com os keypoints originais, preservando o histórico da V4/V5.

Esta política visa reduzir reprovações causadas por uma única medição lateral
incerta. **Não comprova** acurácia da contagem em vídeos reais sem rotulagem
independente; não serve como critério clínico.
