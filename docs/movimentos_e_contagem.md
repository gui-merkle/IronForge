# IronForge v0.3 — Como a contagem funciona
> **ATUALIZACAO V3 - barra fixa:** as explicacoes abaixo sobre **retorno angular
> obrigatorio e repeticao completa** aplicam-se ao **agachamento** ou ao modo
> legado `angle_cycle`. Na barra fixa padrao, a contagem depende da ultrapassagem
> do queixo estimado por uma linha de barra marcada manualmente, com rearme
> abaixo da linha. Consulte `docs/contagem_barra_v3.md`.


## Conceitos para interpretar a análise

- **Repetição observada:** o ângulo corporal flexiona (diminui) e depois retorna próximo ao ângulo de origem. É um evento de ida e volta observável em 2D.
- **Repetição completa (critério experimental):** além da ida e volta, início e fim atendem ao ângulo de extensão e o menor ângulo atende à flexão configurada. Na barra fixa, a amplitude angular mínima configurada também é exigida.
- **Repetição parcial:** houve ida e volta mensurável, mas um ou mais limites acima não foram atendidos. O relatório identifica quais condições falharam.
- **Tentativa inconclusiva:** movimento detectado cuja conclusão não foi observada por término do vídeo, perda prolongada de pontos ou outras interrupções. Não é contado como repetição completa nem parcial.
- **Qualidade insuficiente:** número de frames com ângulos confiáveis abaixo do mínimo ou detecções múltiplas em excesso. Contagens preliminares são mostradas com asterisco, mas `count` é `null` no JSON.

## Técnicas usadas

1. Estimação de pose real no vídeo (RTMPose). Sem simulação no fluxo de produção.
2. Agachamento: um único lado do corpo escolhido pela melhor cobertura de quadril, joelho e tornozelo em todos os frames. Mede ângulo do joelho e inclinação do segmento ombro–quadril. Não mede altura real, profundidade 3D ou valgo.
3. Barra fixa: flexão de cotovelos, usando média bilateral quando ambos são medidos, senão lado disponível. Exibe assimetria apenas quando os dois lados aparecem. Não detecta o equipamento e não confirma que o queixo cruzou a barra.
4. Pequenas falhas de sinal com amostras válidas nas duas pontas podem ser interpoladas temporalmente se todo o intervalo for menor que `quality.maximum_gap_seconds`; pontos interpolados são marcados e **não aumentam a cobertura real de pose**.
5. Mediana centrada (`smoothing_window`) reduz oscilações sem deslocamento causal do sinal. Valores brutos continuam em `signals_raw.csv` e `keypoints_raw.jsonl`.
6. Segmentação com deslocamento angular mínimo (`minimum_observed_excursion`), confirmação da inversão de fase (`reversal_delta`), tolerância de retorno (`return_tolerance`) e estabilidade (`min_stable_samples`).
7. Cada evento guarda início, ponto de flexão máxima, fim, duração, tempos de flexão/extensão, amplitude, mínimo angular, qualidade e regras acionadas.

## Configuração padrão (apenas para testes exploratórios)

Arquivo `configs/default.yaml`:

| Configuração | Agachamento | Barra fixa | Efeito |
| --- | ---: | ---: | --- |
| `ready_angle` | 155° | 155° | Ângulo de extensão inicial/final esperado |
| `bottom_angle` / `top_angle` | 130° | 115° | Flexão mínima para considerar ciclo completo |
| `minimum_observed_excursion` | 28° | 30° | Queda angular mínima para reconhecer movimento |
| `return_tolerance` | 18° | 18° | Tolerância da proximidade do retorno ao ângulo inicial |
| `reversal_delta` | 12° | 12° | Quantidade de aumento angular que indica retorno |

**Cuidado:** os números são heurísticos de engenharia para iniciar validação, não faixas clínicas nem provas de execução correta. Eles variam com posição de câmera, anatomia, orientação e oclusão de membros.

## Recalcular SEM executar novamente YOLOX ou RTMPose

O IronForge salva, por análise, o arquivo `keypoints_raw.jsonl` de observações efetivamente inferidas. Se o arquivo de vídeo original estiver disponível (mesmo SHA256), é possível alterar limites e recalcular sinais/contagens/relatórios sem gastar novamente a GPU.

**Na interface:** Histórico → selecione a análise → *Recalcular a análise sem rodar a IA novamente* → altere ângulos/limites/confiança das articulações → clique no botão.

**No CMD (na pasta de instalação, após ativar o ambiente):**

```bat
.venv\Scripts\python.exe -m ironforge.cli reanalyze --result "artifacts\PASTA_DA_ANALISE\result.json" --ready-angle 150 --flexion-angle 120 --minimum-excursion 26 --return-tolerance 20
```

A nova execução recebe outro ID e aparece no Histórico. **Mudar `detector_score_threshold`, `sample_fps`, perfil do modelo, câmera, posição da pessoa ou pesos exige nova inferência**, porque os keypoints já estão fixos. Durante reanálise, o IronForge precisa reler o vídeo original para gerar novamente o MP4 e as imagens de evidência. Essa fase usa CPU para renderizar, mas não chama IA.

## Diagnóstico de resultados zerados

- `frames_with_usable_signal=0`: uma ou mais articulações fundamentais não foram detectadas com confiança suficiente; verifique vídeo e limiar `pose.min_confidence`.
- `multiple_person_frames > max_multiple_person_frames`: pessoa falsa (sombra) ou outra pessoa detectada; a análise requer confirmação manual, e os números não são validados.
- `max_observed_angle < ready_angle`: extensão inicial/final não observada pelo critério usado.
- `min_observed_angle > bottom_angle/top_angle`: flexão máxima não atingida (ou câmera impede ver corretamente).
- Movimento incompleto no fim: não há confirmação da volta; mostra tentativa inconclusiva.
- Amplitude total pequena: variar por poucos graus não caracteriza uma repetição; evite baixar demais o limiar sem confrontar o vídeo.

**Validar cientificamente:** comparar eventos detectados com intervalos anotados manualmente em vídeos reais autorizados dos dois exercícios, incluindo ângulos, erros e condições de captura. Os testes sintéticos verificam a lógica, não medem precisão em campo.
