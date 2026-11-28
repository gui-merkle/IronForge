# IRONFORGE V5 — Registro de alterações

Base: `IronForge_V4_COMPLETO(1).zip` (54 entradas, ~240 KB descompactados).
A evolução é incremental: o pipeline, detector YOLOX/RTMPose, SQLite, conversor
H.264 e os contadores existentes **não foram substituídos**.

## 1. Nova modalidade: flexão de braços (`push_up`)

- `src/ironforge/analyzers/push_up.py`: nova máquina de estados independente.
- `src/ironforge/signals/extract.py`: seleção de lado estável durante o vídeo,
  ângulos de cotovelo, deslocamento vertical normalizado do ombro, projeção
  do alinhamento ombro-quadril-tornozelo e pontuação de confiança. Medidas
  são extraídas apenas de keypoints com confiança suficiente.
- `domain/models.py`: novos campos opcionais no `Signal` (sem quebrar chamadas
  antigas) e tolerância explícita a valor ausente em `DetectedError`.
- `config.py` / `configs/default.yaml`: limites experimentais V5 verificáveis.
- `pipeline/service.py`: validação da modalidade, seleção do analisador,
  cobertura real, avisos, gravação de resultados, vídeo, frames e reanálise.
- `reporting/output.py`: gráficos com escala angular, CSV com colunas de
  postura, `inconclusive.csv`, relatório HTML com causas da inconclusão.
- `cli.py`: `--exercise push_up`; reanálise por keypoints com parâmetros.

**Estados:** `aguardando_inicio` → `pronto` → `descida` → `subida` →
repetição confirmada → `pronto`/`aguardando_inicio`. A máquina registra o
ponto inferior, detecta inversão com histerese, exige retorno observado e
classifica completa/parcial. Tentativas sem retorno, com lacuna excessiva ou
fim de vídeo passam a inconclusivas com motivo e quadros correspondentes.
Oscilações abaixo do mínimo de excursão são ignoradas.

**Medições por repetição:** duração total, tempo de descida, tempo de subida,
ângulos inicial/final/inferior, amplitude angular, deslocamento vertical do
ombro em % da altura do frame, alinhamento 2D, assimetria se ambos os braços
forem detectados e confiança média. Todos os limiares são experimentais.

**Importante:** na flexão, não há interpolação angular de pontos ausentes.
Se ombro ou tornozelo não permitirem verificar o critério corporal/descida,
a repetição observada não recebe rótulo "completa". O vídeo não identifica
contato do tórax com o chão, distância física ou postura fora do plano 2D.

## 2. Nova interface Streamlit

- Tema preto profundo `#080B0A`, grafite `#151A17`, branco `#F5F7F5`,
  verde `#39FF14` e destaque secundário `#00E676`.
- Dashboard com contagens **reais do SQLite**, distribuição por exercício,
  últimas análises e atalho funcional.
- Nova análise com seleção por cartões, upload, prévia, orientação de câmera,
  controles experimentais específicos, CPU/GPU, região de detecção e progresso
  extraído de callbacks do pipeline.
- Resultados com player H.264 priorizado, indicadores, gráficos, tabela de
  repetições, detalhes de tentativas inconclusivas, frames e exportações.
- Histórico com filtros por exercício/estado e reanálise sem executar IA.
- Configurações com persistência de parâmetros por modalidade e diagnóstico
  de Python/ONNX. Backup do YAML de configuração antes da alteração.
- Player/recuperação de vídeo legado por conversão H.264 foram preservados.
- Nenhum framework frontend extra foi adicionado.

## 3. Persistência e atualização

A estrutura das tabelas `analyses`, `repetitions` e `detected_errors`
permanece compatível. O `exercise` passa a aceitar `push_up`; as novas medidas
são mantidas no campo `data_json` já existente. Não houve migração destrutiva.
O método `SQLiteRepository.statistics()` usa consultas agregadas de leitura.

O utilitário `atualizar_v5_sobre_v4.bat` chama
`scripts/update_v4_to_v5.py`, cria backup do código/configuração anterior,
mescla YAML e não altera `.venv`, `artifacts`, `data` ou `models`.

## 4. Compatibilidade com V4

- `CycleAnalyzer` agachamento e contagem angular legada: preservados.
- `BarCrossingAnalyzer` e linha de barra da V4: preservados.
- Estimador RTMPose/YOLOX, filtros contra múltiplas pessoas e ROI: preservados.
- Codec H.264 com FFmpeg embarcado e conversão MP4V: preservados.
- Biblioteca de dependências de produção: mesmas versões/faixas da V4.
- Reanálise de registros V4 continua habilitada (precisa arquivo original e JSONL).

## 5. Execução de testes

- Suíte: **56 testes aprovados** em Linux / Python **3.13.5**.
- Inclui 41 testes originais V4, 10 novos testes de flexão/integração,
  1 teste de atualização não destrutiva (preservação de banco/vídeo/modelos)
  e 4 testes de navegação simulada com um stub do Streamlit.
- Testado: geometria e ciclos sintéticos, classificação, tolerância a lacunas,
  múltiplas repetições, relatórios, SQLite, geração e leitura de H.264,
  exportação CSV e reanálise em vídeo sintético.
- **Não testado neste ambiente:** interface em execução real (Streamlit não
  instalado), modelo real RTMPose/ONNX (dependências não instaladas), Windows,
  Python 3.14.4 e CUDA/RTX 3050. Também não houve teste com vídeos reais de
  flexões humanas, logo não se alega acurácia biomecânica validada.

Consulte `docs/validation_protocol_v5.md` para os passos de verificação
necessários no computador de destino.
