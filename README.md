# IRONFORGE V5 — Motion Lab

**Versão 0.5.0, evolução incremental da V4.** Três exercícios: agachamento
(`squat`), barra fixa (`pull_up`) e flexão de braços (`push_up`). Interface
Streamlit em preto/grafite/branco/verde neon, novos parâmetros configuráveis,
vídeo H.264, histórico SQLite V4 compatível, reanálise usando keypoints e
relatórios HTML/JSON/CSV.

**Para quem já usa a V4:** não execute `instalar_windows.bat` no projeto
antigo e não apague a pasta existente. Extraia a V5 em pasta separada e execute
`atualizar_v5_sobre_v4.bat "C:\CAMINHO\DA\PASTA_V4"` a partir da pasta V5.
O script copia somente código/documentação/configuração, faz backup e mescla
configurações existentes preservando `artifacts/`, `data/`, `models/` e `.venv/`.
Consulte `ATUALIZACAO_V4_PARA_V5.md` antes de atualizar.

**Instalação limpa:** execute `instalar_windows.bat` e depois, se desejar,
`instalar_gpu_windows.bat`; abra `iniciar_interface.bat`. A primeira inferência
pode baixar pesos ONNX. Para flexão, use câmera **lateral fixa**, corpo inteiro
visível e boa iluminação. Na nova análise, clique no cartão **Flexão de braços**
e ajuste o intervalo angular, deslocamento do ombro e desvio do tronco.

**CLI:**

```powershell
.\.venv\Scripts\python.exe -m ironforge.cli analyze --video "C:\videos\flexao.mp4" --exercise push_up --device cpu
.\.venv\Scripts\python.exe -m ironforge.cli reanalyze --result "artifacts\PASTA\result.json" --minimum-excursion 24 --flexion-angle 100
.\.venv\Scripts\python.exe -m pytest -q
```

**Limite da validação:** 56 testes automatizados executados com sucesso em
Python 3.13.5 (Linux); os testes da flexão usam sinais/poses artificiais, sem
avaliar desempenho em atletas. O ambiente de desenvolvimento aqui não possui
Streamlit, ONNX Runtime ou rtmlib instalados, portanto a interface efetivamente
aberta, o RTMPose real, Python 3.14.4 e CUDA/RTX 3050 permanecem **não
validados neste ambiente**. A parte histórica sobre a V4 foi preservada abaixo.

Veja `ALTERACOES_V5.md`, `docs/flexao_v5.md` e `docs/validation_protocol_v5.md`.

---

# IronForge — prototipo executavel para o TCC

Aplicacao local para analizar **agachamento lateral** e **barra fixa frontal**
por visao monocular 2D. Extrai keypoints reais COCO17 via **RTMPose/ONNX**,
segmenta repeticoes por maquina de estados, aplica limiares experimentais, gera
relatorios auditaveis e guarda historico SQLite. Interface em Streamlit e CLI.


## Novidades V4 (vídeo e contagem)

A partir da V4, o `annotated.mp4` é exportado em **H.264/yuv420p** com
`imageio-ffmpeg` (o FFmpeg vem no pacote Python), compatível com os navegadores
modernos e o player do Streamlit. A exportação valida codec e frames antes
de marcar uma execução como concluída. `report.html` contém um player HTML5.

A barra fixa contabiliza **passagem do marcador facial estimado pela linha
horizontal manual da barra**, sem exigir retorno com extensão total. O modelo
COCO17 não estima o queixo como ponto anatômico; parte de nariz, olhos e
orelhas e pode calibrar, usando o próprio vídeo, quadros com só nariz.
Configure a linha na prévia, use 20 FPS para vídeos rápidos e confira os eventos
no gráfico e no vídeo anotado. As margens, tempo mínimo e subida mínima são
heurísticas calibráveis; não afirmam execução tecnicamente perfeita.

O agachamento detecta movimentos de ida e volta pelo ângulo do joelho. Com a
V4, o sistema reconhece retorno após recuperação configurável da amplitude e
classifica separadamente repetições completas e parciais.

Se sombras forem detectadas como outra pessoa, em **Nova análise → Região do
atleta**, delimite a área do corpo. Isso requer nova inferência; reanálise
com keypoints salvos não pode recuperar uma pessoa que o detector ignorou.

**Atualização de uma instalação V3 com GPU:** extraia o pacote V4 em cima da
pasta atual, preserve `.venv`, `artifacts`, `data` e `models`, execute
`atualizar_v4_windows.bat` (instala somente `imageio-ffmpeg`, sem reinstalar
`onnxruntime`) e abra `iniciar_interface.bat`. No Histórico há um botão para
converter `annotated.mp4` antigos de MP4V para H.264 **sem rodar IA**.

O núcleo não foi validado ainda com os vídeos do usuário nem em Python 3.14.4
com RTX 3050; a validação local incluiu testes com keypoints sintéticos, não
medidas reais de atletas. Veja `ALTERACOES_V4.md`.


## 1. Comecar em Windows (Python 3.14.4)

1. Baixe e instale **Python 3.14.4 (64 bits)** no site oficial:
   https://www.python.org/downloads/release/python-3144/
2. Extraia este ZIP numa pasta SEM espacos problematicos, como `C:\IronForge`.
3. Execute **`instalar_windows.bat`** uma vez com internet (pode demorar em
   maquinas lentas devido aos pacotes de visao computacional).
4. Opcional para NVIDIA GeForce RTX 3050: execute `instalar_gpu_windows.bat`
   **apos** `instalar_windows.bat` para instalar o runtime GPU CUDA 13/cuDNN 9
   (driver NVIDIA compativel necessario; ver `docs/environment.md`).
5. Execute **`iniciar_interface.bat`**. Abra o endereco `http://localhost:8501`
   exibido no console, se o navegador nao abrir sozinho.
6. Selecione seu video, o exercicio e marque a autorizacao. Clique em **Iniciar
   analise real**. Os modelos serao baixados no primeiro processamento.
7. Consulte o relatorio, grafico, historico e arquivos na interface.
8. Para ajustar limites sem rodar novamente a IA, selecione a analise no
   Historico e use a secao "Recalcular a analise sem rodar a IA novamente".

**O que inicia imediatamente?** Depois da instalacao, a UI, historico e
comando `doctor` abrem sem videos ou pesos. **Para obter a primeira analise**,
voce precisa fornecer um video e baixar os pesos reais. Nenhum video/dado de pose
ficticio acompanha o produto.

## 2. Linha de comando

```powershell
.\.venv\Scripts\python.exe -m ironforge.cli doctor
.\.venv\Scripts\python.exe -m ironforge.cli inspect-video --video "C:\videos\squat.mp4"
.\.venv\Scripts\python.exe -m ironforge.cli analyze --video "C:\videos\squat.mp4" --exercise squat
.\.venv\Scripts\python.exe -m ironforge.cli analyze --video "C:\videos\barra.mp4" --exercise pull_up --device cpu --sample-fps 12 --bar-y 0.30
.\.venv\Scripts\python.exe -m ironforge.cli reanalyze --result "artifacts\PASTA_DA_ANALISE\result.json" --ready-angle 150 --flexion-angle 120
```

Ou, com ambiente ativado, `ironforge doctor` e `ironforge analyze ...`.

## Ajuste de sensibilidade: pessoas x sombras

O IronForge faz duas tarefas distintas: **YOLOX** identifica uma caixa de pessoa;
**RTMPose** identifica articulações dentro dessa caixa. A sensibilidade para falsos
positivos como sombras é `pose.detector_score_threshold`, e **não** `min_confidence`
(que atua sobre as articulações).

- Pela interface: **Nova análise > Confiança mínima do detector de pessoas (YOLOX)**.
  Padrão desta versão: **0.85 (85%)**. Teste **0.90** se ainda detectar a sombra.
  Se deixar de reconhecer você, volte para **0.80** ou **0.75**.
- Pelo arquivo: abra `configs/default.yaml`, edite
  `pose.detector_score_threshold: 0.85` e reinicie a interface.
- Pela CLI: `ironforge analyze --video "C:\videos\squat.mp4" --exercise squat --device cuda --detector-threshold 0.90`.
- Alternativamente, variável de ambiente: `IRONFORGE_DETECTOR_THRESHOLD=0.90`.

**Limites:** 0.85 não é acurácia medida. Detecções acima desse valor ainda podem
ser falsas; se a sombra e a pessoa forem ambas detectadas em muitos frames, o
IronForge marca a contagem como nao validada quando existe excesso de deteccoes multiplas, por seguranca. Melhorar
iluminação para reduzir a sombra, afastar a pessoa da parede e eliminar sombras
fortes frequentemente ajuda mais que subir o limiar.

## 3. Contagem do agachamento e barra fixa (v0.3)

**BARRA FIXA NOVA (V3):** o sistema conta a passagem do queixo estimado
acima da linha horizontal marcada pelo operador no vídeo, com histerese.
Nao precisa descer ate estender totalmente os bracos para contar a primeira
passagem. Precisa voltar abaixo da linha para habilitar a proxima passagem.
Nao e detector real de queixo: a altura e aproximada com nariz e olhos/orelhas
COCO17; o usuario deve conferir no video anotado a linha e o marcador facial.
A altura precisa ser escolhida na **Nova analise** ou ao **Recalcular** no
Historico, ou usar `--bar-y` na CLI (0 = topo, 1 = inferior do video).
O pipeline de agachamento continua com a logica angular anterior.

**Exemplo: recontar antiga barra sem rodar GPU:**

```powershell
.\.venv\Scripts\python.exe -m ironforge.cli reanalyze --result "artifacts\PASTA_DA_ANALISE\result.json" --bar-y 0.30
```

O antigo metodo por retorno angular continua disponivel internamente como
`count_mode: angle_cycle`, mas **nao e mais o padrao para barra fixa**.

### Sobre o agachamento (inalterado)

- **Repeticoes completas:** houve flexao, inversao do movimento e retorno, com os
  angulos experimentais de inicio/fim e flexao atingidos.
- **Repeticoes parciais:** movimento de ida e volta reconhecido, mas nao cumpre
  os criterios; o relatorio explica cada insuficiencia.
- **Tentativas inconclusivas:** movimento interrompido sem retorno observavel,
  como falha prolongada de deteccao ou final do arquivo; nao entram na contagem.
- **Por repeticao no agachamento:** duracao, flexao e extensao, amplitude,
  inclinacao do tronco, grafico, anotacoes e frames de evidencia.
- **Por passagem na barra fixa:** instante da ultrapassagem, tempo observado
  abaixo da linha ate passagem, altura da linha, estimativa facial, margem
  acima da linha e imagem de evidencia. Angulos dos cotovelos sao auxiliares;
  nenhum retorno angular e exigido para validar uma passagem.
- **Diagnostico:** mostra por que a contagem foi zero ou nao validada, com
  cobertura de keypoints e extremos angulares observados.
- **Reanalise sem inferencia:** permite mudar parametros e gerar um novo relatorio
  a partir dos keypoints salvos. Nao reprocessa o detector nem RTMPose, mas
  precisa reler o video original para recriar o MP4 e as imagens.

Consulte `docs/movimentos_e_contagem.md` para definicoes, limites e instrucoes.

## 4. Saidas

Cada execucao gera uma pasta nova em `artifacts/AAAA-MM-DD_<uuid>/`:

- `result.json`, `report.html` (abra no navegador), `status.json`;
- `keypoints_raw.jsonl`, `signals_raw.csv`, `signals.csv`, `repetitions.csv`;
- `angle.png` (grafico angular para agachamento, posicao do queixo para barra),
  `annotated.mp4`, `evidence/frame_*.png` quando existem eventos ou regras.
- `artifacts/history.sqlite` mantem o historico entre inicializacoes.

Quando a qualidade dos dados e insuficiente (`status=review`), a contagem e
marcada como **nao validada** (`count: null`). Nunca interprete falta de
repeticoes como prova de execucao inadequada.

## 5. Critérios experimentais

`configs/default.yaml`: FPS, confianca, janela de suavizacao, tolerancia a
lacunas, angulos, cadencia e assimetria. Sao pontos de partida **experimentais**.
Agachamento requer camera lateral; nao detecta valgo frontal. Barra fixa requer
camera frontal/diagonal; a barra e marcada manualmente no primeiro quadro e o
queixo estimado em 2D pela face, sem ponto anatomico especifico nem deteccao da
barra. Nao substitui orientacao profissional nem faz diagnostico clinico.

## 6. Verificacao do criterio novo

Se dois movimentos de subida atingirem a linha da barra, com descida ate abaixo
da margem de rearme entre eles, devem ser registrados 2 eventos (mesmo sem retorno
angular completo). Para conferir cada evento, abra `annotated.mp4`, o grafico
e os arquivos de evidencia. Se os olhos ou nariz sumirem em quadros relevantes,
a contagem pode ficar abaixo do real; nesse caso a ausencia e documentada.

## 7. Testar

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
```

Os testes de unidade usam sinais sinteticos e um `FakePoseEstimator` **somente
nos testes**. A CLI e a UI de producao instanciam sempre estimador real.

## 7. Limitações e próximos passos

Estado: **MVP operacional de codigo**; a inferencia real deve ser validada em um
ambiente local Python 3.14.4 e com videos autorizados. Neste pacote nao houve
smoke test de modelos pretreinados, GPU ou Streamlit em navegador na maquina-alvo.

Pendente de implementar/validar:

1. Smoke tests reais para os dois exercicios e ajuste de regras com videos
   rotulados por avaliador humano.
2. Matriz de confusao, MAE e validacao experimental completa.
3. Hash criptografico dos pesos ONNX baixados e congelamento de dependencias
   baseado na maquina executora.
4. CUDA GPU e H.264/FFmpeg validados no Windows. O script GPU e o
   diagnostico existem, mas nao foram executados num notebook RTX 3050.
5. Melhor estimativa temporal para videos VFR e controle da identidade da
   pessoa em videos com entradas e saidas de quadro.
6. Ajustes de maquina de estados e criterios biomecanicos para diferentes
   movimentos, enquadramentos e velocidades; verificacao por anotador.
7. Exclusao do historico com confirmacao. Reanalise sem IA ja foi implementada.

Leia `docs/architecture.md`, `docs/environment.md` e `docs/validation_protocol.md`.

### Referencias tecnicas

- https://github.com/Tau-J/rtmlib
- https://github.com/open-mmlab/mmpose
- https://mmpose.readthedocs.io/en/latest/installation.html
- https://onnxruntime.ai/docs/install/
- https://www.python.org/downloads/release/python-3144/

## Atualizar a instalacao anterior (sem apagar historico)

Feche o Streamlit. Extraia esta versao **na mesma pasta e estrutura** do
IronForge anterior, substituindo os arquivos de codigo e configuracao. **Nao
apague** `.venv`, `artifacts` nem `data` (historico, videos e relatorios).
Execute `iniciar_interface.bat`. Nao e necessario instalar CUDA novamente.
O `pip install -e .` da instalacao anterior aponta para os fontes atualizados.
Se reinstalou do zero, rode os instaladores CPU/GPU normalmente.

A reanalise funciona com sessoes anteriores somente quando `keypoints_raw.jsonl`
e o video original ainda existirem. As analises antigas mantem seu relatorio
original; o novo metodo gera outra entrada no Historico.
