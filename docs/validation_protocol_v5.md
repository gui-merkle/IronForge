# Validação e riscos ainda abertos — IRONFORGE V5

## Escopo da execução automática

Ambiente utilizado na criação: **Linux, Python 3.13.5**, OpenCV 4.13,
NumPy 2.3, pytest 9.0. A revisão de detecção e flexões executou **98/98 testes passando**.
Não houve acesso ao ambiente alvo com Python 3.14.4, Windows, Streamlit,
ONNX Runtime/rtmlib ou CUDA. A inferência em vídeo de pessoa real e a precisão
biomecânica **não foram avaliadas**.

### O que os testes automatizados cobrem

- Regressões de agachamento, barra fixa por passagem e tratamento de sombras.
- Seleção de atleta em múltiplas caixas YOLOX sintéticas: duplicação,
  detecção secundária pequena, rastreio temporal e ambiguidade não resolvida.
- Tratamento de assimetria bilateral como aviso ou reprovação rigorosa opcional;
  medições isoladas não invalidam toda a repetição.
- Extração angular, calibração facial e funções de reanálise da V4.
- Flexões completas, rasas, ruído angular, duas repetições consecutivas,
  lacunas curtas e longas, fim do vídeo sem retorno e bloqueio por
  desalinhamento/ombro sem observação.
- Geometria de cotovelo/ombro/quadril/tornozelo usando keypoints COCO17
  gerados **exclusivamente como test double dentro de `tests/`**.
- Pipeline H.264 e relatório HTML/CSV/JSON com frames de evidência e SQLite.
- Reanálise a partir do JSONL original sem estimador na segunda execução.
- Atualizador V4 para V5 preserva integralmente os bytes de arquivos das
  pastas `.venv/`, `artifacts/`, `data/` e `models/` no teste isolado.

## Testes necessários no Windows de destino

1. Executar `py -3.14 --version` e conferir `3.14.4`.
2. Na raiz do projeto, executar:

   ```bat
   .venv\Scripts\python.exe -m ironforge.cli doctor
   .venv\Scripts\python.exe -m pytest -q
   iniciar_interface.bat
   ```

3. Abrir dashboard, analisar um vídeo real lateral de flexão, comparar cada
   repetição com contagem manual e investigar erros/oclusões no vídeo anotado.
4. Validar que os controles de amplitude, tolerância e deslocamento do ombro
   alteram a classificação após uma reanálise, sem executar novamente RTMPose.
5. Conferir codec/abertura de `annotated.mp4` no Streamlit, Google Chrome e
   relatório HTML; validar `result.json`, CSV e frames `evidence/`.
6. Repetir os casos da V4 conhecidos pelo usuário, com vídeos originais:
   uma barra rápida cruzando a linha real e um agachamento de amplitude clara.
7. Se houver RTX 3050, executar `doctor --device cuda`, conferir
   `CUDAExecutionProvider` e realizar uma inferência **real** CPU e outra CUDA
   usando o mesmo vídeo; comparar resultados e registrar dispositivo/versão.
8. Inspecionar a representação em diferentes resoluções de tela e com vídeos
   com 240p, 720p e 1080p, inclusive limitações de câmera lateral.

## Protocolo científico sugerido para o TCC

Selecione vídeos consentidos, com repetições anotadas independentemente por
observadores humanos e variabilidade de execução (completa/parcial), ângulo
lateral, iluminação e oclusões. Separe vídeos para calibrar os limiares e vídeos
mantidos fora da calibração para validar. Calcule precisão e sensibilidade de
repetição completa, erro absoluto de contagem, concordância nos eventos
parciais/inconclusivos e taxa de keypoints utilizáveis. Registre falsos
positivos e negativos por categoria, intervalos de confiança e limitações de
projeção 2D. Sem esse protocolo, não relatar percentual de acurácia nem
alegar prontidão clínica.

## Limitações técnicas

- Posição do ombro normalizada pela altura do quadro não é deslocamento em cm.
- Alinhamento em 2D não mede curvatura da coluna em 3D nem contato com o solo.
- Frame-rate baixo ou oclusão pode ocultar reversões e impedir contagem.
- Sensibilidade do detector de pessoa e ROI exigem nova inferência.
- Reanálise só funciona com o arquivo de vídeo original ainda presente e SHA256
  idêntico; novos relatórios são salvos sem sobrescrever resultados anteriores.
- Streamlit e rtmlib precisam ser instalados para execução de ponta a ponta.

## Verificações específicas desta correção no Windows

1. Analisar o **mesmo vídeo de flexão** uma vez com a revisão antiga e outra
   com a versão atualizada, mantendo os mesmos parâmetros de amplitude e
   profundidade. Compare `repetitions.csv`/`errors` e a classificação.
2. Na configuração padrão, diferenças entre braços aparecem como **Atenção**;
   habilite **Reprovar por assimetria persistente** somente se ambos os
   braços estiverem visíveis. Observe que o modo rigoroso pode reduzir a
   contagem e exige keypoints suficientes.
3. Use um vídeo com uma pessoa e falsas caixas secundárias para conferir
   `quality.frames_primary_selected_amid_extra_detections` e o esqueleto
   anotado. Se houver duas pessoas semelhantes, a inferência permanece
   ambígua e o quadro não recebe uma pose escolhida arbitrariamente.
4. Compare as classificações manualmente com a execução visível. Registre
   falsos positivos, falsos negativos, qualidade e mudanças de contagem.

**Atenção:** screenshots não permitem determinar a causa de cada repetição
parcial. As causas reais estão em `repetitions.csv` e `result.json`. Se as
reprovações restantes ocorrerem por profundidade, deslocamento do ombro ou
retorno, não devem ser ignoradas automaticamente.
