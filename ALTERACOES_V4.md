# IronForge V4 — vídeo anotado H.264 e correções de contagem

## Motivos da atualização

- **Vídeo não reproduzido:** a V3 escrevia `annotated.mp4` em `mp4v`. O player do navegador do Streamlit não garante suporte a esse codec. A V4 grava H.264 (`libx264`, `yuv420p`, `faststart`) pelo binário FFmpeg incluído em `imageio-ffmpeg` e valida a leitura, a quantidade de quadros e o codec após finalizar. Um vídeo incompleto não é apresentado como resultado concluído.
- **Mapeamento invisível:** o vídeo apresenta esqueleto apenas quando os pontos reais de RTMPose estão disponíveis. Em quadros sem detecção confiável exibe aviso visível. O painel agora é proporcional à altura do vídeo e migra para a região inferior se a linha da barra estiver perto do topo, para não encobrir a referência em vídeos pequenos.
- **Contagem de barras:** 20 FPS por padrão (aumenta custo), rearme de 1% da imagem e tempo mínimo de 0,30 s (configuráveis), mínima subida observada de 2%, confirmação por 1 quadro e margem acima da linha de 0,5%. O evento é a subida pela linha, **não o retorno ao chão**. Essas quantidades são heurísticas experimentais.
- **Perda de olhos/orelhas:** quando há calibração facial suficiente no próprio vídeo (ao menos 3 frames com nariz + pontos faciais), o deslocamento facial mediano permite estimar o marcador a partir do nariz em alguns quadros sem olhos. A aproximação é explicitamente marcada em `signals.csv` (`chin_source=calibrated_nose`). Não substitui a detecção direta do queixo.
- **Agachamento:** identifica um movimento de ida e volta quando recupera 70% da amplitude observada; classifica em seguida se ele atende aos critérios experimentais para ser `completa` ou `parcial`, separando movimentos observados de repetições completas.
- **Sombra na parede:** permite delimitar região do atleta (ROI), filtrando caixas do detector pelo centro antes de chamar RTMPose. Altere ROI somente numa nova inferência; reanálise de keypoints não altera o detector.
- **Resultados antigos:** o Histórico oferece conversão MP4V → H.264 com o botão **Corrigir reprodução deste vídeo (sem executar IA)**. A conversão não recria um esqueleto que nunca tenha sido inferido.

## Atualização segura no Windows

1. Feche o Streamlit.
2. Extraia os arquivos do ZIP na **pasta raiz** da instalação V3, a que contém `src`, `configs` e `iniciar_interface.bat`.
3. Não apague `.venv`, `artifacts`, `data` ou `models`.
4. Execute `atualizar_v4_windows.bat`: instala apenas `imageio-ffmpeg`, preservando `onnxruntime-gpu`, CUDA/cuDNN e os demais componentes instalados.
5. Inicie `iniciar_interface.bat`.
6. No Histórico, converta o vídeo antigo ou clique **Recalcular a análise sem rodar a IA novamente** para regerar anotação/relatórios com as poses existentes.

## Limitações e testes

- A visualização corrigida foi testada com codificação e leitura de H.264, com esqueleto sintético em vídeo de teste e duas passagens sintéticas. Os testes de regressão adicionais cobrem ROI, calibração facial, retornos parciais e conversão de vídeo legado.
- Não foram executados testes reais no Acer Nitro V15 / RTX 3050 / Python 3.14.4 do usuário ou com os seus dois vídeos: os testes aqui disponíveis são Python 3.13 e pose sintética. Não se deve afirmar contagem clinicamente ou cientificamente validada.
- O modelo COCO17 **não** possui ponto de queixo nem detector físico da barra. O IronForge compara uma aproximação da posição do queixo com a linha manual marcada pelo usuário. Isso pode gerar discrepância em movimentos com rotação de cabeça, oclusão ou perspectiva.
- Se o vídeo tiver mais de uma pessoa dentro da região ou o rosto desaparecer durante a passagem, a contagem poderá ser preliminar/inconclusiva. Visualize o vídeo anotado e confira `signals.csv`/`repetitions.csv` antes de usar os dados no TCC.
