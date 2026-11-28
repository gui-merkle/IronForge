# Arquitetura do IronForge — entrega 0.1

```text
Streamlit / CLI
       |
       v
PipelineService -----> SQLite
       |
       +-- VideoReader (metadados, hash, amostragem por tempo)
       |
       +-- Detector YOLOX (um participante) --> RTMPose-s COCO17 (ONNX/rtmlib)
       |                                         |
       |                                         +--> PoseFrame, JSONL bruto
       +-- Geometria 2D + confianca + mediana curta
       |    |
       |    +--> Signal --> CycleAnalyzer, histerese --> Repetition, DetectedError
       +-- Relatorio JSON, CSV, HTML, PNG, evidencias, MP4
```

O nucleo `src/ironforge/pipeline` nao importa Streamlit. `PoseEstimator` e
um contrato; no fluxo de producao so ha inferencia real. Um fake pode ser injetado
nos testes, identificado e restrito a `tests/`.

## Motivo para ONNX

A cadeia PyTorch/MMEngine/MMCV/MMPose possui dependencias de extensoes compiladas
com matriz propria e nao esta validada para Python 3.14.4 neste ambiente.
O IronForge usa os pesos **RTMPose oficiais, exportados a ONNX**, por meio da
rtmlib e ONNX Runtime. Essa adaptacao mantem o RTMPose real, embora NAO esteja
executando os pacotes python `mmpose`/`mmcv` diretamente. O detector por YOLOX
faz parte do par pretreinado RTMPose da rtmlib; e requerido para recusar frames
sem nenhuma pessoa ou com varias pessoas. Nao ha YOLO para estimar pose.

## Limitacoes tecnicas

- Os checkpoints sao baixados automaticamente na primeira inferencia. A origem
  fica registrada em `result.json`; hash do checkpoint em cache nao e coletado
  nesta versao e precisa ser adicionado para auditoria completa.
- O suporte inicial oferece CPU. CUDA depende de um ambiente com `onnxruntime-gpu`
  compatível, runtime CUDA instalado e validacao real por hardware.
- A taxa variavel (VFR) usa `CAP_PROP_POS_MSEC` quando disponivel; recomendam-se
  arquivos constantes (CFR) para evidencias e preservacao temporal exata.
- O MP4 usa `mp4v`; reproducao HTML5 no navegador pode exigir transcodificacao
  H.264 com ffmpeg. O original nao e alterado.
- A mediana causal tem defasagem. Nao interpola dados perdidos.
- Erros de baixa qualidade podem gerar estado `review` e contagem nao validada.
- Banco salva sessoes, repeticoes e erros. Migracoes versionadas de schema,
  auditoria de modelos por hashes, barra e camera nao estao implementadas.
