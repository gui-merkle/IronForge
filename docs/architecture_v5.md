# Arquitetura V5 — acréscimos à V4 (sem reescrita)

```text
Streamlit V5 (CSS local / .streamlit/config.toml) -- CLI
   |                                                        
   +----> SQLiteRepository [mesmas tabelas V4] <-------------+
   |                  | summaries e history
   v
pipeline/service.py [mantido, novo roteamento push_up]
   |
   +-- inspect_video + sampled_frames [V4]
   +-- RTMPoseONNX (YOLOX+RTMPose/rtmlib, CPU/CUDA) [V4]
   +-- keypoints_raw.jsonl [V4]
   +-- signals/extract.py
   |      +-- agachamento (seleção estável de perna) [V4]
   |      +-- barra fixa (face/queixo proxy) [V4]
   |      +-- flexão (braço estável, cotovelo, ombro, eixo corporal) [V5]
   +-- analyzers/state_machine.py [CycleAnalyzer e BarCrossingAnalyzer V4]
   +-- analyzers/push_up.py [PushUpAnalyzer V5: estados, retorno e erros]
   +-- reporting/output.py: H.264, PNG, CSV, HTML, JSON (V4 + V5)
   +-- artifacts/history.sqlite + pasta/resultado
```

Os objetos `PoseFrame` e `Signal` são contratos entre visão e regras. O
SQLite guarda o JSON completo de cada repetição, sem criar novas colunas ou
migrar o banco. O histórico aponta para o `result.json` de cada execução.
Os callbacks de progresso são originados no processamento real. A interface
não possui algoritmos de pose nem substitutos artificiais para resultados.

**Código atualizado:** `analyzers/push_up.py`, `signals/extract.py`,
`pipeline/service.py`, `config.py`, `domain/models.py`, `reporting/output.py`,
`ui/app.py`, `cli.py`, `persistence/database.py` e testes de V5.
**Algoritmos da V4 não alterados:** `CycleAnalyzer`, `BarCrossingAnalyzer`,
RTMPoseONNX e exportador H.264.
