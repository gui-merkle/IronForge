# IronForge 0.2.0 — análise e relatórios

### Principais mudanças

1. Contagem experimental de movimentos de flexão/retorno com classificação de **repetições completas**, **parciais** e **tentativas inconclusivas**. Termo "ciclos" retirado da interface/relatório.
2. Agachamento: lado estável para joelho/quadril/tornozelo; duração da descida/subida; amplitude angular; profundidade angular; inclinação do tronco e evidências.
3. Barra fixa: duração da subida/descida; cotovelos bilaterais; assimetria quando visível; amplitude; deslocamento horizontal do centro dos ombros em porcentagem da largura do vídeo.
4. Lacunas pequenas interpoladas e **marcadas**, mantendo medidas brutas e fração real de frames confiáveis independente de interpolação.
5. Avisos de motivos para zero: insuficiência de extensão/flexão observada, baixa variação angular, qualidade ruim, oclusões e detecção múltipla.
6. Em excesso de pessoas detectadas (inclusive falsos positivos de sombra), a execução é marcada para revisão, sem afirmar contagem validada, e produz relatório.
7. Histórico e UI mostram métricas de fácil interpretação, gráficos, vídeos e CSV/JSON. Relatório HTML inclui tempos, amplitude, evidência e parâmetros.
8. **Reanálise sem inferência** via Histórico ou CLI `reanalyze`: reutiliza keypoints brutos, refaz medidas/contagens e gera outro relatório com novo identificador sem sobrescrever o anterior.
9. Configuráveis os parâmetros de início, flexão, excursão mínima, retorno e confiança das articulações.

### Arquivos principais modificados

- `src/ironforge/analyzers/state_machine.py`
- `src/ironforge/signals/extract.py`
- `src/ironforge/pipeline/service.py`
- `src/ironforge/reporting/output.py`
- `src/ironforge/ui/app.py`
- `src/ironforge/cli.py`
- `src/ironforge/domain/models.py`
- `src/ironforge/config.py`
- `configs/default.yaml`
- `tests/test_analysis_improvements.py` (adicionado)
- `docs/movimentos_e_contagem.md` (adicionado)

### Evidências e ressalvas

- 25 testes automatizados aprovados no ambiente de desenvolvimento **Python 3.13.5**, incluindo testes com estimador falso isolado **apenas para testar a lógica e o pipeline**. Não constituem validação de desempenho da IA.
- `compileall` e CLI `--help` executaram sem erros.
- Este ambiente não fornece Python 3.14.4, GPU RTX 3050, seus vídeos ou modelos ONNX já baixados. **Compatibilidade e exatidão em vídeos reais ainda exigem testes no notebook de destino.**
- Sem vídeos reais autorizados de referência, não há métricas de acurácia, F1 ou parâmetros biomecânicos cientificamente calibrados. Não é ferramenta diagnóstica.
- `ruff` não estava instalado neste ambiente; não há alegação de lint aprovado.

### Atualização segura

Feche a interface, extraia sobre a mesma pasta do projeto preservando `.venv`, `artifacts` e `data`, e abra `iniciar_interface.bat`. O pacote completo traz tudo; o pacote de atualização contém apenas os arquivos que mudaram. Não precisa reinstalar CUDA ou Python.
