# IronForge V5 — Correção de barra fixa com cabeça oclusa

Esta atualização **não é o projeto completo**. Foi preparada sobre o pacote
`IronForge_V5_DETECCAO_FLEXAO_CORRIGIDAS_COMPLETO.zip` fornecido anteriormente.

## Instalação segura no Windows

1. Feche o Streamlit e faça uma cópia da sua pasta V5 atual.
2. Extraia o pacote de correção.
3. Copie a pasta `src` do ZIP sobre a pasta `src` de sua V5, confirmando a substituição dos arquivos existentes.
4. A pasta `tests` é opcional: copie-a para manter a suíte automatizada atualizada.
5. **Não substitua** `configs/default.yaml`, `data`, `artifacts`, `models` ou `.venv`.
6. Execute `iniciar_interface.bat` e recarregue a tela no navegador (`Ctrl+F5`).

## Novo comportamento

Na **Nova análise → Barra fixa**, **Histórico → Reanálise** e **Configurações**,
existe a opção **Permitir validação alternativa quando o rosto estiver encoberto**.
Ela aparece ativada inicialmente; pode ser desativada para preservar apenas a
contagem facial original.

O software prioriza a referência facial normalmente. Quando a medição do queixo
fica indisponível durante a subida e há cobertura suficiente dos pontos de
ombro/cotovelo/punho, escolhe **para aquele vídeo inteiro** uma análise
alternativa por ciclo corporal. Essa alternativa exige:

- Ângulo do cotovelo em extensão no começo, registrado de forma real.
- Flexão suficiente para atingir o ângulo superior configurado.
- Elevação dos ombros de pelo menos **3,5% da altura do quadro** (valor
  experimental interno, não distância física em centímetros).
- Retorno dos ombros próximo à altura inicial (tolerância de **3% da altura
  do quadro**) e extensão de cotovelo verificada.
- Histerese de dois quadros, duração plausível e continuidade das medições.
- No modo rigoroso já existente, extensão **bilateral** verificada no início
  e no retorno; keypoint bilateral ausente não confirma extensão.

**Limite metodológico indispensável:** essa modalidade NÃO demonstra que o queixo
passou acima da barra. Em resultado, CSV, JSON, gráfico e relatório HTML,
ela aparece identificada como `ciclo_cotovelo_ombro_sem_confirmacao_do_queixo_2d`.
Os resultados devem ser conferidos visualmente antes de serem apresentados
como execução aprovada. A linha manual da barra permanece visível, mas ela **não
é utilizada como prova** no protocolo sem rosto.

O protocolo antigo pela altura estimada do queixo não foi removido. Os exercícios
agachamento e flexão não foram modificados.

## Ajustes e validação

Para testar com o vídeo mostrado, deixe a alternativa habilitada, mantenha a
altura da barra corretamente marcada e inicie **nova análise**. Uma reanálise
com keypoints salvos também pode usar o novo protocolo se os keypoints de
ombros, cotovelos e punhos já estiverem presentes. Pontos que não foram
inferidos anteriormente não podem ser recuperados sem processar o vídeo de novo.

A regra automática seleciona a alternativa quando a cobertura facial é inferior
a 20%, ou quando há amostras de cotovelos flexionados com rosto ausente no topo
e nenhuma passagem facial comprovada. Em ambos os casos, exige pelo menos
35% dos quadros com medidas corporais observáveis. Isso reduz a chance de
converter pequenas perdas isoladas de rosto em contagens improvisadas.

Para variar o nível de rigor em experimentos, é possível configurar no dicionário
interno de regras (ou YAML, caso deseje futuramente):

- `enable_occluded_head_fallback`: true/false (padrão true quando não informado);
- `occluded_min_shoulder_ascent_fraction`: 0.035;
- `occluded_shoulder_return_tolerance_fraction`: 0.03.

Os dois últimos continuam como parâmetros técnicos internos, não exigem
alterações no YAML para usar a correção.

### Testes

Execute na raiz da V5:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

Foram aprovados **108 testes automatizados** em Linux/Python 3.13.5, incluindo
integração com vídeo sintético, exportação, reanálise, oclusão de rosto,
perda de pontos e regressão dos modos anteriores. **Não foi validado** com o
vídeo real mostrado, Python 3.14.4 nem CUDA/RTX 3050 no Windows.
