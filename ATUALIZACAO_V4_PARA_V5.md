# Atualizar a V4 para a V5 no Windows — preservar dados

**Primeiro feche o Streamlit** e, se possível, crie um backup externo da pasta
V4. Não execute a instalação limpa sobre a V4 em funcionamento.

## Procedimento recomendado (sem sobrescrever manualmente)

1. Deixe sua V4 intacta, por exemplo em `C:\IronForge\IronForge_3.14.4`.
   Os dados existentes devem continuar dentro dela.
2. Extraia `IronForge_V5_COMPLETO.zip` em uma **outra** pasta, por exemplo
   `C:\IronForge_V5`. Entre na subpasta `IronForge_3.14.4` extraída da V5.
3. Na pasta da V5, execute no Prompt:

   ```bat
   atualizar_v5_sobre_v4.bat "C:\IronForge\IronForge_3.14.4"
   ```

4. O script cria `backups\v4_antes_v5_AAAAMMDD_HHMMSS` **dentro da V4**,
   contendo cópias dos arquivos de código e configuração anteriores.
5. O script copia o código V5 e mescla `configs\default.yaml`: mantém
   parâmetros V4 personalizados e acrescenta `analysis.push_up`.
6. As pastas `.venv`, `artifacts`, `data` e `models` não são sobrescritas,
   esvaziadas ou movidas. O banco `artifacts\history.sqlite` e os vídeos
   anteriores permanecem nos mesmos caminhos absolutos.
7. Entre na pasta V4 atualizada e abra `iniciar_interface.bat`. Sua V4 foi
   convertida em V5; a extração separada da V5 pode ser guardada como backup.

**Importante:** execute o atualizador apontando para a **pasta raiz da V4**,
aquela que contém `src`, `configs`, `.venv` e `iniciar_interface.bat`.

## Se houver falha

- Se `pip install --no-deps -e` falhar após copiar, os arquivos podem estar
  corretos. Rode manualmente no diretório atualizado:

  ```bat
  .venv\Scripts\python.exe -m pip install -e .
  .venv\Scripts\python.exe -m ironforge.cli doctor
  .venv\Scripts\python.exe -m pytest -q
  ```

- Caso precise desfazer, feche o programa e recupere `src`, `docs`, `tests`,
  `pyproject.toml` e `configs/default.yaml` a partir da pasta `backups`.
  Restaure manualmente os arquivos do backup na raiz antes de abrir a V4.
- Não apague a pasta de backup, nem `.venv`, nem `data`, nem `artifacts`.
- Se o ambiente antigo não possuir PyYAML, a migração não será iniciada;
  instale PyYAML no .venv ou utilize uma instalação limpa separada.

## Verificação pós-atualização

1. O dashboard deve mostrar todas as análises anteriores.
2. Abra um relatório V4: o vídeo anotado deverá tocar (ou oferecer conversão).
3. Confira o terceiro cartão **Flexão de braços** em Nova análise.
4. Rode uma flexão real filmada de perfil; verifique os pontos corporais,
   amplitude, número de completas, parciais e inconclusivas no player.
5. Selecione **Histórico → Reanalisar** em uma flexão e mude a amplitude mínima.
   Uma nova linha deve ser criada no histórico, sem substituir a análise anterior.
6. Refaça um teste de agachamento e barra fixa para verificar a ausência de
   regressões no seu conjunto de vídeos já conhecido.
7. Para CUDA, execute `doctor --device cuda` e faça teste de inferência real;
   a presença do provedor CUDA por si só não é evidência de funcionamento.

A base entregue é testada em Linux/Python 3.13.5 com dados sintéticos.
A execução Windows/Python 3.14.4/RTX 3050 precisa ser verificada localmente.
