# IronForge V3 — conserto do contador de barra fixa

## O defeito real da V2

O modo antigo so criava `Repetition` quando reconhecia a fase de
retorno angular do cotovelo. `top_angle` era usado em `_complete`, ou seja,
na classificacao de um ciclo **ja** detectado; por isso nao era efetivo para
contar subidas cujo retorno nao atingiu o limiar esperado.

## Correcao

1. `BarCrossingAnalyzer` independente do contador de agachamento.
2. A linha horizontal da barra e marcada manualmente na interface e aparece
   em preview, no MP4 e nos frames de evidencia.
3. Estimativa facial 2D explicita (nariz + olhos/orelhas), sem inventar
   keypoints que COCO17 nao possui.
4. Nova subida registrada no CRUZAMENTO; nao exige ciclo angular completo.
5. Rearme apos voltar abaixo da linha, com histerese e duas amostras;
   passagem conta com uma amostra clara por padrao, ajustavel para 2 ou 3.
6. `Historia > Recalcular` aceita a linha da barra e reusa os keypoints antigos.
7. Grafico passa a exibir a altura do queixo estimado relativa a barra;
   relatorio e interface chamam o evento de **passagem**.
8. Linha, margens e confianca chegam ao analisador: testes cobrem contagem
   com 2 subidas, anti-duplicacao, alteracao de linha e reanalise.

## Instalacao na versao anterior

Feche a interface, faca backup de `configs/default.yaml` se o personalizou,
e extraia o ZIP de atualizacao sobre a pasta que contem `src`, `configs` e
`iniciar_interface.bat`. Preserve `.venv`, `data` e `artifacts`. Inicie com
`iniciar_interface.bat`. Nao precisa reinstalar dependencias para esta etapa.

## Limitacoes verificadas

Testes automatizados com sinais e video sinteticos de teste. O ambiente desta
entrega nao inclui Python 3.14.4, GPU RTX 3050 nem os videos reais do usuario.
A qualidade da estimativa facial e a precisao da contagem precisam ser
verificadas visualmente no notebook com videos reais.

Consulte `docs/contagem_barra_v3.md` para detalhes e comandos CLI.
