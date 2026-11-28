# Protocolo de validacao cientifica — pendente de coleta real

1. Obter consentimento, camera fixa e enquadramento adequado; nao incluir rostos
   ou dados pessoais desnecessarios no pacote publico.
2. Registrar video, exercicio, vista da camera, quantidade real de repeticoes,
   instante de inicio, extremo e fim, rep e eventos incorretos (anotacao humana).
3. Coletar pelo menos diferentes amplitudes, ritmos e condicoes de luminosidade;
   diferenciar experimentos de agachamento e barra fixa.
4. Rodar `ironforge analyze` com configuracao controlada. Nao alterar criterios
   apos avaliar o conjunto de teste, exceto em uma nova rodada documentada.
5. Comparar contagens por MAE, eventos por precisao/recall/F1 e erros por matriz
   de confusao, com tolerancia temporal descrita em segundos.
6. Separar falhas de captura, de detector, de keypoints, da maquina de estados,
   das regras e da anotacao humana. Publicar limites e exemplos negativos.

**Ainda nao foram coletados videos reais anotados para este pacote.** Ferramenta
formal de importacao de anotacoes, matriz de confusao e relatorio agregado ficam
para a proxima etapa. Nao usar resultados sinteticos como evidencia do TCC.
