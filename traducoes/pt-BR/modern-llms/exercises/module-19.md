# Módulo 19 — Exercícios

## E1. Discriminação e comparação pareada

Planeje $N=500$ tarefas por sistema, supondo probabilidades de sucesso 0,955 e 0,950. Calcule erro padrão aproximado e $z$ sob aproximação de taxas independentes. Depois, use uma tabela pareada de 200 itens: 150 corretos em ambos, 20 apenas A, 10 apenas B e 20 errados em ambos. Calcule o valor exato bilateral de McNemar.

**Solução.** Sob aproximação de taxas independentes,

$$SE=\sqrt{\frac{0{,}955(1-0{,}955)}{500}+\frac{0{,}950(1-0{,}950)}{500}}=0{,}013452,$$

$$z=\frac{0{,}955-0{,}950}{SE}=0{,}3717.$$

A diferença suposta de 0,005 é muito menor que a meia-largura planejada $1{,}96SE$; essas configurações não prometem discriminação fina. Intervalo observado exige resultados reais. Na tabela pareada, acurácias são 0,85 e 0,80, mas McNemar usa apenas os 30 resultados discordantes. Sob a hipótese nula, contagem A-only é $\operatorname{Bin}(30,0{,}5)$; o valor bilateral exato é $2P[X\le10]\approx0{,}09874$. O pareamento preserva informação perdida nas duas taxas agregadas.

## E2. `pass@k` em amostra finita

Para $n=20$, $c=4$, calcule `pass@1`, `pass@5` e `pass@10` não enviesados e compare com a fórmula plug-in.

**Solução.** Entre os $n$ programas gerados, $c$ estão corretos. A probabilidade de um subconjunto de tamanho $k$ não conter nenhum correto é $\binom{n-c}{k}/\binom nk$, portanto

$$\widehat{pass@k}=1-\frac{\binom{n-c}{k}}{\binom nk}.$$

Para $n=20,c=4$, os valores são 0,2000; 0,718266; e 0,956656 para $k=1,5,10$. A aproximação plug-in $1-(1-c/n)^k$ dá 0,2000; 0,672320; e 0,892626. Substituir a proporção observada ruidosa em uma função não linear introduz viés. O estimador combinatório é não enviesado sob amostras independentes de uma política fixa. A elevação de uma para dez amostras mede potencial de candidatos com seletor, não a confiabilidade de uma única chamada em produção.

## E3. Juiz, contexto de trabalho e tamanho do conjunto-ouro

Um juiz dá 650 vitórias a A em 1.000 quando A aparece primeiro e 350 depois da troca de posições. Calcule a taxa média de A. Para $0{,}95-0{,}35\sin^2(\pi x)$, calcule acurácia média e fração acima de 0,9. Por fim, planeje um conjunto-ouro para $p=0{,}8$ e meia-largura de três pontos percentuais.

**Solução.** A média de A nas duas ordens é $(650/1000+350/1000)/2=0{,}5$; fixar a primeira posição mostraria 0,65 contra 0,35, criando diferença falsa de 30 pontos.

Para $a(x)=0{,}95-0{,}35\sin^2(\pi x)$, a acurácia média em $[0,1]$ é $0{,}95-0{,}35/2=0{,}775$. A condição $a(x)\ge0{,}9$ equivale a $\sin^2(\pi x)\le1/7$; a fração nas duas extremidades é $\frac2\pi\arcsin(1/\sqrt7)=0{,}246752$.

A aproximação normal de planejamento dá $n\approx1{,}96^2\cdot0{,}8\cdot0{,}2/0{,}03^2=682{,}95$, arredondando para cima: **683**. O intervalo final deve usar um método como Wilson; a fórmula estima o tamanho necessário.

O notebook de projeto guarda saídas de duas regras em 200 pedidos fictícios de reembolso: A ignora integridade da embalagem; B erra o limite de 30 dias. A passa no conjunto comum e falha em exceções críticas; B passa nas exceções e erra quatro casos comuns. A suíte de trajetória repete gravações no ledger e inspeciona o estado final. Nenhum sistema passa todos os critérios pré-registrados. São regras didáticas determinísticas, não resultados de LLM nem tráfego real de clientes.

Neste experimento, A acerta 200/200 casos comuns e B, 196/200. A diferença é 0,02; bootstrap percentil pareado com 5.000 reamostragens dá [0,005, 0,04], enquanto McNemar exato dá $p=0{,}125$. Há apenas quatro discordâncias, todas na mesma direção. O bootstrap empírico não cria sucesso de B que não esteja nos dados e pode dar intervalo excessivamente confiante próximo a essa fronteira. Não declare vitória só com esse intervalo; templates fictícios repetidos tampouco evidenciam generalização a clientes.

## E4. [Projeto]

Monte um harness de avaliação executado uma vez para 200–500 itens. Versione prompts e modelos, preserve previsões brutas, latência e custo, compare dois sistemas em pares e acrescente intervalo bootstrap e análise de McNemar.

**Orientação.** A demonstração do notebook de projeto do módulo 19, seção “Demo 1”, é um ponto inicial. Fixe previamente consultas, métrica primária e regra de pareamento.

## E5. [Projeto]

Crie três suítes complementares para uma aplicação: tráfego normal, casos críticos raros e uma trajetória de ferramenta baseada em ambiente. Pré-registre métrica primária e regressão aceitável; observe se o modelo preferido muda entre as três visões.

**Orientação.** A demonstração na seção “Demo 2” usa exemplos sintéticos. Declare cobertura e risco de cada suíte; diferenças nas prioridades podem justificar preferências distintas entre os recortes.
