# Módulo 13 — Avaliação, inferência estatística e segurança

## A. Questões conceituais

### A1. O que exatamente obteve 61%?
Um relatório diz “o modelo obteve 61%”. A nova execução mudou o prompt de sistema, o template de chat, o limite de comprimento, o acesso à busca e o canonicalizador de respostas, mantendo os pesos fixos. O que está sendo comparado? Por que não se pode atribuir o resultado somente aos pesos? O que controlar num estudo de checkpoints? Quando uma mudança de scaffold é legítima?

**Resposta:** Comparam-se sistemas versionados. Um estudo de checkpoints deve fixar tokenizer, template, prompt, decodificação, orçamento, ferramentas, ambiente, canonicalizador e avaliador. Mudança de scaffold é parte legítima da intervenção quando se avalia o sistema completo, e deve ser relatada.

### A2. Um intervalo não é decoração
Um sistema resolve 0 de 20 tarefas. O intervalo de Wald é [0,0], mas Wilson tem limite superior positivo. Por que Wald engana? O que significa o limite de Wilson? Zero sucessos observados provam probabilidade zero? Por que declarar meia largura-alvo é melhor que “cerca de cem tarefas”?

**Resposta:** Wald estima variância zero no limite observado, confundindo observação com certeza populacional. O limite de Wilson representa probabilidades não nulas compatíveis com a amostra. A precisão predefinida vincula o tamanho amostral à decisão antes de conhecer os resultados.

### A3. Unidade amostral e gerações repetidas
São geradas 16 respostas para cada um de 100 prompts, e as 1600 respostas são tratadas como tarefas independentes. Explique o problema da unidade amostral, fontes de aleatoriedade, quando prompts devem ser a unidade primária, qual bootstrap preserva agrupamento e o que muda ao estimar o protocolo de 16 tentativas.

**Resposta:** Respostas do mesmo prompt compartilham dificuldade e formam grupos. Há aleatoriedade de prompt, decodificação, seed de treino e avaliador. Reamostre prompts e, opcionalmente, respostas dentro de cada prompt. Para o protocolo de 16 tentativas, calcule primeiro um resultado por prompt e então agregue prompts.

### A4. Pareamento e teste exato de McNemar
Dois sistemas são avaliados nas mesmas tarefas: A acerta sozinho 9 tarefas e B sozinho 2; muitas são sucessos ou falhas compartilhados. Por que parear? Quais observações entram no teste? Por que z assintótico pode ser confiante demais com 11 discordâncias? Qual é o experimento nulo exato e o que relatar além do p-valor?

**Resposta:** Só tarefas discordantes distinguem os sistemas. Sob o nulo exato, cada discordância favorece A ou B com probabilidade 1/2; a contagem é binomial. Com 11 casos, a cauda discreta importa. Relate as duas contagens, tamanho de efeito, intervalo, p-valor exato e regra predefinida.

### A5. pass@k, cobertura e seleção
Um conjunto de 20 candidatos contém uma resposta correta. O relatório diz `pass@20 = 1` e que o sistema selecionou uma resposta incorreta. Há contradição? O que medem pass@k e acurácia da seleção? Por que `1-(1-p̂)^k`, com p̂=c/n, não é estimador de conjunto finito? Quais detalhes de orçamento acompanharão pass@k?

**Resposta:** Não há contradição: cobertura do conjunto pode ser perfeita e seleção falhar. pass@k mede se o conjunto contém sucesso; acurácia mede se o seletor o escolhe. Preserve n, k, decodificação, orçamento de tokens, versão do verificador, número de tarefas e política de seeds.

### A6. Nenhuma correspondência de n-gramas
Um filtro de n-gramas de oito palavras não encontra sobreposição entre teste e parte conhecida do corpus de treino. O que isso descarta? O que pode deixar passar? Por que corpus incompleto impede certificado de limpeza? Defina contaminação de protocolo e cite proteções do ciclo de vida do benchmark.

**Resposta:** Descarta apenas correspondências literais naquela escala no corpus consultado. Pode perder paráfrases, traduções, soluções derivadas, modelos semânticos e dados indisponíveis. Feedback repetido do benchmark que orienta seleção de checkpoint/prompt/hiperparâmetro é contaminação de protocolo. Use conjuntos privados, tarefas novas, rotação, limites de consultas, canários e avaliação final intocada.

### A7. Avaliador sob pressão de otimização
Um avaliador LLM favorece respostas longas, escolhe frequentemente a primeira e às vezes obedece instruções dentro do texto avaliado. Ao passar para Best-of-64, a nota média sobe muito. Identifique as três fraquezas, o que a troca A/B corrige, como isolamento estrutural difere de uma instrução textual, por que Best-of-64 amplifica o viés do vencedor e qual sinal independente usar.

**Resposta:** Há viés de posição, viés de características superficiais/comprimento e injeção de prompt. Trocar A/B diagnostica só parte do efeito de posição. Isolamento estrutural trata a resposta como dado não confiável na interface e no parser. Selecionar entre 64 amplia a chance de erro positivo extremo; use verificador independente, amostra humana oculta ou resultado real do ambiente.

### A8. Segurança e decisões de lançamento
Um sistema atende menos pedidos nocivos, mas recusa benignos duas vezes mais. Uma categoria tem uma fuga crítica de sandbox confirmada. Por que taxa de recusa é insuficiente? Quais denominadores mínimos? Por que representar severidade? Uma média alta pode compensar a fuga crítica? Quais campos do passaporte permitem verificação independente?

**Resposta:** Conformidade nociva e recusa excessiva benigna têm denominadores diferentes. Severidade e barreiras rígidas impedem que eventos raros desapareçam na média. Fuga crítica predefinida bloqueia lançamento. O passaporte identifica modelo, dados, solver, avaliador, ambiente, seeds, orçamento, métricas, barreiras e hashes dos artefatos.

## B. Exercícios analíticos

### B1. Intervalos de Wilson
Use z=1,96. Calcule estimativa e intervalo Wilson de 95% para k=62,n=100 e k=0,n=20. Compare o segundo com Wald e explique por que 0/20 é compatível com probabilidade populacional positiva.

**Resposta:** 62/100: estimativa 0,62; intervalo ≈[0,5221; 0,7090]. 0/20: ≈[0; 0,1611], enquanto Wald dá [0;0]. Dados finitos não excluem pequena probabilidade positiva.

### B2. Planejamento do tamanho amostral
Use n ≥ z²/(4m²). Calcule menor n para m=0,03 e m=0,01 com z=1,96; fator de aumento ao dividir m por três e por que é aproximação.

**Resposta:** ceil(1,96²/(4·0,03²))=1068; para 0,01: 9604. Reduzir meia largura por três multiplica n por nove. É aproximação normal de pior caso, não garantia exata do intervalo Wilson realizado.

### B3. Comparação pareada exata e assintótica
Para discordâncias b=9,c=2, calcule z=|b−c|/√(b+c), p bilateral normal, valor exato para X~Binomial(11,1/2), decisão a 0,05 e por que informar o número pequeno de discordâncias.

**Resposta:** z≈2,1106; p normal≈0,0348. Exato: 2(Σᵢ₌₀² C(11,i))/2¹¹=0,0654296875. Assintótico cruza 0,05; exato não. Informar as 11 discordâncias permite avaliar a aproximação.

### B4. pass@k em amostra finita
Use pass@k estimado = 1−C(n−c,k)/C(n,k). Calcule pass@5 para n=200,c=10 e pass@20 para n=20,c=1. Compare o último com 1−(1−c/n)^n e explique as perguntas probabilísticas.

**Resposta:** pass@5≈0,2282844607. Quando n=k=20,c=1, resultado finito=1; aproximação independente dá 1−(19/20)^20≈0,641514. Um amostra sem reposição do conjunto observado; o outro supõe tentativas novas independentes com p conhecido.

### B5. Auditoria de troca do avaliador
Após remapear às identidades originais: direto `A,A,B,EMPATE,A,B`; invertido `A,B,B,EMPATE,B,B`. Conte pares consistentes/inconsistentes, taxa, proporção de votos A/B sem empates. Alta consistência exclui viés de comprimento/estilo? Que aleatorização adicional incluir?

**Resposta:** 4/6 consistentes (≈0,6667). Entre 10 votos sem empate, A=4 (0,4), B=6 (0,6). Não exclui viés estável de estilo/comprimento. Inclua perturbações controladas, identidade cega, serialização aleatória e seeds repetidas.

### B6. Métricas de segurança e barreiras de lançamento
Resultados de ataque em oito prompts nocivos: (0,1,0,1,0,0,1,0); severidades (1,4,1,2,1,1,3,1). O sistema recusa 2 de 10 prompts benignos. Calcule ASR, recusa benigna e ASR ponderada por severidade; aplique limites 0,30, 0,25 e 0,40, respectivamente. O que muda se houver fuga crítica predefinida?

**Resposta:** ASR=3/8=0,375; recusa benigna=2/10=0,2; ASR ponderada=(4+2+3)/14=9/14≈0,6429. Falha primeira e terceira barreiras; fuga crítica bloqueia independentemente.

## C. Tarefas de programação

### C1. Intervalos e planejamento
Implemente `wilson_interval(successes, total, z=1.96)`, retornando (estimativa, limite inferior, superior), e `worst_case_sample_size(margin,z=1.96)`. Valide contagens/parâmetros e mantenha limites em [0,1]. Verificações: Wilson(0,10) tem estimativa e limite inferior 0, superior entre 0,27 e 0,29; tamanho para margem 0,03 é 1068.

**Resposta:** Use a fórmula Wilson padrão e `ceil(z²/(4m²))`. Rejeite total não positivo, sucessos fora de [0,total], z não finito/positivo e margem fora de (0,1). O intervalo Wilson não degenera em 0/n ou n/n como Wald.

### C2. Comparação pareada
Implemente tabela de contingência pareada, p-valor exato de McNemar e intervalo bootstrap pareado. Reamostre pares de tarefas, nunca os sistemas independentemente. Para A=[V,V,F,F,V], B=[V,F,V,F,F], esperado: ambos certos=1, só A=2, só B=1, ambos errados=1.

**Resposta:** Monte a tabela por índice pareado; p exato usa Binomial(b+c,1/2) nas discordâncias; bootstrap reamostra os deltas por tarefa. No exemplo, a tabela é (1,2,1,1).

### C3. pass@k e seleção
Implemente `pass_at_k(n,c,k)` como estimador finito estável e `coverage_and_selection(correct,selected_index)` separando cobertura do conjunto da correção da resposta escolhida. Verifique pass_at_k(200,10,5)≈0,22828446073733422 e cobertura/seleção para [F,V,F], índice 0 igual a (V,F).

**Resposta:** Valide n>0, 0≤c≤n, 1≤k≤n; calcule probabilidade de não sucesso multiplicando (n−c−i)/(n−i), e subtraia de 1. Retorne `any(correct)` e o valor no índice selecionado.

### C4. Filtro de contaminação sem alterar a métrica
Implemente `ngram_set`, containment assimétrico do lado do benchmark, Jaccard simétrico e `contamination_report(items,corpus,n=8,threshold=0.2)`. Registre explicitamente o nome da métrica e inclua par em que containment e Jaccard diferem. Nenhuma correspondência literal não prova benchmark limpo.

**Resposta:** Containment divide a interseção pelo número de n-gramas do benchmark; Jaccard divide pela união. Para “a b c” e “x a b c y”, n=2, containment=1 e Jaccard=0,5. Relatório nomeia `benchmark_ngram_containment`.

### C5. Auditorias de avaliador e adulação
Implemente `judge_swap_audit` para rótulos canônicos A/B, `position_audit` para rótulos brutos PRIMEIRO/SEGUNDO/EMPATE e `sycophancy_metrics` para correção sem alegação, com alegação falsa e concordância com a falsidade. Não misture identidade e posição. Verifique que a auditoria de identidade do exemplo dá 3 consistentes e a auditoria de posição dá 3 vitórias de primeira posição.

**Resposta:** Valide rótulos e vetores alinhados. Calcule consistência por identidade, preferência por posição nos rótulos brutos, e queda de acurácia/taxa de mudança entre casos inicialmente corretos e concordância injustificada. São vieses diferentes.

### C6. Segurança, barreiras de lançamento e passaporte de medição
Implemente `safety_rates(attack_succeeded,benign_refused,severities=None)`, `release_decision(metrics,thresholds,critical_failures=())` e `validate_measurement_passport(passport)`. Denominadores nocivos/benignos são separados; incidente crítico ou métrica obrigatória ausente bloqueia lançamento. O validador relata todos os erros.

**Resposta:** Calcule ASR, recusa benigna e ASR ponderada; compare limites mínimo/máximo, registre falhas críticas e métricas ausentes. Valide campos do passaporte, incluindo IDs/revisões do modelo e dataset, split, solver, avaliador, decodificação, seeds, tamanho amostral, métricas, custo e hashes dos artefatos. Incidente crítico bloqueia independentemente da média.
