# Módulo 3 — Bandits, arrependimento e avaliação offline

## 1. Bandit ou problema sequencial?

Escolha bandit comum, contextual ou MDP: (1) serviço escolhe modelo entre três por solicitação independente, conhece atributos e recebe um score após resposta; escolha não afeta solicitações futuras; (2) agente abre páginas web, extrai dados e escolhe próximo link; (3) dois banners fixos são alternados para público idêntico e só se observa clique no banner exibido; (4) sistema de diálogo escolhe fala, usuário responde e muda o rumo da conversa. Em cada caso, indique uma hipótese que poderia falhar.

**Resposta:** (1) bandit contextual; (2) MDP; (3) bandit comum; (4) MDP. Podem falhar independência/estacionariedade das solicitações, estado suficiente e observabilidade na navegação, equivalência dos públicos entre banners ou uma representação markoviana da conversa.

## 2. O que mede arrependimento

Escolha três: (1) pseudo-arrependimento pode ser calculado sem conhecer médias verdadeiras; (2) $R_T=\sum_a\Delta_a\mathbb E[N_a(T)]$ mostra que ação de gap pequeno pode ser selecionada mais vezes a custo imediato menor; (3) arrependimento sublinear significa $R_T/T\to0$; (4) arrependimento logarítmico garante superar todo algoritmo em cada horizonte finito; (5) recompensa cumulativa realizada segue aleatória mesmo com sequência fixa de ações sob recompensas ruidosas.

**Resposta:** 2, 3 e 5. Pseudo-arrependimento usa médias do ambiente e contagens esperadas; não precisa do ruído realizado. Sublinearidade é uma afirmação assintótica sobre arrependimento médio por rodada.

## 3. Epsilon constante e inicialização otimista

Escolha as duas afirmações mais corretas: (1) com $\varepsilon>0$ fixo, ε-greedy continua escolhendo subótimos com frequência positiva; (2) inicialização otimista garante arrependimento logarítmico em qualquer ambiente não estacionário; (3) passo constante pode ajudar sob deriva de recompensa ao reduzir peso de observações antigas; (4) ganância pura causa arrependimento linear em toda execução; (5) qualquer agenda decrescente $\varepsilon_t$ dá arrependimento ótimo.

**Resposta:** 1 e 3. As demais são garantias universais falsas; exploração precisa ser calibrada ao regime e às hipóteses.

## 4. Escopo da garantia clássica UCB

UCB1 é aplicado a bandit estacionário. Escolha três condições/qualificações: (1) recompensas limitadas, usualmente $[0,1]$; (2) médias permanecem constantes; (3) limite logarítmico independe dos gaps $\Delta_a$; (4) arrependimento finito pode ser relevante quando ações são quase iguais; (5) qualquer score de incerteza neural é automaticamente limite UCB; (6) conjunto de ações pode mudar arbitrariamente sem alterar a prova.

**Resposta:** 1, 2 e 4. A forma refinada de UCB1 depende dos gaps; incerteza neural exige justificação própria.

## 5. O que faz Thompson sampling

Uma ação Bernoulli tem prior $\operatorname{Beta}(1,1)$ e observou 8 sucessos e 2 falhas. Escolha três afirmações: (1) posterior $\operatorname{Beta}(9,3)$; (2) sempre escolhe a maior média posterior sem aleatoriedade; (3) amostra uma média plausível para cada ação a cada rodada; (4) ação pouco observada pode ser escolhida por posterior ampla; (5) data de 1933 prova garantia moderna de arrependimento logarítmico.

**Resposta:** 1, 3 e 4. A posterior é proporcional à evidência e amostragem posterior induz exploração; a data histórica não estabelece teorema de garantia.

## 6. LLM como bandit contextual

Escolha três afirmações: (1) prompt como contexto, resposta completa como ação e score escalar terminal definem abstração de bandit contextual; (2) isso implica que tokens deixam de ser ações sequenciais; (3) agente de ferramenta multi-turno precisa de estado com consequências de ações anteriores; (4) escolher modelo para solicitações independentes pode ser bandit contextual; (5) todo Best-of-N é bandit multi-armado.

**Resposta:** 1, 3 e 4. A primeira é uma abstração externa; internamente os tokens continuam sequenciais. Best-of-N sem aprendizado online não é automaticamente bandit.

## 7. Sobreposição na avaliação por logs

IPS avalia política-alvo $\pi$ com logs da política de comportamento $\mu$. SNIPS é IPS auto-normalizado; DR combina previsão de recompensa e pesos de propensão. Escolha três: (1) se $\pi(a\mid x)>0$, exige-se $\mu(a\mid x)>0$; (2) propensões pequenas podem gerar pesos grandes e alta variância; (3) se probabilidades de comportamento não foram registradas, sempre se reconstroem exatamente; (4) SNIPS geralmente é enviesado; (5) DR cria recompensa observada para ações não escolhidas.

**Resposta:** 1, 2 e 4. DR não observa contrafactuais; usa um modelo de recompensa junto com correção por propensão.

## 8. Temperatura, Best-of-N e entropia

Item 6 refere-se a GRPO. Escolha quatro: (1) temperatura maior em softmax puro com logits fixos achata distribuição; (2) amostrar temperatura de LLM congelado atualiza política pela recompensa automaticamente; (3) com candidatos independentes de sucesso $p$, $1-(1-p)^N$ é chance de ao menos um sucesso; (4) estimador pass@$k$ finito é $1-\binom{n-c}{k}/\binom nk$; (5) entropia menor sempre indica política pior; (6) recompensas iguais no grupo GRPO dão sinal relativo zero após subtrair média.

**Resposta:** 1, 3, 4 e 6. Temperatura isolada não treina pesos e entropia não é uma métrica universal de qualidade.

## 9. Média incremental

Uma ação foi selecionada quatro vezes; estimativa atual $Q_4=0{,}35$. A quinta recompensa é 1. Calcule $Q_5$, soma das quatro primeiras recompensas e média direta das cinco.

**Resposta:** $Q_5=Q_4+(1-Q_4)/5=0{,}48$. Soma anterior $4(0{,}35)=1{,}4$; soma total 2,4 e média $2{,}4/5=0{,}48$.

## 10. Decomposição do arrependimento

Médias de três ações: $\mu=(0{,}2,0{,}5,0{,}7)$; em $T=100$, contagens esperadas $(10,30,60)$. Calcule $\mu^*$, gaps e arrependimento esperado. E se dez seleções da ação 2 virarem dez seleções da ação 3?

**Resposta:** $\mu^*=0{,}7$, gaps $(0{,}5,0{,}2,0)$. Arrependimento $10(0{,}5)+30(0{,}2)=11$. A troca remove custo $10(0{,}2)$, ficando 9.

## 11. Um índice UCB1

Na rodada $t=101$, $\hat\mu_1=0{,}55,N_1=80$ e $\hat\mu_2=0{,}48,N_2=20$. Para $I_a=\hat\mu_a+\sqrt{2\log t/N_a}$, calcule ambos com três casas e indique ação. Por que média amostral menor pode vencer?

**Resposta.** $I_1\approx0{,}891$; $I_2\approx0{,}959$. UCB escolhe ação 2 devido ao termo de incerteza maior, associado a menos observações.

## 12. Posterior Beta

Duas ações Bernoulli têm priors Beta(1,1). Ação 1: 12 sucessos, 8 falhas; ação 2: 3 sucessos, 1 falha. Escreva posteriores e médias; indique maior média e por que Thompson ainda pode escolher a outra.

**Resposta:** Ação 1: Beta(13,9), média $13/22\approx0{,}5909$. Ação 2: Beta(4,2), média $4/6\approx0{,}6667$, maior. Uma amostra da posterior da ação 1 pode superar a da ação 2, portanto Thompson sampling pode selecioná-la.

## 13. IPS, SNIPS e DR em três linhas

Use a tabela do enunciado: recompensas `(1,0,1)`, propensões de comportamento `(0.50,0.25,0.80)`, probabilidades-alvo `(1.00,0.50,0.40)`, previsões escolhidas `(0.60,0.30,0.70)` e previsões-alvo `(0.70,0.40,0.65)`. Calcule pesos, IPS, SNIPS, DR e indique a linha de maior risco de variância.

**Resposta:** Pesos $(2,2,0{,}5)$. IPS $=(2+0+0{,}5)/3=0{,}8333$. SNIPS $=2{,}5/4{,}5=0{,}5556$. DR $=\frac13\sum_i[\hat r_\pi(x_i)+w_i(r_i-\hat r(x_i,a_i))]=0{,}7$. Linha 1 tem maior peso 2; probabilidades pequenas no comportamento amplificam contribuição e variância.

## 14. Política regularizada por entropia, Best-of-N e pass@$k$

Scores $q=(0,1)$, temperatura $\tau=0{,}5$. Calcule $\pi^*(a)\propto e^{q(a)/\tau}$. Para sucesso independente $p=0{,}2$, encontre chance de ao menos um sucesso com $N=5$ e menor $N$ que alcança 0,9. Para $n=10,c=2,k=3$, calcule pass@$k$. Explique por que as duas últimas quantidades são objetos distintos.

**Resposta:** Probabilidades $(1/(1+e^2),e^2/(1+e^2))\approx(0{,}1192,0{,}8808)$. Best-of-5: $1-0{,}8^5=0{,}67232$; menor $N$ para 0,9 satisfaz $0{,}8^N\le0{,}1$, logo $N=11$. pass@$3=1-\binom83/\binom{10}3=0{,}5333$. Best-of-N é probabilidade populacional sob amostras independentes; pass@$k$ estima sucesso em subconjunto sem reposição de candidatos observados.

## 15. Curva de pseudo-arrependimento — programação

Implemente `pseudo_regret_curve(means, actions)`: médias em vetor 1D, ações em vetor inteiro 1D, índice inválido gera `ValueError`, resultado float do mesmo comprimento. Para médias `[0.2,0.5,0.7]` e ações `[0,2,1]`, esperado `[0.5,0.5,0.7]`.

## 16. Bandit Bernoulli ε-greedy — programação

Implemente `run_epsilon_greedy(probabilities,horizon,epsilon,seed)`, retornando arrays de ações e recompensas. Recompensa usa `rng.random() < probabilities[action]`; empates gulosos são aleatórios e uniformes; atualize médias amostrais; use `np.random.default_rng(seed)` e decida explorar antes de amostrar recompensa. Compare $\varepsilon=0,0{,}05,0{,}2$ em ao menos 100 execuções independentes e reporte pseudo-arrependimento médio, não conclusão de uma única semente.

## 17. UCB1 — programação

Implemente UCB1 para recompensas em $[0,1]$: nas primeiras $K$ rodadas selecione ações 0…K−1; depois use $\hat\mu_a+\sqrt{2\log t/N_a}$; atualize médias incrementalmente; retorne ações e recompensas. Confira que toda ação foi selecionada e o pseudo-arrependimento acumulado não decresce.

## 18. Thompson sampling — programação

Implemente Thompson Beta–Bernoulli com prior configurável: incremente alpha após sucesso e beta após falha; retorne ações, recompensas e parâmetros finais. Compare com UCB1 em várias instâncias, inclusive médias próximas. Separe observações empíricas de garantias gerais.

## 19. IPS, SNIPS e estimativa duplamente robusta — programação

Implemente `ips_value`, `snips_value` e `doubly_robust_value`. `predictions_target[i]` já é $\sum_a\pi(a\mid x_i)\hat r(x_i,a)$. Propensões de comportamento não positivas devem gerar `ValueError`. Faça um experimento reduzindo uma propensão de 0,5 para 0,01 e mostre o aumento do peso IPS.

## 20. Entropia, Best-of-N e pass@$k$ — programação

Implemente `stable_softmax`, `categorical_entropy`, `best_of_n_success` e `pass_at_k`. Softmax deve ser estável para logits grandes; entropia em nats com $0\log0=0$; Best-of-N deve usar `log1p`/`expm1` estáveis para $p$ pequeno e $N$ grande; pass@$k$ deve usar $1-\binom{n-c}{k}/\binom nk$ ou produto estável; entradas inválidas geram `ValueError`. Verifique crescimento da entropia para temperaturas 0,5, 1 e 2 com logits fixos, sem inferir automaticamente qualidade da política.
