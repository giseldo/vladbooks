# Módulo 4 — Gradiente de política, baselines, GAE e PPO

## 1. O que a identidade do log-derivativo realmente oferece

Selecione afirmações corretas para $\nabla_\theta\mathbb E_{X\sim p_\theta}[f(X)]=\mathbb E[f(X)\nabla_\theta\log p_\theta(X)]$: (1) torna amostra discreta diferenciável; (2) permite estimador amostral sem derivar $f$; (3) elimina variância Monte Carlo; (4) permite recompensa não diferenciável se log-probabilidade for diferenciável; (5) vale sem condições de troca entre derivada e soma/integral.

**Resposta:** 2 e 4. A identidade desloca derivada para $\log p_\theta$; não elimina variância nem torna amostragem discreta diferenciável, e exige condições de regularidade. Se $f$ também depender de $\theta$, entra a derivada explícita $\mathbb E[\nabla_\theta f_\theta(X)]$.

## 2. Quando a dinâmica do ambiente desaparece da derivada

Explique se o fator do ambiente some da derivada explícita $\nabla_\theta\log p_\theta(\tau)$: (1) simulador fixo não diferenciável e independente de $\theta$; (2) mesmo parâmetro controla política e transição; (3) modelo de recompensa congelado define recompensa escalar; (4) modelo de mundo diferenciável usado por backpropagation.

**Resposta:** (1) sim, derivada de log-transição é zero; (2) não, surge $\nabla_\theta\log P_\theta(s'\mid s,a)$; (3) sim na derivada explícita, mas score de política é ponderado pela saída do modelo; (4) não para estimador pathwise, pois derivadas de transição entram. O ambiente continua determinando distribuição de trajetórias.

## 3. Causalidade e duas convenções de desconto

Explique por que recompensas anteriores à ação $a_t$ podem ser removidas do multiplicador do score. Compare $G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}$ com o peso $\gamma^tG_t$. Qual derivação produz o fator externo $\gamma^t$ e por que a forma sem ele é correta em outra convenção?

**Resposta.** Condicionado ao histórico anterior a $a_t$, recompensas passadas são fixas, e $C\,\mathbb E_{a_t\sim\pi}[\nabla\log\pi(a_t\mid s_t)]=0$. Se objetivo é literalmente $\mathbb E[\sum_t\gamma^tr_{t+1}]$, reagrupar recompensas dá peso de score $\gamma^tG_t$. Fórmula só com $G_t$ usa frequentemente ocupação descontada ou outra normalização; não é a mesma linha algébrica sem mudar convenção.

## 4. Baselines válidos e inválidos

Com $s$ fixo, classifique como válido direto, inválido sem correção ou válido com escala finita conhecida: subtrair (1) constante 7; (2) $V_\phi(s)$; (3) média de recompensas de respostas independentes ao mesmo prompt, excluindo a atual; (4) $Q_\psi(s,a)$ dependente da ação atual; (5) média do mesmo grupo que inclui recompensa atual.

**Resposta:** 1, 2 e 3 são diretamente válidos; 4 é inválido sem correção; 5 introduz fator conhecido $(G-1)/G$ sob independência condicional, pois a média inclui a recompensa atual.

## 5. Média do grupo versus leave-one-out

Para $G$ respostas independentes condicionadas ao prompt e recompensas $R_i$: por que $\bar R$ não é independente da resposta atual? Qual escala esperada gera $R_i-\bar R$? Por que leave-one-out restaura expectativa correta? Relacione as vantagens e explique caso de recompensas iguais.

**Resposta:** $\bar R$ contém $R_i/G$; escala esperada é $(G-1)/G$. Média das demais respostas é condicionalmente independente de $Y_i$. Algebricamente $R_i-\bar R_{-i}=\frac{G}{G-1}(R_i-\bar R)$. Recompensas iguais produzem zero em ambas, sem sinal de ordenação dentro do grupo.

## 6. Bootstrap e fronteira da recursão GAE

Caso I: limite temporal externo, observação final retornada, depois reset. Caso II: buffer local de rollouts enche, episódio continua, próxima vantagem não está no array. Para cada um, diga se $V(s_{t+1})$ entra no TD residual, se recursão volta ao elemento seguinte e flags `terminated`/`trace_cut`.

**Resposta:** Nos dois casos, bootstrap usa valor da próxima observação porque tarefa não terminou; recursão dentro do array é cortada quando o próximo registro não pertence ao mesmo trecho/cálculo. Flags `terminated=False`, `trace_cut=True`. No caso II, implementação streaming poderia carregar estado de recursão ao concatenar fragmentos.

## 7. Quatro regiões do objetivo PPO clipado

Para $\varepsilon=0{,}2$, complete para $(r,A)=(1{,}4,2),(0{,}6,2),(1{,}4,-2),(0{,}6,-2)$: se clipping muda objetivo e valor $\min(rA,\operatorname{clip}(r)A)$. Explique como `ratio_outside_fraction` pode ser 1 e `active_clip_fraction` 0,5.

| $r$ | $A$ | Muda? | Termo pessimista |
|---:|---:|:---:|---:|
| 1,4 | 2 | sim | 2,4 |
| 0,6 | 2 | não | 1,2 |
| 1,4 | −2 | não | −2,8 |
| 0,6 | −2 | sim | −1,6 |

**Resposta:** Todas as razões saem de [0,8,1,2], portanto fração fora é 1; somente linhas 1 e 4 ativam o mínimo pessimista, fração 0,5.

## 8. RLOO, GRPO e crédito por token

Indique (1) ideia compartilhada por RLOO/GRPO; (2) duas diferenças; (3) por que coeficiente de resposta inteira replicado a todos os tokens dá gradiente válido para recompensa total; (4) por que não resolve atribuição de crédito token-level.

**Resposta:** Ambos usam várias respostas ao mesmo prompt e sinal relativo sem crítico separado. RLOO básico usa média leave-one-out e REINFORCE; GRPO canônico usa razões PPO/clipping, normaliza grupo e geralmente regulariza em relação à referência. Log-probabilidade da sequência soma logs dos tokens, então coeficiente total multiplica gradiente da sequência. Esse coeficiente uniforme não identifica qual escolha local causou a recompensa.

## 9. Gradiente log-softmax

Para logits $z=(1,2,3)$ e ação amostrada índice 2, calcule $\nabla_z\log\pi(a)=e_a-\operatorname{softmax}(z)$ com ao menos seis casas e verifique soma zero.

**Resposta:** Softmax $(0{,}09003057,0{,}24472847,0{,}66524096)$; gradiente $(-0{,}09003057,-0{,}24472847,0{,}33475904)$, soma zero até arredondamento.

## 10. Reward-to-go e desconto externo

Para recompensas $(1,2,3)$ e $\gamma=0{,}5$, calcule vetor $G_t$ e $\gamma^tG_t$ para $t=0,1,2$. Identifique objetivo associado ao segundo.

**Resposta:** $G=(2{,}75,3{,}5,3)$; $\gamma^tG_t=(2{,}75,1{,}75,0{,}75)$. Segundo vetor corresponde ao score direto para objetivo com recompensas descontadas desde o início do episódio.

## 11. Valor do estado e baseline escalar de variância mínima

Logits $(2,0)$ e valores de ação $(1,4)$. Calcule probabilidades, $V^\pi$, norma quadrática de cada score e $b^*=\frac{\sum_a\pi(a)Q(a)\|\nabla\log\pi(a)\|^2}{\sum_a\pi(a)\|\nabla\log\pi(a)\|^2}$. Por que $V^\pi$ difere de $b^*$?

**Resposta:** $\pi\approx(0{,}88079708,0{,}11920292)$ e $V^\pi\approx1{,}35760877$. Normas quadradas: 0,02841867 e 1,55160699. O baseline $b^*\approx3{,}64239123$. Ele pondera ações pela norma do score; ação menos provável tem score muito maior e recebe mais peso que na média de valor.

## 12. Vantagens de grupo

Para $R=(1,3,8,2)$ calcule média, vantagens centradas, baselines leave-one-out, vantagens RLOO, fator proporcional e escala esperada do estimador com média do próprio grupo.

**Resposta:** Média 3,5; centradas $(-2{,}5,-0{,}5,4{,}5,-1{,}5)$. LOO $(13/3,11/3,2,4)$. RLOO $(-10/3,-2/3,6,-2)$, isto é, $4/3$ vezes vantagens centradas. Escala da média que inclui a própria amostra é $(G-1)/G=3/4$.

## 13. GAE em truncamento por limite temporal

Dois registros consecutivos pertencem a episódios distintos: $r=(1,100)$, $V=(2,0)$, $V_{next}=(10,0)$, `terminated=(0,1)`, `episode_end=(1,1)`, $\gamma=0{,}9$, $\lambda=1$. Calcule resíduos TD e vantagens GAE. Por que recompensa 100 não entra na primeira vantagem?

**Resposta:** Primeiro é truncado, não terminal: $\delta_0=1+0{,}9(10)-2=8$. Segundo é terminal: $\delta_1=100$. Como `episode_end[0]=1`, recursão não leva $\delta_1$ ao primeiro: $A=(8,100)$. O 100 pertence a episódio diferente após reset e só é adjacente no armazenamento.

## 14. Termos PPO e diagnóstico KL amostral

Para $r=(1{,}5,0{,}5,1{,}5,0{,}5)$, $A=(2,2,-2,-2)$, $\varepsilon=0{,}2$, calcule $rA$, termos clipados, mínimos pessimistas, objetivo médio, frações fora/ativas e $\hat D=\frac1N\sum_i[(r_i-1)-\log r_i]$.

**Resposta:** $rA=(3,1,-3,-1)$; razões clipadas $(1{,}2,0{,}8,1{,}2,0{,}8)$ dão $(2{,}4,1{,}6,-2{,}4,-1{,}6)$; mínimos $(2{,}4,1,-3,-1{,}6)$; média −0,3. Fora = 1; clipping ativo = 0,5. Diagnóstico $\hat D\approx0{,}143841$.

## 15. Softmax estável e score function — programação

Implemente `stable_softmax(logits)` e `grad_log_softmax(logits, action)`, entrada 1D, estável para `[1000,999]`, gradiente soma zero com tolerância $10^{-12}$ e ação inválida gera `ValueError`.

## 16. Reward-to-go e convenções de desconto — programação

Implemente `reward_to_go(rewards,gamma)` e `discounted_score_weights(rewards,gamma)`, retornando respectivamente $G_t$ e $\gamma^tG_t$. Complexidade $O(T)$ sem loops aninhados; conferir `[1,2,3]`, $\gamma=0{,}5$ → `[2.75,3.5,3.0]`.

## 17. Média, LOO e normalização intra-grupo — programação

Implemente `leave_one_out_baselines`, `group_mean_advantages` e `group_zscore_advantages`. LOO deve rejeitar grupo unitário; recompensas iguais devem gerar vantagens z-score zero, não NaN.

## 18. GAE com máscaras separadas — programação

Implemente recursão reversa `gae_advantages(rewards, values, next_values, terminated, trace_cuts, gamma, gae_lambda)`. `terminated` desativa bootstrap no resíduo TD; `trace_cuts` impede recursão para o próximo registro do array. Esses sinais não são intercambiáveis.

## 19. Termos e diagnósticos PPO clipados — programação

Implemente `ppo_clipped_terms` e `ppo_diagnostics`. Retorne `ratio_outside_fraction`, `active_clip_fraction`, `approx_kl_nonnegative = mean((ratio-1)-log_ratio)` e `mean_log_ratio`; calcule razão a partir de diferenças de log-probabilidade.

## 20. Máscara de resposta, probabilidade de sequência e vantagens por token — programação

Implemente `response_token_mask`, `sequence_log_probability` e `broadcast_sequence_advantages`. Máscara `[batch,T-1]` deve alinhar rótulos `input_ids[:,1:]`, excluir prompt e PAD, incluir primeiro EOS gerado e excluir posições posteriores. Probabilidade da sequência soma log-probabilidades dos tokens mascarados; vantagem de sequência é difundida somente às posições de resposta válidas.
