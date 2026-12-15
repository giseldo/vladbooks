# Módulo 1 — Exercícios de Aprendizado por Reforço para LLMs

## 1. Agente, ambiente, estado, ação e recompensa

Considere dois episódios: num corredor, o agente ocupa uma célula, escolhe esquerda/direita e recebe +1 ao alcançar o terminal direito; um LLM recebe um prompt e prefixo gerado, escolhe o próximo token e um verificador pontua a resposta completa. Associe: A) índice da célula ou prompt+prefixo; B) regra para escolher direção ou distribuição do próximo token; C) movimento/token concreto; D) dinâmica do corredor ou ferramentas externas e restrições de geração; E) recompensa terminal ou pontuação final. Escreva `A-?, B-?, C-?, D-?, E-?`.

**Resposta:** `A-3, B-1, C-5, D-2, E-4`. Estado descreve a situação; política define a regra de escolha; ação é uma escolha concreta; ambiente determina a dinâmica; recompensa avalia a consequência.

## 2. Política não é a ação selecionada

Escolha a afirmação mais correta: (1) $\pi_\theta(a\mid s)$ é a ação, e $a$ sua probabilidade; (2) $\pi_\theta(\cdot\mid s)$ é uma distribuição e $a$ uma amostra dela, cuja consequência recebe recompensa; (3) política e recompensa são a mesma função escalar; (4) política estocástica deve uniformizar as ações.

**Resposta:** 2. A política é a distribuição sobre ações; $a$ é uma seleção concreta, e a recompensa avalia uma consequência.

## 3. Em que sentido exato um LLM é uma política

Associe $s_t$, $a_t$, $\pi_\theta(\cdot\mid s_t)$ e $\theta$ a: pesos do Transformer; prompt mais prefixo gerado; próximo token escolhido; distribuição completa do próximo token. Explique por que essa correspondência não implica que todo LLM pré-treinado tenha sido treinado com RL.

**Resposta:** `A-2, B-3, C-4, D-1`. No nível de tokens, $s_t=(x,y_{<t})$, $a_t=y_t$ e $\pi_\theta=\operatorname{softmax}(z_\theta(s_t))$. Isso descreve uma parametrização probabilística; não afirma como os pesos foram aprendidos.

## 4. Recompensa e retorno

Escolha duas afirmações corretas. Retorno é a soma descontada de recompensas futuras: (1) $r_{t+1}$ pertence a uma transição e $G_t$ agrega recompensas futuras; (2) retorno é sempre a recompensa final; (3) se $\gamma=0$, só conta $r_{t+1}$; (4) se $\gamma=1$, todos os episódios finitos têm o mesmo retorno.

**Resposta:** 1 e 3. $G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2r_{t+3}+\cdots$.

## 5. O que cria o ciclo de feedback em RL online

Escolha a afirmação mais correta: (1) RL não usa descida do gradiente; (2) RL nunca usa demonstrações ou rótulos; (3) na coleta online, a política afeta a distribuição das próximas experiências e a recompensa geralmente não revela os resultados de todas as ações não escolhidas; (4) toda perda escalar é recompensa e todo problema de otimização é RL.

**Resposta:** 3. A política atual participa da criação dos dados seguintes; uma atualização altera ações, estados visitados e resultados observados.

## 6. Etapas distintas de um pipeline de LLM

Associe SFT, DPO em pares fixos, PPO-RLHF e Best-of-N a: maximizar verossimilhança de demonstrações; otimizar perda pareada em relação a uma política de referência; pontuar rollouts recentes com modelo de recompensa e atualizar política/crítico; gerar candidatos e escolher um sem alterar parâmetros.

**Resposta:** SFT → verossimilhança; DPO → perda pareada; PPO-RLHF → rollouts e atualização; Best-of-N → seleção sem treino.

## 7. Escolha o nível de abstração

Indique a representação mais natural: (1) um prompt, uma resposta completa e uma pontuação terminal, sem atribuição de crédito por token; (2) derivação que exige $\log\pi_\theta(y\mid x)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$ e KL por token; (3) agente usa browser, observa parcialmente o estado do site e as chamadas têm durações distintas. Opções: bandit contextual; MDP finito ao nível de tokens; POMDP ou semi-MDP agentivo.

**Resposta:** (1) bandit contextual; (2) MDP finito por token; (3) POMDP ou semi-MDP.

## 8. Por que DPO não é simplesmente RL offline clássico

Escolha duas: (1) DPO usa pares de preferência fixos e é offline no sentido de acesso a dados; (2) necessariamente treina função de valor com backups de Bellman; (3) problema típico de DPO não tem tuplas de transição nem o mesmo erro de extrapolação de RL offline clássico; (4) ocorre apenas na inferência e não atualiza pesos.

**Resposta:** 1 e 3. DPO atualiza parâmetros usando pares de dados fixos, sem necessariamente formar um problema clássico de transições e backups de Bellman.

## 9. O que significa near/on-policy em PPO

Escolha a descrição mais correta: (1) cada amostra é usada uma única vez; (2) um snapshot gera um lote que pode ser reutilizado em várias épocas de minibatches com surrogate de razões de probabilidade clipadas, sem limite rígido às razões reais; a defasagem aceitável faz parte do protocolo; (3) dados podem ser arbitrariamente antigos pois clipping elimina todo viés off-policy; (4) on-policy significa apenas não usar replay buffer.

**Resposta:** 2. O snapshot $\pi_{old}$ coleta rollouts; o lote pode ser reutilizado por algumas épocas, e o protocolo controla a defasagem.

## 10. Recompensas verificáveis e otimização relativa a grupo: regime versus algoritmo

Escolha a correta: (1) RLVR é uma fórmula de clipping e GRPO, um tipo de dataset; (2) RLVR descreve feedback verificável automaticamente e GRPO é uma família de algoritmos que pode usar esse feedback; (3) GRPO não tem baseline por definição; (4) todo RLVR precisa usar GRPO canônico.

**Resposta:** 2. RLVR caracteriza a origem do sinal; GRPO, um modo de atualizar a política.

## 11. Encontre o componente sem treino de política

Um sistema gera 32 respostas de um LLM congelado, pontua-as com verificador baseado em regras e retorna a melhor. Que operação é? Explique o que precisa mudar para existir um loop de treino.

**Resposta:** Best-of-N/seleção durante inferência. Para treino, é necessário atualizar parâmetros usando um objetivo e dados de feedback adequados.

## 12. Dois limites: softmax de temperatura e divergência KL

Escolha duas afirmações corretas: (1) para logits finitos fixos e softmax puro, entropia não diminui com temperatura; (2) isso prova monotonicidade para qualquer combinação de top-p/top-k, penalidades e transformações ocultas de API; (3) KL pode limitar desvio da política de referência, mas não valida modelo de recompensa ou objetivo proxy; (4) KL pequena garante recompensa verdadeira alta.

**Resposta:** 1 e 3. Para $\pi_i(T)\propto e^{z_i/T}$, $dH/dT=\operatorname{Var}_{\pi_T}(z)/T^3\ge0$. Isso vale para softmax puro com logits fixos e não valida o objetivo de recompensa.

## 13. Retorno

Para recompensas `[1,0,0,10]` e $\gamma=0{,}9$, calcule $G_0$.

**Resposta:** $G_0=1+0{,}9^3\cdot10=8{,}29$.

## 14. Onde o parâmetro entra na distribuição de trajetórias

Para MDP finito, dado $p_\theta(\tau)=\rho_0(s_0)\prod_t\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)P_R(r_{t+1}\mid s_t,a_t,s_{t+1})$, identifique o fator dependente de $\theta$ em uma formulação model-free padrão, explique por que atualização muda futuras trajetórias coletadas e declare as hipóteses sobre $P$ e $P_R$.

**Resposta.** O fator dependente é $\pi_\theta(a_t\mid s_t)$. Atualizar a política altera probabilidades de ações e, consequentemente, a distribuição de trajetórias futuras. Assume-se que dinâmica do ambiente $P$ e mecanismo de recompensa $P_R$ não dependem dos parâmetros da política.

## 15. Baseline exato do corredor

No corredor simétrico, inicie em $s=2$, terminais 0 e 4, política aleatória com probabilidade 1/2 por direção, recompensa 1 apenas ao chegar a 4 e limite de 20 ações. Qual é $V_{20}^{\pi}(2)$?

**Resposta:** $1023/2048=0{,}49951171875$. O valor fica próximo de 0,5 por simetria; a pequena diferença decorre da convenção de timeout do episódio finito.

## 16. Probabilidade de uma resposta completa

Uma resposta de três tokens tem probabilidades condicionais 0,5, 0,2 e 0,1. Calcule $\pi_\theta(y\mid x)$, seu logaritmo natural, mostre que é a soma dos logs por token e explique por que uma recompensa final cria atribuição de crédito.

**Resposta.** A probabilidade é $0{,}5\cdot0{,}2\cdot0{,}1=0{,}01$ e seu log é $\ln0{,}01=\ln0{,}5+\ln0{,}2+\ln0{,}1$. Uma recompensa terminal não identifica por si só qual token contribuiu para o resultado.

## 17. Retorno descontado — implementação

Implemente `discounted_return(rewards, gamma)` para sequência finita, não vazia e unidimensional de valores finitos, com $0\le\gamma\le1$, usando recorrência reversa $G_t=r_{t+1}+\gamma G_{t+1}$. Entrada inválida deve gerar `ValueError`. Verifique `[1,0,0,10]` com 0,9 → 8,29; `[1,1,1]` com 1 → 3; `[5,100]` com 0 → 5. Inclua recompensas negativas, um item, 1000 itens, NaN, sequência vazia e gamma inválido.

## 18. Softmax de temperatura numericamente estável — implementação

Implemente `softmax_with_temperature(logits, temperature)`: entrada é vetor não vazio, unidimensional e finito; temperatura finita e positiva; estável para logits perto de 1000; saída finita, não negativa e soma 1; adicionar constante a todos os logits não muda o resultado. Confira `[2,1,0]` e `[1002,1001,1000]` com temperatura 1.

## 19. Entropia da política e curva de temperatura — implementação

Implemente `categorical_entropy(probabilities)` e `policy_entropy(logits, temperature)`. Entropia em nats; convenção $0\ln0=0$; rejeite probabilidades negativas ou soma diferente de 1. Para logits `[2,1,0,-1]`, reproduza a grade do texto em tolerância $10^{-6}$ e confira que entropia não decresce em `np.geomspace(0.1,10,100)`, tolerância $10^{-12}$. Monotonicidade se aplica ao softmax puro.

## 20. Avaliação Monte Carlo do corredor — implementação

Implemente `run_corridor_episode(rng, max_steps=20)` e `estimate_corridor_value(n_episodes, seed=7, max_steps=20)`. Estados 0–4, início 2; ação 0 = esquerda, 1 = direita; amostre com `rng.integers(0,2)`; terminal 0 retorna 0, terminal 4 retorna 1 e timeout retorna 0. Crie um único `np.random.default_rng(seed)` para todo o experimento. Confira as verificações abertas do enunciado e explique por que 0,5 é uma referência intuitiva, enquanto o baseline exato desta execução é $1023/2048$.
