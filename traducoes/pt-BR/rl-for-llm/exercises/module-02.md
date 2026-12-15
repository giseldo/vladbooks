# Módulo 2 — Estados, valores e alvos de aprendizado

## 1. Estado, observação e dinâmica oculta

Classifique cada caso como **A**, observação já suficiente para ser estado de Markov, ou **B**, observação incompleta e modelo parcialmente observável mais natural:

1. Só a posição de uma bola é visível; velocidade está oculta e há inércia.
2. Uma posição de xadrez inclui lado a jogar, direitos de roque e status en passant.
3. Geração autorregressiva pura expõe prompt e prefixo completo; a transição apenas acrescenta o token escolhido.
4. Um agente vê apenas as duas últimas mensagens. Uma mensagem antiga de ferramenta identificava o arquivo aberto, mas saiu do contexto, e a resposta depende desse arquivo.

Escreva `1-?, 2-?, 3-?, 4-?`. Explique por que “estado é histórico comprimido” é uma construção útil, mas não definição universal do estado do ambiente.

**Resposta:** `1-B, 2-A, 3-A, 4-B`. Posições iguais com velocidades diferentes geram distribuições distintas para a próxima posição; a posição de xadrez listada contém o estado relevante; prefixo mais prompt determina a próxima distribuição autorregressiva; o agente perdeu informação necessária sobre o arquivo. Um estado pode ser definido diretamente pelas variáveis físicas e não precisa ser construído como resumo do histórico.

## 2. O que pertence a um MDP

Escolha três afirmações corretas sobre MDP finito: (1) política faz parte de $P(s'\mid s,a)$ e não muda sem mudar o MDP; (2) $\bar r(s,a)$ é a média de $\bar r(s,a,s')$ sobre próximos estados com pesos $P(s'\mid s,a)$, sem exigir independência condicional; (3) estado de Markov retém informação passada relevante para a próxima transição dado que a ação é conhecida; (4) transcrição de ferramentas é automaticamente estado completo; (5) o mesmo MDP aceita políticas diferentes; (6) recompensa recebida ao entrar em terminal deve ser descartada pois valor terminal é zero.

**Resposta:** 2, 3 e 5. A esperança total dá $\bar r(s,a)=\sum_{s'}P(s'\mid s,a)\bar r(s,a,s')$. A recompensa de transição terminal permanece; é a continuação após o terminal que vale zero.

## 3. Término versus truncamento

Para cada transição, escolha o alvo TD de um passo, com $r=1$, $\gamma=0{,}9$ e $V(s')=4$: (1) tarefa alcança o terminal; (2) coleta de dados para por limite externo, mas processo poderia continuar; (3) tarefa é “terminar em até 100 passos”, orçamento restante faz parte do estado e acabou. Opções: A) $y=r=1$; B) $y=r+\gamma V(s')=4{,}6$. Explique por que um único sinal legado `done` é insuficiente.

**Resposta:** `1-A, 2-B, 3-A`. A máscara deve refletir término verdadeiro da tarefa, não qualquer interrupção da coleta; truncamento externo pode permitir bootstrap.

## 4. V, Q e vantagem

Escolha três afirmações: (1) $V^\pi(s)=\max_aQ^\pi(s,a)$ sempre; (2) $V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)$; (3) $A^\pi(s,a)>0$ indica ação melhor que a média da política atual; (4) mudanças arbitrárias de recompensa não alteram $A^\pi$; (5) $\sum_aA^\pi(s,a)=0$ para toda política; (6) somar constante comum $c(s)$ a todos $Q(s,a)$ e recalcular $V$ mantém vantagens.

**Resposta:** 2, 3 e 6. Em geral, a soma ponderada pela política é zero, não a soma sem pesos.

## 5. Equações e operadores de Bellman

Escolha cinco: (1) equação de expectativa Bellman para política fixa é linear em $V^\pi$; (2) operador ótimo troca média pelas ações por máximo; (3) equação Bellman já é algoritmo completo de treino de rede neural; (4) para $0\le\gamma<1$, $T_\pi$ e $T_*$ são contrações $\gamma$ na norma máxima; (5) para $\gamma=1$, alguns problemas episódicos próprios ainda são solúveis, mas prova de contração estrita usual não se aplica; (6) resíduo Bellman pequeno implica erro de valor igualmente pequeno independentemente de $\gamma$; (7) ponto fixo de $T_\pi$ é valor da política fixa.

**Resposta:** 1, 2, 4, 5 e 7. $T_\pi V=r_\pi+\gamma P_\pi V$ é afim (linear apenas se $r_\pi=0$); a contração controla erro com fator que depende de $1/(1-\gamma)$.

## 6. Monte Carlo, TD(0) e alvos multi-step

Associe Monte Carlo, TD(0) e alvo n-step a: retorno observado completo $G_t$; $R_{t+1}+\gamma V(S_{t+1})$; várias recompensas observadas seguidas de $V(S_{t+n})$. Depois escolha a afirmação correta: (1) MC sempre tem menor variância que TD; (2) TD sempre é mais preciso em qualquer orçamento; (3) compromisso depende de ambiente, horizonte, representação, passo e orçamento de dados; (4) bootstrapping é reamostrar episódios com reposição.

**Resposta:** MC→retorno; TD(0)→alvo de um passo; n-step→recompensas e bootstrap. Afirmação correta: 3. MC espera retorno observado; TD faz bootstrap com estimativa corrente.

## 7. Por que Q-learning é off-policy

As ações são coletadas por política $\varepsilon$-greedy. Escolha: (1) SARSA e Q-learning são off-policy porque exploram aleatoriamente; (2) SARSA usa o $A_{t+1}$ selecionado, Q-learning usa $\max_{a'}Q(S_{t+1},a')$ e avalia alvo guloso com dados de comportamento $\varepsilon$-greedy; (3) só é off-policy com replay buffer; (4) SARSA não pode explorar com $\varepsilon$-greedy.

**Resposta:** 2. SARSA segue a ação seguinte realmente amostrada; Q-learning usa o máximo para a política-alvo.

## 8. Baselines de grupo e viés de maximização

Escolha quatro: (1) média de recompensa do grupo GRPO é valor token-level exato $V^\pi(s_t)$ para cada prefixo; (2) normalização de grupo gera sinal relativo sem crítico aprendido, mas permanece estatística amostral sobre respostas completas; (3) máximo de estimativas não enviesadas ruidosas pode ter viés de seleção positivo; (4) Double Q separa seleção e avaliação entre estimadores; (5) Double Q é exatamente não enviesado sob qualquer dependência dos erros; (6) selecionar resposta LLM com maior score de recompensa ruidoso compartilha mecanismo estatístico do viés de maximização, mas não é literalmente Q-learning tabular.

**Resposta:** 2, 3, 4 e 6. A analogia em 6 limita-se ao mecanismo de seleção.

## 9. Calcule V e A

Em $s$, $Q^\pi(s,a_1)=2$, $Q^\pi(s,a_2)=6$, $\pi(a_1\mid s)=0{,}25$ e $\pi(a_2\mid s)=0{,}75$. Calcule valor e vantagens; verifique média ponderada zero.

**Resposta:** $V=0{,}25(2)+0{,}75(6)=5$; $A(a_1)=-3$, $A(a_2)=1$; $0{,}25(-3)+0{,}75(1)=0$.

## 10. Um backup de otimalidade Bellman

Em $s$, $a_1$ chega deterministicamente a $s_1$ com recompensa 1 e $V(s_1)=3$. $a_2$ chega a $s_2$ com probabilidade 0,5, recompensa 0 e $V(s_2)=6$, ou a $s_3$ com probabilidade 0,5, recompensa 2 e $V(s_3)=1$. Com $\gamma=0{,}9$, calcule ambos os valores de ação, $(T_*V)(s)$ e ação gulosa.

**Resposta:** $Q(s,a_1)=1+0{,}9(3)=3{,}7$. $Q(s,a_2)=0{,}5(0+0{,}9(6))+0{,}5(2+0{,}9(1))=4{,}15$. Logo $(T_*V)(s)=4{,}15$ e escolhe $a_2$.

## 11. Sistema de Bellman de um estado

Há um estado não terminal $s$ e um terminal. Sob política fixa, $s$ vai ao terminal com probabilidade 0,5 e recompensa 0; ou retorna a $s$ com probabilidade 0,5 e recompensa 1. Para $\gamma=0{,}9$, escreva e resolva a equação.

**Resposta:** $V(s)=0{,}5(0)+0{,}5(1+0{,}9V(s))$, portanto $0{,}55V(s)=0{,}5$ e $V(s)=10/11\approx0{,}90909$.

## 12. Atualização TD com máscara terminal

Dados $V(s)=2$, $V(s')=3$, $r=1$, $\gamma=0{,}9$, $\alpha=0{,}1$, calcule novo $V(s)$ para transição comum, terminal verdadeiro e truncamento externo com processo continuável.

**Resposta:** atualização $V\leftarrow V+\alpha(y-V)$. Não terminal: $y=3{,}7$, novo valor 2,17. Terminal: $y=1$, novo valor 1,9. Truncamento: continua o bootstrap e o resultado também é 2,17.

## 13. Alvo de três passos

Recompensas `[1,2,3]`, $\gamma=0{,}5$ e $V(S_{t+3})=4$. Calcule $G_{t:t+3}=R_{t+1}+\gamma R_{t+2}+\gamma^2R_{t+3}+\gamma^3V(S_{t+3})$. O que muda se a terceira transição termina a tarefa?

**Resposta:** final não terminal: $1+0{,}5(2)+0{,}25(3)+0{,}125(4)=3{,}25$. Terminal verdadeiro remove apenas o bootstrap final: 2,75.

## 14. Alvos Q padrão e Double-Q

Em próximo estado, $Q^A=[1,4,3]$, $Q^B=[10,2,8]$, $r=0{,}5$, $\gamma=0{,}9$. Calcule alvo Q-learning com $Q^A$ para seleção e avaliação; alvo Double-Q com seleção $Q^A$ e avaliação $Q^B$; explique diferença.

**Resposta:** Q padrão: $0{,}5+0{,}9(4)=4{,}1$. Double-Q seleciona índice 2 por $Q^A$ e avalia $Q^B_2=2$: $0{,}5+0{,}9(2)=2{,}3$. Separar seleção e avaliação reduz o viés de maximização.

## 15. Calcule V a partir de Q e forme vantagens — programação

Implemente `v_from_q(q_values, policy)` e `advantage(q_values, policy)` para arrays `(n_states,n_actions)`, com $V(s)=\sum_a\pi(s,a)Q(s,a)$ e $A=Q-V$. Verifique formas e média ponderada zero usando exemplos públicos do enunciado.

## 16. Avaliação exata de política — programação

Implemente `exact_policy_value(transitions, rewards, policy, gamma, terminals)`. Construa $P_\pi$ e $r_\pi$ e resolva $(I-\gamma P_{NN})V_N=r_N$ apenas em estados não terminais; valores terminais devem ser zero. Confira o exemplo público, cujo valor inicial esperado é $10/11$.

## 17. Uma varredura de otimalidade Bellman — programação

Implemente um backup síncrono `bellman_optimality_sweep(...)`, retornando $T_*V$ com componentes terminais iguais a zero. Todos os novos valores devem usar o mesmo vetor antigo `values`; confira o exemplo público, cuja saída para estado 0 é 3,7.

## 18. Alvos TD com término explícito — programação

Implemente `td_target(reward,next_value,gamma,terminated,truncated=False)` e `n_step_target(rewards,bootstrap_value,gamma,terminated_at_end)`. `truncated=True` externo não deve, sozinho, mascarar continuação. Confira alvos 2,8; 1,0; 2,8 para transição comum/terminal/truncada e 3,25/2,75 para alvo de três passos não terminal/terminal.

## 19. Alvos SARSA e Q-learning — programação

Implemente `q_learning_target` com máximo sobre valores de ação seguintes e `sarsa_target` com a ação seguinte efetivamente selecionada pela política de comportamento. Nenhum deve fazer bootstrap em terminal verdadeiro; confira os casos públicos, incluindo vetor vazio no terminal.

## 20. Seleção e avaliação em Double Q-learning — programação

Implemente `double_q_target(reward, selector_q, evaluator_q, gamma, terminated)`: um estimador escolhe índice de ação e o outro avalia esse índice. Para `selector=[1,4,3]`, `evaluator=[10,2,8]`, $r=0{,}5$ e $\gamma=0{,}9$, o resultado não terminal é 2,3; em terminal, o alvo é 0,5.
