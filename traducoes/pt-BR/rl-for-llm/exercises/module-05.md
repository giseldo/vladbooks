# Módulo 5 — Clonagem comportamental e RL offline

## 1. Quando SFT é literalmente clonagem comportamental

Decida se SFT por token pode ser visto literalmente como BC e identifique estado, ação e máscara: (1) prompt e resposta de especialista; perda só em tokens da resposta; (2) perda tanto no prompt do usuário quanto na resposta do assistente; (3) tarefa externa considera resposta inteira uma única ação, sem modelar tokens.

**Resposta:** (1) sim no nível de tokens: $s_t=(x,y_{<t})$, $a_t=y_t$ e máscara só na resposta. (2) ainda é máxima verossimilhança da sequência serializada, mas também treina para reproduzir prompt. (3) pode ser visto como clonagem de política de ação inteira, mas não é o mesmo objetivo token-level.

## 2. Duas distribuições de estado

Uma política tem erro de 1% em estados de especialista. Explique por que isso não implica erro de 1% em produção; quando $d_t^{\pi_E}$ e $d_t^{\pi_\theta}$ permanecem próximos; dê erro recuperável e irreversível; indique medição além de acurácia em ação demonstrada.

**Resposta.** Erro é medido sob $d_t^{\pi_E}$; política aprendida pode visitar estados raros para especialista, com taxa de erro distinta. Distribuições podem ficar próximas se desvios forem corrigidos e a dinâmica for estável, ou com horizonte curto. Erro recuperável: abrir link errado e voltar; irreversível: enviar transação externa. Meça sucesso de tarefa e distribuição/qualidade dos estados visitados, além de acurácia de imitação.

## 3. DAgger, RLHF e formato do feedback

Associe: (1) especialista rotula ação correta num estado visitado pela política atual; (2) humano escolhe melhor entre duas respostas completas; (3) verificador automático emite recompensa escalar para resposta completa. Qual é DAgger, aprendizado por preferência e RL com recompensa verificável? Que dados ficam disponíveis em cada caso?

**Resposta:** (1) DAgger, com rótulo de ação em estado visitado; (2) preferência, comparação em pares; (3) RLVR, recompensa computada por programa. O formato de feedback define informação observada e não deve ser confundido entre os regimes.

## 4. Replay e log fixo

Compare DQN com replay e RL offline: por que ambos podem ser off-policy; por que replay DQN não torna problema offline; o que ocorre se política descobre região útil nova; por que falta de cobertura é mais fundamental em log fixo?

**Resposta.** Alvo pode diferir da política que gerou transições em ambos. DQN padrão continua interagindo e adicionando transições, portanto dados não são fixos. Se encontra região nova, pode ampliar cobertura; log offline não contém novas consequências e não permite observá-las sem coleta adicional.

## 5. Rede-alvo e política de referência

Para cada uma, diga grandeza definida, se entra em bootstrap Bellman, como/quando atualiza e por que semelhança de implementação não implica papel matemático igual: rede-alvo DQN; política de referência RLHF.

**Resposta:** Rede-alvo fornece valor do próximo estado no alvo Bellman, participa diretamente do bootstrap e é copiada periodicamente ou atualizada lentamente. Política de referência fornece distribuição de referência/penalidade KL, não valor Bellman, e costuma ficar congelada. Ambos podem ser cópias congeladas, mas definem termos distintos.

## 6. Impossibilidade sem cobertura

Log contém somente ação $a_0$ com recompensa zero; $a_1$ nunca aparece. Construa dois ambientes compatíveis com log, mas com ótimos diferentes; explique por que nenhum algoritmo pode garantir ótimo nos dois; cite hipótese adicional que permitiria conclusão; explique por que rede maior não resolve.

**Resposta.** Mundo A: $r(a_0)=0,r(a_1)=+1$; mundo B: $r(a_0)=0,r(a_1)=-1$. Logs são idênticos, logo algoritmo recebe mesma entrada e não distingue mundos. Uma hipótese estrutural sobre recompensa/dinâmica ou dados exploratórios adicionais seria necessária. Mais capacidade de modelo não cria a observação ausente.

## 7. Quatro salvaguardas de RL offline

Associe BCQ, TD3+BC, CQL e IQL aos mecanismos: (1) restringir candidatos a ações semelhantes às do log; (2) penalidade de clonagem no ator; (3) reduzir valores sobre ações candidatas amplas em relação a ações dos dados; (4) aprender valor por expectil e política ponderada sem alvo Bellman padrão de Q.

**Resposta:** BCQ→1; TD3+BC→2; CQL→3; IQL→4. Restrições excessivas podem excluir melhorias raras; BC forte pode reduzir a clonagem; conservadorismo forte pode subestimar ações boas.

## 8. DT, DPO e ILQL

Para Decision Transformer, DPO e Implicit Language Q-Learning, identifique objetos aprendidos e se há bootstrap Bellman. Por que todos podem usar dados fixos sem ser a mesma forma de RL offline?

**Resposta:** DT aprende distribuição de ações condicionada ao histórico e retorno-alvo, sem bootstrap Bellman explícito. DPO aprende política de pares de preferência com referência. ILQL aprende objetos de valor/expectil e política implícita, com estimativas relacionadas a RL offline. Compartilhar dados fixos não torna objetivos e operadores iguais.

## 9. Perda BC/SFT mascarada

Log-probabilidades selecionadas $L=[[-0{,}1,-0{,}2,-1{,}0],[-0{,}3,-0{,}7,-0{,}4]]$ e máscara $M=[[0,1,1],[0,0,1]]$. Calcule NLL somada e média sobre tokens ativos. Por que dividir pelas seis entradas define outro objetivo?

**Resposta:** Entradas ativas −0,2, −1,0 e −0,4 dão soma NLL 1,6 e média $1{,}6/3=0{,}533333$. Dividir por seis dilui perda em posições mascaradas e altera escala/objetivo.

## 10. Tightrope sem atalho assintótico

Para $\varepsilon=0{,}02,T=20$, calcule retorno BC exato, arrependimento exato, aproximação $\varepsilon T(T+1)/2$ e arrependimento normalizado $(T-J)/(\varepsilon T^2)$. Por que aproximação já difere?

**Resposta.** Com $q=0{,}98$, $J=\frac{0{,}98(1-0{,}98^{20})}{0{,}02}\approx16{,}287209384$; arrependimento 3,712790616. Aproximação de primeira ordem é 4,2; normalizado é cerca de 0,4641. Em $T=20$, termos de ordem superior ainda são relevantes, então expansão assintótica não é exata.

## 11. Alvos DQN e máscara terminal

Para $r=(1,-2,0{,}5)$, $d=(0,1,0)$, $\gamma=0{,}9$ e máximos da rede-alvo $(4,100,3)$, calcule alvos. Por que 100 não entra no segundo?

**Resposta:** $y=(1+0{,}9(4),-2,0{,}5+0{,}9(3))=(4{,}6,-2,3{,}2)$. Segundo estado é terminal e sua continuação é mascarada.

## 12. DQN versus Double DQN

Para $Q_\theta=[[3,5,4],[2,1,0]]$, $Q_{\theta^-}=[[10,1,2],[-1,6,7]]$, recompensas $(0,1)$, sem terminais e $\gamma=0{,}5$, calcule alvos DQN padrão, ações escolhidas pela online e alvos Double-DQN; explique a diferença.

**Resposta:** DQN usa máximos da rede-alvo 10 e 7: $(5,4{,}5)$. Online seleciona índices $(1,0)$. Double-DQN avalia esses índices na rede-alvo: $(0+0{,}5(1),1+0{,}5(-1))=(0{,}5,0{,}5)$. Separar seleção e avaliação reduz sobreestimação por maximização.

## 13. CQL e perda expectil IQL

Para $Q=(2,0,-1)$ e ação de dados 0, calcule $\log\sum_a e^{Q(a)}-Q(0)$. Para resíduos $u=(-2,1,3)$ e $\tau=0{,}8$, calcule $|\tau-\mathbf1\{u<0\}|u^2$ por componente e média. Por que resíduos positivos recebem peso maior para $\tau>1/2$?

**Resposta:** Termo CQL $\log(e^2+1+e^{-1})-2\approx0{,}169846$. Perdas expectil $(0{,}8,0{,}8,7{,}2)$, média 2,93333. Expectil alto pondera mais resíduos positivos para ajustar estimativa acima da média condicional.

## 14. Retorno-alvo e condição DT

Para $r=(1,0,-2,4)$, calcule retorno não descontado por etapa; partindo de retorno desejado 5, atualize após cada recompensa; com alvo descontado $G_t=5,r_t=1,\gamma=0{,}5$, calcule próximo alvo. Explique por que alvo alto não garante retorno realizado alto.

**Resposta:** $G=(3,2,2,4)$. Alvo não descontado evolui $5\to4\to4\to6\to2$. Caso descontado: $G_{t+1}=(5-1)/0{,}5=8$. Condicionar no retorno desejado não força política a alcançá-lo.

## 15. NLL BC mascarada — programação

Implemente `masked_bc_nll(selected_log_probs, mask, reduction="mean")`; formatos iguais, máscara binária, rejeite máscara sem posições ativas e suporte redução soma/média conforme enunciado.

## 16. Retorno tightrope exato — programação

Implemente `tightrope_return(epsilon,horizon)` e `tightrope_regret(...)`; trate $\varepsilon=0$, $T=0$ e entradas inválidas.

## 17. DQN e Double DQN — programação

Implemente funções vetorizadas de alvos, arrays Q `[B,A]`; terminais não fazem bootstrap. DQN usa máximo da rede-alvo; Double-DQN seleciona com rede online e avalia com rede-alvo.

## 18. Regra mínima de escolha pessimista — programação

Para médias empíricas $\hat\mu_a$ e contagens $n_a$, implemente $\hat\mu_a-c/\sqrt{n_a}$; ação sem observações recebe $-\infty$. Explique por que ilustra cobertura, mas não é algoritmo universal de RL offline.

## 19. Penalidade CQL, expectis e pesos IQL — programação

Implemente `cql_penalty`, `expectile_loss`, `iql_weights`; use log-sum-exp estável e limite superior para pesos IQL.

## 20. Retorno por etapa e atualização do alvo — programação

Implemente `return_to_go(rewards,gamma=1)` e `update_target_return(current_target,reward,gamma=1)` usando $(G_t-r_t)/\gamma$; rejeite $\gamma=0$ e verifique exemplo público.
