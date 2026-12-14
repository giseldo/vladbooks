# Módulo 2. Estado, valor e equações de Bellman

> **Versão do material:** 2026.7  
> **Revisão do texto:** 2026-10-26  
> **Recorte do conteúdo:** 2026-08-04  
> **Idioma:** PT-BR  
> **Prática principal:** Nível A — navegador, Python, NumPy e unidade central de processamento (CPU)  
> **Estrutura:** 4 aulas, 20 etapas  
> **Tempo estimado:** 8–12 horas, incluindo o laboratório principal

O Módulo 1 apresentou RL como um ciclo de seleção de ações e feedback. Agora enfrentamos uma pergunta mais difícil: **como avaliar um estado ou uma ação antes de conhecer o resultado final?** A resposta começa com uma representação de estado bem escolhida, passa pelas funções de valor e chega às equações de Bellman.

No fim do Módulo 1, medimos o desempenho de uma política que não mudava. Agora precisamos de mais do que o resultado médio a partir do estado inicial: precisamos estimar o que ainda é possível depois de cada decisão intermediária. Primeiro calcularemos essas estimativas quando o ambiente for conhecido; depois, vamos aprendê-las a partir de observações e, por fim, usá-las para mudar o comportamento.

Não é necessário ter feito antes um curso clássico de RL. Quem já conhece o tema pode avançar rapidamente pelas §§2.1.1–2.1.4 e se concentrar nos limites do modelo em nível de token, na diferença entre término e truncamento, nas condições exatas por trás das afirmações de convergência e nas conexões com o pós-treinamento moderno de LLMs.

**Objetivos de aprendizagem.** Ao fim deste módulo, você será capaz de:

1. verificar se uma representação de estado contém informação suficiente para um modelo de Markov;
2. distinguir estado de observação e término da tarefa de truncamento técnico da trajetória;
3. calcular $V^\pi$, $Q^\pi$ e a vantagem $A^\pi$, interpretando-os na geração com LLMs;
4. derivar a equação de expectativa de Bellman a partir da recursão do retorno;
5. resolver um pequeno processo de decisão tabular como sistema linear ou por iteração;
6. distinguir avaliação por Monte Carlo, aprendizado por diferença temporal de um passo e alvos de $n$ passos;
7. explicar dois métodos tabulares de controle por meio das políticas de comportamento e alvo;
8. reconhecer o viés de maximização e explicar como separar seleção de avaliação o reduz;
9. reproduzir experimentos numéricos em Gridworld, FrozenLake, Corridor e CliffWalking.

O laboratório computacional está disponível na seção de prática executável do curso. Ele implementa avaliação exata de políticas, iteração de valores, previsão por Monte Carlo, TD(0), TD de múltiplos passos, Q-learning, SARSA e Double Q-learning. NumPy, Matplotlib e uma CPU são suficientes; não é necessária uma GPU.

---

> **Percurso prático.** As tarefas avaliadas, as soluções comentadas — reveladas depois de uma tentativa — e a prática executável vêm após as aulas. A explicação é autossuficiente.

## Aula 2.1. Da história ao estado e, então, ao valor

### Etapa 2.1.1 — Por que precisamos de um estado

Considere um agente que usa arquivos. Uma mensagem anterior identificou o arquivo aberto na sessão, mas desde então saiu da janela de contexto. A sessão do arquivo continua ativa: a próxima chamada de ferramenta ainda opera sobre o arquivo selecionado. Assim, duas janelas atuais podem parecer iguais, embora informações observadas antes mudem o que devemos esperar da chamada.

O problema não é simplesmente o tamanho do registro. A questão é se ele retém as informações necessárias para prever as consequências das ações futuras. O histórico completo de interação no instante $t$ pode ser longo:

$$
H_t=(O_0,A_0,R_1,O_1,\ldots,A_{t-1},R_t,O_t).
$$

A palavra *estado* é usada para dois objetos relacionados, mas distintos.

1. Um **estado do ambiente** é uma variável em relação à qual a dinâmica futura é de Markov. Ele não precisa ser uma compressão de algo que o agente observou.
2. Um **estado ou representação do agente** é construído a partir do histórico disponível: uma transcrição, uma janela finita, memória recorrente ou um registro de memória externa. É apenas um candidato a estado suficiente.

Seja $S_t=f(H_t)$ a representação escolhida. Ela é suficiente em um passo quando

$$
P(S_{t+1},R_{t+1}\mid H_t,A_t)
=
P(S_{t+1},R_{t+1}\mid S_t,A_t).
$$

Essa equação não afirma que o mundo esqueceu o passado. Ela diz que, fixados $S_t$ e $A_t$, o histórico anterior não deve alterar ainda mais a distribuição condicional do próximo estado e da próxima recompensa.

> **Três perguntas, não uma.** O que o ambiente realmente armazena? O que o agente consegue observar? Que registro interno o agente usa para escolher uma ação? Em tarefas didáticas simples, os três coincidem; em sistemas que usam ferramentas, muitas vezes não.

Uma observação $O_t$ pode ser incompleta. Um estado suficiente sustenta um **processo de decisão de Markov** (MDP). Quando variáveis ocultas do ambiente afetam as transições futuras, um **processo de decisão de Markov parcialmente observável** (POMDP) é o modelo natural; o agente pode depender do histórico de observações, da memória ou de uma crença sobre o estado oculto.

![Quando o histórico é um estado](assets/rl-for-llm/en/module-02/M2_state_sufficiency_EN.png)

Para geração puramente autorregressiva, podemos escrever

$$
S_t=(x,y_{<t}),
\qquad
A_t=y_t,
\qquad
S_{t+1}=(x,y_{\le t}).
$$

Se a transição apenas acrescenta o token escolhido, os parâmetros do modelo e as regras de decodificação são fixos, e a parada depende do prefixo visível, o prefixo completo é suficiente. A amostragem aleatória de tokens não viola essa propriedade: ela pertence à política $\pi(a\mid s)$, enquanto a transição para o próximo prefixo é determinística depois de fixada a ação-token.

Um navegador, uma sessão de arquivo, um usuário ou uma ferramenta externa pode carregar estado oculto. Para um modelo de ambiente e uma distribuição inicial fixos, o histórico completo $H_t$ pode servir como um estado de informação crescente: ele determina a distribuição condicional das observações e recompensas futuras sem revelar o estado real do mundo. A crença $b_t(s)=P(s_t=s\mid H_t)$ resume esse histórico para a previsão em um POMDP. Estados ocultos diferentes, compatíveis com o mesmo histórico, podem produzir resultados distintos e ainda pertencer à mesma lei de probabilidade condicional.

Volte agora à janela de contexto do início desta etapa. Ela contém apenas parte de $H_t$: a informação sobre o arquivo selecionado estava disponível e depois se perdeu. Consequentemente, a janela pode juntar históricos com distribuições condicionais diferentes para a próxima resposta da ferramenta. Essa perda de informação relevante — e não a mera existência de um mundo oculto — torna a representação insuficiente. Um histórico completo pode permitir uma previsão probabilística suficiente sem identificar de forma única o estado real do mundo.

> **Teste prático de suficiência.** Dois históricos completos, mapeados para o mesmo registro $S_t$, podem produzir distribuições condicionais diferentes para a próxima observação e recompensa sob a mesma ação? Se sim, a representação perdeu informação relevante. Resultados aleatórios diferentes, amostrados da mesma distribuição condicional, não violam a propriedade de Markov.

**Contexto de arquitetura:** *LLMs modernos*, [Módulo 18, “Agentes e uso de ferramentas”](/courses/modern-llms/module-18/), desenvolve a perspectiva de sistemas. Aqui, precisamos apenas distinguir estado do ambiente, observação e representação interna do agente.

---

### Etapa 2.1.2 — Um MDP finito e a convenção para recompensas

Definimos um MDP finito por

$$
\mathcal{M}
=
(\mathcal{S},\mathcal{A},P,P_R,\rho_0,\gamma).
$$

Aqui:

- $\mathcal{S}$ é o espaço de estados;
- $\mathcal{A}$ é o espaço de ações;
- $P(s'\mid s,a)$ é a distribuição do próximo estado;
- $P_R(r\mid s,a,s')$ é a distribuição da recompensa numa transição;
- $\rho_0(s)$ é a distribuição do estado inicial;
- $\gamma\in[0,1]$ é o fator de desconto.

Cálculos tabulares muitas vezes armazenam a recompensa média condicional, em vez da distribuição completa da recompensa:

$$
\bar r(s,a,s')
=
\mathbb{E}[R_{t+1}\mid S_t=s,A_t=a,S_{t+1}=s'].
$$

Isso não substitui todas as recompensas do ambiente por um único número fixo. A média é condicionada a uma transição específica: de onde partimos, que ação tomamos e aonde chegamos. As recompensas individuais ainda podem variar sob essas mesmas três condições. É a média condicional que entra num cálculo de valor esperado.

Também podemos fazer uma pergunta um passo antes. A ação está fixada, mas ainda não conhecemos o próximo estado; portanto, precisamos calcular a média sobre os destinos possíveis. Para uma recompensa integrável, $\bar r(s,a)=\mathbb{E}[R_{t+1}\mid s,a]$ e $\bar r(s,a)=\sum_{s'}P(s'\mid s,a)\bar r(s,a,s')$. Não é necessária uma hipótese de independência condicional: a dependência do destino é considerada dentro da média, e não descartada por suposição.

Uma afirmação mais forte igualaria $\bar r(s,a,s')$ ao mesmo $\bar r(s,a)$ para todo próximo estado alcançável. Isso significaria que conhecer o destino não altera a recompensa média condicional. Do mesmo modo, $\bar r(s)$ pode calcular a média sobre ações segundo uma política especificada; um modelo de recompensa independente da ação é uma hipótese adicional. Manteremos a forma condicionada à transição, para que a notação deixe claro quais resultados já foram incorporados à média.

A política $\pi(a\mid s)$ **não faz parte da dinâmica do ambiente**. O mesmo MDP pode ser combinado com políticas diferentes. Sob uma política fixa, a distribuição conjunta de um passo se fatora assim:

$$
P(A_t=a,S_{t+1}=s',R_{t+1}=r\mid S_t=s)
=
\pi(a\mid s)P(s'\mid s,a)P_R(r\mid s,a,s').
$$

Essa fatoração em breve dará origem à equação de Bellman: calculamos a média primeiro sobre as ações da política e, depois, sobre as transições e recompensas do ambiente.

Uma tarefa **episódica** alcança um estado terminal. Uma tarefa **contínua** pode não ter um estado terminal natural; para um horizonte infinito, é comum usar $\gamma<1$ ou outro objetivo que permaneça finito.

Neste módulo, a recompensa pertence a uma **transição**. Se entrar no objetivo paga $+1$, essa recompensa continua em $R_{t+1}$, mesmo que $V(s_{terminal})=0$. O valor terminal zero remove a continuação futura; não apaga a recompensa final.

---

### Etapa 2.1.3 — Término da tarefa e truncamento técnico são diferentes

Um arquivo de trajetórias pode registrar o mesmo fato superficial — “não há próxima amostra” — por dois motivos matematicamente distintos.

1. **Término** significa que a própria tarefa chegou a um estado terminal: sucesso, falha ou token que encerra a resposta. O MDP especificado não tem continuação após essa transição.
2. **Truncamento** significa que a coleta parou por causa de um limite externo: número de passos, tempo de parede, capacidade do buffer ou tamanho do lote. A tarefa subjacente poderia continuar.

Para transformar essa distinção num cálculo, formamos um alvo $y_t$ com duas partes. A recompensa da transição recém-observada é conhecida. O restante do resultado ainda é desconhecido e é representado por uma estimativa atual $V(S_{t+1})$. O término verdadeiro remove essa segunda parte por definição da tarefa; parar a gravação não a remove por si só. A Aula 2.3 explicará como o alvo atualiza uma tabela de valores. Por ora, precisamos decidir qual continuação deve entrar no alvo.

Definimos uma máscara de continuação

$$
m_t=\mathbf 1\{\text{a transição }t\text{ não é terminal}\}.
$$

Um alvo de um passo passa a ser

$$
y_t=R_{t+1}+\gamma m_tV(S_{t+1}),
$$

ou, de forma equivalente,

$$
y_t=
\begin{cases}
R_{t+1}, & \text{em caso de término verdadeiro},\\[4pt]
R_{t+1}+\gamma V(S_{t+1}), & \text{em caso de truncamento externo de um processo contínuo}.
\end{cases}
$$

![Término verdadeiro e truncamento externo](assets/rl-for-llm/en/module-02/M2_termination_truncation_EN.png)

Quando um limite de tempo define a **tarefa**, o tempo restante pertence ao estado e esgotá-lo pode ser um resultado terminal verdadeiro. Quando o limite existe apenas para coletar dados, zerar a continuação costuma estar errado.

Em sistemas com LLMs:

- um token de fim de sequência (EOS) geralmente representa o término da resposta;
- `max_tokens` costuma ser truncamento quando uma conclusão mais longa ainda faria sentido;
- “responder em até 256 tokens” incorpora o mesmo limite ao objetivo;
- parar um rollout porque o lote está cheio é uma decisão de infraestrutura, não o fim da tarefa.

Confundir os casos cria viés sistemático. Com valor de continuação positivo, tratar o truncamento como término reduz o alvo; com valor negativo, aumenta-o. Por isso, o Gymnasium expõe `terminated` e `truncated` separadamente. Duas sinalizações não eliminam a decisão de modelagem: ainda cabe a quem define o ambiente decidir se o limite pertence à tarefa.

---

### Etapa 2.1.4 — Três funções de valor: V, Q e vantagem A

A mesma situação pode ter consequências diferentes sob regras de comportamento distintas. Portanto, um valor pertence a uma política: não é uma medida de quão boa é uma célula isoladamente, mas um resultado esperado quando o agente age de uma maneira especificada a partir dela.

Fixe uma política $\pi$ e defina o retorno

$$
G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}
$$

para uma tarefa contínua, ou a soma finita correspondente para um episódio.

A **função de valor de estado** é o resultado esperado ao começar no estado $s$ e seguir a política:

$$
V^\pi(s)
=
\mathbb{E}_\pi[G_t\mid S_t=s].
$$

A **função de valor de ação** faz uma pergunta mais específica. Fixar a primeira ação não fixa todo o caminho restante; as decisões seguintes continuam sendo tomadas pela política. Ela é o resultado esperado depois de impor essa primeira ação e seguir a política dali em diante:

$$
Q^\pi(s,a)
=
\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a].
$$

Assim, o valor do estado é a média dos valores das ações, ponderada pela política:

$$
V^\pi(s)
=
\sum_a \pi(a\mid s)Q^\pi(s,a).
$$

A **função de vantagem** compara uma ação com o comportamento médio da política atual:

$$
A^\pi(s,a)
=
Q^\pi(s,a)-V^\pi(s).
$$

![Valor e vantagem para o próximo token](assets/rl-for-llm/en/module-02/M2_value_advantage_EN.png)

Pela própria definição,

$$
\sum_a \pi(a\mid s)A^\pi(s,a)=0.
$$

Uma vantagem $A^\pi(s,a)$ positiva significa “melhor que a ação média da política atual neste estado”, e não “objetivamente boa sob qualquer política”.

Uma invariância útil também decorre imediatamente. Se somarmos a mesma constante $c(s)$ a todos os valores de ação de um estado, o valor recalculado do estado se desloca pela mesma quantidade e as vantagens permanecem iguais:

$$
Q'(s,a)=Q(s,a)+c(s),
\quad
V'(s)=V(s)+c(s),
\quad
A'(s,a)=A(s,a).
$$

Essa afirmação se refere ao deslocamento das **estimativas de valor de ação dentro de um estado fixo**. Ela não implica que uma mudança arbitrária na função de recompensa deixe as vantagens inalteradas em todo o MDP.

Na convenção em que a recompensa pertence à transição, $V^\pi(s_{terminal})=0$. A pontuação final de um episódio ou resposta é paga na transição para o terminal e já faz parte de $G_t$.

---

### Etapa 2.1.5 — Interpretando funções de valor para um LLM

Num modelo em nível de token, o estado é o prompt mais o prefixo gerado, e a ação é o próximo token. Então:

- $Q^\pi(s,a)$ é a recompensa final esperada depois de fixar o token $a$ agora e continuar segundo $\pi$;
- $V^\pi(s)$ é a média da política sobre as possíveis escolhas do próximo token;
- $A^\pi(s,a)$ mede o desvio desse token em relação à média da política atual.

Uma pequena árvore de prefixos torna as definições concretas. As palavras são rótulos dos ramos, não uma afirmação sobre a naturalidade da frase. Neste cálculo, $\gamma=1$ e a recompensa é paga quando um ramo termina. Suponha que o prefixo “porque” leve a “verificar” com probabilidade $0{,}7$ e recompensa $1$, ou a “pular” com probabilidade $0{,}3$ e recompensa $0{,}4$. Então:

$$
V^\pi(\text{porque})=0{,}7\cdot1+0{,}3\cdot0{,}4=0{,}82.
$$

Leia o mesmo nó pelas lentes de $Q$ e $A$. Escolher “verificar” encerra o ramo com recompensa $1$; escolher “pular” o encerra com $0{,}4$. Esses são os dois valores de ação. A média sob as probabilidades de escolha atuais é $V=0{,}82$, então as vantagens são $1-0{,}82=0{,}18$ e $0{,}4-0{,}82=-0{,}42$.

O segundo ramo tem vantagem negativa sem ter recompensa negativa. Seu resultado é positivo, mas fica abaixo da média desta política no nó. A propriedade de média zero aparece nos próprios números: $0{,}7\cdot0{,}18+0{,}3\cdot(-0{,}42)=0$. Não introduzimos uma nova medida de qualidade; comparamos os mesmos dois resultados a um nível de referência comum.

Se o prefixo alternativo “adivinhar” tiver valor $-0{,}10$ e o prefixo vazio escolher “porque” com probabilidade $0{,}55$, então

$$
V^\pi(\varnothing)=0{,}55\cdot0{,}82+0{,}45\cdot(-0{,}10)=0{,}406.
$$

O notebook calcula exatamente essa árvore. Não é uma alegação em miniatura sobre a escala de LLMs reais; ela isola o significado de $Q$ em nível de token: fixar um próximo token e, então, calcular a média de todas as continuações que vêm depois segundo a política.

Estimar valores em sistemas reais é difícil. Os espaços de prefixos são enormes, a recompensa final muitas vezes só chega depois de uma resposta completa e trajetórias de raciocínio quase idênticas podem receber avaliações diferentes. Por isso, o RL neural usa críticos aprendidos, avaliadores de processo, preditores de continuação ou algoritmos sem um crítico treinado separadamente.

Uma extrapolação comum diz respeito à **otimização de política relativa a grupos** (GRPO). Na formulação original do DeepSeekMath, várias respostas completas são amostradas para um prompt e suas recompensas são normalizadas dentro do grupo. Isso fornece um sinal relativo sem um modelo de valor aprendido. Ainda assim, a estatística de um grupo finito é uma linha de base amostral no nível da resposta, não um $V^\pi(s_t)$ exato para cada prefixo de token. Variantes posteriores de GRPO alteram normalização, agregação e atribuição aos tokens; portanto, o nome do método, por si só, não especifica todos os detalhes.

> **A conexão a reter.** Uma função de valor pergunta quanto vale, em expectativa, uma continuação ainda não vista. Um crítico do PPO, uma linha de base de grupo do GRPO e um avaliador de raciocínio parcial aproximam essa pergunta ampla de maneiras diferentes; não são o mesmo objeto matemático.

[O Módulo 4](module-04.md) conectará vantagem a gradientes de política e GAE. [O Módulo 9](module-09.md) desenvolve variantes do GRPO. O [Módulo 15, “Modelos de raciocínio e computação no momento do teste”](/courses/modern-llms/module-15/), de *LLMs modernos*, fornece o contexto de arquitetura para pontuar etapas intermediárias.

---

## Aula 2.2. Equações de Bellman: avaliação e melhoria

### Etapa 2.2.1 — Decomposição do retorno em um passo

O Módulo 1 nos deu a recursão do retorno

$$
G_t=R_{t+1}+\gamma G_{t+1}.
$$

Fixe o estado atual $S_t=s$ e a política $\pi$. A próxima recompensa ainda é aleatória: a política pode escolher ações diferentes e o ambiente pode chegar a estados seguintes distintos. Porém, uma vez especificado o próximo estado $s'$, o retorno restante esperado sob a mesma política já tem um nome: $V^\pi(s')$. É a propriedade de Markov que permite omitir o histórico anterior nesse nome.

Assim, calcular a esperança condicional da recursão do retorno produz uma forma intermediária:

$$
V^\pi(s)
=
\mathbb{E}_\pi[R_{t+1}\mid S_t=s]
+\gamma\mathbb{E}_\pi[V^\pi(S_{t+1})\mid S_t=s].
$$

Agora podemos explicitar a média. Uma ação é escolhida com probabilidade $\pi(a\mid s)$, seguida por um destino com probabilidade $P(s'\mid s,a)$. Para essa transição, a recompensa imediata aleatória contribui com sua média condicional $\bar r(s,a,s')$. Expandindo essas possibilidades, obtemos a **equação de expectativa de Bellman**:

$$
V^\pi(s)
=
\sum_a \pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')+\gamma V^\pi(s')
\right].
$$

Estados terminais podem permanecer na soma quando seus valores de continuação são definidos como zero. A recompensa paga ao entrar neles permanece em $\bar r(s,a,s')$.

Em palavras:

> o valor do estado é a recompensa imediata esperada mais o valor de continuação descontado, calculados como média sobre a ação da política e a transição do ambiente.

Para o valor de ação, a primeira ação já está fixada:

$$
Q^\pi(s,a)
=
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')
+
\gamma\sum_{a'}\pi(a'\mid s')Q^\pi(s',a')
\right].
$$

Até aqui, a equação descreve o valor verdadeiro $V^\pi$, que em geral é desconhecido. Para obter uma operação computável, permitimos uma tabela atual qualquer $V$ no lado direito. Ela pode estar imprecisa, mas ainda nos permite construir uma nova tabela: em cada estado, combinamos a recompensa imediata esperada com a continuação estimada.

Definimos o operador de Bellman para política fixa

$$
(T_\pi V)(s)
=
\sum_a \pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')+\gamma V(s')
\right].
$$

O valor verdadeiro é seu ponto fixo:

$$
V^\pi=T_\pi V^\pi.
$$

Um operador é simplesmente uma regra que mapeia um vetor inteiro de valores para outro vetor, atualizado com um passo de retorno. A identidade $V^\pi=T_\pi V^\pi$ diz que a tabela correta já é consistente com sua própria continuação: recalculá-la não muda nada. Aplicar $T_\pi$ a uma tabela imprecisa é outra operação. Isso permite revisar estimativas, mas ainda são necessárias condições para garantir convergência.

Definir valor por continuação, portanto, não é um argumento circular vazio. Os estados formam um sistema acoplado de equações. Podemos resolvê-lo em conjunto ou, sob condições adequadas, aproximar sua solução por atualizações repetidas.

> **O que a consistência de Bellman não especifica.** Ela não escolhe uma fonte de dados, uma classe de funções ou um otimizador, e não garante que o treinamento neural alcance o ponto fixo. Diferentes algoritmos exatos e aproximados partem da mesma relação de consistência.

### Etapa 2.2.2 — Avaliação exata de política como sistema linear

Para uma política fixa, incorpore a escolha de ação em

$$
P_\pi(s,s')
=
\sum_a\pi(a\mid s)P(s'\mid s,a),
$$

$$
r_\pi(s)
=
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)\bar r(s,a,s').
$$

A matriz $P_\pi$ agora descreve as transições sob essa regra específica de escolha de ações. O ambiente não mudou; as transições possíveis foram ponderadas pela política. Uma linha de $P_\pi$ indica aonde podemos chegar a partir de um estado quando deixamos essa política escolher a ação.

A equação de Bellman se torna

$$
V^\pi=r_\pi+\gamma P_\pi V^\pi,
$$

portanto,

$$
(I-\gamma P_\pi)V^\pi=r_\pi.
$$

Num MDP finito descontado, com $0\le\gamma<1$, $I-\gamma P_\pi$ é invertível e a solução é única. Para $\gamma=1$, a garantia genérica baseada no desconto deixa de valer. Ainda é possível resolver um problema episódico nos estados não terminais se a política fixa alcançar um estado terminal quase certamente e a matriz resultante for não singular.

Uma grade clássica $4\times4$ tem estados terminais nos cantos superior esquerdo e inferior direito, recompensa $-1$ por movimento e uma política aleatória equiprovável. Tentar sair da grade mantém o agente na mesma célula e ainda custa um movimento. Sua função de valor exata para $\gamma=1$ é

$$
V^\pi=
\begin{bmatrix}
0 & -14 & -20 & -22\\
-14 & -18 & -20 & -20\\
-20 & -20 & -18 & -14\\
-22 & -20 & -14 & 0
\end{bmatrix}.
$$

As entradas são o negativo do número esperado de passos até um estado terminal sob a política aleatória.

Para uma função de valor aproximada $\widehat V$, definimos o **resíduo de Bellman**

$$
e_\pi=T_\pi\widehat V-\widehat V.
$$

Podemos calcular esse resíduo sem conhecer $V^\pi$: ele compara a tabela atual com seu próprio recálculo de um passo. O erro $\widehat V-V^\pi$ faz outra pergunta — a distância entre a tabela e o resultado esperado correto. Resíduo zero satisfaz a equação exatamente, mas um resíduo pequeno não implica necessariamente um erro igualmente pequeno.

Para a desigualdade seguinte, voltemos ao caso descontado $\gamma<1$. Ela não se aplica diretamente ao exemplo de Gridworld acima, que tem $\gamma=1$:

$$
\|\widehat V-V^\pi\|_\infty
\le
\frac{\|e_\pi\|_\infty}{1-\gamma}.
$$

O denominador $1-\gamma$ vem de uma propriedade de contração demonstrada na próxima etapa. Uma aplicação do operador deixa no máximo $\gamma$ vezes a distância entre duas tabelas. Escrevendo $d=\|\widehat V-V^\pi\|_\infty$, obtemos $d\le\|e_\pi\|_\infty+\gamma d$: chegamos à tabela verdadeira passando primeiro pela versão atualizada da tabela. Isolando o último termo à esquerda, obtemos o limite acima.

Assim, um resíduo pequeno de um passo pode coexistir com um erro perceptível num horizonte longo quando $\gamma$ está próximo de um. O resíduo mede consistência local, não o caminho restante diretamente.

### Etapa 2.2.3 — Otimalidade e a condição exata de contração

A avaliação de política pergunta: “quão boa é esta política fixa?”. O controle pergunta: “qual ação deve ser escolhida?”.

A função de valor ótima satisfaz

$$
V^*(s)
=
\max_a
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')+\gamma V^*(s')
\right].
$$

Definimos o operador de otimalidade

$$
(T_*V)(s)
=
\max_a
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')+\gamma V(s')
\right].
$$

![Dois operadores de Bellman](assets/rl-for-llm/en/module-02/M2_bellman_operators_EN.png)

Para entender por que recálculos repetidos podem convergir, compare duas tabelas quaisquer $V$ e $W$. A norma máxima registra a maior diferença coordenada a coordenada. Calcular a média com probabilidades de transição não aumenta essa diferença; multiplicar a continuação por $\gamma<1$ a reduz. O máximo entre ações também não cria uma discrepância maior que a maior discrepância entre as estimativas correspondentes.

Para $0\le\gamma<1$, ambos os operadores são, portanto, contrações de fator $\gamma$ na norma máxima. O passo principal para $T_*$ é

$$
\begin{aligned}
|(T_*V)(s)-(T_*W)(s)|
&\le
\max_a
\left|
\gamma\sum_{s'}P(s'\mid s,a)(V(s')-W(s'))
\right|\\
&\le
\gamma\|V-W\|_\infty.
\end{aligned}
$$

Tomando o máximo sobre os estados, temos

$$
\|T_*V-T_*W\|_\infty
\le
\gamma\|V-W\|_\infty.
$$

Isso garante um ponto fixo único e convergência geométrica de $V_{k+1}=T_*V_k$. Em particular, ao comparar cada nova tabela com o ponto fixo, uma atualização síncrona completa reduz o limite do erro pelo mesmo fator. A afirmação trata da distância entre funções; não exige que cada valor individual aumente monotonicamente.

O limite importa. Para $\gamma=1$, o fator de contração é um, então esta prova deixa de estabelecer convergência. Alguns problemas episódicos finitos com $\gamma=1$ continuam bem definidos e admitem esquemas convergentes de programação dinâmica, mas exigem hipóteses adicionais. Numa formulação de caminho estocástico mínimo, por exemplo, deve haver uma política que alcance um estado terminal a partir de todo estado relevante quase certamente e em tempo esperado finito; além disso, políticas que não terminam não podem continuar competitivas como se tivessem um custo finito comum. Apenas adicionar um estado terminal não basta. A afirmação “o operador de Bellman é sempre uma contração estrita” é falsa sem especificar o regime.

### Etapa 2.2.4 — Avaliação, melhoria e iteração generalizada de política

Agora sabemos avaliar uma regra de comportamento. Como usar essa avaliação para escolher uma regra melhor? A palavra “gulosa” pode induzir ao erro: a maximização não considera apenas a recompensa imediata, pois cada estimativa de ação já inclui o valor do que vem depois.

As equações de Bellman sugerem duas operações alternadas.

1. **Avaliação da política:** aproximar $V^\pi$ para a política atual $\pi$.
2. **Melhoria da política:** escolher as ações que maximizam a estimativa de um passo

$$
Q(s,a)=
\sum_{s'}P(s'\mid s,a)
\left[
\bar r(s,a,s')+\gamma V(s')
\right].
$$

Com avaliação exata, a continuação à direita é $V^\pi$: depois da primeira ação, o futuro ainda é avaliado segundo a política antiga. Seja $\pi'$ uma nova regra determinística que escolhe, de forma gulosa, de acordo com esses valores $Q^\pi$. Em cada estado,

$$
Q^\pi(s,\pi'(s))
=\max_a Q^\pi(s,a)
\ge\sum_a\pi(a\mid s)Q^\pi(s,a)
=V^\pi(s).
$$

Inicialmente, isso estabelece uma afirmação local: tomar a nova primeira ação e depois retornar à política antiga não produz resultado esperado pior. Num problema descontado finito com recompensas limitadas, o argumento se estende à nova política inteira. Seu operador de Bellman preserva a ordem coordenada: estimativas de continuação maiores não podem gerar estimativas de um passo menores. Aplicar repetidamente esse operador a partir de $V^\pi$ produz tabelas não decrescentes, que convergem para $V^{\pi'}$. Portanto, uma melhoria gulosa exata não reduz o valor em nenhum estado.

A tabela antiga, porém, não se torna magicamente a tabela de valores da nova política. As escolhas futuras mudaram, então é preciso avaliar novamente as continuações esperadas. Por isso, avaliação e melhoria formam um ciclo. Com valores imprecisos, uma ação pode parecer melhor devido ao erro de estimativa; o argumento exato não garante qualquer atualização aproximada.

Avaliar até a convergência e depois melhorar de forma gulosa é **iteração de política**. Maximizar em cada varredura produz **iteração de valores**:

$$
V_{k+1}(s)=\max_a Q_k(s,a).
$$

O padrão mais amplo é a **iteração generalizada de política** (GPI): avaliação e melhoria podem ser parciais, assíncronas e executadas em escalas de tempo diferentes. As estimativas influenciam as escolhas de ações, enquanto as novas escolhas alteram o comportamento que precisa ser avaliado. Isso descreve processos que interagem; não garante convergência sob erros de aproximação ou cronogramas de atualização arbitrários.

| Método | O que permanece fixo durante a atualização | Resultado na convergência |
|---|---|---|
| Avaliação iterativa | política $\pi$ | $V^\pi$ |
| Iteração de política | avaliação completa e, depois, melhoria gulosa | uma política ótima |
| Iteração de valores | maximização em cada atualização de um passo | $V^*$ e uma política gulosa |

GPI não é um algoritmo único com uma fórmula própria. É um padrão. Em métodos ator-crítico, o crítico avalia enquanto o ator melhora. O controle tabular expõe as mesmas duas operações sem redes neurais nem otimizadores.

### Etapa 2.2.5 — Exemplo reproduzível: FrozenLake

`module_2_reference.py` contém uma implementação autossuficiente em NumPy do FrozenLake escorregadio de $4\times4$. Para cada direção pretendida, o movimento desejado e os dois desvios laterais têm probabilidade $1/3$. Buracos e o objetivo são terminais, e a recompensa $1$ é paga apenas ao entrar no objetivo.

Seja $T\ge1$ o número de transições até o fim do episódio, seja no objetivo ou num buraco. Como a recompensa $1$ só é emitida ao entrar no objetivo, uma trajetória bem-sucedida contribui com $\gamma^{T-1}$ para $G_0$; uma trajetória malsucedida contribui com zero. Sob comportamento ótimo,

$$
V^*(s)
=
\mathbb E\!\left[
\gamma^{T-1}\mathbf 1\{\text{objetivo alcançado}\}
\mid S_0=s
\right].
$$

Com $\gamma=0{,}9$, o valor não é apenas uma probabilidade de sucesso: sucessos mais rápidos recebem peso maior.

```python
from module_2_reference import build_frozen_lake_4x4, value_iteration

P, R, terminal = build_frozen_lake_4x4()
V, sweeps = value_iteration(P, R, gamma=0.9, terminals=terminal)
print(sweeps)
print(V.reshape(4, 4))
```

Começando de zero, a iteração síncrona de valores com tolerância $10^{-10}$ exige 145 varreduras completas e retorna:

```text
[[0.068891 0.061415 0.074410 0.055807]
 [0.091855 0.000000 0.112208 0.000000]
 [0.145436 0.247497 0.299618 0.000000]
 [0.000000 0.379936 0.639020 0.000000]]
```

![Propagação de valores pelo FrozenLake](assets/rl-for-llm/en/module-02/M2_frozen_lake_propagation_EN.png)

Depois de uma varredura, o valor é diferente de zero apenas onde o objetivo pode ser alcançado em uma transição. As varreduras seguintes levam o sinal para trás, através da dinâmica estocástica. Nada físico está “fluindo” pela grade; a imagem mostra aplicações repetidas de um operador de um passo a uma estimativa de continuação que melhora.

O número 145 pertence a este protocolo exato: dinâmica, índice das ações, $\gamma$, inicialização em zero, atualizações síncronas e tolerância de parada. Se qualquer um deles mudar, o número de varreduras pode mudar.

O exemplo tabular importa num curso de LLMs porque expõe três ideias duradouras:

- um alvo de um passo conecta a estimativa presente ao valor de continuação;
- avaliação e melhoria formam um ciclo de feedback;
- o erro de continuação se propaga ao longo do horizonte.

A aproximação neural remove as garantias tabulares simples. Agora importam a distribuição dos dados, a otimização, a arquitetura e os parâmetros que mudam em conjunto. A equação de Bellman continua sendo uma relação de alvo, não um certificado automático de convergência.

---

## Aula 2.3. Previsão sem modelo: de trajetórias completas ao bootstrapping

### Etapa 2.3.1 — Previsão a partir de trajetórias amostradas

Até aqui, $P$ e $\bar r$ eram conhecidos. Num ambiente real, em geral o agente só observa transições amostradas:

$$
S_t,A_t,R_{t+1},S_{t+1}.
$$

O **problema de previsão** consiste em estimar $V^\pi$ ou $Q^\pi$ para uma política fixa a partir de dados de interação, sem uma tabela explícita da dinâmica.

A política nesta aula permanece fixa. O que muda é nosso conhecimento das consequências, não a regra de escolha de ações. Como no experimento de Monte Carlo do Módulo 1, estimar o comportamento com mais precisão ainda não é o mesmo que melhorá-lo.

Esse tipo de método escolhe um alvo $Y_t$ e move a estimativa atual em sua direção. Para o valor tabular $V$,

$$
V(S_t)
\leftarrow
V(S_t)+\alpha\bigl(Y_t-V(S_t)\bigr),
$$

em que $\alpha$ é o tamanho do passo. A principal diferença entre os métodos é a escolha de $Y_t$.

- Um retorno completo observado depende pouco da estimativa atual, mas exige esperar até o fim do episódio.
- Um alvo de um passo fica disponível imediatamente, mas usa a estimativa imperfeita $V(S_{t+1})$.
- Alvos intermediários de $n$ passos consomem várias recompensas observadas e, depois, fazem bootstrapping.

**Bootstrapping** significa atualizar uma estimativa a partir de outra estimativa atual. Não tem relação com o bootstrap estatístico baseado em reamostragem.

---

### Etapa 2.3.2 — Avaliação por Monte Carlo

Um método de **Monte Carlo** (MC) usa o próprio retorno observado:

$$
Y_t^{\mathrm{MC}}=G_t.
$$

Para as primeiras visitas ao estado $s$, podemos calcular a média de todos os retornos subsequentes:

$$
V_n(s)=\frac{1}{n}\sum_{i=1}^{n}G^{(i)}(s).
$$

Quando os episódios realmente vêm de uma política fixa, o término é tratado corretamente e os retornos têm esperança finita, essa é uma média amostral comum cuja esperança é $V^\pi(s)$. Nesse sentido restrito, o alvo MC não contém viés proveniente da estimativa atual de continuação.

Isso não torna automaticamente não enviesado todo estimador MC prático. Truncamento técnico, política variável, tamanho de passo constante, inicialização e reutilização de dados dependentes podem alterar suas propriedades estatísticas.

**Pontos fortes:**

- não exige um modelo de transição;
- não usa bootstrapping;
- o erro atual de estimativa de valor não aparece no alvo.

**Limitações:**

- é preciso observar boa parte da trajetória, muitas vezes o episódio inteiro;
- uma única recompensa terminal pode produzir alta variância;
- episódios longos são caros;
- os dados se acumulam devagar em estados visitados raramente.

Uma resposta completa de LLM com uma única pontuação final é um sinal semelhante a MC no nível da sequência: o resultado é observado depois da geração, mas a contribuição de cada token continua oculta.

---

### Etapa 2.3.3 — Um passo observado e uma estimativa de continuação

O **aprendizado por diferença temporal** (TD) atualiza os valores antes de o episódio terminar. O alvo TD(0) de um passo é

$$
Y_t^{\mathrm{TD}(0)}
=
R_{t+1}+\gamma V(S_{t+1})
$$

para uma transição não terminal. O **erro de diferença temporal** é

$$
\delta_t
=
R_{t+1}+\gamma V(S_{t+1})-V(S_t).
$$

A atualização é

$$
V(S_t)\leftarrow V(S_t)+\alpha\delta_t.
$$

Num estado terminal verdadeiro, a continuação é zero:

$$
\delta_t=R_{t+1}-V(S_t).
$$

Num truncamento técnico em que o processo poderia continuar, normalmente mantemos $V(S_{t+1})$.

Ainda resta uma preocupação evidente: se $V(S_{t+1})$ estiver errado, estaremos apenas ensinando a tabela a repetir seus próprios palpites? O alvo contém uma estimativa, mas contém mais do que isso. O próximo estado e a recompensa imediata vieram do ambiente. Eles ancoram a revisão nas consequências observadas das ações.

No nosso Corredor, mover-se da célula adjacente para o terminal à direita gera recompensa $1$ sem exigir um palpite sobre qualquer caminho posterior: o episódio terminou. A atualização revisa o valor da célula adjacente. Em visitas posteriores às células anteriores, esse valor revisado pode contribuir para os alvos delas. A informação se propaga pelas transições observadas; sua precisão ainda depende dos dados coletados e da qualidade das estimativas atuais.

A conexão com a aula anterior é exata. Mantendo fixa a tabela atual $V$ e considerando uma nova transição do estado $s$ sob a política $\pi$, com continuação zero num estado terminal, temos

$$
\mathbb{E}_\pi[\delta_t\mid S_t=s]
=(T_\pi V)(s)-V(s).
$$

O lado direito é o resíduo de Bellman dessa tabela. Na Aula 2.2, calculamos esse resíduo pela média sobre um modelo conhecido; o TD obtém uma contribuição aleatória de uma única transição observada. Mesmo com o $V^\pi$ exato, um erro TD específico pode ser diferente de zero: o resultado realizado pode ser melhor ou pior que o esperado. O que desaparece é a média condicional, não necessariamente cada resíduo observado.

TD(0) usa menos recompensas futuras aleatórias, mas depende da estimativa atual. Por isso, seu alvo com amostra finita herda o erro de estimativa de valor. Muitas vezes isso reduz a variância ao custo de viés, mas não há uma ordenação universal em que TD sempre supere MC, ou vice-versa. O resultado depende do ambiente, da representação, do tamanho do passo e do orçamento de dados.

Uma intuição útil: MC espera a conta de todo o percurso; TD revisa a estimativa atual após cada novo trecho observado.

### Etapa 2.3.4 — Um alvo de vários passos conecta MC e TD

Se a tarefa não terminar nas próximas $n$ transições, o alvo de $n$ passos é

$$
G_{t:t+n}
=
\sum_{k=0}^{n-1}\gamma^kR_{t+k+1}
+
\gamma^nV(S_{t+n}).
$$

Para $n=1$, temos TD(0). Se ocorrer um término verdadeiro antes do fim da janela, a soma observada para nessa transição e nenhum termo de continuação é acrescentado. Quando a janela cobre o restante do episódio, o alvo se torna Monte Carlo.

![Alvos de um passo, de vários passos e de retorno completo](assets/rl-for-llm/en/module-02/M2_mc_td_targets_EN.png)

Aumentar $n$ geralmente significa:

- mais recompensas observadas no alvo;
- menos dependência da estimativa atual de $V$;
- mais espera antes da atualização;
- mais exposição à aleatoriedade num trecho mais longo da trajetória.

Essas tendências não garantem uma qualidade monotônica. Erro de representação, tamanho do passo, correlação temporal e duração do episódio podem mudar qual horizonte funciona melhor.

A estimativa generalizada de vantagem (GAE) combinará depois resíduos de diferença temporal ao longo de vários horizontes, usando pesos exponenciais. O precursor importante já está aqui: um alvo de $n$ passos escolhe o ponto em que os dados observados da trajetória dão lugar à estimativa atual de continuação.

A função de referência `n_step_target()` recebe recompensas observadas, um valor de bootstrap, $\gamma$ e uma sinalização explícita de término para o fim da janela. Essa interface impede que um truncamento externo seja tratado silenciosamente como término da tarefa.

---

### Etapa 2.3.5 — O Corredor: compare estimadores, não slogans

Considere um Corredor simétrico de cinco células, com terminais em 0 e 4, início no meio e ações para a esquerda ou direita com probabilidades iguais. A recompensa $1$ é paga apenas ao entrar no terminal à direita. O Módulo 1 mediu separadamente o sucesso até a vigésima ação. O valor exato apresentado aqui, em vez disso, se refere à tarefa até seu término natural, sem esse limite na definição do resultado. Para $\gamma=1$, os valores são as probabilidades de alcançar o lado direito antes do esquerdo:

$$
V^\pi=[0,\ 0{,}25,\ 0{,}50,\ 0{,}75,\ 0].
$$

A figura usa um protocolo controlado:

- orçamentos de 20 a 2.500 episódios;
- 40 sementes aleatórias independentes;
- Monte Carlo de primeira visita;
- TD(0) e TD de três passos com $\alpha=0{,}1$ constante;
- erro quadrático médio da raiz (RMSE) nos três estados não terminais;
- linha da mediana e faixa interquartil.

![MC, TD(0) e alvo de três passos](assets/rl-for-llm/en/module-02/M2_prediction_rmse_EN.png)

O experimento foi projetado para resistir a slogans universais. Com orçamentos pequenos, ruído e inicialização predominam. Com mais dados, a média amostral MC continua se aproximando do valor exato. TD com tamanho de passo constante mantém variação residual. Não há garantia de que o TD de três passos fique entre as outras curvas em todos os orçamentos; ele segue sua própria interação entre recompensas observadas e estimativas atuais.

Saídas de referência incluem:

```text
exact: [0.00, 0.25, 0.50, 0.75, 0.00]
MC, 1000 episodes, seed=7:
       [0.00, 0.255539, 0.496000, 0.733728, 0.00]
TD(0), 1000 episodes, seed=42, alpha=0.1:
       [0.00, 0.233105, 0.582660, 0.829850, 0.00]
3-step TD, 1000 episodes, seed=42, alpha=0.1:
       [0.00, 0.248712, 0.523243, 0.769480, 0.00]
```

As sementes diferentes nestas linhas são configurações para reprodução, não uma competição. Tamanhos de passo decrescentes, outro horizonte, aproximação funcional, reutilização de dados ou não estacionariedade mudariam o resultado.

**Conexão com LLMs.** Uma pontuação final de uma resposta completa pode fornecer um alvo MC para um preditor de valor aprendido. Ter um crítico não implica, por si só, usar bootstrapping: o crítico pode ser treinado com retornos totalmente observados. O bootstrapping aparece quando o alvo de treinamento substitui a continuação não observada por uma estimativa atual. O que importa é como o alvo é construído, não apenas o nome do modelo.

Um avaliador de processo tampouco se torna um método TD só por pontuar uma etapa intermediária; ele pode aprender a partir de rótulos fornecidos independentemente. A normalização por grupo compara respostas completas, mas, por si só, não se torna uma função de valor exata em nível de token. Essas distinções voltarão no Módulo 4, quando escolhermos um sinal para atualizar a política, em vez de apenas avaliá-la.

---

## Aula 2.4. Controle: políticas de comportamento e alvo

### Etapa 2.4.1 — Da previsão sob política fixa à melhoria do comportamento

Até aqui, as estimativas mudaram enquanto a regra de ação permaneceu fixa. No controle, a tabela $Q$ atualizada influencia as escolhas seguintes. Essas escolhas produzem novos dados, os dados revisam $Q$ e o ciclo se fecha.

Por isso, precisamos distinguir não apenas tabelas antigas e novas, mas também dois papéis de política:

- a **política de comportamento**, que de fato seleciona ações e coleta dados;
- a **política alvo**, cujo valor está sendo estimado ou melhorado.

Quando coincidem, o aprendizado é **on-policy**. Quando diferem, é **off-policy**. Esses rótulos não são definidos pela presença de um buffer de replay nem pela exploração aleatória em si; descrevem **qual política está sendo inferida a partir dos dados de qual política**.

Uma regra simples de exploração é a $\varepsilon$-gulosa:

- com probabilidade $1-\varepsilon$, escolhe-se uma ação que maximiza $Q(s,a)$;
- com probabilidade $\varepsilon$, escolhe-se uma ação aleatória.

Isso impede que o aprendiz se fixe imediatamente no primeiro caminho que parece bom. A exploração sistemática é tema do Módulo 3; aqui, $\varepsilon$ nos permite expor a diferença entre dois alvos de atualização.

---

### Etapa 2.4.2 — Os alvos de atualização diferem por uma linha, não por um detalhe

Os dois métodos atualizam $Q(S_t,A_t)$ tabular:

$$
Q(S_t,A_t)
\leftarrow
Q(S_t,A_t)
+
\alpha\bigl(Y_t-Q(S_t,A_t)\bigr).
$$

O método **estado–ação–recompensa–estado–ação** (SARSA) usa a próxima ação realmente selecionada pela política de comportamento:

$$
Y_t^{\mathrm{SARSA}}
=
R_{t+1}+\gamma Q(S_{t+1},A_{t+1}).
$$

Com comportamento $\varepsilon$-guloso, SARSA avalia as consequências da exploração futura. É on-policy.

Q-learning usa um alvo guloso, independentemente da ação que será realmente executada em seguida:

$$
Y_t^Q
=
R_{t+1}+\gamma\max_{a'}Q(S_{t+1},a').
$$

Os dados podem ser coletados por uma política de comportamento $\varepsilon$-gulosa, enquanto o alvo se refere à política gulosa. Portanto, Q-learning é off-policy.

Numa transição terminal, os dois alvos se reduzem a $R_{t+1}$. Num truncamento técnico, normalmente se mantém a continuação.

Num MDP tabular finito, descontado e com recompensas limitadas, a convergência clássica do Q-learning exige que cada par estado–ação seja visitado infinitas vezes e que, para cada par, os tamanhos dos passos satisfaçam $\sum_t\alpha_t(s,a)=\infty$ e $\sum_t\alpha_t^2(s,a)<\infty$. Esse é um resultado assintótico de aproximação estocástica tabular. Tamanho de passo constante, dados finitos, funções $Q$ neurais, alvos variáveis e componentes treinados conjuntamente não herdam essa garantia automaticamente.

---

### Etapa 2.4.3 — CliffWalking: um protocolo, caminhos diferentes

Em CliffWalking, o agente se move do canto inferior esquerdo para o canto inferior direito. Um passo comum gera recompensa $-1$. Entrar no precipício gera $-100$ e retorna o agente ao início, mas não encerra o episódio: a jornada continua depois do reinício naquela posição. Durante o treinamento, o comportamento permanece $\varepsilon$-guloso.

A figura estática usa:

- semente aleatória 0;
- 500 episódios;
- $\alpha=0{,}5$;
- $\gamma=1$;
- $\varepsilon=0{,}1$;
- avaliação gulosa depois do treinamento.

![Trajetórias de Q-learning e SARSA](assets/rl-for-llm/en/module-02/M2_cliff_routes_EN.png)

As duas colunas medem comportamentos diferentes. A avaliação gulosa remove o componente exploratório da seleção de ações depois do treinamento. O retorno médio de treinamento descreve o comportamento usado de fato para coletar experiência, que ainda explorava e podia se desviar do caminho preferido. Os resultados registrados nesta execução são:

| Método | Retorno do caminho guloso | Retorno médio no treinamento |
|---|---:|---:|
| Q-learning | $-13$ | $-54{,}72$ |
| SARSA | $-17$ | $-33{,}656$ |

Q-learning avalia uma continuação gulosa e encontra o caminho curto junto ao precipício. O comportamento exploratório real às vezes se desvia e paga uma penalidade alta. SARSA avalia a continuação do comportamento exploratório e, nesta execução, aprende um caminho mais longo, com mais margem de segurança.

Esta **não é uma classificação universal**. Mude $\varepsilon$, a penalidade, o orçamento de episódios, a inicialização ou a regra de avaliação, e os números podem mudar. O ponto é a relação causal entre o alvo de atualização e o risco representado na função $Q$ aprendida.

---

### Etapa 2.4.4 — Por que o máximo superestima valores ruidosos

Suponha que várias ações tenham o mesmo valor verdadeiro, mas estimativas ruidosas:

$$
\widehat Q(a)=Q(a)+\varepsilon_a,
\qquad
\mathbb{E}[\varepsilon_a]=0.
$$

Cada estimativa pode ser não enviesada isoladamente e, ainda assim, o máximo seleciona a ação que por acaso recebeu um erro positivo:

$$
\mathbb{E}\left[\max_a \widehat Q(a)\right]
\ge
\max_a Q(a).
$$

Isso é **viés de maximização**. Q-learning usa uma única tabela tanto para selecionar a ação quanto para avaliá-la no alvo, permitindo que o ruído da seleção entre como um valor de continuação inflado.

O **Double Q-learning** separa os dois papéis. Ao atualizar a primeira tabela, seleciona com $Q^A$ e avalia com $Q^B$:

$$
a^*=\arg\max_a Q^A(s',a),
$$

$$
Y_t^{\mathrm{Double}}
=
R_{t+1}+\gamma Q^B(s',a^*).
$$

As tabelas podem depois trocar de papel. O ponto principal não é apenas haver duas tabelas, nem calcular a média de suas entradas: uma tabela escolhe o índice da ação e a outra fornece o valor nesse índice. Se os erros de estimativa forem suficientemente independentes, o erro positivo que levou à seleção em $Q^A$ não precisa se repetir em $Q^B$. O método reduz a superestimação típica, mas não elimina todos os erros e pode subestimar em alguns regimes.

Há uma analogia útil com LLMs. Quando muitas respostas são classificadas por um modelo de recompensa ruidoso e apenas a melhor é retida, a vencedora pode se beneficiar do ruído do avaliador, além de sua qualidade real. Separar geração, seleção e verificação independente pode reduzir esse efeito. É um mecanismo estatístico compartilhado, não uma afirmação de que reclassificar respostas de LLM seja literalmente Q-learning.

---

### Etapa 2.4.5 — O que se aplica ao RL de LLMs e o que continua sendo um modelo didático tabular

As ideias duradouras deste módulo são:

1. **Estado não é apenas um registro de entrada.** Ele precisa ser suficiente para a dinâmica futura. Um prefixo completo funciona para autorregressão pura; um ambiente externo pode tornar a tarefa parcialmente observável.
2. **$V$, $Q$ e $A$ respondem a perguntas diferentes.** $V$ calcula a média segundo a política, $Q$ fixa a primeira ação e $A$ compara uma ação à média da política atual.
3. **Uma equação de Bellman expressa consistência de um passo; não é um algoritmo completo de aprendizado.** Ela liga o valor presente à recompensa e ao valor de continuação.
4. **MC e TD escolhem onde começa o bootstrapping.** MC observa o retorno restante; TD substitui-o por uma estimativa atual; alvos de vários passos conectam as duas pontas.
5. **As políticas de comportamento e alvo podem diferir.** Essa divergência — e não a mera presença de um buffer de replay — torna o Q-learning off-policy.
6. **Maximizar estimativas ruidosas cria viés de seleção.** Double Q-learning separa seleção de avaliação e trata uma fonte específica de superestimação.
7. **O motivo pelo qual uma trajetória para faz parte da matemática.** O término verdadeiro mascara a continuação; o truncamento externo normalmente não.

As garantias tabulares dependem de espaços finitos, um modelo de Markov correto, exploração suficiente e cronogramas específicos para o tamanho do passo. O RL para LLMs usa espaços enormes, aproximadores neurais, recompensas potencialmente mal especificadas e uma distribuição de dados que muda com a política. As equações oferecem uma linguagem e alvos locais de treinamento; não certificam a convergência do sistema completo.

**Referência de abreviações:**

| Abreviação | Nome completo | Papel neste módulo |
|---|---|---|
| MDP | processo de decisão de Markov | modelo de decisão de Markov totalmente observável |
| POMDP | processo de decisão de Markov parcialmente observável | modelo com estado oculto do ambiente |
| MC | Monte Carlo | avaliação a partir de retornos observados |
| TD | aprendizado por diferença temporal | atualização com bootstrapping |
| GPI | iteração generalizada de política | alternância entre avaliação e melhoria |
| GAE | estimativa generalizada de vantagem | combinação ponderada de resíduos TD em vários horizontes |
| RMSE | raiz do erro quadrático médio | métrica de erro do experimento |
| EOS | fim de sequência | token de término de uma sequência |

## Fontes e percurso de leitura sugerido

Os links foram verificados em 4 de agosto de 2026. Cada item fundamenta uma parte específica do módulo e explicita seus limites.

1. **Sutton e Barto, *Reinforcement Learning: An Introduction*, 2ª ed.** — <https://incompleteideas.net/book/the-book-2nd.html>. Fonte fundamental para MDPs finitos, funções de valor, equações de Bellman, MC, TD, SARSA, Q-learning e GPI. A teoria tabular não prova a convergência do treinamento neural de LLMs.
2. **Farama Foundation, “Handling Time Limits”.** — <https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/>. Fundamenta a distinção prática entre `terminated` e `truncated` e a regra de bootstrap. É uma orientação sobre interface e projeto de ambientes, não um teorema universal para todo objetivo de horizonte finito.
3. **Watkins e Dayan, “Q-learning” (1992).** — <https://doi.org/10.1007/BF00992698>. Fonte primária para Q-learning tabular clássico e suas condições de convergência. Essas condições não devem ser transferidas implicitamente para aproximação não linear.
4. **van Hasselt, “Double Q-learning” (2010).** — <https://proceedings.neurips.cc/paper/3964-double-q-learning.pdf>. Fonte primária para viés de maximização e separação entre seleção e avaliação. Double Q-learning reduz um mecanismo característico de superestimação; não é universalmente não enviesado.
5. **Schulman et al., “High-Dimensional Continuous Control Using Generalized Advantage Estimation”.** — <https://arxiv.org/abs/1506.02438>. Conecta resíduos TD de múltiplos passos à GAE. Seu papel em gradientes de política fica para o Módulo 4.
6. **Shao et al., *DeepSeekMath*.** — <https://arxiv.org/abs/2402.03300>. Relato dos autores descrevendo a construção original de grupos do GRPO sem crítico aprendido. Não é uma replicação independente de todas as afirmações empíricas nem abrange todas as variantes posteriores.
7. **Páginas oficiais do Gymnasium sobre FrozenLake e CliffWalking.** — <https://gymnasium.farama.org/environments/toy_text/frozen_lake/> e <https://gymnasium.farama.org/environments/toy_text/cliff_walking/>. Documentam os ambientes didáticos canônicos. Os valores numéricos deste curso vêm de implementações NumPy próprias, executadas sob um protocolo declarado.

O registro expandido de afirmações, o estado de verificação e os limites de escopo estão no pacote original do curso, em `Module_2_Sources.md`. Para a distinção entre crítico aprendido e bootstrapping, consulte também [Spinning Up: ajuste de uma função de valor a retornos observados](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html#baselines-in-policy-gradients).

**Próximo: [Módulo 3, bandits e exploração](module-03.md).** Vamos remover temporariamente a dinâmica de vários passos e estudar o custo da exploração, métodos de limite superior de confiança, amostragem de Thompson e a conexão entre escolher várias respostas de LLM e bandits contextuais.
