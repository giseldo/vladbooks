# Módulo 1. Introdução: aprendizado por reforço para LLMs

> **Versão do conteúdo:** 2026.18  
> **Texto revisado:** 26/10/2026  
> **Retrato de fatos:** 16/07/2026  
> **Idioma:** PT-BR  
> **Prática principal:** Nível A — navegador e CPU  
> **Estrutura:** 4 aulas, 19 etapas  
> **Tempo estimado:** 5–7 horas, sem contar exercícios opcionais

Um modelo de linguagem pode propor uma solução sem aprender nada com o resultado. Podemos guardar uma resposta bem-sucedida, descartar uma falha ou pedir outra tentativa. Nenhuma dessas operações necessariamente altera o que o modelo fará da próxima vez. O aprendizado exige uma conexão adicional: o resultado de uma ação precisa influenciar a regra que seleciona ações futuras.

O aprendizado por reforço, ou **RL**, estuda essa conexão. Neste curso, uma ação pode ser um passo num ambiente pequeno, um token gerado por um LLM ou a chamada de uma ferramenta por um agente. O Módulo 1 desenvolve uma linguagem comum para esses casos. Começaremos com uma interação, distinguiremos essa interação de uma atualização de aprendizado e, então, usaremos essa distinção para entender os nomes dos métodos empregados ao longo do curso.

Não é necessário ter feito um curso prévio de RL. É preciso ter familiaridade com Python, PyTorch básico, probabilidade, otimização por gradientes e arquitetura Transformer.

> **Dois percursos de leitura.** Se RL é novidade para você, leia a Aula 1.1 em ordem; ela apresenta o vocabulário mínimo completo. Se já estudou RL clássico, passe rapidamente pelas Seções 1.1.1–1.1.3 e dedique mais tempo às Seções 1.1.4–1.1.6, que conectam notações conhecidas aos LLMs e explicitam a fronteira entre RL e métodos vizinhos de pós-treinamento.

**Objetivos do módulo.** Ao concluir este módulo, você deverá ser capaz de:

1. descrever o ciclo agente → ação → ambiente → observação e recompensa;
2. distinguir estados, observações, ações, recompensas, episódios, trajetórias e políticas;
3. explicar em que sentido exato um LLM é uma política estocástica;
4. calcular um retorno e interpretar $J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[G_0(\tau)]$ em palavras;
5. escolher entre um modelo de resposta única, um modelo de Markov em nível de token e uma formulação agêntica de várias etapas;
6. distinguir aprendizado por demonstrações, otimização direta por preferências, otimização de política on-line e seleção de candidatos sem atualização de parâmetros;
7. concluir quatro exercícios reproduzíveis de Nível A: retorno, softmax estável, entropia e avaliação de política Monte Carlo.

---

> **Percurso prático.** Verificações conceituais, exercícios com soluções comentadas e prática executável são partes separadas da aula. Não são pré-requisitos para acompanhar a explicação. Os experimentos numéricos da Aula 1.4 rodam em CPU.

## Aula 1.1. A linguagem mínima do aprendizado por reforço

Vamos acompanhar uma decisão até suas consequências antes de reunir a terminologia. As definições nomeiam as partes desse processo: quem age, o que muda, o que é observado e o que se aprende. Quando essas funções estiverem claras, a geração comum de texto já conterá algo que podemos reconhecer como uma política.

### Etapa 1.1.1 — O que é RL: primeiro um ciclo, depois um catálogo de algoritmos

Suponha que um modelo de linguagem escreva um programa e os testes indiquem uma falha. Temos feedback, mas não um token substituto para cada decisão equivocada. Podemos pedir outra resposta, escolher outro candidato ou usar o resultado para mudar o comportamento do modelo em solicitações futuras. Só a última operação treina o próprio modelo.

No **aprendizado supervisionado**, um exemplo geralmente vem acompanhado de um alvo: a classe de uma imagem, uma tradução ou um rótulo de spam. No **aprendizado autossupervisionado**, o alvo é extraído dos dados; o próximo token já está presente no corpus. O exemplo dos testes segue outra ordem. Primeiro, o sistema propõe uma solução; depois, descobre o que essa escolha produziu. Um teste pode avaliar um programa concluído sem demonstrar toda a sequência de decisões necessária para escrever um programa correto.

RL chama o sistema decisor de **agente**, o mecanismo que recebe suas ações e produz consequências de **ambiente**, e o feedback numérico de **recompensa**. Dentro do agente, uma **política** $\pi_\theta$ determina como as ações são escolhidas. O sistema completo pode ser complexo, mas fica muito mais fácil entender seu comportamento quando distinguimos dois ciclos.

![Dois ciclos aninhados no RL on-line](assets/rl-for-llm/en/module-01/M1_rl_feedback_loop_EN.png)

**O primeiro ciclo é o de interação.** O agente recebe um estado ou observação e seleciona uma ação $a_t$. O ambiente responde com a próxima observação $o_{t+1}$ e uma recompensa local $r_{t+1}$. A decisão seguinte é tomada na situação então alcançada. Uma sequência dessas transições forma uma execução (*rollout*) ou trajetória $\tau\sim p_\theta$.

Num corredor pequeno, uma ação é mover-se para a esquerda ou para a direita, e alcançar o estado terminal correto rende $+1$. Na geração de tokens, o token selecionado é acrescentado ao texto e passa a fazer parte do contexto para a escolha seguinte. Quando um verificador pontua apenas a resposta concluída, uma geração inteira separa a primeira decisão de um feedback significativo.

**O segundo ciclo é o de aprendizado.** Trajetórias coletadas recebem pontuações: recompensas acumuladas do ambiente, resultados de testes executáveis ou avaliações de um modelo de recompensa. Um algoritmo de aprendizado usa essa experiência para atualizar $\theta\rightarrow\theta'$. A regra de comportamento mudou, assim como a distribuição de trajetórias que ela pode induzir: $p_{\theta'}(\tau)$ não precisa ser igual a $p_\theta(\tau)$.

A figura mantém separados esses horizontes temporais. Um sistema pode produzir uma resposta inteira com pesos fixos. Receber uma observação ou recompensa não é, por si só, uma atualização de parâmetros; é preciso uma etapa de aprendizado separada que conecte o feedback a uma mudança de comportamento. Ainda não estamos escolhendo esse algoritmo. Estamos identificando o que ele precisa conectar.

Essa é a estrutura de feedback do RL on-line: a política influencia a experiência coletada, a experiência informa uma atualização e a nova política produz a experiência seguinte. **Agente e política, portanto, não são sinônimos.** A política seleciona ações dentro do sistema, o ambiente determina suas consequências e o algoritmo de aprendizado altera a regra de seleção.

> **RL estuda como escolher ações a partir de feedback para melhorar o resultado esperado de uma sequência de decisões.**

Vamos definir precisamente “resultado esperado” e, mais adiante, considerar uma situação em que a experiência já foi coletada. Ao longo do curso, a distinção útil permanece: realizar uma ação, observar sua consequência e mudar o comportamento futuro são operações diferentes.

---

### Etapa 1.1.2 — Agente, ambiente, estado, ação e recompensa

Considere um movimento no corredor. Antes de agir, o agente recebe informações sobre sua situação. Depois do movimento, sua posição muda, e chegar a um terminal pode gerar uma recompensa. A própria situação, a informação disponível sobre ela e o movimento selecionado são três objetos diferentes. O ambiente pequeno facilita enxergá-los; um sistema de linguagem exige as mesmas distinções.

Agora podemos dar nomes estáveis aos componentes. No instante $t$:

- o **agente** é o sistema decisor;
- o **ambiente** é tudo que responde às ações do agente e determina suas consequências;
- o **estado** $s_t$ descreve a situação o suficiente para modelar a próxima transição;
- a **observação** $o_t$ é a informação realmente disponível ao agente e pode ser incompleta;
- a **ação** $a_t$ é a escolha do agente num espaço de ações $\mathcal A$;
- a **recompensa** $r_{t+1}\in\mathbb R$ é um sinal escalar local que sucede uma ação;
- a **transição** $P(s_{t+1}\mid s_t,a_t)$ descreve a dinâmica do ambiente;

- um **episódio** vai de uma condição inicial até uma condição terminal ou limite de tempo;
- uma **trajetória** $\tau=(s_0,a_0,r_1,s_1,a_1,r_2,\ldots)$ registra um episódio.

Quando o estado escolhido contém todas as informações necessárias para determinar a distribuição do próximo estado e recompensa, o modelo é um **processo de decisão de Markov** (MDP). “Markov” não significa que o mundo não tenha memória; significa que toda memória relevante foi incluída no estado.

Um MDP finito costuma ser escrito como

$$
\mathcal M=(\mathcal S,\mathcal A,P,R,\rho_0,\gamma),
$$

em que $\mathcal S$ é o espaço de estados, $\mathcal A$ o espaço de ações, $P$ a dinâmica, $R$ a regra de recompensa, $\rho_0$ a distribuição do estado inicial e $\gamma$ o fator de desconto. A maioria desses objetos já apareceu numa transição. A distribuição inicial indica onde começa a interação; o desconto será importante quando combinarmos recompensas ao longo do tempo. A tupla reúne a especificação da tarefa, em vez de substituir sua explicação.

Podemos colocar os mesmos conceitos lado a lado num ambiente de brinquedo e num LLM:

| Conceito | Corredor | Geração de tokens por LLM |
|---|---|---|
| Agente | sistema que escolhe movimentos conforme sua política | sistema de geração cuja política é parametrizada por um Transformer |
| Ambiente | casas e estados terminais | acréscimo de tokens, limite de comprimento, avaliador |
| Estado | índice da casa | prompt + prefixo gerado |
| Ação | esquerda / direita | próximo token |
| Recompensa | $+1$ no terminal à direita | por exemplo, se os testes passam ou como a resposta é pontuada |
| Episódio | caminho até um terminal | geração até EOS ou um limite de comprimento |

Na tarefa considerada aqui, um token de **fim de sequência** (EOS) marca a conclusão, assim como uma casa terminal encerra o caminho pelo corredor. Um limite externo de comprimento tem outra causa: a coleta para mesmo que o processo pudesse continuar. Por ora, basta manter distintas essas causas. O Módulo 2 mostrará por que isso importa ao estimar o retorno futuro.

Não confunda **recompensa** com **ambiente**. Um modelo de recompensa aprendido, uma suíte de testes unitários, um verificador matemático ou um usuário podem calcular a recompensa. O ambiente também inclui transições, restrições, estado oculto das ferramentas e tudo mais que determina a próxima etapa.

---

### Etapa 1.1.3 — Política: uma regra para escolher ações

Uma **política** é a regra pela qual um agente escolhe uma ação.

Uma política determinística retorna uma ação:

$$
a=\mu(s).
$$

Uma política estocástica define uma distribuição de probabilidades sobre as ações:

$$
\pi(a\mid s)\ge0,\qquad
\sum_{a\in\mathcal A}\pi(a\mid s)=1.
$$

Em RL profundo, a política costuma ser parametrizada por uma rede neural:

$$
\pi_\theta(a\mid s),
$$

em que $\theta$ denota os pesos treináveis. A rede primeiro produz pontuações das ações, essas pontuações são convertidas numa distribuição e, então, uma ação concreta é selecionada dessa distribuição.

A política é a distribuição inteira $\pi_\theta(\cdot\mid s)$, não a ação já selecionada. Uma execução específica produz uma amostra $a_t$; outra execução na mesma situação pode escolher diferente. A recompensa pertence ao outro lado da interação: avalia uma consequência e não é uma probabilidade atribuída pela política.

Para um LLM, isso separa verossimilhança de utilidade. Uma probabilidade alta de token diz que o modelo tende a produzir aquele token. Não diz que o programa completo passará nos testes. O aprendizado por recompensa pretende conectar essas inclinações às consequências importantes para a tarefa.

A estocasticidade não está presente apenas por “aleatoriedade”. Ela permite exploração, produz experiências diversas e permite que probabilidades relativas de ações mudem suavemente. Na inferência, uma política pode se tornar quase determinística, mas torná-la determinística cedo demais durante o treinamento pode eliminar alternativas úteis.

---

### Etapa 1.1.4 — Um LLM como política: a correspondência exata e sua fronteira

Agora podemos construir a ponte principal do curso.

Seja $x$ um prompt e $y_{<t}=(y_1,\ldots,y_{t-1})$ o prefixo gerado. Numa formulação em nível de token,

$$
s_t=(x,y_{<t}),\qquad a_t=y_t.
$$

O Transformer produz logits $z_\theta(s_t)$. Comecemos pela regra básica de amostragem: uma softmax comum, sem transformações adicionais de decodificação. A distribuição do próximo token é então

$$
\pi_\theta(a_t\mid s_t)=\operatorname{softmax}\!\left(z_\theta(s_t)\right)_{a_t}.
$$

Assim, um **LLM realmente é $\pi_\theta(a\mid s)$**: o contexto é o estado, o próximo token é a ação e os pesos do Transformer são os parâmetros da política. Dentro dessa abstração em nível de token, a correspondência é matemática, não metafórica.

![Um LLM como política de tokens](assets/rl-for-llm/en/module-01/M1_llm_policy_EN.png)

Produzir uma resposta específica exige selecionar cada token em sequência. Cada probabilidade é condicionada às escolhas já feitas; não são previsões independentes. Portanto, a probabilidade da resposta completa se fatoriza autorregressivamente:

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{<t}),
$$

e o logaritmo da probabilidade converte o produto numa soma:

$$
\log\pi_\theta(y\mid x)
 =\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Essas duas equações reaparecerão em métodos de gradiente de política e na regularização pela **divergência de Kullback–Leibler** (KL). Daremos nome aos algoritmos concretos de preferência e relativos a grupos depois de completar a formulação básica.

Duas fronteiras importam:

- Chamar um LLM de política descreve **como ele escolhe ações**; não afirma que seus pesos necessariamente foram treinados com RL. Um modelo pré-treinado já define uma política, embora tenha sido treinado por previsão do próximo token.
- Num sistema implantado, o LLM costuma ser **uma política ou um componente de política**, não o ambiente inteiro. Ferramentas externas, arquivos, navegadores, usuários e verificadores têm estado e dinâmica próprios.

“Um LLM é uma política” é, portanto, exato depois de especificar estado e ação. Temperatura e outras transformações de logits alteram a distribuição realmente usada para a seleção. Veremos temperatura na Aula 1.4 e o contrato completo da política comportamental no Módulo 6. A correspondência continua válida; precisamos apenas identificar de qual distribuição a ação foi realmente amostrada.

---

### Etapa 1.1.5 — Recompensa, retorno, desconto e objetivo do RL

Uma recompensa $r_{t+1}$ pertence a uma transição. O **retorno** é a recompensa futura acumulada a partir do instante $t$:

$$
G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k+1},\qquad
G_t=r_{t+1}+\gamma G_{t+1}.
$$

Aqui $\gamma\in[0,1]$ é o **fator de desconto**. Ele pode cumprir várias funções:

1. atribuir peso menor a consequências mais distantes;
2. controlar um horizonte efetivo de planejamento;
3. fazer convergir uma soma de horizonte infinito.

O treinamento de LLMs para respostas finitas costuma usar $\gamma=1$: EOS ou um comprimento máximo já limita o episódio, e a pontuação final se aplica à resposta inteira. Isso não é universal. Atraso, custo de tempo e risco de interrupção podem tornar significativo $\gamma<1$ em tarefas agênticas longas.

Para recompensas $[1,0,0,10]$ e $\gamma=0.9$,

$$
G_0=1+0.9\cdot0+0.9^2\cdot0+0.9^3\cdot10=8.29.
$$

O valor 8,29 descreve um episódio que já ocorreu. Uma política, porém, não é útil apenas porque uma vez produziu um bom resultado. Repeti-la pode levar a outras ações, condições iniciais e consequências. Portanto, passamos do resultado de uma trajetória ao resultado esperado da regra que gera trajetórias.

O objetivo do RL cabe numa linha:

$$
\max_\theta J(\theta)=\mathbb E_{\tau\sim p_\theta}\!\left[G_0(\tau)\right].
$$

Maximizamos o retorno esperado sobre as trajetórias induzidas pela política parametrizada. O ambiente pode ser estocástico, a política pode ser estocástica, ou ambos; $p_\theta(\tau)$ inclui esses mecanismos. Por isso, a realização de uma trajetória não basta para avaliar o objetivo. A política é avaliada pela distribuição de resultados que produz.

Leia em palavras: buscamos parâmetros de política sob os quais **as trajetórias produzidas por essa política no ambiente escolhido tenham retorno médio alto**.

A esperança inclui a aleatoriedade especificada pela tarefa: a situação inicial, as escolhas da política e as respostas do ambiente, quando forem estocásticas. Mesmo para um prompt fixo, um LLM pode produzir soluções diferentes. Uma resposta bem-sucedida não nos diz com que frequência o modelo terá sucesso; isso exige informação sobre a distribuição dos resultados.

O ciclo de feedback agora se fecha. Os parâmetros $\theta$ determinam a política, a política influencia as trajetórias coletadas e a experiência é usada para estimar o objetivo e construir uma atualização. O Módulo 4 explicará como obter essa atualização sem diferenciar o programa de testes. Aqui, o ponto importante é o que a atualização pretende melhorar.

#### Aprofundamento matemático: onde os parâmetros da política entram na distribuição de trajetórias

> Você pode pular esta seção na primeira leitura. O Módulo 4 deriva o gradiente de política e usa esta fatoração por completo.

Para um MDP finito e totalmente observável,

$$
p_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid s_t)P(s_{t+1}\mid s_t,a_t)P_R(r_{t+1}\mid s_t,a_t,s_{t+1}).
$$

Aqui, $P_R$ é a distribuição da recompensa; para uma recompensa determinística, ela se concentra num único valor. Nesta fatoração, a distribuição inicial, a dinâmica $P$ e a regra de recompensa $P_R$ são fixas em relação aos parâmetros da política $\theta$; a dependência desses parâmetros entra por meio de $\pi_\theta$. É uma hipótese da parametrização da tarefa, não a definição de aprendizado livre de modelo. Saber se o algoritmo usa um modelo do ambiente é outra questão, apresentada na Aula 1.3. Depois de uma atualização, as frequências das ações mudam, assim como os estados visitados, os erros e as recompensas. Um novo checkpoint de LLM gera uma nova distribuição de respostas e, numa tarefa agêntica, pode alcançar estados externos diferentes.

---

### Etapa 1.1.6 — Por que RL não é apenas “aprender sem resposta correta”

Volte ao programa avaliado pelos testes. A tarefa pode ter um resultado correto perfeitamente definido. Ainda assim, verificar um programa concluído não precisa informar ao aprendiz qual construção deveria ter escolhido no meio da geração. **Um critério de correção não é o mesmo que uma demonstração de decisões corretas.** Por isso, “RL não tem resposta correta” não é uma fronteira confiável.

No **aprendizado por imitação**, um especialista fornece ações ou soluções completas. Elas podem ser aprendidas por supervisão mesmo quando a tarefa é sequencial. A **clonagem comportamental** usa trajetórias, mas seu objetivo é a verossimilhança das ações do especialista nos dados registrados, não a maximização direta do retorno esperado da política atual.

No **RL off-line**, nenhuma nova interação está disponível durante a otimização. O aprendiz tem uma coleção fixa de trajetórias e consequências, mas o objetivo continua sendo melhorar as decisões segundo a recompensa. O ciclo de coleta fica fechado durante o aprendizado. Um registro fixo, ou a ausência de interação nova, não transforma por si só um problema de RL em cópia de demonstrações.

Um **bandido contextual** oferece uma formulação mais curta. Uma ação é escolhida para um contexto, recebe feedback e nenhuma decisão posterior dentro daquela rodada é modelada. O aprendizado por preferências fornece uma comparação explícita — a resposta A foi preferida à resposta B —, mas é a função de perda escolhida que determina como essa observação altera o modelo. Supervisão pareada não nomeia um único algoritmo universal de RL.

Em vez de decidir o rótulo antes de especificar o problema, este curso fará quatro perguntas:

1. **Que decisão a política toma?** Um token, uma resposta completa ou uma chamada de ferramenta?
2. **Que feedback está disponível?** Uma demonstração, uma preferência, uma recompensa aprendida ou um resultado verificável?
3. **Há consequências sequenciais e um problema de atribuição de crédito?**
4. **Quem gerou os dados?** Um conjunto fixo, a política atual, uma política antiga ou busca no momento da inferência?

Essas perguntas ajudam a ler um sistema; não são outra taxonomia para memorizar. No **RL on-line**, a política ajuda a determinar a próxima experiência coletada. O RL off-line remove essa oportunidade durante o treinamento. Nos dois cenários, ainda precisamos saber quais consequências devem melhorar e que evidências sustentam a melhoria.

> **Uma política escolhe ações; o ambiente determina consequências e recompensas; RL busca uma política com retorno esperado alto. O algoritmo concreto depende de como os dados são coletados e de como essa esperança é estimada.**

## Aula 1.2. Escolhendo uma formulação de RL para um LLM

A mesma geração pode ser descrita em várias resoluções. Às vezes, só nos importamos com uma resposta completa e sua pontuação. Às vezes, precisamos da probabilidade de cada token. O uso de ferramentas também introduz mudanças fora do texto. Vamos separar a escolha da escala das ações de outras duas questões: o que o agente observa e como o tempo passa entre decisões.

### Etapa 1.2.1 — Três abstrações úteis: resposta, token e macroação

Para o exemplo de programação, poderíamos inicialmente considerar apenas a resposta concluída e o resultado de seus testes. Depois, poderíamos abrir essa resposta em decisões token a token. Ou permitir que o modelo use ferramentas e revise o programa em resposta às saídas delas. Cada sistema contém um LLM, mas os limites de uma decisão e de uma trajetória são diferentes.

“Um LLM é um MDP” é, portanto, uma afirmação incompleta. Primeiro, escolha a **unidade da ação**; depois, especifique as informações disponíveis e a regra de transição. A tabela reúne três formulações úteis; não é uma escala de modelos simples a modelos superiores.

![Três abstrações para uma tarefa com LLM](assets/rl-for-llm/en/module-01/M1_llm_abstractions_EN.png)

| Formulação | Contexto ou estado | Ação | Transição | Útil para | O que deliberadamente oculta |
|---|---|---|---|---|---|
| **Bandido contextual** | prompt $x$ | resposta completa $y$ | nenhuma próxima decisão é modelada | aprendizado de preferências em turno único com recompensa terminal | atribuição de crédito por token e custo de decodificação |
| **MDP finito em nível de token** | prefixo completo $(x,y_{<t})$ | próximo token $y_t$ | acréscimo determinístico do token | log-probabilidades, KL, gradientes de política, comprimento da resposta | estado externo oculto e ações grosseiras |
| **Processo de decisão de Markov parcialmente observável (POMDP)** ou **semi-Markov (semi-MDP)** | observações, histórico, memória | mensagem, chamada de ferramenta ou macroação | um ambiente externo, possivelmente oculto, muda | navegadores, programação, jogos, diálogos longos | tratamento explícito do tempo, falhas de ferramentas e observabilidade parcial |

#### O que cada nome realmente afirma

Depois de escolher a escala da ação, restam duas perguntas: o que o agente sabe sobre a situação e quanto tempo passa entre decisões? É aí que MDPs, POMDPs e semi-MDPs diferem. Resposta versus token é uma escolha de escala; observabilidade e duração são propriedades da formulação resultante.

Num **MDP**, o estado escolhido contém tudo o que é relevante para a distribuição da próxima transição e recompensa. Uma vez fixado esse estado, o histórico anterior não deveria acrescentar informação preditiva. Na autorregressão pura sob regras fixas, o prefixo completo $(x,y_{<t})$ fornece tal estado: o token selecionado é simplesmente acrescentado. A Etapa 1.1.2 apresenta a definição formal.

Um **POMDP** mantém um modelo de Markov para o estado oculto do ambiente, mas não expõe todo esse estado ao agente. Uma **observação** pode ser incompleta ou ruidosa: um arquivo ainda não foi lido, um serviço remoto tem estado desconhecido ou a intenção do usuário continua incerta. As decisões precisam se basear no histórico e na memória disponíveis. Isso não significa que o passado seja inútil; significa que a entrada visível no momento pode não revelar o estado do mundo externo.

Um **semi-MDP** aborda a duração. Um modelo de Markov é definido em épocas de decisão, mas as ações entre elas podem levar tempos diferentes. Uma chamada de um segundo e outra de um minuto ocupam, cada uma, uma entrada no registro de ações, mas consomem quantidades diferentes do orçamento de tempo. Sua duração pode, portanto, importar para o custo e para a avaliação das consequências posteriores.

Observabilidade parcial e duração variável podem coexistir. Contabilizar o tempo não revela informações ocultas, e fornecer mais memória a um agente não torna suas ferramentas igualmente rápidas. O Módulo 11 desenvolverá essas características para RL agêntico. Aqui, basta saber qual parte do problema cada nome descreve.

#### Uma resposta completa como uma ação

Seja $x$ um prompt, $y$ uma resposta completa e $r(x,y)$ uma recompensa. Então

$$
J(\theta)=\mathbb E_{x\sim\mathcal D,\,y\sim\pi_\theta(\cdot\mid x)}[r(x,y)].
$$

Esta é uma representação de bandido contextual. É conveniente para derivar um objetivo no nível da resposta: um contexto produz uma macroação e uma recompensa. Não afirma que a resposta apareça fisicamente em uma única etapa; a decodificação interna foi deliberadamente condensada.

#### Um token como ação

Seja

$$
s_t=(x,y_{<t}),\qquad a_t=y_t,\qquad s_{t+1}=s_t\mathbin{\Vert}a_t.
$$

Até EOS, a transição é determinística: o token selecionado é acrescentado ao prefixo. Esse modelo é natural para log-probabilidades, KL, gradientes de política e comprimento da resposta. Se o prefixo completo contém todas as informações relevantes para a tarefa escolhida, a formulação é Markov.

#### Uma mensagem ou chamada de ferramenta como ação

Depois de uma chamada ao navegador, shell ou executor de testes, o mundo externo muda: um arquivo foi sobrescrito, um servidor retornou um erro ou o usuário esclareceu o objetivo. A janela de mensagens disponível ao agente não precisa revelar o estado externo completo; por isso, um POMDP pode ser uma formulação útil. Se as ações tiverem durações diferentes — por exemplo, uma chamada leva um segundo e outra inclui um minuto de trabalho interno —, um semi-MDP pode ser mais natural que um modelo de tokens.

**Regra do curso:** antes de uma equação importante, declararemos o que conta como estado, ação e recompensa. O mesmo LLM pode ser uma política nas três formulações, mas o significado de trajetória e a dificuldade de atribuir crédito mudam.

---

### Etapa 1.2.2 — Recompensa esparsa, atribuição de crédito e custo de execução

Um **rollout** é uma trajetória produzida pela política: uma resposta completa ou uma sequência de ações de um agente num ambiente.

Muitas tarefas com LLM só revelam a recompensa no fim da execução:

- os testes unitários passaram?
- a resposta numérica final correspondeu ao resultado?
- o agente concluiu a tarefa no navegador?
- um avaliador preferiu uma resposta à outra?

Esse feedback é uma **recompensa esparsa**, muitas vezes uma **recompensa terminal**. Se uma resposta contém mil tokens e recebe apenas 0 ou 1 no final, o problema de atribuição de crédito aparece imediatamente: quais decisões causaram o sucesso ou a falha?

Uma pontuação final comprime muitas decisões. Um erro pode ter surgido cedo e só ficar visível na linha final; uma resposta bem-sucedida pode conter passos essenciais junto com outros desnecessários. Surgem duas tarefas relacionadas: reduzir a variação aleatória do sinal de aprendizado e obter informações mais locais sobre as consequências das decisões.

Uma **função de valor** e um **crítico** estimam o resultado futuro esperado a partir da situação atual. Fornecem uma referência para avaliar se o retorno observado foi melhor ou pior que o esperado. Comparar várias respostas ao mesmo prompt produz uma **linha de base de grupo**, mantendo a comparação dentro de um contexto comum. Essa comparação pode ajudar a organizar o sinal sem identificar o token específico responsável pelo sucesso.

**Recompensas de processo** fornecem feedback antes do final quando uma propriedade intermediária pode ser avaliada com confiabilidade. Decomposição de tarefas e projeto deliberado de recompensas podem associar feedback a ações maiores. Esses mecanismos fazem trabalhos diferentes: uma referência mais útil, uma estimativa menos ruidosa e uma observação adicional sobre o processo da solução não são a mesma melhoria.

#### Prévia dos gradientes de política

> Você pode pular esta seção na primeira leitura. O Módulo 4 apresenta a derivação completa.

Em muitos métodos de gradiente de política, a contribuição de uma ação selecionada tem a forma

$$
A_t\,\nabla_\theta\log\pi_\theta(a_t\mid s_t),
$$

em que $A_t$ é a **vantagem**: quanto melhor ou pior foi a ação selecionada em relação a uma linha de base esperada. Na forma mais simples do REINFORCE, um retorno final afeta as log-probabilidades de todas as ações da trajetória. O estimador pode não ter viés e, ainda assim, apresentar alta variância.

Nenhum desses métodos transforma uma recompensa ruim no objetivo correto. Feedback mais denso ou menos ruidoso só ajuda a otimizar aquilo que foi de fato especificado.

Há também um custo de sistema. Num MDP abstrato em nível de token, “acrescentar um token” é quase gratuito, mas selecioná-lo exige uma passagem direta por um modelo grande. Para respostas longas, a geração de rollouts costuma ser o custo dominante. RL agêntico acrescenta latência de ferramentas, sandboxing, rede e novas tentativas. Eficiência estatística de amostras e vazão do sistema de inferência, portanto, convergem num único problema de engenharia.

---

## Aula 1.3. Um mapa moderno do pós-treinamento de LLMs

O vocabulário agora nos permite comparar métodos sem tratar seus nomes como definições. Primeiro distinguiremos operações realizadas em modelos e respostas. Depois perguntaremos quais questões clássicas de RL continuam se aplicando e o que sistemas de linguagem acrescentam. As tabelas são um mapa para leitura posterior, não uma exigência de dominar todos os algoritmos antes de continuar.

### Etapa 1.3.1 — Onde RL se encaixa no ciclo de vida de um LLM

Pense em várias operações, não numa sequência obrigatória de etapas de treinamento. Um modelo pode aprender continuações a partir de um corpus. Pode aprender a reproduzir demonstrações. Pode ser treinado com comparações entre respostas concluídas. Pode gerar respostas novas, receber feedback e atualizar sua política. Ou o sistema pode manter os pesos e selecionar uma resposta entre várias tentativas.

A primeira distinção é **que informação é fornecida e o que muda depois**. O **ajuste fino supervisionado (SFT)** fornece demonstrações do comportamento desejado. A **otimização direta por preferências (DPO)** usa pares de respostas preferidas e rejeitadas. O **aprendizado por reforço a partir de feedback humano (RLHF)** conecta feedback humano à melhoria da política; um pipeline conhecido primeiro treina um modelo de recompensa a partir de comparações.

**Otimização de política proximal (PPO)** e **otimização de política relativa a grupos (GRPO)** nomeiam mecanismos de atualização. **Aprendizado por reforço com recompensas verificáveis (RLVR)** responde a outra pergunta: de onde vem a pontuação? Ela é fornecida por um procedimento de verificação executável ou especificado explicitamente de outra forma. A **divergência de Kullback–Leibler (KL)** mede diferença entre distribuições e costuma ser usada para penalizar o afastamento de uma política de referência.

Ainda não precisamos derivar os algoritmos. Comece pelas duas últimas colunas da tabela: é necessário coletar respostas novas e os parâmetros são atualizados? Depois, leia os dados e objetivos associados a cada operação.

| Operação | Dados e feedback | Quantidade otimizada | Exige novas gerações da política atual? | Atualiza parâmetros? |
|---|---|---|---|---|
| **Pré-treinamento** | sequências de texto; observa-se o próximo token | log-verossimilhança / entropia cruzada | não; o corpus é fixo | sim |
| **SFT / clonagem comportamental** | demonstrações de respostas ou ações desejadas | verossimilhança das demonstrações | não | sim |
| **DPO como exemplo de otimização direta por preferências** | pares fixos de respostas preferida/rejeitada | perda de preferência pareada em relação a uma política de referência | não durante a própria atualização | sim |
| **PPO-RLHF ou GRPO/RLVR** | respostas ou trajetórias da política atual ou recente, mais uma recompensa ou verificador | recompensa esperada, frequentemente com regularização KL | sim | sim |
| **Best-of-N** | $N$ candidatos mais um avaliador ou verificador | seleção de candidato com modelo fixo | são necessárias gerações para a solicitação | não |

**Pós-treinamento não é um único ciclo específico de RL.** Demonstrações e preferências fixas podem contribuir para um sistema, mas sustentam objetivos diferentes. Dados fixos, por si só, não demarcam a fronteira do RL; o RL off-line já mostrou por quê. Best-of-N difere ainda antes: escolhe uma resposta com pesos congelados, então a seleção não se transforma automaticamente em comportamento aprendido pelo modelo.

O mesmo verificador de programas pode servir a dois propósitos. Na inferência, ajuda a escolher uma resposta para esta solicitação. Durante o treinamento, seu resultado contribui para mudar a distribuição das respostas futuras. A fonte de feedback pode ser idêntica, enquanto a operação realizada no modelo é diferente.

Esta tabela é um mapa inicial das operações. As seções seguintes acrescentam as coordenadas necessárias para interpretar um algoritmo: quem produziu os dados, quais componentes aprendem e quais hipóteses conectam o feedback à atualização. O nome do método não é uma descrição completa do experimento.

> **Leitura adicional:** arquitetura Transformer, pré-treinamento e SFT são abordados em *LLMs Modernos*. Aqui, são apresentados apenas na profundidade necessária para um percurso autossuficiente de RL.

---

### Etapa 1.3.2 — O que mudou depois do RL clássico: marcos históricos

Os modelos de linguagem não eliminaram as questões antigas de RL. Como avaliar uma decisão antes do fim da trajetória? Como o aprendiz deve explorar uma alternativa sobre a qual sabe pouco? O que pode inferir de uma experiência produzida por outra regra de comportamento? Equações de Bellman, funções de valor e gradientes de política foram desenvolvidos para tratar questões desse tipo, que continuam relevantes.

Os objetos concretos mudaram. Uma ação agora pode ser um token ou uma chamada de ferramenta. O feedback pode vir de comparações ou de um verificador executável. Coletar um episódio pode exigir inferência autorregressiva cara. A história a seguir não substitui um RL obsoleto por uma nova tecnologia; acompanha mecanismos conhecidos à medida que mudam de cenário e implementação.

| Ano | Trabalho ou linha de referência | O que permanece neste curso |
|---|---|---|
| 2015 | **rede Q profunda (DQN)** em Atari | aprendizado profundo de valores e replay como linha clássica off-policy |
| 2016–2018 | AlphaGo / AlphaZero | autojogo, aprendizado de política/valor e **busca em árvore de Monte Carlo (MCTS)** como componentes separados de sistema |
| 2017 | PPO | rollouts próximos/on-policy e várias épocas sobre um objetivo substituto recortado |
| 2022 | InstructGPT | pipeline prático SFT → modelo de recompensa → PPO-RLHF |
| 2023 | DPO | objetivo pareado direto derivado de uma formulação de preferência/RLHF regularizada por KL |
| 2024 | DeepSeekMath | GRPO: otimização semelhante a PPO com linha de base de grupo e sem crítico treinado separadamente |
| 2025 | **Decoupled Clip and Dynamic sAmpling Policy Optimization (DAPO)**, **GRPO Done Right (Dr. GRPO)** e **Group Sequence Policy Optimization (GSPO)** | alterações diferentes em clipping, normalização, seleção de grupos e nível da razão de importância |
| 2025–2026 | relatórios de modelos e agentes abertos | ênfase crescente em ambientes interativos, ferramentas e trajetórias longas |

As fontes primárias e o status exato de cada afirmação estão listados em `Module_1_Sources.md`.

> **Retrato da fronteira — 14/07/2026.** Relatórios públicos não revelam um único pipeline universal de pós-treinamento. Descrevem várias famílias coexistentes: treinamento com dados fixos de preferências; otimização PPO/GRPO sobre rollouts novos; RLVR para matemática e código; e RL interativo para uso de ferramentas e tarefas agênticas. O Qwen3 relata um projeto unificado de raciocínio/não raciocínio; o Kimi K2/K2.5 relata etapas conjuntas de RL, incluindo ambientes reais e sintéticos; o GLM-5 relata infraestrutura assíncrona de RL e treinamento em trajetórias longas de tarefas agênticas. São **afirmações feitas por relatórios técnicos primários**, não confirmação independente de uma receita completa e nem evidência de que “todo o setor treina da mesma maneira”.

Leia esses marcos pelas perguntas que abordam, e não como uma sequência de vencedores. DQN ilustra estimativa de valor, PPO atualiza a partir de experiências recentes, InstructGPT atribui uma função a uma recompensa aprendida num sistema de linguagem, e DPO e métodos relativos a grupos alteram partes diferentes da construção do aprendizado. As derivações vêm mais adiante. Por ora, a história explica por que RL clássico, proveniência dos dados e infraestrutura pertencem ao mesmo curso.

---

### Etapa 1.3.3 — Eixos clássicos e seus limites

Saber que um sistema contém uma rede neural e recebe recompensa não basta para explicar como funciona. Precisamos perguntar se ele prevê consequências das ações, o que aprende e de quem vem a experiência que fornece a atualização. As coordenadas clássicas fazem perguntas diferentes sobre um sistema; não são categorias mutuamente exclusivas numa única classificação.

| Eixo | Pergunta | Exemplos |
|---|---|---|
| **livre de modelo / baseado em modelo** | usa-se um modelo da dinâmica para planejar consequências? | PPO é livre de modelo; MCTS com modelo de transição é planejamento baseado em modelo |
| **baseado em valor / baseado em política / ator-crítico** | qual objeto é aprendido para escolher ações? | DQN; REINFORCE; PPO |
| **on-policy / off-policy** | quão próximos estão os dados da política atualizada? | REINFORCE e PPO são próximos/on-policy; DQN é off-policy |
| **on-line / off-line** | coletam-se interações novas durante o treinamento? | RL on-line; RL off-line a partir de trajetórias fixas |

Comece pelo objeto aprendido. Métodos **baseados em valor** estimam o resultado futuro de um estado ou ação, por exemplo $Q(s,a)$, e usam essa estimativa para selecionar ações. Métodos **baseados em política** alteram diretamente a regra $\pi_\theta$. Um método **ator-crítico** aprende ambos: o ator seleciona ações, enquanto o crítico estima consequências esperadas e ajuda a construir um sinal de aprendizado com menor variância. Os Módulos 2 e 4 desenvolverão essas estimativas.

Depois, considere a experiência. O aprendizado **on-line** permite novas interações durante o treinamento; o aprendizado **off-line** começa a partir de uma coleção fixa. **On-policy versus off-policy** pergunta outra coisa: a política avaliada ou melhorada corresponde à política que gerou os dados? Por exemplo, um buffer de replay alimentado continuamente pode conter experiências de várias versões de um agente. A interação continua, mas muitos registros já não descrevem seu comportamento atual. Off-line e off-policy são conceitos relacionados, não intercambiáveis.

Mesmo “dados da política atual” não significa usar cada exemplo uma só vez. PPO coleta um lote com $\pi_{\text{old}}$ e depois executa várias épocas de minibatches enquanto atualiza $\pi_\theta$. Depois da primeira mudança, a distribuição registrada já não corresponde literalmente à distribuição dos novos pesos. A Etapa 1.3.5 esclarecerá como interpretar a restrição de atualização; o Módulo 4 explicará seu mecanismo.

Por fim, o **modelo** em RL baseado em modelo é um modelo das consequências ambientais usado para planejamento. Um modelo de linguagem grande não é baseado em modelo apenas por ser grande ou chamado de modelo. Ele pode selecionar comandos sem prever a dinâmica externa. A classificação diz respeito ao uso que o sistema faz de um modelo de transição, não ao rótulo atribuído à sua rede neural.

---

### Etapa 1.3.4 — Cinco coordenadas adicionais para sistemas com LLMs

O mapa clássico descreve mecanismos de aprendizado, mas um sistema de linguagem pode combinar várias etapas, algumas sem aprendizado algum. Uma única pontuação de qualidade também pode vir de testes, de uma comparação humana ou de outro LLM. Para reconstruir o processo, amplie as perguntas da primeira aula às fronteiras entre os componentes:

1. **Fonte do feedback:** demonstração, par de preferências, recompensa aprendida, avaliação de LLM, verificador baseado em regras ou resultado do ambiente?
2. **Origem dos dados:** conjunto fixo, rollouts novos da política atual, rollouts de uma política antiga, buffer de replay ou candidatos apenas na inferência?
3. **Unidade da decisão:** token, sequência, chamada de ferramenta ou trajetória longa?
4. **O que é atualizado:** política, crítico/valor, modelo de recompensa, política de referência, vários componentes ou nada?
5. **Onde ocorre a otimização:** nos parâmetros durante o treinamento ou em busca e seleção durante a inferência?

![Um mapa dos métodos de pós-treinamento](assets/rl-for-llm/en/module-01/M1_method_map_EN.png)

Cada pergunta separa operações que parecem semelhantes à distância. O mesmo avaliador pode filtrar exemplos de treinamento ou fornecer uma recompensa de RL, mas esses usos alteram partes diferentes do sistema. Uma resposta completa pode ser a unidade de recompensa, enquanto sua probabilidade é calculada token a token. Treinar um modelo de recompensa não significa que a política de linguagem já tenha sido atualizada.

O mapa, portanto, não é uma escada do “pior” ao “melhor”. SFT, DPO, PPO, GRPO e Best-of-N podem coexistir e cumprir funções diferentes. Quando surgir o nome de um método novo, reconstruir essas funções é mais útil do que tentar colocá-lo num ranking.

---

### Etapa 1.3.5 — SFT, DPO, PPO-RLHF, GRPO/RLVR e Best-of-N

Agora podemos montar uma comparação de referência. A Etapa 1.3.1 separou operações em modelos e respostas. Esta tabela aplica as mesmas perguntas a métodos específicos, enfatizando componentes aprendidos adicionais e o significado preciso de atualização.

| Método | Dados | Feedback e objetivo | Rollouts novos no treinamento | Outros modelos treináveis | Caracterização precisa |
|---|---|---|---|---|---|
| **SFT** | demonstrações fixas | máxima verossimilhança em nível de token | não | nenhum | clonagem comportamental supervisionada, não RL |
| **DPO** | pares fixos de preferências | perda pareada direta em relação a uma política de referência | não | nenhum modelo de recompensa ou crítico separado | otimização de preferências off-line derivada de uma formulação de RLHF regularizada por KL; não é RL off-line clássico |
| **PPO-RLHF** | rollouts da política | recompensa aprendida + KL ou restrições + objetivo substituto PPO | sim | geralmente um modelo de recompensa e um crítico/valor | pipeline ator-crítico próximo/on-policy |
| **Família GRPO em RLVR** | grupos de candidatos para um prompt | recompensa verificável ou escalar + vantagem relativa ao grupo + objetivo semelhante a PPO | geralmente sim | GRPO canônico não tem crítico aprendido | RLVR descreve o regime de feedback; GRPO é um algoritmo; não ter crítico não significa não ter linha de base |
| **Best-of-N** | $N$ candidatos no momento da inferência | avaliador ou verificador seleciona o melhor | não é questão de treinamento | nenhum | busca ou seleção em tempo de inferência com parâmetros congelados |

#### Por que DPO não deve ser chamado simplesmente de RL off-line

“Off-line” informa primeiro que os dados já foram coletados. Não especifica seu conteúdo nem a função de perda. RL off-line clássico estuda melhoria de políticas a partir de registros fixos de interações e recompensas, sobretudo quando uma política nova pode selecionar ações mal representadas no registro. Muitos métodos conhecidos usam estimativas de valor e atualizações de Bellman, mas essas operações não definem todo o campo.

DPO, no cenário considerado aqui, recebe pares de respostas comparadas e otimiza diretamente um objetivo de política pareado. Sua conexão com RLHF vem da derivação, não apenas da existência de um arquivo de dados estático. Por isso, usaremos a descrição mais informativa: **otimização direta de preferências off-line derivada de uma formulação de RLHF regularizada por KL**. O Módulo 8 apresenta os detalhes. Nesta etapa, o importante é não tratar todos os métodos de dados fixos como um único algoritmo.

#### O que on-policy significa para PPO e GRPO

Rollouts normalmente são gerados por um retrato da política atual ou recente $\pi_{\text{old}}$, enquanto $\pi_\theta$ é atualizada. O objetivo substituto recortado remove o incentivo a certas mudanças adicionais da razão; não garante que as razões reais ou a KL permaneçam dentro de um limite fixo. Várias épocas e sistemas assíncronos de rollout introduzem algum componente defasado ou off-policy; a defasagem aceitável faz parte da especificação do algoritmo.

#### Por que não existe uma única linha evolutiva “depois de GRPO”

Vários métodos posteriores revisitam componentes diferentes do GRPO. O DAPO altera o clipping e remove dinamicamente grupos pouco informativos; o Dr. GRPO remove normalizações contestadas; o GSPO move a razão de importância e o clipping para o nível da sequência. Eles respondem a perguntas diferentes sobre como construir uma atualização, não a uma pergunta sobre qual método é o mais novo.

Na primeira leitura, não é necessário destrinchar cada modificação. Guarde a ideia organizadora: dois algoritmos podem usar as mesmas respostas e recompensas, mas atribuir pesos diferentes às suas contribuições. O Módulo 9 derivará e comparará essas escolhas depois que a maquinaria necessária estiver apresentada.

---

### Etapa 1.3.6 — Percurso do curso e divisão de trabalho com cursos relacionados

| Módulo | Pergunta principal |
|---|---|
| 1 | como entrar na linguagem de RL e escolher uma formulação de LLM |
| 2 | como MDPs, equações de Bellman, $V$ e $Q$ formalizam uma tarefa sequencial |
| 3 | como exploração, bandidos e orçamentos de amostragem se conectam à geração de candidatos |
| 4 | de onde vêm os gradientes de política e como REINFORCE leva a PPO |
| 5 | o que muda com imitação, dados off-policy e RL off-line |
| 6 | como calcular log-probabilidades de tokens, KL e objetivos de sequência para LLMs |
| 7 | como são construídos dados de preferência e modelos de recompensa |
| 8 | como funcionam PPO-RLHF, DPO e métodos diretos de preferência |
| 9 | como GRPO, DAPO, Dr. GRPO, GSPO e RLVR são derivados e estabilizados |
| 10 | o que pertence à busca em tempo de teste, modelos de recompensa de processo e escalonamento de inferência |
| 11 | como formular interação multietapas com ferramentas e ambientes |
| 12 | como separar infraestrutura de rollout, inferência e treinamento |
| 13 | como avaliar uma política sem autoengano e detectar exploração da recompensa |

As referências cruzadas oferecem aprofundamento, não preenchem lacunas lógicas.

- **Teoria da Informação para ML, Módulo 2:** entropia e unidades;
- **Teoria da Informação para ML, Módulo 3:** entropia cruzada e KL;
- **Teoria da Informação para ML, Módulo 8:** máxima entropia, softmax, inclinação de Gibbs e o ótimo exato regularizado por KL;
- **LLMs Modernos:** arquitetura Transformer, pré-treinamento, SFT, inferência e visão geral de agentes e uso de ferramentas.

O texto principal de *RL for LLM* permanece autossuficiente. Os cursos relacionados oferecem tratamentos mais profundos de componentes matemáticos ou arquiteturais específicos, mas a explicação necessária para continuar este curso não é delegada a eles.

---

## Aula 1.4. O contrato prático e os primeiros experimentos numéricos

Agora podemos calcular alguns dos objetos do mapa. O primeiro experimento altera a distribuição de ações produzida a partir de logits fixos; o segundo mede o retorno de uma regra de comportamento fixa. Nenhum deles é uma atualização de pesos causada por recompensa. Mantê-los separados facilitará o entendimento dos algoritmos de aprendizado posteriores.

### Etapa 1.4.1 — Quatro níveis de prática

O Módulo 1 precisa apenas do **Nível A: navegador e CPU local**. Não é necessário baixar um modelo grande nem ter GPU. Calcularemos pequenas distribuições e repetiremos episódios do corredor, mantendo os resultados independentes de uma pilha de treinamento complicada.

Os demais níveis orientam módulos posteriores; não é necessário preparar todo o equipamento agora. A prática é opcional para concluir formalmente o curso, mas transforma definições em habilidades de trabalho.

Primeiro, vamos expandir as abreviações computacionais.

- **unidade central de processamento** (CPU);
- **unidade de processamento gráfico** (GPU);
- **interface de programação de aplicações** (API);
- **memória de acesso aleatório de vídeo** (VRAM), disponível numa GPU.

| Nível | Ambiente | Objetivo | O que conta como resultado |
|---|---|---|---|
| **A** | Questionários neste site ou Stepik; código local em CPU | funções, mini-MDPs, estimadores, testes unitários | testes passam e números são reproduzíveis |
| **B** | Colab T4 gratuito | execução exploratória ou didática de um modelo aberto | notebook roda do início ao fim; métricas e configuração são salvas |
| **B+** | API paga de um grande provedor | rota alternativa de agente ou avaliação sem modelo local grande | provedor, identificador do modelo, data, parâmetros de decodificação, saídas brutas e custo registrados |
| **C** | GPU paga ou várias GPUs | execução completa opcional ou projeto final | dados, etapas, checkpoints e protocolo de avaliação declarados são concluídos |

Exercícios posteriores de DPO, modelo de recompensa, GRPO e RL agêntico terão pelo menos dois modos:

- um **perfil exploratório** que verifica o pipeline completo em pequena escala;
- um **perfil educacional completo** que produz uma curva ou estimativa significativa e relata honestamente VRAM, tempo e custo.

Uma execução exploratória não é apresentada como reprodução de artigo. O Módulo 1 exige apenas o Nível A.

Configuração local mínima:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install numpy matplotlib
```

O código de referência verificado está em `module_1_reference.py`.

---

### Etapa 1.4.2 — Softmax com temperatura: uma primeira política computável

Suponha que o modelo produza $K$ logits $z=(z_1,\ldots,z_K)$. Um logit é uma pontuação de ação não normalizada. A política com temperatura é

$$
\pi_i(T)=\frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)},\qquad T>0.
$$

A exponenciação transforma diferenças de pontuação em razões de pesos positivos, e o denominador normaliza esses pesos para que somem um. A exponenciação direta pode transbordar com logits grandes. Subtrair a mesma pontuação máxima de cada logit introduz um fator comum que se cancela entre numerador e denominador, deixando a distribuição inalterada.

Uma forma numericamente estável subtrai o maior logit:

$$
\pi_i(T)=\frac{\exp((z_i-\max_j z_j)/T)}{\sum_k\exp((z_k-\max_j z_j)/T)}.
$$

Uma temperatura $T$ pequena concentra a probabilidade nas ações de logit alto. Uma temperatura grande deixa a distribuição mais uniforme. Esta é uma das maneiras mais simples de entender uma política como uma distribuição completa, em vez de “o token selecionado”.

Quão concentrada é a distribuição sobre as ações? A **entropia** mede essa incerteza calculando a média de $-\ln\pi_i(T)$ segundo as próprias probabilidades das ações. Uma escolha quase predeterminada tem pouca incerteza; uma escolha uniforme entre várias alternativas tem mais. Isso descreve a dispersão da seleção, não a qualidade do resultado. Uma política muito aleatória pode ter entropia alta e ainda falhar frequentemente.

A entropia da política em nats é

$$
H(T)=-\sum_i\pi_i(T)\ln\pi_i(T),\qquad 0\le H(T)\le\ln K.
$$

Um nat é a unidade associada ao logaritmo natural. O limite superior $\ln K$ é atingido pela distribuição uniforme. O limite inferior descreve uma escolha certa; com logits finitos e temperatura positiva, uma softmax comum se aproxima desse limite quando há um máximo único.

Escreva a soma de normalização como $Z(T)=\sum_j\exp(z_j/T)$. Então $\log\pi_i(T)=z_i/T-\log Z(T)$. Substituir isso na definição de entropia produz a primeira igualdade abaixo. A derivação também precisa considerar que as próprias probabilidades mudam. Para **logits finitos fixos, sem top-k, top-p ou outras transformações**, o resultado é

$$
H(T)=\log Z(T)-\frac{\mathbb E_{\pi_T}[z]}{T},\qquad
\frac{dH}{dT}=\frac{\operatorname{Var}_{\pi_T}(z)}{T^3}\ge0.
$$

O numerador da derivada é a variância dos logits sob a distribuição atual. Ele é não negativo, e $T^3>0$, portanto a entropia não pode diminuir quando a temperatura aumenta. Quando todos os logits são iguais, a distribuição já é uniforme e a temperatura nada muda. É uma propriedade exata da função especificada, não uma promessa de que maior temperatura melhore as respostas.

![Entropia de uma política com temperatura](assets/rl-for-llm/en/module-01/M1_temperature_entropy_EN.png)

**Limite da afirmação.** Uma API real pode combinar `temperature` com top-p, top-k, penalidades de repetição, filtros de segurança e transformações específicas do provedor. A equação descreve a softmax pura com temperatura aplicada a um conjunto de logits, não todo o pipeline de decodificação.

> **Leitura adicional:** *Teoria da Informação para ML*, Módulo 2 aborda entropia; o Módulo 8 deriva a softmax como solução de máxima entropia ou de Gibbs.

---

### Etapa 1.4.3 — Experimento reproduzível: $T\mapsto H(T)$

Para logits $z=(2,1,0,-1)$:

| $T$ | $H(\pi_T)$, nats | $H/\ln4$ |
|---:|---:|---:|
| 0.25 | 0.093113 | 0.0672 |
| 0.50 | 0.455429 | 0.3285 |
| 1.00 | 0.947537 | 0.6835 |
| 2.00 | 1.245050 | 0.8981 |
| 4.00 | 1.348243 | 0.9726 |
| 10.00 | 1.380071 | 0.9955 |

Leia as duas pontas da tabela. Com temperatura 0,25, quase toda a seleção se concentra na ação de maior logit, então a entropia é pequena. Com temperatura 10, a distribuição fica próxima da uniforme: 1,380071 está perto do máximo para quatro ações. A última coluna expressa o mesmo comportamento como fração desse máximo.

Todas as linhas usam **os mesmos logits**. Nenhum modelo foi treinado e nenhum peso foi atualizado; apenas mudou a transformação das pontuações em probabilidades de seleção. Essa distinção simples separará mais adiante mudanças introduzidas pela decodificação de mudanças aprendidas por otimização.

Código mínimo:

```python
from __future__ import annotations

import numpy as np

def softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("logits must be a non-empty 1D array")
    if not np.isfinite(logits).all():
        raise ValueError("logits must be finite")
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    scaled = logits / temperature
    scaled -= scaled.max()
    weights = np.exp(scaled)
    return weights / weights.sum()

def policy_entropy(logits: np.ndarray, temperature: float) -> float:
    p = softmax_with_temperature(logits, temperature)
    positive = p > 0
    return float(-(p[positive] * np.log(p[positive])).sum())
```

No material prático, essas funções viram pequenos exercícios verificados com explicações comentadas. Eles testam não só a fórmula, mas também os cuidados numéricos: $T\le0$, vetor vazio e `nan` devem gerar erros claros, enquanto logits em torno de 1000 ainda precisam produzir probabilidades finitas.

---

### Etapa 1.4.4 — Retorno e avaliação Monte Carlo num corredor

O exemplo clássico é uma caminhada aleatória simétrica por cinco casas:

```text
terminal           início             terminal, recompensa +1
   [0] ---- [1] ---- [2] ---- [3] ---- [4]
```

A ação `0` move para a esquerda e a ação `1`, para a direita. O episódio termina em 0 ou 4; chegar a 4 dá recompensa $+1$.

![Um corredor semicaricatural para o primeiro exemplo de RL](assets/rl-for-llm/en/module-01/M1_corridor_world_EN.png)

O corredor é intencionalmente pequeno, mas já contém os objetos de RL necessários: o estado é a casa atual, a ação é um passo à esquerda ou à direita, a recompensa é o evento de alcançar o terminal direito e uma trajetória é todo o caminho antes da parada. A questão não é que este seja um ambiente realista; é que podemos verificar a fórmula antes de transferir a mesma lógica a tokens, respostas e rollouts de LLM.

A regra de comportamento permanece fixa durante todo o experimento: em cada casa não terminal, o agente escolhe esquerda ou direita com a mesma probabilidade. Não melhoramos essa regra após observar os episódios; medimos o que ela alcança. As recompensas não são descontadas, com $\gamma=1$.

A **função de valor de estado** é o retorno esperado a partir de um estado:

$$
V^\pi(s)=\mathbb E_\pi[G_0\mid s_0=s].
$$

A casa inicial é simétrica em relação aos terminais, e a regra de movimento trata as duas direções igualmente. Sem um limite artificial de comprimento, a caminhada alcança um terminal com probabilidade um. A simetria atribui a mesma probabilidade a cada terminal, mas apenas o direito dá recompensa. A política equiprovável iniciada no centro tem

$$
V^\pi(2)=0.5.
$$

O código trunca o episódio após 20 ações, portanto o valor exato do protocolo executado é ligeiramente menor:

$$
V_{20}^\pi(2)=\Pr(\text{alcançar 4 até a ação 20})=\frac{1023}{2048}=0.49951171875.
$$

A fração pode ser entendida em pares de movimentos. Começando no centro, um par de movimentos alcança um terminal ou retorna ao centro. A probabilidade de voltar ao centro é $1/2$. Permanecer dentro do corredor após vinte movimentos exige sobreviver a dez desses pares, evento com probabilidade $2^{-10}$. A massa de probabilidade restante se divide igualmente entre os terminais; portanto, a probabilidade de chegar ao direito é $\tfrac12(1-2^{-10})$, a fração acima.

Este experimento mede **sucesso em até vinte ações**. A notação $V_{20}^\pi$ refere-se a esse protocolo; ao tratá-lo como tarefa de horizonte finito, o orçamento restante também pertence ao estado. Isso não determina valor de continuação zero para toda trajetória tecnicamente interrompida. Se a tarefa original permitir mais interação, sua avaliação precisa contabilizar em separado o que ocorre além do limite de coleta. O Módulo 2 desenvolverá essa distinção.

A diferença numérica é pequena, mas o ponto metodológico importa: compare o experimento com a tarefa realmente executada, não com uma tarefa quase idêntica sem limite de horizonte.

O **método Monte Carlo** estima uma esperança pela média de episódios independentes:

$$
\widehat V_N=\frac1N\sum_{i=1}^{N}G_0^{(i)}.
$$

Aqui, o retorno é Bernoulli com $p=1023/2048$; portanto, o erro padrão para $N=1000$ é aproximadamente

$$
\sqrt{\frac{p(1-p)}{1000}}\approx0.0158.
$$

Valores como 0,48, 0,50 e 0,52 não contradizem a teoria; refletem ruído de amostra finita. Com $N=1000$, `seed=7` e `max_steps=20`, o código de referência retorna `0.494`.

![Convergência da estimativa Monte Carlo no corredor](assets/rl-for-llm/en/module-01/M1_corridor_mc_EN.png)

O gráfico não deve ser lido como promessa de convergência monotônica organizada: uma estimativa finita pode ficar acima ou abaixo do valor exato. A lição útil é que o ruído de uma média de episódios independentes diminui na ordem de $1/\sqrt N$, enquanto horizonte e regra de parada precisam corresponder ao protocolo realmente implementado no código.

Coletar mais episódios independentes dá uma estimativa mais precisa desta política fixa. Não torna o agente cada vez mais propenso a mover para a direita. **A avaliação reduz a incerteza sobre uma regra de comportamento; o aprendizado precisa mudar a própria regra.** Nenhuma probabilidade de ação ou peso do modelo foi atualizado a partir da recompensa neste experimento.

A mesma lógica retornará no treinamento com recompensas verificáveis: vários rollouts para um prompt fornecem uma estimativa aleatória de qualidade, e o tamanho do grupo afeta tanto a variância quanto o custo. Módulos posteriores acrescentarão melhoria da política à maquinaria de avaliação.

---

### Etapa 1.4.5 — Conclusões e glossário compacto

Podemos agora voltar à pergunta inicial: o que precisa acontecer para que o resultado de um teste mude decisões futuras? Separamos o sistema que age, a distribuição por trás de suas escolhas e a avaliação de suas consequências. Também vimos que alterar a temperatura, medir com mais precisão uma política fixa e treinar a partir de recompensa são três operações diferentes.

As principais conclusões do módulo são:

- Um agente age num ambiente, recebe recompensas e produz trajetórias.
- Uma política é uma distribuição sobre ações; numa abstração em nível de token, um LLM define exatamente $\pi_\theta(a_t\mid s_t)$.
- Uma recompensa pertence a uma transição; um retorno é um resultado futuro acumulado.
- No RL on-line, a política muda a distribuição da experiência seguinte.
- Uma resposta completa pode ser modelada como bandido contextual, a geração de tokens como MDP e um agente que usa ferramentas como POMDP ou semi-MDP.
- SFT, DPO, PPO-RLHF, GRPO/RLVR e Best-of-N diferem nos dados, feedback, componentes atualizados e local da otimização.
- O resultado de temperatura diz respeito à softmax pura; um pipeline real de decodificação é mais amplo.
- Uma recompensa mais conveniente ou um orçamento maior de rollouts não provam que o próprio objetivo esteja correto.

Glossário compacto de siglas:

| Sigla | Nome por extenso | Função no curso |
|---|---|---|
| RL | aprendizado por reforço | otimização de uma política a partir de consequências |
| LLM | modelo de linguagem grande | modelo que pode parametrizar uma política |
| MDP | processo de decisão de Markov | tarefa sequencial com estado que satisfaz a propriedade de Markov |
| POMDP | processo de decisão de Markov parcialmente observável | decisão quando o agente não vê o estado completo |
| semi-MDP | processo de decisão semi-Markov | modelo em que ações têm durações diferentes |
| SFT | ajuste fino supervisionado | aprendizado por demonstrações |
| RLHF | aprendizado por reforço a partir de feedback humano | família de pipelines que usam feedback humano para melhorar a política |
| DPO | otimização direta por preferências | objetivo pareado que dispensa um modelo de recompensa separado no passo de atualização |
| PPO | otimização de política proximal | algoritmo de gradiente de política com objetivo substituto recortado |
| GRPO | otimização de política relativa a grupos | método tipo PPO com comparação dentro de grupos de candidatos |
| RLVR | RL com recompensas verificáveis | regime de feedback cuja recompensa é calculada por verificação |
| KL | divergência de Kullback–Leibler | medida de divergência entre distribuições, usada por vezes como regularização |
| MCTS | busca em árvore de Monte Carlo | busca usada como componente de planejamento |
| API | interface de programação de aplicações | interface externa de software para um modelo ou ferramenta |

**Verificação final:** responda às perguntas conceituais e conclua quatro exercícios de Nível A: retorno, softmax estável, entropia e avaliação Monte Carlo. Na plataforma de aprendizado, cada item é seguido por uma explicação comentada depois da tentativa do aluno. A prática é opcional para a conclusão formal, mas transforma definições em hábitos de trabalho.

**Próximo — [Módulo 2](module-02.md):** MDPs, equações de Bellman, funções $V$ e $Q$, predição e controle tabular. Ele formaliza a parte sequencial do mapa aqui apresentado em palavras.

---

## Fontes e atualidade

A lista abaixo é um percurso curto de leitura para as afirmações deste módulo. O registro bilíngue completo, incluindo status das afirmações, datas de verificação e limitações explícitas, está incluído nos materiais originais do curso como `Module_1_Sources.md`.

- Richard S. Sutton e Andrew G. Barto. [*Reinforcement Learning: An Introduction*, 2ª ed.](http://incompleteideas.net/book/the-book-2nd.html) — fonte fundamental para MDPs, políticas, retornos, funções de valor e avaliação Monte Carlo. É um livro-texto de RL, não uma receita de pós-treinamento de LLMs.
- John Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) — artigo primário sobre PPO: coleta de rollouts, várias épocas de minibatches sobre um lote e objetivo substituto recortado. A expressão “próximo/on-policy” do módulo deve ser interpretada junto com o reaproveitamento do lote e possível defasagem da política.
- Long Ouyang et al. [*Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155) — relato dos autores sobre o pipeline InstructGPT de SFT → modelo de recompensa baseado em rankings → PPO-RLHF. É uma implementação historicamente importante, não uma sequência universal obrigatória.
- Rafael Rafailov et al. [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290) — fonte do DPO, seu objetivo pareado e sua conexão com uma formulação de preferências regularizada por KL. O curso deliberadamente não reclassifica DPO como RL off-line clássico.
- Zhihong Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300) — apresenta GRPO como método semelhante a PPO, com estimativas relativas a grupos e sem crítico treinado separadamente. Não ter crítico não significa não ter linha de base.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948) — receita de RL/GRPO em larga escala, relatada pelos autores para raciocínio, que distingue R1-Zero do sistema R1 em várias etapas. Seus resultados e interpretações não são uma replicação independente completa.
- Zichen Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783) — qualificação útil da família GRPO, analisa consequências de normalizações selecionadas e propõe Dr. GRPO. Suas conclusões dizem respeito a um estimador e objetivo específicos, não a uma garantia universal de “RL sem viés”.

Os exemplos contemporâneos da aula formam um **retrato datado**, não um ranking de modelos nem uma afirmação de que uma arquitetura de pós-treinamento se tornou universalmente correta. Para esses itens, a coluna “Fronteira / limitação” do registro completo faz parte da citação.
