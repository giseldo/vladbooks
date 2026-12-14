# Módulo 3. Bandits, exploração e decisões de um passo

> **Versão do material:** 2026.9  
> **Recorte factual:** 2026-08-04  
> **Revisão do texto:** 2026-10-26  
> **Idioma:** PT-BR  
> **Prática principal:** navegador, Python e NumPy em CPU; um notebook separado reúne algoritmos de bandit, avaliação com feedback registrado e roteamento no estilo de LLMs  
> **Estrutura:** 4 aulas, 21 etapas  
> **Tempo estimado:** 7–10 horas, sem contar o perfil completo de múltiplas execuções do notebook

No Módulo 2, uma ação alterava tanto a recompensa imediata quanto a situação em que as decisões posteriores seriam tomadas. Agora deixamos de lado esse segundo efeito. Um sistema pode escolher um modelo para a próxima solicitação, observar o resultado e supor que a escolha não altera a distribuição das solicitações futuras. Decisões repetidas de um passo, desse tipo, formam um problema de bandit.

Ainda há um motivo para pensar no futuro. Experimentar uma opção pouco conhecida pode nos ensinar algo útil para a próxima solicitação. A conexão com o futuro passa agora pelo que o aprendiz descobre, em vez de uma transição controlada no ambiente. A pergunta central é **como obter recompensa agora enquanto coletamos as evidências necessárias para tomar decisões melhores depois**.

Não é necessário ter feito um curso anterior de RL. Começaremos pela definição e, depois, introduziremos arrependimento, métodos de limite superior de confiança (UCB) e sua variante clássica UCB1, amostragem de Thompson e bandits contextuais antes de transferir cuidadosamente as ideias para sistemas com LLMs. Quem já conhece RL clássico pode avançar mais rápido pelas duas primeiras aulas e se concentrar na avaliação de políticas com dados registrados, nos limites da abstração de bandit, na matemática de Best-of-N e na distinção entre temperatura de amostragem e exploração durante o aprendizado.

**Objetivos de aprendizagem.** Ao fim deste módulo, você será capaz de:

1. distinguir bandits estacionários, com múltiplas ações e contextuais, de um processo de decisão de Markov (MDP);
2. calcular o arrependimento esperado e decompô-lo pelo número de vezes que ações subótimas são escolhidas;
3. explicar por que ganância pura e exploração aleatória constante podem produzir arrependimento linear;
4. implementar ε-guloso, UCB1 e amostragem de Thompson para recompensas de Bernoulli;
5. declarar as hipóteses por trás da garantia logarítmica de UCB1 e o escopo dos limites inferiores de arrependimento;
6. formular um bandit contextual linear e interpretar LinUCB, a variante linear de UCB;
7. avaliar uma política a partir de feedback registrado com pontuação de propensão inversa (IPS) e explicar a condição de sobreposição;
8. explicar quando uma resposta completa de LLM pode ser tratada como uma ação e quando a abstração de bandit oculta dinâmicas essenciais;
9. derivar a política ótima de um passo sob regularização por entropia ou divergência de Kullback–Leibler (KL);
10. distinguir exploração durante o aprendizado, geração estocástica, Best-of-N e pass@k;
11. discutir a queda de entropia em RL com recompensas verificáveis (RLVR) como modo de falha empírico, não como lei universal.

A plataforma de aprendizagem apresenta exercícios depois das ideias relevantes e revela uma solução comentada após uma tentativa ou na etapa seguinte. A prática executável compara estratégias de exploração de forma reproduzível, demonstra não estacionariedade e percorre o fluxo completo desde um conjunto de interações registradas até a avaliação IPS, SNIPS, método direto e estimador duplamente robusto. O pacote-fonte do curso mantém o registro de afirmações em `Module_3_Sources.md`; os links de leitura direta aparecem no fim desta aula.

---

> **Percurso prático.** Os [testes](/courses/rl-for-llm/module-03/tests/), [exercícios](/courses/rl-for-llm/module-03/exercises/) e [notebook](/courses/rl-for-llm/module-03/notebooks/) existentes são separados da aula. A explicação é autossuficiente.

## Aula 3.1. Decisões de um passo e o preço da incerteza

### Etapa 3.1.1 — O que resta do RL quando não há próximo estado

Num MDP, uma ação afeta tanto a recompensa imediata quanto os estados que o agente pode alcançar depois. Um bandit remove essa segunda ligação. Em cada rodada $t$, o agente:

1. escolhe uma de $K$ ações, $A_t\in\{1,\ldots,K\}$;
2. recebe uma recompensa aleatória $X_t$;
3. observa apenas a recompensa da ação selecionada;
4. passa à rodada seguinte sem uma transição controlada no ambiente.

Num bandit estocástico estacionário, a ação $a$ tem uma distribuição de recompensa $\nu_a$, desconhecida mas fixa, com média

$$
\mu_a=\mathbb{E}[X_t\mid A_t=a].
$$

A metáfora clássica das máquinas caça-níqueis chama as ações de **braços**. Em geral, diremos “ação”, pois as mesmas equações podem descrever a escolha de um modelo, uma rota de processamento de solicitações ou uma variante de resposta.

![Bandit e MDP: onde o futuro desaparece](assets/rl-for-llm/en/module-03/M3_bandit_vs_mdp_EN.png)

O bandit estocástico estacionário considerado aqui é mais do que “RL sem notação de estado”. Suas hipóteses especificam quais aspectos do mundo permanecem fixos:

- o conjunto de ações é fixo;
- as distribuições de recompensa são estacionárias;
- apenas o resultado da ação selecionada é observado;
- uma ação não muda o contexto nem a distribuição de recompensa da rodada seguinte;
- condicionada à ação escolhida, uma nova observação segue sua distribuição fixa, sem depender das observações anteriores.

Os dois últimos pontos importam na prática. Alternar entre duas manchetes pode ser um bandit, desde que mostrar uma delas não altere o público futuro nem suas preferências. Gerenciar uma conversa, um robô ou um agente que usa ferramentas geralmente exige estado, pois cada ação altera o que acontecerá em seguida.

Isso não torna o registro de interações uma sequência de linhas independentes. O aprendiz se lembra dos resultados anteriores e os usa para escolher a próxima ação; por isso, as escolhas e as recompensas observadas podem depender do passado. O que permanece fixo é a distribuição de recompensa de cada ação. Removemos os efeitos atrasados sobre o mundo externo, não o valor futuro da informação.

> **Teste prático.** Se avaliar uma ação exige perguntar que estado ela criará e o que ficará possível depois, o problema já não é um bandit puro.

---

### Etapa 3.1.2 — O dilema entre exploração e aproveitamento

Seja

$$
\mu^*=\max_a\mu_a
$$

a recompensa média da melhor ação. Se todas as médias fossem conhecidas, o agente escolheria sempre uma ação ótima. Mas elas são desconhecidas, então o agente precisa resolver dois problemas ao mesmo tempo:

- **aproveitar** o conhecimento atual, selecionando a ação com a maior estimativa;
- **explorar** alternativas que talvez sejam melhores do que parecem no momento.

A exploração tem um custo imediato: o agente abre mão da ação que parece melhor. Recusar-se a explorar tem um custo atrasado: uma ação que teve sorte no começo pode ser confundida para sempre com a ótima.

O dilema existe porque a política determina os próprios dados. Uma ação que nunca é selecionada não produz novas evidências. Assim, uma política gulosa pode perpetuar seu próprio erro: “não escolho esta ação porque a estimei mal; estimei-a mal porque nunca a escolho”.

A palavra *exploração* não deve abranger qualquer aleatoriedade. Se um LLM com pesos congelados amostra várias respostas em temperatura alta, ele produz candidatos diversos, mas suas estimativas e sua política não mudam. Isso é amostragem ou busca no momento da inferência. Só se torna exploração durante o aprendizado quando o feedback desses candidatos afeta decisões posteriores.

---

### Etapa 3.1.3 — Recompensa acumulada, arrependimento e pseudoarrependimento

Uma forma de avaliar uma estratégia é sua recompensa aleatória acumulada,

$$
\sum_{t=1}^{T}X_t.
$$

Para a teoria, é conveniente comparar sua esperança com a de um oráculo que conhece a melhor ação. O **arrependimento esperado** depois de $T$ rodadas é

$$
R_T
=
T\mu^*
-
\mathbb{E}\left[\sum_{t=1}^{T}X_t\right].
$$

Sob recompensas estacionárias, ele equivale ao **pseudoarrependimento** esperado:

$$
\bar R_T
=
\mathbb{E}\left[\sum_{t=1}^{T}(\mu^*-\mu_{A_t})\right].
$$

“Pseudo” não significa irrelevante. Significa que as recompensas aleatórias foram substituídas por suas médias. Para uma trajetória simulada cujas médias verdadeiras são conhecidas, a quantidade realizada

$$
\sum_{t=1}^{T}(\mu^*-\mu_{A_t})
$$

usa as médias das ações selecionadas, em vez de inserir as recompensas que efetivamente ocorreram. Assim, um simulador pode avaliar o custo das decisões sem acrescentar a esse custo a flutuação da recompensa mais recente. As médias verdadeiras estão disponíveis ao avaliador, não ao algoritmo de aprendizado.

O pseudoarrependimento realizado ainda é aleatório entre execuções. O ruído de recompensas anteriores ajudou a determinar quais ações seriam selecionadas depois. Substituir resultados pelas médias remove o termo direto de ruído da recompensa da soma relatada, mas não a aleatoriedade do histórico de decisões.

Defina a diferença da ação $a$ como

$$
\Delta_a=\mu^*-\mu_a
$$

e seu número de seleções como

$$
N_a(T)=\sum_{t=1}^{T}\mathbf{1}\{A_t=a\}.
$$

Então,

$$
R_T
=
\sum_{a=1}^{K}\Delta_a\,\mathbb{E}[N_a(T)].
$$

Essa identidade resume toda a mecânica do arrependimento: cada escolha de uma ação subótima custa sua diferença $\Delta_a$. Por isso, a maioria das análises pergunta quantas vezes um algoritmo volta a selecionar cada ação subótima.

- $R_T=O(1)$ significaria um custo total finito da incerteza;
- $R_T=O(\log T)$ significa um custo que cresce lentamente;
- $R_T=o(T)$ significa que a perda média $R_T/T$ tende a zero;
- $R_T=\Theta(T)$ significa uma taxa de perda que não desaparece nem em horizontes longos.

Nem todo problema permite arrependimento logarítmico. A taxa alcançável depende da estacionariedade, da família de recompensas, da separabilidade das ações e do comparador usado para definir o arrependimento.

### Etapa 3.1.4 — Médias amostrais e a armadilha gulosa

Suponha que a ação $a$ já tenha sido selecionada $n$ vezes e que sua estimativa atual seja $Q_n(a)$. Após uma nova recompensa $x$, a média amostral pode ser atualizada sem armazenar todo o histórico:

$$
Q_{n+1}(a)
=
Q_n(a)+\frac{1}{n+1}\bigl(x-Q_n(a)\bigr).
$$

O padrão deve parecer familiar pelo aprendizado por diferença temporal: estimativa antiga mais tamanho do passo vezes um erro. Aqui não há valor de continuação nem bootstrapping; o alvo é a recompensa observada de um passo.

Uma estratégia puramente gulosa escolhe

$$
A_t\in\arg\max_a Q_t(a).
$$

Se o ruído inicial fizer uma ação medíocre parecer a melhor, as alternativas talvez nunca recebam mais dados. A ganância encontra o ótimo rapidamente em algumas execuções e fica presa em outras; por isso, seu arrependimento médio pode crescer linearmente.

Há duas maneiras elementares de quebrar o ciclo:

1. **ε-guloso:** escolhe uma ação aleatória com probabilidade $\varepsilon$ e, caso contrário, age de forma gulosa;
2. **inicialização otimista:** começa com valores $Q_0(a)$ inflados, para que ações ainda não testadas continuem atraentes.

Um $\varepsilon>0$ fixo nunca desliga a exploração. Quando existe uma ação subótima, o ramo aleatório continua escolhendo-a com frequência positiva, então o arrependimento esperado costuma ser linear. Um $\varepsilon_t$ decrescente pode alcançar comportamento sublinear ou logarítmico, mas apenas sob um cronograma e hipóteses de problema adequados.

Para recompensas não estacionárias, uma média amostral pode guardar dados obsoletos por tempo demais. Uma alternativa comum é usar um tamanho de passo constante:

$$
Q_{t+1}(a)=Q_t(a)+\alpha\bigl(X_t-Q_t(a)\bigr),
$$

que reduz exponencialmente o peso das observações antigas. É uma heurística de engenharia para acompanhar a deriva, não uma extensão gratuita das garantias estacionárias. O comparador também muda: um problema não estacionário pode exigir arrependimento dinâmico em relação a um ótimo que varia, em vez de arrependimento em relação a uma única ação fixa.

---

### Etapa 3.1.5 — Um banco de testes reproduzível com mais de uma lição

Considere cinco ações de Bernoulli com médias

$$
(0{,}10,\ 0{,}25,\ 0{,}40,\ 0{,}55,\ 0{,}60).
$$

Protocolo:

- horizonte $T=2000$;
- 400 execuções independentes;
- fluxo aleatório fixo separado para cada algoritmo;
- o gráfico mostra o pseudoarrependimento médio e um intervalo de confiança de 95% por aproximação normal entre execuções;
- empates nas estimativas gulosas são desfeitos uniformemente;
- UCB1 seleciona cada ação uma vez antes de usar seu índice;
- a amostragem de Thompson usa prioris $\operatorname{Beta}(1,1)$.

![Arrependimento de quatro estratégias num banco de testes de Bernoulli](assets/rl-for-llm/en/module-03/M3_regret_curves_EN.png)

Pseudoarrependimento médio:

| Algoritmo | $T=100$ | $T=500$ | $T=2000$ | Taxa de ação ótima em $T=2000$ |
|---|---:|---:|---:|---:|
| Guloso | 12,54 | 61,84 | 246,72 | 0,297 |
| ε-guloso, $\varepsilon=0{,}1$ | 8,64 | 26,34 | 74,55 | 0,684 |
| UCB1 | 13,88 | 45,39 | 104,60 | 0,586 |
| Amostragem de Thompson | 9,37 | 21,72 | 37,92 | 0,786 |

Por ora, a tabela deixa uma pergunta: por que estratégias submetidas às mesmas leis de recompensa pagam preços tão diferentes pela exploração? A regra ε-gulosa já nos é familiar. A próxima aula explica UCB1 e a amostragem de Thompson, permitindo voltar a essas curvas e entender as decisões que as produziram.

O banco de testes não é apresentado como uma classificação universal.

- A ganância fica presa numa fração das execuções.
- Um $\varepsilon$ constante ajuda, mas mantém o custo das ações aleatórias.
- UCB1 canônico explora de forma conservadora neste exemplo: com médias próximas, 0,55 e 0,60, seu bônus teórico continua perceptível por bastante tempo.
- A amostragem de Thompson tem o menor arrependimento final neste protocolo, mas isso é um resultado empírico deste caso, não uma ordenação válida em todo lugar.

Os números e o gráfico são reproduzidos por `module_3_reference.py` e `generate_m3_diagrams.py`.

---

## Aula 3.2. Exploração direcionada pela incerteza

### Etapa 3.2.1 — Do raio de confiança a um índice UCB

A exploração aleatória uniforme trata da mesma forma dois casos bem diferentes:

- uma ação foi amostrada três vezes e continua pouco conhecida;
- uma ação foi amostrada três mil vezes e já tem estimativa precisa.

Um método de **limite superior de confiança** (UCB) acrescenta um bônus de incerteza à média amostral. Para recompensas em $[0,1]$, a desigualdade de Hoeffding fornece

$$
P\!\left(\mu_a>\widehat\mu_a(n)+c\right)
\le
\exp(-2nc^2).
$$

Para uma contagem fixa de amostras $n$, escolha $c=\sqrt{2\log t/n}$. O lado direito passa a ser $\exp(-2nc^2)=t^{-4}$. Com o avanço das rodadas, a probabilidade permitida de subestimar a média diminui; coletar mais observações aumenta $n$ e permite que o raio encolha. É por isso que aparece um logaritmo do tempo, que cresce devagar, dividido pela contagem de amostras.

Essa substituição explica o bônus, não o teorema completo de arrependimento. Numa execução adaptativa, o número de observações é aleatório e depende de recompensas anteriores. A análise de UCB1 também precisa controlar as possíveis contagens de amostras e as falhas dos limites. Seu índice canônico é

$$
A_t
\in
\arg\max_a
\left[
\widehat\mu_a(t-1)
+
\sqrt{\frac{2\log t}{N_a(t-1)}}
\right].
$$

Primeiro, cada ação é selecionada uma vez; assim, o índice posterior nunca divide por zero.

Tanto a estimativa quanto seu raio se referem à **recompensa média**, não a uma garantia sobre o próximo resultado. A probabilidade de sucesso pode ser conhecida com bastante precisão e, ainda assim, a próxima tentativa continuar imprevisível. A exploração trata da incerteza sobre a média; ela não elimina a aleatoriedade de uma recompensa individual.

O primeiro termo aproveita as estimativas atuais; o segundo explora a incerteza. O bônus:

- diminui quando a ação recebe novas observações;
- cresce lentamente quando uma ação é ignorada;
- é maior onde a estimativa é menos confiável.

![UCB e amostragem de Thompson: duas representações da incerteza](assets/rl-for-llm/en/module-03/M3_ucb_thompson_EN.png)

A expressão “limite de confiança” se refere a um objeto matemático sob hipóteses declaradas. Uma pontuação arbitrária de incerteza num sistema neural não é automaticamente um limite de confiança calibrado.

---

### Etapa 3.2.2 — O que UCB1 realmente garante

Para $K$ ações estacionárias, com recompensas independentes em $[0,1]$ e diferenças $\Delta_a>0$, a análise de UCB1 fornece, para cada ação subótima,

$$
\mathbb{E}[N_a(T)]
\le
\frac{8\log T}{\Delta_a^2}
+
1+\frac{\pi^2}{3}.
$$

Multiplicando por $\Delta_a$ e somando, obtemos

$$
R_T
\le
8\log T
\sum_{a:\Delta_a>0}\frac{1}{\Delta_a}
+
\left(1+\frac{\pi^2}{3}\right)
\sum_{a:\Delta_a>0}\Delta_a.
$$

Esse é um limite **dependente da instância**. Uma ação com diferença pequena é estatisticamente difícil de distinguir da ótima e pode exigir muitas amostras. A assintótica logarítmica não promete arrependimento pequeno em todo horizonte finito.

Lembre-se das duas maiores médias do banco de testes: 0,55 e 0,60. A diferença entre elas é pequena, embora cada resultado observado ainda seja zero ou um. Portanto, não surpreende que sejam necessárias muitas observações para compará-las. Um limite de arrependimento restringe esse custo sob suas hipóteses; não prevê a posição exata do algoritmo na tabela para $T=2000$.

O limite inferior de Lai–Robbins também exige cuidado na formulação. Para certas famílias paramétricas de recompensa e políticas uniformemente eficientes, uma ação subótima precisa ser amostrada assintoticamente na ordem de

$$
\frac{\log T}{D(\nu_a\|\nu_*)},
$$

em que $D$ é a divergência de Kullback–Leibler entre distribuições de recompensa. Isso **não** implica que todo algoritmo, em qualquer instância concebível, tenha necessariamente arrependimento exatamente $\Omega(\log T)$. Problemas degenerados, informação estrutural adicional ou políticas fora da classe uniformemente eficiente podem produzir taxas diferentes. As condições fazem parte do teorema, não são letras miúdas.

A conclusão prática permanece: no bandit clássico, desconhecido e estacionário, um algoritmo não pode quase nunca inspecionar alternativas e ainda assim descartá-las de forma confiável.

---

### Etapa 3.2.3 — Amostragem de Thompson

UCB expressa incerteza por meio de um índice superior. A **amostragem de Thompson** segue outro caminho: mantém uma distribuição sobre parâmetros plausíveis, sorteia uma descrição possível do mundo e escolhe a melhor ação nesse mundo sorteado.

É preciso manter separados dois tipos de incerteza. Uma recompensa de Bernoulli continua sendo um zero ou um um aleatório mesmo quando sua probabilidade de sucesso é conhecida. O parâmetro $\mu_a$ é a própria probabilidade desconhecida. Uma distribuição Beta representa as crenças sobre esse parâmetro, não a distribuição da próxima recompensa. Com parâmetros positivos de prioris $\alpha_a,\beta_a$, o modelo conjugado é

$$
\mu_a\sim\operatorname{Beta}(\alpha_a,\beta_a),
$$

$$
X_t\mid\mu_a\sim\operatorname{Bernoulli}(\mu_a).
$$

Conjugação significa que a posterior continua na família Beta. Podemos entender o motivo sem tratar a atualização como uma receita. Seja $u$ um possível valor de $\mu_a$. A densidade a priori é proporcional a $u^{\alpha_a-1}(1-u)^{\beta_a-1}$. Observar $s_a$ sucessos e $f_a$ falhas acrescenta o fator de verossimilhança $u^{s_a}(1-u)^{f_a}$. A multiplicação resulta em

$$
f(u\mid\mathcal D_t)
\propto
u^{\alpha_a-1}(1-u)^{\beta_a-1}
u^{s_a}(1-u)^{f_a}
=
u^{\alpha_a+s_a-1}(1-u)^{\beta_a+f_a-1}.
$$

Normalizar essa densidade produz

$$
\mu_a\mid\mathcal{D}_t
\sim
\operatorname{Beta}(\alpha_a+s_a,\beta_a+f_a).
$$

Um sucesso incrementa o primeiro parâmetro; uma falha incrementa o segundo. A priori $\operatorname{Beta}(1,1)$ do banco de testes é uniforme no intervalo unitário: antes de observar resultados, não favorece nenhuma probabilidade de sucesso específica. Isso descreve a informação inicial do aprendiz; não afirma que todas as ações tenham, de fato, a mesma taxa de sucesso.

Em cada rodada, o algoritmo:

1. amostra $\widetilde\mu_a$ de cada posterior atual;
2. seleciona $A_t\in\arg\max_a\widetilde\mu_a$;
3. observa a recompensa real e atualiza apenas a posterior da ação selecionada.

O sorteio $\widetilde\mu_a$ é uma **média possível**, não uma recompensa simulada para a próxima tentativa. Em conjunto, os sorteios descrevem um conjunto plausível de médias das ações. Uma ação pouco conhecida pode ocasionalmente parecer a melhor nesse conjunto, dando ao algoritmo motivo para experimentá-la. Ao contrário de uma moeda de exploração aleatória que não muda, essa decisão responde às evidências já coletadas.

As prioris separadas nesta construção são independentes, e o resultado de uma ação não informa os parâmetros das outras. Por isso, apenas uma posterior é atualizada. Um modelo de atributos compartilhados pode transferir evidências entre ações; a Aula 3.3 desenvolve essa possibilidade.

Desconsiderando empates, a chance de uma ação ser selecionada é igual à sua probabilidade posterior de ser ótima. O motivo é direto: ela é selecionada exatamente quando é a melhor ação no vetor de parâmetros sorteado da posterior conjunta. Isso é **correspondência de probabilidades**. É uma propriedade do modelo probabilístico assumido, não uma garantia de que a verossimilhança ou a priori estejam corretas.

A proposta original de Thompson data de 1933 e tratava da alocação sequencial de observações. As garantias modernas de arrependimento e a teoria geral vieram muito depois; portanto, a data histórica não deve ser tomada como evidência das garantias contemporâneas.

---

### Etapa 3.2.4 — UCB e amostragem de Thompson diferem em mais do que aleatoriedade

Ambos os métodos direcionam a exploração pela incerteza, mas a codificam de maneiras diferentes.

| Pergunta | UCB | Amostragem de Thompson |
|---|---|---|
| Representação da incerteza | índice superior analítico | distribuição posterior sobre parâmetros |
| Seleção de ação | em geral, máximo determinístico de um índice | máximo de amostras posteriores aleatórias |
| O que precisa ser especificado | hipóteses de concentração e um bônus | modelo probabilístico e priori |
| Ponto forte típico | garantia transparente baseada em otimismo | aleatorização adaptativa natural |
| Modo de falha típico | bônus largo demais ou mal calibrado | verossimilhança ou priori mal especificada |

Nenhuma coluna é uma receita automática para sistemas com LLMs. Um ensemble pode fornecer um sinal útil de dispersão, mas essa dispersão não precisa ser uma posterior bayesiana. A entropia de tokens tampouco é um intervalo de confiança para a utilidade verdadeira de uma resposta.

A transferência robusta é mais modesta: **a exploração deve responder ao que o sistema ainda não sabe, em vez de depender apenas do lançamento de uma moeda ε fixa**.

---

### Etapa 3.2.5 — Estacionariedade, feedback atrasado e outros limites

Até aqui, a lei de recompensa permaneceu fixa enquanto o conhecimento do aprendiz mudou. Numa implantação, é preciso verificar tanto a própria lei quanto o momento em que as evidências ficam disponíveis. Algumas situações merecem atenção separada:

- a população de solicitações muda;
- usuários se adaptam a uma variante da interface;
- o modelo-base é atualizado;
- as recompensas chegam com atraso;
- o mesmo usuário interage repetidamente;
- uma exposição altera a probabilidade de visitas futuras.

Nem todas essas situações são formas de não estacionariedade. Uma nova população de usuários ou uma nova versão do modelo pode mudar a lei de recompensa. Um atraso pode deixar essa lei intacta, mas reter o resultado até mais tarde, obrigando o aprendiz a agir antes de receber todo o feedback. Se uma exposição altera visitas futuras, o problema é mais fundamental: a ação atual passa a afetar interações posteriores e talvez exija uma formulação sequencial.

A deriva pode ser tratada com janelas deslizantes, desconto ou um modelo explícito de mudança. Recompensas atrasadas não devem ser registradas silenciosamente como zero antes de chegar. Interações repetidas exigem um contexto que capture o histórico relevante — ou um modelo sequencial.

Um salto tentador, mas inválido, é dizer: “UCB tem arrependimento logarítmico, então basta acrescentá-lo a qualquer sistema de recomendação”. O teorema se aplica a um modelo estatístico específico. Antes, uma implantação de engenharia precisa justificar esse modelo e, depois, validar separadamente a calibração, o tratamento de atrasos, as restrições de segurança e o custo da exploração.

---

## Aula 3.3. Bandits contextuais e feedback registrado

### Etapa 3.3.1 — Uma rodada, situações diferentes

Um bandit padrão com múltiplas ações atribui a cada ação um único valor médio em todas as rodadas. Em muitas aplicações, porém, a melhor ação depende da solicitação, do usuário ou da tarefa. Um **bandit contextual** acrescenta um contexto observado $X_t$:

1. o ambiente revela $X_t$;
2. a política escolhe $A_t\sim\pi(\cdot\mid X_t)$;
3. observa-se apenas $R_t(A_t)$;
4. a rodada termina.

A política busca maximizar

$$
V(\pi)
=
\mathbb{E}[R(\pi(X))]
$$

para uma política determinística, ou a esperança correspondente sobre as ações para uma política estocástica.

O contexto informa a decisão atual; o modelo não dá à ação uma transição controlada para o contexto seguinte. Essa é uma restrição da tarefa, não a afirmação de que um problema de um passo não possa ser escrito como um MDP especial. Se uma resposta mudar o diálogo futuro, a confiança do usuário ou o estado de uma ferramenta, essas consequências exigem outro tratamento.

Exemplos:

- contexto: características do usuário; ação: recomendação; recompensa: clique;
- contexto: características clínicas; ação: tratamento; recompensa: resultado observado;
- contexto: solicitação; ação: um entre vários modelos; recompensa: qualidade ajustada por latência e custo;
- contexto: prompt; ação: resposta completa; recompensa: pontuação escalar, após a qual o episódio termina.

O último exemplo conecta bandits ao alinhamento de LLMs sem afirmar que a geração interna de tokens deixou de ser sequencial.

---

### Etapa 3.3.2 — Bandits contextuais lineares e LinUCB

O bandit comum mantinha uma média desconhecida separada para cada ação. O contexto torna essa descrição insuficiente: uma ação que funciona para uma solicitação pode falhar em outra. Manter uma estimativa distinta para cada par possível de solicitação e ação deixaria quase todos os pares com poucas observações. Precisamos de uma forma de compartilhar evidências sem supor que todas as situações sejam iguais.

Representamos cada par por atributos

$$
\phi(x,a)\in\mathbb{R}^d,
$$

e adotamos um modelo linear da recompensa média condicional:

$$
\mathbb{E}[R\mid x,a]
=
\phi(x,a)^\top\theta_*.
$$

O vetor de parâmetros $\theta_*$ é compartilhado entre os pares. Assim, a recompensa de uma ação selecionada pode alterar previsões em outros lugares por meio dos atributos compartilhados. Ela não revela as recompensas não observadas de outras ações; a transferência vem da hipótese de modelagem. Quando a linearidade é apenas aproximada, a igualdade especifica o modelo ajustado, não um fato estabelecido sobre o ambiente.

Seja $\phi_i=\phi(x_i,a_i)$ o vetor de atributos da ação realmente selecionada, com recompensa observada $r_i$. Antes da rodada $t$, ajustamos os parâmetros por mínimos quadrados regularizados:

$$
\widehat\theta_t
=\arg\min_\theta
\left\{
\sum_{i<t}(r_i-\phi_i^\top\theta)^2
+\lambda\|\theta\|_2^2
\right\},\qquad \lambda>0.
$$

O termo de dados ajusta as recompensas observadas; a penalidade controla o tamanho dos parâmetros, sobretudo nas direções com pouca evidência. A derivada é $2[(\lambda I+\sum_{i<t}\phi_i\phi_i^\top)\theta-\sum_{i<t}r_i\phi_i]$. Igualá-la a zero produz um sistema linear com dois acumuladores:

$$
A_t
=
\lambda I+
\sum_{i<t}\phi_i\phi_i^\top,
\qquad
b_t
=
\sum_{i<t}r_i\phi_i,
$$

Aqui, $A_t$ é uma matriz, não a ação selecionada que antes também foi denotada por essa letra. Ela registra a geometria dos atributos observados; $b_t$ registra sua associação com as recompensas. Como $\lambda>0$, a matriz é definida positiva e a solução única é

$$
\widehat\theta_t=A_t^{-1}b_t.
$$

Isso fornece uma previsão para um novo par. Escolher apenas a maior previsão recriaria a armadilha gulosa no espaço de atributos. Em vez disso, LinUCB usa

$$
\phi(x_t,a)^\top\widehat\theta_t
+
\alpha
\sqrt{
\phi(x_t,a)^\top A_t^{-1}\phi(x_t,a)
}.
$$

O primeiro termo estima a recompensa média. Para entender o segundo, considere uma direção $u$. A quantidade $u^\top A_tu=\lambda\|u\|_2^2+\sum_{i<t}(u^\top\phi_i)^2$ aumenta quando as observações cobrem essa direção. Nas direções próprias da matriz, a inversão transforma autovalores grandes em pequenos. Assim, $\phi^\top A_t^{-1}\phi$ mede quanto o novo vetor de atributos aponta para direções ainda pouco exploradas.

A palavra *elíptica* tem aqui um significado preciso. Se os desvios plausíveis dos parâmetros satisfazem $\delta^\top A_t\delta\le\alpha^2$, o maior aumento possível numa previsão linear é $\alpha\sqrt{\phi^\top A_t^{-1}\phi}$. O índice é otimista dentro dessa região. A validade da região como conjunto de confiança depende das hipóteses sobre recompensa, dos atributos e da escolha de $\alpha$; a raiz quadrada, sozinha, não garante calibração.

Contagens de ações iguais podem, portanto, produzir incertezas preditivas diferentes. O que importa é a geometria dos contextos em que cada ação foi observada. Também é importante manter separados os coeficientes: $\lambda$ regulariza a regressão, enquanto $\alpha$ define a escala do bônus de exploração.

LinUCB é um mecanismo transparente, mas a linearidade é uma hipótese substantiva. Alimentar uma cabeça linear com um embedding de LLM não prova que a recompensa verdadeira seja linear nesse embedding nem que o bônus esteja calibrado. Um sistema real ainda precisa de validação on-line controlada e em dados reservados.

---

### Etapa 3.3.3 — Quando uma resposta de LLM é uma ação

Para uma única solicitação, definimos:

- contexto $x$ como o prompt e os metadados disponíveis;
- ação $y$ como uma resposta completa;
- recompensa $r(x,y)$ como uma pontuação humana, saída de modelo de recompensa ou resultado de verificador;
- término imediatamente depois que a pontuação é produzida.

Sob essa **abstração externa de resposta completa**, o problema é, de fato, um bandit contextual. O artigo do InstructGPT, por exemplo, descreve explicitamente seu ambiente como um bandit que apresenta um prompt, recebe uma resposta, retorna uma recompensa escalar e encerra o episódio.

![Bandit contextual de resposta completa e política interna de tokens](assets/rl-for-llm/en/module-03/M3_contextual_llm_EN.png)

Dentro da ação $y$, porém, a fatoração autorregressiva continua sendo

$$
\pi_\theta(y\mid x)
=
\prod_{t=1}^{|y|}
\pi_\theta(y_t\mid x,y_{<t}).
$$

As duas perspectivas são válidas ao mesmo tempo:

- **externamente**, a resposta completa é uma ação de bandit contextual;
- **internamente**, os tokens são ações sequenciais e o prefixo é o estado.

A abstração adequada depende da pergunta. Um bandit é útil para comparar respostas concluídas. Ele oculta estrutura essencial para atribuição de crédito por token, controle de comprimento, uso de ferramentas e interações com várias rodadas.

> **Limite da transferência.** “O alinhamento de turno único pode ser representado como um bandit contextual” é exato sob uma recompensa para a resposta inteira e uma rodada terminal. “Todo treinamento de LLM é um bandit” não é.

**Referência cruzada:** preparação de dados e ajuste fino supervisionado (SFT) são abordados em *LLMs modernos*, Módulo 13, “Ajuste fino supervisionado e trabalho com dados” ([abrir módulo](/courses/modern-llms/module-13/)); o mapa de arquitetura de RLHF, DPO e GRPO está no Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)). Este módulo continua sendo a referência principal para a estatística do feedback de um passo.

---

### Etapa 3.3.4 — Por que um registro não contém todos os contrafactuais

Um sistema implantado costuma registrar tuplas

$$
(x_i,a_i,r_i,p_i),
$$

em que $p_i=\mu(a_i\mid x_i)$ é a probabilidade com que a **política de comportamento** $\mu$ selecionou a ação exibida. As recompensas das ações não escolhidas não são observadas.

A propensão $p_i$ é uma probabilidade de atribuição, não uma confiança de que a resposta está correta. Uma média comum do registro descreve a mistura de ações da política antiga. Uma nova política pode usar essas ações em frequências diferentes; por isso, não pode simplesmente herdar aquela média.

Não estamos reconstruindo todos os resultados ausentes em cada linha. A tarefa, mais restrita, é estimar a recompensa média de uma política alvo fixa sob a mesma distribuição de contextos. Escolher a melhor política usando os dados de avaliação é uma etapa adicional, com seu próprio risco de sobreajustar as estimativas.

Para avaliar uma nova política $\pi$ sem implantá-la imediatamente, a **pontuação por propensão inversa** (IPS) usa

$$
\widehat V_{\mathrm{IPS}}(\pi)
=
\frac{1}{n}
\sum_{i=1}^{n}
\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}r_i.
$$

A identidade de ponderação, condicionada a $x$ e às recompensas potenciais, é

$$
\mathbb{E}_{a\sim\mu}
\left[
\frac{\pi(a\mid x)}{\mu(a\mid x)}r(a)
\right]
=
\sum_a\pi(a\mid x)r(a).
$$

![De registros da política de comportamento à avaliação da política alvo](assets/rl-for-llm/en/module-03/M3_logged_feedback_EN.png)

A imparcialidade exige condições importantes:

1. **sobreposição:** se $\pi(a\mid x)>0$, então $\mu(a\mid x)>0$;
2. as propensões armazenadas correspondem ao mecanismo de escolha aleatória realmente usado;
3. recompensa e contexto foram registrados corretamente;
4. condicionado ao contexto registrado, a ação não depende de um fator não registrado que também afete a recompensa potencial; é preciso haver randomização correta ou um modelo de atribuição justificável.

Raridade, por si só, não cria um peso extremo. O problema é uma razão grande $\pi(a_i\mid x_i)/\mu(a_i\mid x_i)$: a política alvo dá muito mais peso a uma ação do que a política de registro dava. Quando $\pi=\mu$, todos os pesos são um, mesmo que probabilidades individuais de ação sejam minúsculas. Pesos concentrados podem fazer poucos registros raros dominarem a estimativa e aumentar sua variância. O estimador de **pontuação por propensão inversa auto-normalizada** (SNIPS) é

$$
\widehat V_{\mathrm{SNIPS}}
=
\frac{\sum_i w_i r_i}{\sum_i w_i},
\qquad
w_i=\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}.
$$

Esse estimador costuma ser numericamente mais estável, mas geralmente é enviesado.

A própria normalização é aleatória; portanto, o cancelamento de IPS não demonstra imparcialidade exata para a razão das somas. Se nenhuma ação observada receber peso positivo da política alvo, o denominador finito será zero e SNIPS ficará indefinido. A auto-normalização não cria cobertura.

Por isso, os registros de produção devem guardar probabilidades das ações, versões da política, detalhes da randomização e marcas de tempo. Sem isso, dados históricos podem ser inutilizáveis para uma avaliação defensável da política.

---

### Etapa 3.3.5 — Avaliação duplamente robusta e os limites da evidência off-line

IPS corrige as frequências das ações, mas seus pesos podem produzir alta variância. Uma alternativa direta ajusta a recompensa média condicional $\widehat r(x,a)$ e calcula a média de suas previsões sob a política alvo. Isso evita pesos extremos, mas torna a avaliação dependente dos erros do modelo de recompensa.

Um estimador **duplamente robusto** (DR) não se limita a calcular a média dessas duas respostas. Ele parte da previsão do modelo e acrescenta uma correção ponderada pela ação que foi efetivamente observada:

$$
\widehat V_{\mathrm{DR}}
=
\frac{1}{n}\sum_{i=1}^{n}
\left[
\sum_a\pi(a\mid x_i)\widehat r(x_i,a)
+
\frac{\pi(a_i\mid x_i)}{\mu(a_i\mid x_i)}
\bigl(r_i-\widehat r(x_i,a_i)\bigr)
\right].
$$

O primeiro termo é o que o modelo de recompensa prevê para a nova política neste contexto. O segundo compara a recompensa observada com a previsão para a ação registrada e transfere esse resíduo da frequência da política de comportamento para a frequência da política alvo.

Para ver os dois caminhos até a correção, escreva $r_*(x,a)=\mathbb E[R\mid x,a]$ para a média condicional verdadeira. Inicialmente, trate a política alvo e $\widehat r$ como fixas em relação ao registro avaliado e use as probabilidades reais de comportamento. Sob sobreposição,

$$
\mathbb E_{a\sim\mu,\,R\mid x,a}
\left[
\frac{\pi(a\mid x)}{\mu(a\mid x)}
\bigl(R-\widehat r(x,a)\bigr)
\right]
=
\sum_a\pi(a\mid x)
\bigl(r_*(x,a)-\widehat r(x,a)\bigr).
$$

**Quando as probabilidades de comportamento estão corretas**, a correção esperada é exatamente o erro que falta à estimativa baseada no modelo. Somar o primeiro termo cancela $\widehat r$ e deixa $\sum_a\pi(a\mid x)r_*(x,a)$. O modelo de recompensa não precisa ser exato.

**Quando o modelo de recompensa média condicional está correto**, o resíduo $R-\widehat r(x,a)$ tem média zero para cada par fixo. Um peso finito, determinado pelo contexto e pela ação, não altera essa média condicional. O termo baseado no modelo já está correto, e a correção não introduz um deslocamento sistemático, mesmo que o modelo de propensão esteja impreciso.

A etapa anterior usou probabilidades salvas pelo mecanismo de registro aleatorizado. Não foi necessário inferir essas propensões a partir das recompensas. Se estiverem indisponíveis, usa-se no denominador uma estimativa $\widehat\mu$. Seja $D_{\widehat\mu}$ a contribuição de um único registro para a expressão DR resultante. Com funções fixas e denominadores positivos no suporte necessário, seu viés condicional é

$$
\mathbb E[D_{\widehat\mu}\mid x]
-\sum_a\pi(a\mid x)r_*(x,a)
=
\sum_a\pi(a\mid x)
\left(1-\frac{\mu(a\mid x)}{\widehat\mu(a\mid x)}\right)
\bigl(\widehat r(x,a)-r_*(x,a)\bigr).
$$

O lado direito contém o produto dos dois erros. Eliminar qualquer um deles elimina essa fonte de viés: esse é o significado de dupla robustez. Uma afirmação de consistência assintótica também exige as condições habituais sobre como as funções auxiliares e os pesos são estimados. Nem imparcialidade nem consistência prometem baixa variância ou um resultado preciso para todo registro finito.

A qualificação de funções fixas importa na prática. Ajustar um modelo de recompensa nos mesmos resultados usados para corrigi-lo não preserva automaticamente o cálculo simples com dados independentes acima. Uma abordagem transparente é ajustar modelos auxiliares numa parte separada dos dados e avaliar em registros reservados. Da mesma forma, estimar uma propensão de comportamento não a torna a probabilidade real de atribuição só porque pode ser inserida na fórmula.

DR ainda não cria evidências quando falta sobreposição. Se a política alvo escolhe uma ação que a política de comportamento nunca exibiu naquele contexto, a recompensa contrafactual não é identificada apenas pelo registro. Extrapolar seria uma hipótese adicional do modelo, não uma consequência da dupla robustez.

Para LLMs, os espaços de respostas são enormes, e pequenas diferenças no nível de token podem se acumular numa razão de probabilidades da resposta inteira altamente variável. Strings semanticamente parecidas também continuam sendo ações distintas. Uma probabilidade minúscula da string, sozinha, não é motivo para IPS falhar — políticas coincidentes ainda produzem pesos unitários —, mas uma divergência substancial entre políticas pode deixar pouca cobertura efetiva e concentrar os pesos. Aplicações práticas muitas vezes restringem o conjunto de ações, avaliam roteamento entre modelos ou templates, impõem estrutura ou usam um experimento on-line controlado.

---

## Aula 3.4. Entropia, temperatura e múltiplos candidatos

### Etapa 3.4.1 — Decisões de um passo regularizadas por entropia

Suponha que um conjunto finito de ações tenha pontuações de qualidade conhecidas $q(a)$. Maximizar apenas a qualidade esperada,

$$
\max_{\pi\in\Delta}
\sum_a\pi(a)q(a),
$$

concentra a probabilidade na melhor ação quando o máximo é único. Se houver empate nos máximos, qualquer distribuição apoiada nessas ações maximizadoras também é ótima. O próprio objetivo não dá motivo para preservar outras ações. Acrescentemos a entropia

$$
H(\pi)=-\sum_a\pi(a)\log\pi(a)
$$

com coeficiente $\tau>0$:

$$
\max_{\pi\in\Delta}
\left[
\sum_a\pi(a)q(a)+\tau H(\pi)
\right].
$$

A lagrangiana para $\sum_a\pi(a)=1$ fornece

$$
q(a)-\tau\bigl(\log\pi(a)+1\bigr)+\lambda=0,
$$

portanto,

$$
\pi^*(a)
=
\frac{\exp(q(a)/\tau)}
{\sum_b\exp(q(b)/\tau)}.
$$

A temperatura $\tau$ controla a troca entre qualidade e entropia: quando $\tau\to0$, a política se concentra num máximo; com temperatura alta, aproxima-se da distribuição uniforme.

Aqui, $\Delta$ é o simplex de probabilidades e $q(a)$ consiste em pontuações de qualidade fornecidas para as ações. Estamos otimizando probabilidades em relação a essas pontuações. Não estabelecemos que os logits de um modelo de linguagem arbitrário meçam utilidade externa. A mesma expressão softmax pode receber entradas diferentes e servir a finalidades distintas.

Uma formulação mais geral penaliza a divergência de Kullback–Leibler (KL) em relação a uma política de referência $\rho$:

$$
\max_\pi
\left[
\mathbb{E}_{a\sim\pi}[q(a)]
-
\beta D_{\mathrm{KL}}(\pi\|\rho)
\right],
$$

cuja solução é

$$
\pi^*(a)\propto\rho(a)\exp(q(a)/\beta).
$$

Para $\beta>0$ e pontuações de qualidade finitas, normalizamos sobre o suporte de referência usando o denominador $\sum_b\rho(b)\exp(q(b)/\beta)$. A recompensa repondera a massa existente na referência, sem criar suporte. Atribuir massa alvo positiva onde $\rho(a)=0$ tornaria infinita a KL direta; assim, uma solução de valor finito não pode fazer isso.

A conexão com a regularização por entropia é direta. No suporte de referência, $-\beta D_{\mathrm{KL}}(\pi\|\rho)=\beta H(\pi)+\beta\mathbb E_\pi[\log\rho(a)]$. Somar $\beta\log\rho(a)$ às pontuações de qualidade reduz o problema ao cálculo de softmax anterior. Uma referência uniforme recupera o objetivo de entropia, a menos de uma constante; uma referência não uniforme muda o ponto de ancoragem da política.

Este é um resultado exato de um passo. Não afirma que uma otimização neural arbitrária alcance a distribuição nem que a pontuação $q$ esteja correta.

**Aprofundamento matemático:** *Teoria da informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)), deriva o resultado variacional, a forma de Gibbs e a constante de normalização em detalhe. Este módulo continua autossuficiente: as equações e sua interpretação foram derivadas aqui.

---

### Etapa 3.4.2 — Temperatura de amostragem não é exploração durante o aprendizado

Para logits fixos $z_a$, a temperatura de decodificação define

$$
\pi_\tau(a)
=
\frac{\exp(z_a/\tau)}{\sum_b\exp(z_b/\tau)}.
$$

Aumentar $\tau$ achata a softmax pura quando os logits diferem; a entropia não diminui. Reduzir a temperatura concentra a probabilidade nas ações com logits maiores. Três limites importam:

1. a afirmação supõe logits fixos, enquanto o treinamento altera os próprios logits;
2. a temperatura muda a distribuição dos candidatos, mas não atualiza as estimativas de qualidade;
3. filtros exigem atenção à ordem das operações e a se o conjunto retido é recalculado. Uma proibição fixa de token permanece após o aumento de temperatura. Em contrapartida, mudar a temperatura antes de executar novamente top-$p$ altera as probabilidades usadas para o corte de massa cumulativa e, portanto, pode mudar o conjunto retido. Top-$k$ puro, aplicado a logits fixos, mantém o mesmo conjunto sob escala positiva de temperatura, desde que $k$ e o desempate permaneçam fixos, pois a ordenação não muda.

![Políticas regularizadas por entropia e ganho com candidatos independentes](assets/rl-for-llm/en/module-03/M3_entropy_candidates_EN.png)

Assim, é útil separar:

- **exploração durante o aprendizado:** as ações produzem feedback que muda a política futura;
- **geração estocástica:** uma política fixa produz candidatos diferentes;
- **busca no momento da inferência:** o sistema gasta computação adicional para selecionar, verificar ou melhorar candidatos.

Os mecanismos podem ser combinados, mas não são sinônimos. Decodificação, seleção de candidatos e computação no momento da inferência são tratados de forma mais ampla em *LLMs modernos*, Módulo 15, “Modelos de raciocínio e computação no momento do teste” ([abrir módulo](/courses/modern-llms/module-15/)).

---

### Etapa 3.4.3 — Best-of-N: probabilidade exata e rótulo impreciso de “bandit”

Suponha que cada candidato independente tenha probabilidade $p$ de sucesso e que um verificador ideal selecione um candidato bem-sucedido sempre que houver um. A probabilidade de pelo menos um sucesso entre $N$ candidatos é

$$
P(\text{pelo menos um sucesso})
=
1-(1-p)^N.
$$

Para $p=0{,}2$,

$$
P_N=1-0{,}8^N,
$$

e alcançar pelo menos 90% exige

$$
N
\ge
\frac{\log(0{,}1)}{\log(0{,}8)},
$$

portanto, são necessários no mínimo 11 candidatos independentes.

A matemática é exata sob hipóteses fortes:

- os candidatos são independentes e identicamente distribuídos;
- o verificador identifica o sucesso sem erro;
- o custo de geração e verificação não faz parte do objetivo;
- a resposta selecionada não afeta tarefas futuras.

Best-of-N comum, aplicado a um LLM fixo, **não é um bandit on-line padrão com número finito de braços**. Não há um conjunto fixo de braços desconhecidos cujos valores sejam estimados ao longo de rodadas repetidas. Há amostragem repetida de uma política seguida por seleção com um verificador ou ranqueador.

Um bandit de fato aparece quando um sistema escolhe repetidamente entre modelos, prompts, temperaturas ou rotas de processamento e atualiza essas escolhas a partir do feedback. A presença de vários candidatos, por si só, não basta.

Um ranqueador real também pode errar. Nesse caso, a qualidade da resposta selecionada depende tanto da existência de um bom candidato quanto da capacidade do ranqueador de reconhecê-lo. A fórmula $1-(1-p)^N$ é o limite ideal com verificador perfeito no modelo declarado, não uma garantia da qualidade implantada.

---

### Etapa 3.4.4 — pass@k: probabilidade populacional e estimativa de amostra finita

Na geração de código, pass@$k$ pergunta qual é a probabilidade de pelo menos um entre $k$ candidatos passar nos testes. Se um candidato independente tiver probabilidade verdadeira $p$ de sucesso, então

$$
\operatorname{pass@}k=1-(1-p)^k.
$$

Numa avaliação, porém, $p$ é desconhecido. Suponha que $n$ programas tenham sido amostrados para uma tarefa e que $c$ deles tenham passado. Substituir $\widehat p=c/n$ em $1-(1-\widehat p)^k$ geralmente produz um estimador enviesado. A avaliação do Codex usa o seguinte estimador de amostra finita:

$$
\widehat{\operatorname{pass@}k}
=
1-
\frac{\binom{n-c}{k}}{\binom{n}{k}},
\qquad n\ge k.
$$

Essa é a probabilidade de um subconjunto de tamanho $k$, escolhido uniformemente sem reposição, conter pelo menos um dos $c$ programas bem-sucedidos. Depois, as estimativas são calculadas em média entre tarefas.

Mantenha distintas as duas quantidades:

- $1-(1-p)^k$ é uma fórmula populacional para amostras independentes e identicamente distribuídas;
- a expressão combinatória estima pass@$k$ a partir de um conjunto finito já gerado.

Há dois níveis de aleatoriedade. Condicionada a um conjunto salvo, a expressão combinatória descreve exatamente a seleção de um subconjunto. Se o próprio conjunto veio de amostras independentes de uma política para uma tarefa, a média sobre os conjuntos possíveis produz pass@$k$ populacional. Quando $n-c<k$, é impossível selecionar um subconjunto só com falhas, então aquele coeficiente binomial é zero.

Independência descreve como os candidatos foram obtidos, não o quanto seus textos diferem. Amostras independentes de uma distribuição concentrada podem se repetir com frequência. Em contrapartida, um prefixo compartilhado escolhido aleatoriamente ou um procedimento de ramificação acoplado pode relacionar as amostras mesmo quando os textos finais parecem diferentes. Baixa diversidade e dependência estatística são propriedades distintas.

Temperatura mais alta pode aumentar a diversidade e reduzir a qualidade de uma única amostra. Aplique o modelo a uma tarefa e protocolo de geração fixos e depois calcule a média das estimativas por tarefa, em vez de inserir uma única taxa média de sucesso agregada entre tarefas distintas. O melhor ponto de operação depende do modelo, da tarefa e do orçamento. O Módulo 13 deste curso, “Avaliação, exploração de recompensas e segurança” ([abrir módulo](/courses/rl-for-llm/module-13/)), retoma o protocolo geral de avaliação.

---

### Etapa 3.4.5 — Queda de entropia em RLVR: regime observado, não teorema

Em **aprendizado por reforço com recompensas verificáveis** (RLVR), o modelo recebe um sinal automaticamente verificável, como correção matemática ou aprovação em testes de programa. Um modo de falha discutido é o **colapso de entropia**: as distribuições de tokens ficam concentradas demais cedo, a diversidade das trajetórias cai e a otimização pode estagnar.

Para o estado $s_t$, a entropia dos tokens é

$$
H_t
=
-\sum_a\pi_\theta(a\mid s_t)
\log\pi_\theta(a\mid s_t).
$$

Uma queda na média de $H_t$ não é intrinsecamente errada: uma política bem-sucedida muitas vezes deve se tornar mais decisiva. A preocupação é a perda prematura de diversidade antes que o espaço de soluções tenha sido explorado, ou a concentração causada por patologias de otimização, e não por uma melhoria duradoura da recompensa.

Um preprint de 2026 relata queda substancial de entropia em várias configurações de RLVR para tarefas de raciocínio matemático e analisa como atualizações em tokens individuais contribuem para a mudança da entropia. É um relato empírico primário de um estudo, não uma prova de que toda execução de **otimização de política relativa a grupos** (GRPO) necessariamente colapse.

Uma parte pequena da álgebra explica uma fonte de ausência de sinal no GRPO. Se todas as $G$ respostas para um prompt recebem a mesma recompensa,

$$
r_1=\cdots=r_G,
$$

a centralização pela média dá

$$
r_i-\bar r=0
$$

para todas as respostas. Sob a normalização de grupo padrão, as vantagens relativas são zero se ignorarmos os outros termos do objetivo. O grupo não fornece preferência entre suas amostras. Isso não é uma teoria completa da dinâmica de entropia, mas é um limite local exato: **sem variação no feedback, o sinal relativo do grupo desaparece**.

O Módulo 9 deste curso, “RLVR e GRPO: recompensa verificável, estimativa relativa ao grupo e estabilidade” ([abrir módulo](/courses/rl-for-llm/module-09/)), retoma GRPO, clipping, razões de políticas, construção de grupos e RLVR por meio do objetivo completo.

---

### Etapa 3.4.6 — Mapa final e conexão com gradientes de política

O módulo separou vários mecanismos que podem parecer superficialmente semelhantes.

| Mecanismo | O que é desconhecido | O que muda após o feedback | Risco principal |
|---|---|---|---|
| Bandit estacionário | médias de recompensa das ações | estimativas e escolhas posteriores | exploração insuficiente ou excessiva |
| Bandit contextual | recompensa como função do contexto e da ação | política para contextos futuros | falta de sobreposição, modelo mal especificado |
| Amostragem com temperatura | nenhuma estimativa é atualizada | apenas o conjunto atual de candidatos | confundir diversidade com aprendizado |
| Best-of-N | probabilidade de sucesso do candidato e erro do verificador | em geral, nada nos pesos do modelo | candidatos correlacionados, erro do ranqueador |
| Regularização por entropia | troca entre qualidade e entropia | política otimizada | recompensa mal especificada ou regularização excessiva |
| RLVR | qualidade da trajetória segundo um verificador | parâmetros do LLM | baixa diversidade, sinal esparso, exploração do verificador |

As principais conclusões são:

1. bandit é um modelo preciso de um passo, não uma palavra genérica para escolha;
2. arrependimento mede o preço da incerteza em relação a um comparador explícito;
3. UCB e amostragem de Thompson direcionam a exploração pela incerteza, mas a representam de maneiras diferentes;
4. um bandit contextual é útil para a abstração de um passo que recompensa uma resposta completa de LLM, mas não substitui MDPs em nível de token nem ambientes de várias rodadas;
5. avaliação off-line exige propensões da política de comportamento e sobreposição;
6. temperatura, Best-of-N e pass@$k$ dizem respeito à geração e à avaliação, não automaticamente à exploração durante o aprendizado;
7. entropia é uma propriedade da distribuição de ações, não uma medida da verdade de uma resposta.

O Módulo 4 deste curso, “Gradientes de política: de REINFORCE a PPO” ([abrir módulo](/courses/rl-for-llm/module-04/)), restaura a tomada de decisões sequencial e altera diretamente os parâmetros de uma política estocástica. O bandit se tornará o caso mais simples de gradiente de política: uma ação já é amostrada de $\pi_\theta$; resta saber como sua recompensa produz um gradiente não enviesado do desempenho esperado.

---

## Referência de siglas

| Sigla | Nome completo | Papel neste módulo |
|---|---|---|
| MDP | processo de decisão de Markov | modelo sequencial contrastado com bandit |
| UCB | limite superior de confiança | estimativa mais bônus de incerteza |
| IPS | pontuação por propensão inversa | avaliação da política alvo a partir de ações registradas |
| SNIPS | pontuação por propensão inversa auto-normalizada | variante auto-normalizada de IPS |
| DR | duplamente robusto | estimador que combina previsão de recompensa e pesos de propensão |
| RLVR | aprendizado por reforço com recompensas verificáveis | treinamento com recompensas verificáveis automaticamente |
| GRPO | otimização de política relativa a grupos | família de atualizações de política relativas ao grupo |
| KL | Kullback–Leibler | divergência em relação a uma distribuição de referência |

**Verificação de conclusão:** você deve conseguir explicar por que Best-of-N não é automaticamente um bandit de múltiplas ações, derivar a decomposição do arrependimento por $N_a(T)$, interpretar um bônus UCB, atualizar uma posterior Beta, declarar a condição de sobreposição para IPS e separar temperatura de amostragem de exploração durante o aprendizado.

---

## Percurso prático

1. comparação de múltiplas execuções entre ε-guloso, UCB1 e amostragem de Thompson;
2. adaptação depois que o melhor braço muda num ambiente não estacionário;
3. registro de bandit contextual com política de comportamento conhecida;
4. avaliação IPS, SNIPS, método direto e duplamente robusta;
5. teste de estresse de sobreposição com concentração de pesos e tamanho efetivo da amostra;
6. roteamento de modelos no estilo de LLMs com termos explícitos de qualidade, custo e latência.

A plataforma de aprendizagem oferece 20 tarefas principais e 12 tarefas adicionais, cada qual com solução comentada revelada após uma tentativa. O perfil padrão é executado em CPU; o perfil completo aumenta o número de execuções repetidas para curvas mais estáveis, mas não transforma o experimento do curso num benchmark externo.

---

## Fontes e percurso de leitura adicional

1. [Lattimore e Szepesvári, *Bandit Algorithms*](https://tor-lattimore.com/downloads/book/book.pdf) — tratamento sistemático de bandits estocásticos e contextuais, arrependimento e limites inferiores. Seus teoremas se aplicam a classes explícitas de bandits, não automaticamente a pontuações arbitrárias de incerteza neural.
2. [Auer, Cesa-Bianchi e Fischer, “Finite-time Analysis of the Multiarmed Bandit Problem”](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf) — resultado primário de tempo finito para UCB1 com recompensas limitadas. Não autoriza qualquer heurística de “estimativa mais bônus”.
3. [Thompson, “On the Likelihood that One Unknown Probability Exceeds Another…”](https://doi.org/10.1093/biomet/25.3-4.285) — fonte histórica da correspondência de probabilidades. As garantias modernas da amostragem de Thompson exigem análises posteriores.
4. [Li et al., “A Contextual-Bandit Approach to Personalized News Article Recommendation”](https://arxiv.org/abs/1003.0146) — LinUCB e um contexto contextual concreto. Estrutura linear de recompensa continua sendo uma hipótese, não uma propriedade conferida por embeddings arbitrários.
5. [Ouyang et al., “Training Language Models to Follow Instructions with Human Feedback”](https://arxiv.org/abs/2203.02155) — exemplo em que uma resposta completa é tratada como uma ação externa de bandit durante o treinamento PPO do InstructGPT. Internamente, a geração continua sequencial em nível de token.
6. [Dudík, Langford e Li, “Doubly Robust Policy Evaluation and Learning”](https://arxiv.org/abs/1103.4601) — fonte primária sobre avaliação duplamente robusta. A dupla robustez não corrige falta de sobreposição, confundimento oculto nem probabilidades de comportamento corrompidas.
7. [Chen et al., “Evaluating Large Language Models Trained on Code”](https://arxiv.org/abs/2107.03374) — fonte do estimador pass@$k$ de amostra finita. Não é o mesmo objeto que a fórmula populacional $1-(1-p)^k$.
8. [Xu et al., “Understanding and Preventing Entropy Collapse in RLVR with On-Policy Entropy Flow Optimization”](https://arxiv.org/abs/2605.11491) — relato primário de 2026 sobre queda de entropia nos contextos de RLVR estudados pelos autores. O módulo trata isso como observação contemporânea, não como teorema universal.
9. [Russo et al., “A Tutorial on Thompson Sampling”](https://arxiv.org/abs/1707.02038) — amostragem de parâmetros, atualização Beta–Bernoulli e condições para transferência de evidências entre ações; complemento ao artigo histórico de Thompson.
10. [Hugging Face Transformers, “Utilities for generation”](https://huggingface.co/docs/transformers/en/internal/generation_utils) — transformações de temperatura, top-k e top-p. A referência esclarece a ordem das operações, sem garantir o comportamento de uma API arbitrária.

O pacote-fonte do curso mantém o registro completo de afirmações, as classes de evidência e os limites de escopo em `Module_3_Sources.md`. Os links acima dão acesso direto às fontes de leitura.

