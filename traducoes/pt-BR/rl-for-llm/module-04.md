# Módulo 4. Gradientes de política: de REINFORCE a PPO

> **Versão do material:** 2026.9  
> **Revisão do texto:** 2026-10-26  
> **Recorte factual:** 2026-08-04  
> **Idioma:** PT-BR  
> **Prática principal:** navegador, Python e NumPy em CPU; um notebook separado reúne REINFORCE, GAE, uma implementação completa de PPO para CartPole e um exemplo autorregressivo no estilo de LLM  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 9–13 horas, sem contar o perfil completo de múltiplas sementes do notebook

O [Módulo 2](/courses/rl-for-llm/module-02/) melhorou o comportamento por meio de funções de valor, enquanto o [Módulo 3](/courses/rl-for-llm/module-03/) estudou decisões de um passo. Agora seguimos outro caminho: otimizar diretamente os parâmetros da política. Esse caminho é central para LLMs porque a recompensa final pode vir de uma pessoa, de um verificador executável ou de um modelo de pontuação não diferenciável. O gradiente não atravessa diretamente esse feedback.

O elo que falta não é outra pontuação para a resposta. Uma recompensa informa como terminou uma interação; não fornece uma atualização para os pesos. Primeiro precisamos converter esse feedback numa direção de atualização, depois reduzir o ruído da estimativa e, por fim, decidir até onde os dados coletados sustentam otimizações adicionais.

Não é necessário ter feito outro curso de RL. Começaremos com um estimador de gradiente para distribuições parametrizadas e, então, construiremos REINFORCE, linhas de base, métodos ator-crítico, estimativa generalizada de vantagem e otimização de política proximal (PPO). Quem já tem formação em RL clássico pode tratar as duas primeiras aulas como uma revisão precisa e se concentrar no viés de grupos finitos, no tratamento correto dos limites de tempo e nas razões de probabilidade da trajetória versus as locais. Estimadores em grupo para várias respostas aparecem apenas depois que a base comum estiver estabelecida.

**Objetivos do módulo.** Ao concluir, você será capaz de:

1. derivar a identidade da derivada do logaritmo e o estimador REINFORCE;
2. explicar quando a dinâmica do ambiente desaparece da derivada, mas permanece na distribuição dos dados;
3. distinguir o gradiente do objetivo literal com desconto da convenção comum de ocupação descontada;
4. provar por que uma linha de base independente da ação mantém inalterado o gradiente esperado da política;
5. distinguir a linha de base natural $V^\pi(s)$ da linha de base escalar que minimiza exatamente a variância;
6. calcular vantagens do mesmo grupo e do tipo leave-one-out;
7. implementar GAE com máscaras separadas para término e truncamento por limite de tempo;
8. derivar o objetivo substituto local e os objetivos PPO com clipping;
9. interpretar os diagnósticos centrais do PPO sem confundi-los com garantias universais;
10. conectar REINFORCE em nível de sequência a um estimador que exclui a resposta atual de sua linha de base e distinguir essa construção da família mais ampla de métodos por grupos.

A plataforma apresenta exercícios depois das ideias relevantes e revela uma solução comentada após uma tentativa ou na etapa seguinte. A prática executável implementa o fluxo completo, dos rollouts e GAE até épocas repetidas de PPO, e depois leva a mesma mecânica para um exemplo autorregressivo de resposta. Os links das fontes primárias aparecem no fim da aula; o registro `Module_4_Sources.md` pertence ao pacote original do curso.

---

> **Percurso prático.** [Testes](/courses/rl-for-llm/module-04/tests/), [exercícios com soluções comentadas](/courses/rl-for-llm/module-04/exercises/) e [prática executável](/courses/rl-for-llm/module-04/notebooks/) têm páginas próprias. A aula é autossuficiente.

## Aula 4.1. Estimando um gradiente de política e REINFORCE

A primeira tarefa é obter um gradiente sem diferenciar através da amostragem de ações nem do verificador. Começamos com uma escolha aleatória e depois aplicamos o mesmo recurso a uma trajetória inteira.

### Etapa 4.1.1 — Otimizando diretamente a política

Seja uma política parametrizada $\pi_\theta(a\mid s)$ que gera trajetórias, e seja o objetivo o retorno esperado:

$$
J(\theta)=\mathbb{E}_{\tau\sim p_\theta}[R(\tau)].
$$

No aprendizado supervisionado comum, os dados são fixos e a derivada atravessa a função de perda. Em RL, a própria distribuição dos dados depende de $\theta$: mudar a política altera as ações, os estados e as observações futuras. A operação “amostrar uma ação” também é discreta. Portanto, não podemos simplesmente retropropagar através de um token selecionado ou de um verificador externo.

Isso não torna indisponível o gradiente do objetivo. Precisamos de um estimador que:

- use amostras da política atual;
- não diferencie a recompensa;
- não diferencie a operação de amostragem;
- continue válido para ações discretas.

A identidade da derivada do logaritmo fornece exatamente essa construção. O multiplicador resultante é chamado **função escore**. Aqui, “escore” é um termo estatístico: é a derivada de uma densidade ou probabilidade em log em relação aos parâmetros do modelo, não o valor da recompensa.

Para um LLM, a imagem é simples: o modelo amostra uma sequência de tokens, um verificador devolve um número e o otimizador precisa inferir como alterar as probabilidades dos tokens amostrados. As próximas etapas transformarão essa imagem numa equação.

---

### Etapa 4.1.2 — A identidade da derivada do logaritmo

Para uma variável aleatória discreta $X\sim p_\theta$ e uma função $f(X)$ sem dependência direta de $\theta$,

$$
\nabla_\theta \mathbb{E}_{X\sim p_\theta}[f(X)]
=
\sum_x f(x)\nabla_\theta p_\theta(x).
$$

Usamos

$$
\nabla_\theta p_\theta(x)
=
p_\theta(x)\nabla_\theta\log p_\theta(x).
$$

Então,

$$
\boxed{
\nabla_\theta \mathbb{E}_{X\sim p_\theta}[f(X)]
=
\mathbb{E}_{X\sim p_\theta}
\left[f(X)\nabla_\theta\log p_\theta(X)\right]
}.
$$

A esperança pode ser estimada com amostras independentes:

$$
\widehat g
=
\frac{1}{N}\sum_{i=1}^{N}
f(x_i)\nabla_\theta\log p_\theta(x_i).
$$

Essa é a troca central: evitamos diferenciar $f$, mas pagamos com variância de Monte Carlo. A construção continua funcionando quando $f$ é o resultado de um compilador, uma avaliação humana ou a saída binária de um verificador.

A expressão “sem dependência direta de $\theta$” não é decorativa. Se o integrando for $f_\theta(X)$, a regra do produto produz dois termos:

$$
\boxed{
\nabla_\theta\mathbb{E}_{X\sim p_\theta}[f_\theta(X)]
=
\mathbb{E}\left[
f_\theta(X)\nabla_\theta\log p_\theta(X)
+
\nabla_\theta f_\theta(X)
\right]
}.
$$

Os dois termos descrevem caminhos diferentes pelos quais os mesmos parâmetros afetam a esperança. O primeiro altera **quais resultados são amostrados**. O segundo altera a quantidade avaliada num resultado que já foi fixado. REINFORCE clássico trata a recompensa do ambiente como independente dos parâmetros da política; por isso, o termo direto não aparece.

Uma penalidade construída com a política atual exige mais cuidado. Derive as duas contribuições antes de escolher uma implementação. Aplicar `stop-gradient` a um coeficiente desativa sua derivada direta; isso não demonstra que essa derivada era desnecessária. Numa construção específica, a contribuição omitida pode ter esperança zero, ou uma formulação equivalente pode já levá-la em conta. Em geral, descartá-la muda a atualização esperada. A Etapa 4.5.1 voltará a essa distinção ao montar uma perda em nível de sequência.

Como sempre, a diferenciação e a soma ou integral devem poder ser intercambiadas. Isso costuma ser direto num espaço de ações finito; espaços contínuos exigem as condições de regularidade pertinentes.

Para uma política softmax com logits $z$,

$$
\nabla_z\log\pi(a)=e_a-\pi,
$$

em que $e_a$ é o vetor one-hot da ação amostrada. Um coeficiente positivo eleva o logit dessa ação em relação aos demais; um coeficiente negativo o reduz.

![Do resultado amostrado e da recompensa ao gradiente da função escore](assets/rl-for-llm/en/module-04/M4_score_function_bridge_EN.png)

---
### Etapa 4.1.3 — Probabilidade da trajetória e o desaparecimento do modelo do ambiente

Considere uma trajetória finita

$$
\tau=(s_0,a_0,r_1,s_1,\ldots,a_{T-1},r_T,s_T).
$$

Se a distribuição inicial e a dinâmica do ambiente não dependerem de $\theta$, a probabilidade se fatora como

$$
p_\theta(\tau)
=
\rho(s_0)
\prod_{t=0}^{T-1}
\pi_\theta(a_t\mid s_t)
P(s_{t+1},r_{t+1}\mid s_t,a_t).
$$

O logaritmo transforma o produto numa soma. A diferenciação em relação a $\theta$ atua apenas sobre a política:

$$
\nabla_\theta\log p_\theta(\tau)
=
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(a_t\mid s_t).
$$

Substituindo isso na identidade da função escore, obtemos

$$
\nabla_\theta J(\theta)
=
\mathbb{E}\left[
R(\tau)
\sum_{t=0}^{T-1}
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

A expressão “a dinâmica do ambiente desaparece” precisa ser interpretada com precisão. Ela desaparece da **derivada explícita**, mas ainda determina quais trajetórias são observadas e quais recompensas o agente recebe. Se as transições compartilham parâmetros com a política, se o ambiente é treinado em conjunto ou se diferenciamos explicitamente através de um simulador conhecido, essa simplificação deixa de representar a derivada completa.

No treinamento de LLMs, um verificador externo normalmente não depende dos pesos da política, então sua derivada não é necessária. Ainda assim, ele define o sinal de treinamento: um verificador falho produz um gradiente válido para o objetivo errado.

---

### Etapa 4.1.4 — Causalidade e retorno a partir do instante atual

Na equação anterior, cada termo de escore foi multiplicado pelo retorno completo da trajetória. Porém, a ação $a_t$ não pode afetar recompensas recebidas antes do instante $t$. A contribuição esperada delas desaparece porque a média condicional do escore é zero:

$$
\mathbb{E}_{a_t\sim\pi_\theta(\cdot\mid s_t)}
[\nabla_\theta\log\pi_\theta(a_t\mid s_t)]
=0.
$$

Condicione ao histórico disponível imediatamente antes da seleção de $a_t$. Toda recompensa já recebida é então um número fixo. Multiplicá-lo pelo escore atual gera uma contribuição cuja média condicional é zero e, portanto, cuja média incondicional também é zero. As recompensas futuras são diferentes: sua distribuição pode depender da ação prestes a ser escolhida.

Assim, podemos substituir o retorno completo pelo retorno a partir do instante atual:

$$
G_t
=
\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1}.
$$

Para o objetivo literal

$$
J(\theta)=\mathbb{E}\left[\sum_{t=0}^{T-1}\gamma^t r_{t+1}\right],
$$

uma derivação direta produz o peso $\gamma^tG_t$:

$$
\nabla_\theta J
=
\mathbb{E}\left[
\sum_t
\gamma^tG_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)
\right].
$$

Livros-texto frequentemente mostram a equação sem o fator externo $\gamma^t$. Essa forma geralmente adota outra convenção: o desconto já foi incorporado à medida de ocupação dos estados, ou o objetivo pondera os instantes de decisão de modo diferente. Omitir o fator nem sempre é uma reescala global inofensiva. Num problema de horizonte finito, isso altera o peso relativo de decisões iniciais e finais e pode, portanto, mudar a direção do gradiente. Uma implementação pode escolher deliberadamente esse objetivo por motivos de otimização, mas a derivação, o código e a interpretação precisam usar a mesma convenção.

![Causalidade e retorno a partir do instante atual](assets/rl-for-llm/en/module-04/M4_reward_to_go_EN.png)

---

### Etapa 4.1.5 — Teorema do gradiente de política e REINFORCE

Até aqui, um retorno amostrado $G_t$ ponderou cada termo de escore. Fixe $s_t$ e $a_t$ e calcule a média sobre o restante da trajetória. Pela definição do Módulo 2, essa média condicional é $Q^{\pi_\theta}(s_t,a_t)$. Sob esse condicionamento, o escore $\nabla_\theta\log\pi_\theta(a_t\mid s_t)$ já está fixo. Portanto, substituir a continuação amostrada por sua média condicional mantém inalterado o gradiente esperado.

Também podemos reorganizar a média externa. Em vez de percorrer trajetórias e somar contribuições a cada instante, reunimos as frequências de visita aos estados e os pesos de desconto numa **distribuição de ocupação**. Para $0\le\gamma<1$, uma normalização padrão é

$$
d_\gamma^\pi(s)
=(1-\gamma)\sum_{t=0}^{\infty}\gamma^t
\Pr_\pi(S_t=s).
$$

Esta é uma convenção descontada de horizonte infinito. Um processo episódico pode ser estendido após o término com um estado absorvente de recompensa zero. O fator $1-\gamma$ normaliza as contagens descontadas de visitas para formar uma distribuição. Uma formulação de horizonte finito usa sua própria normalização e pode incluir o tempo no estado; para $\gamma=1$, a soma infinita acima não é a definição apropriada.

Usando uma medida de ocupação descontada, o teorema do gradiente de política pode ser escrito como

$$
\nabla_\theta J(\theta)
\propto
\mathbb{E}_{s\sim d_\gamma^{\pi_\theta},\,a\sim\pi_\theta}
\left[
Q^{\pi_\theta}(s,a)
\nabla_\theta\log\pi_\theta(a\mid s)
\right].
$$

A constante de proporcionalidade depende da normalização; sob a convenção de horizonte infinito apresentada, ela é $1/(1-\gamma)$. A notação compacta preserva os pesos temporais anteriores, não autoriza uma média uniforme arbitrária sobre os instantes. O escore de cada ação é ponderado pelo retorno esperado de sua continuação. A próxima aula apresenta uma linha de base para comparar esse retorno.

REINFORCE, introduzido por Ronald Williams, substitui o $Q^\pi$ desconhecido por um retorno amostrado:

1. coletar trajetórias com a política atual;
2. calcular $G_t$ ou o peso de escore descontado escolhido;
3. formar

$$
\widehat g
=
\frac{1}{N}
\sum_{i=1}^{N}
\sum_t
w_{i,t}
\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t});
$$

4. executar um passo de subida do gradiente.

Com amostragem correta, o estimador é não enviesado para o objetivo escolhido, mas pode ter alta variância. “Não enviesado” não significa “aprende rápido”: um único lote pode apontar numa direção quase arbitrária. A próxima aula desenvolve variáveis de controle que, quando bem escolhidas, reduzem o ruído sem alterar o gradiente esperado.

Para um LLM, a log-probabilidade de uma trajetória se torna a soma das log-probabilidades dos tokens. Por enquanto, mantemos a recompensa no nível da resposta inteira e voltamos à atribuição de crédito por token na Aula 4.5.

---

## Aula 4.2. Linhas de base e estimadores por grupo

Uma esperança correta não torna o lote individual uma direção de atualização confiável. Agora manteremos o objetivo inalterado e procuraremos formas de remover variação evitável da estimativa do gradiente.

### Etapa 4.2.1 — O que pode ser subtraído sem mudar a esperança

Seja $b(s)$ uma função qualquer do estado que não dependa da ação amostrada. Então

$$
\mathbb{E}_{a\sim\pi_\theta}
\left[
b(s)\nabla_\theta\log\pi_\theta(a\mid s)
\right]
=
b(s)\nabla_\theta\sum_a\pi_\theta(a\mid s)
=0.
$$

Consequentemente,

$$
Q^\pi(s,a)
\quad\text{pode ser substituído por}\quad
Q^\pi(s,a)-b(s)
$$

sem alterar o gradiente esperado. Essa construção é uma **variável de controle**, e $b(s)$ é uma **linha de base**.

Escolher

$$
b(s)=V^\pi(s)
$$

transforma o coeficiente na vantagem

$$
A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

Um coeficiente positivo agora significa não apenas “o retorno foi positivo”, mas “a ação teve resultado melhor que a continuação habitual neste estado”. Subtrair a componente positiva comum remove ruído amostral que não distingue as ações. As probabilidades ainda pertencem a uma única distribuição normalizada; não podem todas aumentar ao mesmo tempo.

A independência da ação é essencial. Subtrair uma função arbitrária $b(s,a)$ geralmente altera a esperança. Existem variáveis de controle mais elaboradas que dependem da ação, mas elas exigem termos de correção e estão fora do percurso principal.

Preservar a média e reduzir a variância são requisitos distintos. A independência da ação atual estabelece o primeiro, não o segundo: uma linha de base distante dos retornos típicos pode aumentar o ruído do estimador. Uma linha de base útil remove uma componente comum previsível e preserva as diferenças que importam para escolher ações. A próxima etapa pergunta qual componente comum é melhor segundo um critério preciso de variância.

---

### Etapa 4.2.2 — Por que o valor do estado é natural, mas nem sempre minimiza a variância

$V^\pi(s)$ é uma linha de base natural: transforma $Q$ em vantagem e se encaixa na arquitetura ator-crítico. Mas afirmar que “$V^\pi$ sempre minimiza a variância do gradiente de política” é forte demais.

Num estado fixo, considere uma linha de base escalar $b$ e o estimador vetorial

$$
(Q(s,A)-b)\,g(A),
\qquad
g(A)=\nabla_\theta\log\pi_\theta(A\mid s).
$$

Por que minimizar o segundo momento? Uma linha de base admissível mantém inalterada a média do gradiente. Portanto, a soma das variâncias coordenadas difere da norma quadrática esperada por uma constante. Com a norma euclidiana, o objetivo e sua condição de estacionariedade são

$$
\begin{aligned}
F(b)&=\mathbb E\!\left[(Q(s,A)-b)^2\lVert g(A)\rVert^2\mid s\right],\\
F'(b)&=-2\mathbb E\!\left[(Q(s,A)-b)\lVert g(A)\rVert^2\mid s\right]=0.
\end{aligned}
$$

A quantidade estabilizada é a **atualização vetorial**, não apenas a recompensa. Para o mesmo resíduo $Q-b$, uma ação com norma do escore maior contribui mais para o comprimento quadrático da atualização. Por isso, ela deve pesar mais na escolha do centro. Desde que o denominador abaixo seja positivo e os momentos necessários sejam finitos, minimizar em relação a $b$ fornece

$$
\boxed{
b^*(s)
=
\frac{
\mathbb{E}[Q(s,A)\lVert g(A)\rVert^2\mid s]
}{
\mathbb{E}[\lVert g(A)\rVert^2\mid s]
}
}.
$$

O valor do estado

$$
V^\pi(s)=\mathbb{E}[Q(s,A)\mid s]
$$

coincide com $b^*$ apenas quando a norma quadrática do escore não é correlacionada com $Q$ ou é quase constante entre as ações. Numa rede neural, o ótimo exato também depende de quais coordenadas dos parâmetros e qual norma definem a variância.

Essa ressalva não torna $V^\pi$ uma escolha ruim. É fácil aprendê-lo por regressão, tem uma interpretação clara e muitas vezes reduz bastante a variância. É uma aproximação eficaz, não um minimizador exato universal.

O exercício analítico dá um exemplo marcante: com logits $(2,0)$ e valores de ação $(1,4)$, $V^\pi\approx1{,}358$, enquanto $b^*\approx3{,}642$.

---

### Etapa 4.2.3 — A média do mesmo grupo e a dependência da amostra atual

Para um prompt de LLM, muitas vezes é possível gerar várias respostas. Sejam respostas condicionalmente independentes com recompensas $R_1,\ldots,R_G$ e escores $S_i=\nabla\log\pi(Y_i\mid x)$.

A linha de base mais simples é a média do mesmo grupo:

$$
\bar R=\frac{1}{G}\sum_{j=1}^{G}R_j,
\qquad
A_i=R_i-\bar R.
$$

As vantagens somam zero, mas $\bar R$ inclui a própria recompensa $R_i$. Portanto, ela não é independente da ação amostrada atual. Para ver a consequência, fixe o prompt $x$ e expanda a contribuição da média. Todas as esperanças no cálculo a seguir são condicionadas a esse prompt:

$$
\mathbb E[\bar R S_i]
=\frac{1}{G}\mathbb E[R_iS_i]
+\frac{1}{G}\sum_{j\ne i}\mathbb E[R_j]\,\mathbb E[S_i]
=\frac{1}{G}\mathbb E[RS].
$$

A independência condicional separa as recompensas das outras respostas de $S_i$, cuja média é zero. Ela não separa a recompensa atual do escore atual: ambos dependem da mesma resposta. Portanto, subtrair a média do grupo remove uma fração do sinal desejado, além de fornecer um nível de referência. A esperança resultante é

$$
\mathbb{E}\left[
\frac{1}{G}\sum_i(R_i-\bar R)S_i
\right]
=
\frac{G-1}{G}
\mathbb{E}[RS].
$$

A direção esperada é preservada, mas a magnitude é escalada por $(G-1)/G$. Apenas para esse termo do gradiente, uma atualização comum pode absorver o fator fixo do grupo na taxa de aprendizado. Isso não reescala automaticamente outros termos da mesma função de perda, nem torna o estimador literalmente não enviesado.

Não há contradição com $\sum_i A_i=0$. A atualização soma vetores $A_iS_i$, não apenas os coeficientes, e respostas diferentes têm vetores de escore distintos. Centralizar os coeficientes não força a soma vetorial a zero.

Dividir as recompensas centralizadas pelo desvio padrão amostral introduz outra normalização aleatória. Isso pode estabilizar a escala da atualização, mas deixa de ser uma variável de controle simples que preserva a esperança. Se todas as recompensas forem iguais, o desvio padrão desaparece e o código prático retorna vantagens zero com uma proteção $\varepsilon$.

---

### Etapa 4.2.4 — Excluindo a resposta atual da linha de base

O próprio cálculo sugere a correção: remover a recompensa que não se separou do escore atual. Para um grupo de tamanho $G\ge2$, exclua a resposta atual da média:

$$
b_{-i}
=
\frac{1}{G-1}\sum_{j\ne i}R_j,
\qquad
A_i^{\mathrm{LOO}}=R_i-b_{-i}.
$$

Para respostas condicionalmente independentes, $b_{-i}$ não depende de $Y_i$; portanto, o estimador mantém a esperança correta. Dentro de um grupo,

$$
A_i^{\mathrm{LOO}}
=
\frac{G}{G-1}(R_i-\bar R).
$$

Assim, a centralização pela média do mesmo grupo e a centralização leave-one-out produzem coeficientes colineares, mas com escalas diferentes em amostras finitas.

**REINFORCE leave-one-out** (RLOO) aplica essa ideia a várias respostas de um mesmo prompt. Em sua forma mais simples, para a resposta inteira, cada recompensa é comparada com a média das recompensas das demais respostas, e a vantagem resultante multiplica a soma das log-probabilidades dos tokens.

As hipóteses importam:

- as respostas devem ser amostradas de uma única política congelada;
- o ruído de recompensa entre respostas não deve criar dependência complexa em relação à resposta atual;
- a agregação de tokens e as máscaras precisam ser especificadas para respostas de comprimentos variáveis;
- RLOO ainda não explica qual parte da resposta recebeu o crédito pela recompensa.

Uma instrução computacional não substitui a condição estatística. Interromper o gradiente através de uma linha de base não remove dela a recompensa atual nem torna variáveis aleatórias dependentes independentes. LOO obtém a independência necessária pela forma como o grupo é construído; `detach` especifica, então, quais caminhos o grafo computacional diferencia.

---

### Etapa 4.2.5 — Experimento reproduzível sobre esperança e variância

Considere uma política de Bernoulli de um passo

$$
A\sim\operatorname{Bernoulli}(p),
\qquad
S=A-p,
$$

com $p=0{,}35$. A recompensa é $1$ para $A=1$ e $-0{,}2$ para $A=0$. O gradiente exato em relação ao logit é

$$
g=p(1-p)(1-(-0{,}2))=0{,}273.
$$

Para tamanho de grupo $G=8$, o estimador da média do mesmo grupo tem esperança prevista

$$
\frac{7}{8}g=0{,}238875.
$$

`module_4_reference.py` gera grupos independentes e compara:

- ausência de linha de base;
- média do grupo que inclui a própria amostra;
- centralização leave-one-out.

A simulação confirma as esperanças previstas. Ela **não** estabelece uma classificação universal de variância: a variância depende da política, da distribuição de recompensas, do tamanho do grupo e da parametrização. O objetivo é separar duas perguntas frequentemente confundidas: se um estimador tem a esperança correta e quanto ruído apresenta num contexto específico.

![Valores esperados de estimadores por grupo num experimento reproduzível](assets/rl-for-llm/en/module-04/M4_baseline_variance_EN.png)

---

## Aula 4.3. Métodos ator-crítico e estimativa generalizada de vantagem

Respostas repetidas podem fornecer linhas de base umas às outras. Uma trajetória longa precisa de outra forma de avaliar uma continuação ainda não observada: um crítico aprendido e uma mistura controlada de horizontes de previsão.

### Etapa 4.3.1 — O crítico como linha de base aprendida

Num espaço de estados grande, não podemos revisitar cada estado repetidamente e calcular a média dos retornos futuros. Em vez disso, aprendemos

$$
V_\phi(s)\approx V^{\pi_\theta}(s),
$$

em que $\phi$ parametriza o **crítico** e $\theta$ parametriza o **ator**, isto é, a política. Isso forma uma arquitetura ator-crítico:

- o ator seleciona ações e recebe uma atualização de gradiente de política;
- o crítico prevê o retorno esperado de continuação;
- a diferença entre um alvo e a previsão do crítico estima a vantagem.

O crítico não precisa ser uma rede separada. Em sistemas com LLM, um transformador compartilhado pode ter uma cabeça de valor adicional. Os papéis lógicos continuam distintos: a política define uma distribuição de ações, enquanto o crítico prevê o retorno esperado.

Uma perda comum do crítico é

$$
L_V(\phi)
=
\frac{1}{2}
\mathbb{E}\left[(V_\phi(s_t)-\widehat V_t)^2\right].
$$

Um alvo ruidoso ou enviesado transmite os mesmos defeitos ao crítico. Um crítico ruim pode aumentar a variância da atualização do ator, em vez de reduzi-la. Perda de valor, variância explicada e escala da vantagem são, portanto, diagnósticos substantivos, não mera contabilidade.

O grafo computacional também tem um contrato importante. Durante a atualização do ator, $\widehat A_t$ normalmente é tratado como um coeficiente numérico já calculado: interrompem-se os gradientes através do crítico e da construção do alvo (`detach` / `stop-gradient`). Caso contrário, a perda do ator pode treinar o crítico inadvertidamente ou alterar o próprio estimador de vantagem. O crítico recebe seu gradiente próprio de $L_V(\phi)$. Isso não proíbe uma base compartilhada: se ator e crítico compartilharem representações, a perda combinada ainda pode atualizar os parâmetros compartilhados, mas cada ramo precisa ter um caminho de gradiente explícito.

---

### Etapa 4.3.2 — Resíduos de diferença temporal e alvos de vários passos

O resíduo de diferença temporal (TD) de um passo é

$$
\delta_t
=
r_{t+1}
+
\gamma V_\phi(s_{t+1})
-
V_\phi(s_t).
$$

Se $V_\phi=V^\pi$, a esperança condicional dado $(s_t,a_t)$ é igual a $A^\pi(s_t,a_t)$. Note que a ação, e não apenas o estado, está fixada. A recompensa imediata esperada mais o valor verdadeiro de continuação dá $Q^\pi(s_t,a_t)$; subtrair $V^\pi(s_t)$ deixa a vantagem. Calcular outra média sobre as ações da política atual dá zero. Isso é coerente com a interpretação de resíduo de Bellman do Módulo 2: o condicionamento determina a pergunta respondida pela esperança.

Um crítico aproximado tem dois papéis distintos. Subtrair $V_\phi(s_t)$ de um **retorno totalmente observado** usa-o como linha de base. Sob as condições da Aula 4.2, o erro da linha de base, por si só, não enviesa o gradiente de política. Substituir $V_\phi(s_{t+1})$ **por uma cauda não observada** é bootstrapping. O erro dessa substituição pode depender da ação selecionada por meio do estado sucessor e não precisa desaparecer no gradiente esperado. Assim, um crítico imperfeito pode produzir uma estimativa de vantagem enviesada, embora local e muitas vezes menos ruidosa.

Olhando mais adiante, temos

$$
\widehat A_t^{(n)}
=
\sum_{l=0}^{n-1}\gamma^l r_{t+l+1}
+
\gamma^n V_\phi(s_{t+n})
-
V_\phi(s_t).
$$

Para $n=1$, isso é uma estimativa TD. Se a janela alcançar um término verdadeiro, torna-se um retorno Monte Carlo menos a linha de base. Aumentar $n$ desloca o limite no qual as observações dão lugar a uma previsão de continuação, cujo coeficiente é $\gamma^n$. A linha de base subtraída $V_\phi(s_t)$ permanece. Uma porção maior do alvo agora é observada, mas essas recompensas, ações e transições adicionais também carregam sua própria aleatoriedade.

Não existe uma regra universal segundo a qual alvos mais longos são melhores. Num ambiente determinístico, um alvo longo pode ter quase nenhum ruído. Num diálogo estocástico ou numa tarefa com uso de ferramentas, pode ter variância enorme. Precisamos de uma mistura controlada de horizontes.

---

### Etapa 4.3.3 — Estimativa generalizada de vantagem

A estimativa generalizada de vantagem (GAE) combina as estimativas de vários passos que acabamos de definir. Para ver como, use as mesmas previsões de valor congeladas ao longo de um fragmento. Somar resíduos TD sucessivos cancela os valores intermediários, restando

$$
\widehat A_t^{(n)}
=\sum_{l=0}^{n-1}\gamma^l\delta_{t+l}.
$$

A estimativa de um passo contém o resíduo mais próximo. A de dois passos inclui o próximo, com peso $\gamma$, e as estimativas mais longas continuam o padrão. Temos uma família aninhada de estimativas, não regras desconexas para atribuir uma pontuação à ação.

Suponha que $L=L_t\ge1$ transições consecutivas estejam disponíveis a partir do instante atual. Para $0\le\lambda\le1$, formamos a mistura finita

$$
\widehat A_t^{\mathrm{GAE}}
=(1-\lambda)\sum_{n=1}^{L-1}\lambda^{n-1}\widehat A_t^{(n)}
+\lambda^{L-1}\widehat A_t^{(L)}.
$$

Os alvos mais curtos recebem pesos $1-\lambda$, $(1-\lambda)\lambda$ e assim por diante. O alvo mais longo disponível recebe toda a massa restante. Os pesos somam um: um fragmento finito não descarta simplesmente a cauda ausente de uma mistura infinita. Para $L=1$, há apenas um alvo; interpretamos os valores extremos de $\lambda$ por continuidade.

Substitua cada alvo pela soma de resíduos. O resíduo $\delta_{t+l}$ aparece em todos os horizontes maiores que $l$. Esses horizontes têm peso total $\lambda^l$, enquanto o resíduo já carrega um fator $\gamma^l$ dentro de cada alvo. Portanto, seu coeficiente combinado é $(\gamma\lambda)^l$. Isso produz a conhecida recursão para trás:

$$
\widehat A_t^{\mathrm{GAE}(\gamma,\lambda)}
=
\delta_t
+
\gamma\lambda
\widehat A_{t+1}^{\mathrm{GAE}(\gamma,\lambda)}.
$$

Equivalentemente,

$$
\widehat A_t^{\mathrm{GAE}}
=
\sum_{l=0}^{L_t-1}
(\gamma\lambda)^l\delta_{t+l},
$$

em que $L_t$ é o sufixo ininterrupto disponível antes de um término verdadeiro, de uma reinicialização do ambiente ou do limite computacional do rollout. O parâmetro $\lambda$ seleciona a mistura:

- $\lambda=0$ mantém o resíduo TD de um passo;
- valores intermediários combinam vários horizontes;
- para $\lambda=1$, a soma dos resíduos não apenas se parece com um alvo longo: ela telescopa.

Se o fragmento ininterrupto termina no índice $K$ e seu estado seguinte final usa o valor correto $V(s_{K+1})$, então

$$
\sum_{l=0}^{K-t}\gamma^l\delta_{t+l}
=
\left(
\sum_{l=0}^{K-t}\gamma^l r_{t+l+1}
+
\gamma^{K-t+1}V(s_{K+1})
\right)
-
V(s_t).
$$

Num término verdadeiro, o valor final é zero e a expressão se torna o retorno Monte Carlo menos $V(s_t)$. No limite de um rollout coletado, o ambiente pode continuar; portanto, a cauda com bootstrap permanece. Buffers curtos e conversas longas tornam essa distinção operacional, não cosmética.

Embora se multipliquem na recursão, $\gamma$ e $\lambda$ têm funções distintas. Sob a convenção descontada usada aqui, $\gamma$ especifica o peso de recompensas distantes no retorno alvo. Dada essa convenção, $\lambda$ seleciona como recompensas observadas e previsões de valor são combinadas para estimar a vantagem. Mudar $\lambda$ altera a mistura de horizontes e seu comportamento estatístico; não é apenas outra notação para o fator de desconto.

Depois de calcular as vantagens, um alvo comum para o crítico é

$$
\widehat V_t
=
V_{\text{old}}(s_t)+\widehat A_t.
$$

A previsão antiga, a estimativa de vantagem e o alvo de regressão são três objetos diferentes. Normalizar as vantagens para a atualização da política não deve normalizar silenciosamente também o alvo do crítico.

![GAE como mistura de estimativas de vários passos](assets/rl-for-llm/en/module-04/M4_gae_ladder_EN.png)

---

### Etapa 4.3.4 — Término, truncamento por limite de tempo e limites do rollout

Uma base de código pode expor uma única sinalização conveniente `done`, mas a matemática se beneficia de separar pelo menos três casos.

1. **Término verdadeiro.** A tarefa alcançou um estado terminal; o processo especificado não tem continuação.
2. **Truncamento por limite de tempo ou externo.** O ambiente é reiniciado porque um limite externo foi atingido, embora o último estado possa ter valor de continuação diferente de zero.
3. **Limite do buffer de rollout.** O coletor para o fragmento atual depois de um número fixo de transições, enquanto o ambiente não termina nem reinicia. O próximo fragmento pode continuar o mesmo episódio.

O bootstrap de valor depende da existência de uma continuação verdadeira:

$$
\delta_t
=
r_{t+1}
+
\gamma(1-\mathrm{terminated}_t)V(s_{t+1})
-
V(s_t).
$$

A recursão para trás responde a outra pergunta: $\widehat A_{t+1}$ está disponível dentro do **fragmento que está sendo processado**?

$$
\widehat A_t
=
\delta_t
+
\gamma\lambda
(1-\mathrm{trace\_cut}_t)
\widehat A_{t+1}.
$$

`trace_cut` vale um antes de uma reinicialização do ambiente e no fim de um buffer local quando a próxima vantagem não está nesse vetor. Num truncamento por limite de tempo, faça bootstrap a partir da observação final **antes** de `reset()`, mas não recorra ao primeiro estado do episódio seguinte. Num limite comum de rollout, também faça bootstrap a partir da próxima observação; uma implementação em fluxo pode carregar a recursão ao fragmento seguinte, enquanto uma implementação em lote para localmente e representa a cauda por $V(s_{t+1})$.

| Evento | Fazer bootstrap do próximo estado | Recorrer dentro do vetor atual |
|---|---:|---:|
| Término verdadeiro | não | não |
| Truncamento externo seguido de `reset()` | sim, a partir da observação final | não |
| Limite do buffer sem `reset()` | sim | não, a menos que os fragmentos sejam unidos |
| Transição comum | sim | sim |

Um erro comum usa uma única sinalização `done` para desativar tanto o bootstrap quanto a recursão. Isso confunde duas perguntas independentes e enviesa os alvos próximos aos limites de tempo. Remover um valor de continuação positivo reduz o alvo; remover um valor negativo o aumenta, pois o termo omitido é $\gamma V(s_{t+1})$. Por exemplo, com recompensa zero, $\gamma=0{,}9$ e $V(s_{t+1})=-10$, o alvo muda incorretamente de $-9$ para $0$. Em rollouts de LLM, a distinção análoga é entre um token de fim de sequência (EOS) amostrado naturalmente, um corte forçado em `max_tokens` e um limite de infraestrutura que apenas fecha o lote atual de rollouts.

---

### Etapa 4.3.5 — Um ciclo ator-crítico completo

Uma iteração ator-crítico on-policy é:

1. congelar a política atual $\pi_{\theta_{\text{old}}}$;
2. coletar trajetórias e armazenar ações, log-probabilidades antigas, recompensas, previsões de valor e máscaras;
3. calcular $\widehat A_t$ e os alvos de valor $\widehat V_t$;
4. atualizar o ator com uma estimativa de gradiente de política;
5. atualizar o crítico por regressão em relação a $\widehat V_t$;
6. coletar dados novos depois que a política tiver mudado o suficiente.

Acompanhe um lote ao longo do ciclo. Seus estados, ações e recompensas são observações que já ocorreram; o otimizador não pode revisá-las retroativamente. Log-probabilidades e previsões de valor armazenadas registram o snapshot do modelo associado a essas observações. Na versão considerada aqui, vantagens e alvos do crítico são calculados uma vez a partir desse snapshot e mantidos fixos durante as atualizações de minibatch seguintes.

A distinção também importa quando ator e crítico compartilham parâmetros. Uma previsão de valor nova é comparada com um alvo fixo, em vez de deslocar silenciosamente o alvo depois de cada atualização. Vantagens atuam como pesos numéricos no ramo do ator; a regressão treina a previsão de valor pelo próprio ramo. Outros cronogramas de recálculo são possíveis, mas precisam ser especificados como escolhas do algoritmo.

Um método simples usa cada lote uma vez. É estatisticamente limpo, mas caro: as trajetórias são descartadas após um único passo de otimização. PPO tenta reutilizar um lote por várias épocas e limitar o incentivo local a mudanças grandes. “Limitar” é uma comparação, não uma garantia estrita.

---

## Aula 4.4. Da política antiga a PPO

Coletar trajetórias é caro, então é tentador usar um lote em mais de uma atualização. Porém, cada atualização muda a política cujas probabilidades calculamos. Esta aula acompanha essa divergência e identifica como PPO a trata.

### Etapa 4.4.1 — Por que rollouts antigos ficam desatualizados

Suponha que as trajetórias tenham sido coletadas sob $\pi_{\text{old}}$, mas que os parâmetros já tenham mudado para $\pi_\theta$. Os dados não seguem mais a nova política. Para uma ação observada, definimos a razão de probabilidades

$$
r_t(\theta)
=
\frac{\pi_\theta(a_t\mid s_t)}
{\pi_{\text{old}}(a_t\mid s_t)}
=
\exp\left(
\log\pi_\theta(a_t\mid s_t)
-
\log\pi_{\text{old}}(a_t\mid s_t)
\right).
$$

Se $r_t>1$, a nova política torna a ação observada mais provável; se $r_t<1$, menos provável. A razão lembra a reponderação usada no Módulo 3. Aqui, ela faz parte de uma atualização de política; por isso, também precisamos acompanhar quais partes da distribuição dos dados permanecem fixas.

No início de uma atualização, numerador e denominador coincidem: $r_t(\theta_{\text{old}})=1$. Porém, o denominador é dado armazenado e o numerador ainda depende dos parâmetros treináveis. Um valor igual a um não implica derivada zero:

$$
\left.\nabla_\theta r_t(\theta)\right|_{\theta=\theta_{\text{old}}}
=\left.r_t(\theta)\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right|_{\theta=\theta_{\text{old}}}
=\left.\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right|_{\theta=\theta_{\text{old}}}.
$$

Consequentemente, o objetivo substituto local

$$
L^{\mathrm{PG}}(\theta)
=
\mathbb{E}_{t\sim\pi_{\text{old}}}
[r_t(\theta)\widehat A_t]
$$

reproduz o estimador de gradiente de política escolhido em $\theta=\theta_{\text{old}}$ quando $\widehat A_t$ é mantido fixo: cada coeficiente volta a multiplicar um termo de escore. Para coincidir com o gradiente **verdadeiro** do objetivo original, é preciso mais. As vantagens precisam ser exatas ou fornecer o produto esperado correto com o escore; a amostragem dos estados e os pesos temporais também precisam corresponder ao objetivo das Etapas 4.1.4–4.1.5. Apenas congelar números arbitrários $\widehat A_t$ não basta. Multiplicar por uma razão de probabilidades não remove o viés introduzido por GAE ou por um crítico.

Mesmo quando essas condições são satisfeitas, a concordância ocorre entre as derivadas no ponto inicial, não entre as duas funções em todo lugar. O objetivo substituto mantém os estados antigos e as estimativas de continuação; a nova política pode visitar estados diferentes com maior frequência. Várias épocas de otimização podem afastar bastante as razões de um, enfraquecendo a aproximação local. Melhorar o objetivo substituto num lote antigo não substitui medir o retorno em rollouts novos.

Não se devem confundir duas construções. A razão exata de trajetórias completas é um produto de todas as razões de ações e, com dinâmicas coincidentes e sobreposição de suporte, corrige a distribuição inteira da trajetória. PPO usa razões locais nos estados do lote antigo e um objetivo substituto. Não é uma amostragem por importância exata para uma política arbitrariamente distante.

---

### Etapa 4.4.2 — Razões de trajetória, objetivo substituto local e regiões de confiança

Para dinâmicas de ambiente idênticas, a razão exata de uma trajetória observada é

$$
\frac{p_\theta(\tau)}{p_{\text{old}}(\tau)}
=
\prod_t r_t(\theta).
$$

O produto fica instável em trajetórias longas: pequenos desvios em cada passo se multiplicam. Por isso, métodos práticos usam uma aproximação local e tentam manter modesta cada atualização da política.

A **otimização de política em região de confiança** (TRPO) restringe a divergência média de Kullback–Leibler (KL) entre as políticas antiga e nova. Ela é motivada por um limite inferior monotônico sob condições específicas e resolve aproximadamente um problema restrito de segunda ordem.

**Aprofundamento geométrico opcional:** a métrica local KL, a informação de Fisher e o gradiente natural são desenvolvidos em *Teoria da informação para ML*, Módulo 15, “Geometria da informação: Fisher, gradiente natural e fluxos de distribuições” ([abrir módulo](/courses/information-theory-for-ml/module-15/)). PPO não exige esse desvio: a intuição útil aqui é que passos de mesmo tamanho nos parâmetros podem induzir mudanças muito diferentes na distribuição da política.

PPO foi proposto como alternativa mais simples, de primeira ordem: em vez de resolver explicitamente uma restrição difícil, modifica o objetivo substituto. Isso é conveniente, mas a afirmação exata importa:

> PPO não garante que toda razão de probabilidades permaneça dentro do intervalo de clipping nem impõe um limite estrito de KL.

O clipping limita ganhos adicionais no **objetivo substituto** em direções selecionadas. Parâmetros compartilhados, outras amostras e épocas repetidas ainda podem afastar uma razão individual.

---

### Etapa 4.4.3 — O objetivo PPO com clipping

O objetivo de PPO com clipping é

$$
L^{\mathrm{CLIP}}(\theta)
=
\mathbb{E}_t\left[
\min\left(
r_t(\theta)\widehat A_t,
\operatorname{clip}(r_t(\theta),1-\varepsilon,1+\varepsilon)
\widehat A_t
\right)
\right].
$$

O mínimo forma uma versão pessimista do ganho local.

Para $\widehat A_t>0$, é desejável tornar a ação mais provável. Aumentar $r_t$ é recompensado apenas até $1+\varepsilon$; acima disso, aumentos adicionais não trazem ganho ao objetivo. Uma queda abaixo de $1-\varepsilon$ ainda é penalizada.

Para $\widehat A_t<0$, é desejável tornar a ação menos provável. Reduzir $r_t$ é recompensado apenas até $1-\varepsilon$; abaixo disso, não há ganho adicional. Aumentar $r_t$ acima de $1+\varepsilon$ continua plenamente penalizado.

| Sinal da vantagem | Movimento da razão | O platô é ativado? |
|---|---|---|
| $\widehat A>0$ | aumento excessivo | sim |
| $\widehat A>0$ | redução excessiva | não |
| $\widehat A<0$ | aumento excessivo | não |
| $\widehat A<0$ | redução excessiva | sim |

Por causa de `min`, a fração de razões fora do intervalo e a fração de amostras em que o clipping realmente altera o objetivo são estatísticas diferentes.

![Objetivo PPO com clipping para vantagens positivas e negativas](assets/rl-for-llm/en/module-04/M4_ppo_clip_EN.png)

---

### Etapa 4.4.4 — A perda completa e os diagnósticos

Uma implementação típica minimiza uma combinação de três termos:

$$
L(\theta,\phi)
=
-L^{\mathrm{CLIP}}(\theta)
+
c_VL_V(\phi)
-
c_H\,\mathcal H(\pi_\theta).
$$

Aqui, $L_V$ é a perda do crítico, $\mathcal H$ é a entropia da política e os coeficientes definem as escalas relativas. Implementações também podem limitar mudanças de valor, normalizar vantagens e interromper uma época quando a KL empírica fica grande demais.

Diagnósticos úteis incluem:

- retorno médio e duração do episódio;
- perda do crítico e variância explicada;
- entropia da política;
- fração de razões fora de $[1-\varepsilon,1+\varepsilon]$;
- fração de amostras em que o ramo com clipping é realmente o mínimo;
- estimativa empírica de KL nos dados da política antiga;
- média e desvio padrão das vantagens;
- norma do gradiente.

Uma expressão amostral numericamente estável e não negativa é formada a partir de cada $r_i>0$:

$$
\widehat D
=
\frac{1}{N}\sum_i
\left[(r_i-1)-\log r_i\right]
\ge0,
$$

pois $x-1\ge\log x$. Para um estado fixo, com ações amostradas da política antiga e a sobreposição de suporte necessária,

$$
\mathbb{E}_{a\sim\pi_{\mathrm{old}}}
\left[(r(a)-1)-\log r(a)\right]
=
D_{\mathrm{KL}}\!\left(\pi_{\mathrm{old}}\,\|\,\pi_\theta\right).
$$

A igualdade usa $\mathbb{E}_{\pi_{\mathrm{old}}}[r-1]=0$. Um lote finito de rollouts satisfaz essa identidade apenas aproximadamente; portanto, $\widehat D$ é um diagnóstico amostral, não uma medição exata da KL nem uma garantia de que a atualização permaneceu numa região de confiança.

Não existe uma fração de clipping ou um valor de KL universalmente “correto”. As escalas apropriadas dependem do tamanho do modelo, da agregação de tokens, do número de épocas, do tamanho do lote, do otimizador e da qualidade das vantagens. Diagnósticos comparam execuções dentro de um protocolo definido; não são certificados mágicos.

---

### Etapa 4.4.5 — Por que detalhes de implementação fazem parte do algoritmo

O pseudocódigo de PPO em alto nível é curto, mas o comportamento depende bastante de:

- inicialização e escala da cabeça de valor;
- normalização de observações, recompensas e vantagens;
- tratamento de término e truncamento;
- ordem de embaralhamento dos minibatches;
- épocas por lote de rollout;
- cronograma da taxa de aprendizado;
- clipping da norma do gradiente;
- bônus de entropia;
- estabilidade numérica das log-probabilidades;
- armazenamento das log-probabilidades antigas antes de qualquer atualização.

Nas configurações de PPO e TRPO estudadas pelos autores, essas escolhas alteraram substancialmente os resultados e, às vezes, explicaram diferenças antes atribuídas aos próprios algoritmos. A conclusão não é que PPO “não seja um algoritmo”. Uma especificação reproduzível inclui o protocolo de coleta de dados, otimização e avaliação, além da equação.

Por isso, o notebook tem dois modos. `smoke` valida formas, máscaras, perdas finitas e um ciclo curto de atualização. `full` executa um treinamento completo e relata estatísticas de tempo e resultado. Uma semente bem-sucedida não estabelece robustez; comparações exigem múltiplas sementes e intervalos de incerteza.

![PPO no ambiente CartPole autossuficiente: mediana e intervalo interquartil](assets/rl-for-llm/en/module-04/M4_ppo_training_EN.png)

A figura é gerada pela mesma implementação que treina a política do notebook. Ela demonstra um ciclo completo e auditável; CartPole não é apresentado como prova de que PPO terá o mesmo comportamento em LLMs.

---

## Aula 4.5. A conexão com o treinamento de LLMs

Agora reunimos as peças em torno de uma resposta salva de LLM. A soma das log-probabilidades dos tokens é apenas parte da construção; seu coeficiente, sua máscara e a distribuição de amostragem precisam preservar o significado estabelecido anteriormente.

### Etapa 4.5.1 — REINFORCE em nível de sequência

Para o prompt $x$ e a resposta

$$
y=(y_1,\ldots,y_T),
$$

uma política autorregressiva se fatora como

$$
\pi_\theta(y\mid x)
=
\prod_{t=1}^{T}
\pi_\theta(y_t\mid x,y_{<t}).
$$

Portanto,

$$
\log\pi_\theta(y\mid x)
=
\sum_{t=1}^{T}
\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Acompanhe uma resposta desde a geração até a atualização. Primeiro, a política amostra seus tokens; a sequência completa e o resultado do verificador são salvos. Para calcular um gradiente, o modelo é avaliado nos prefixos salvos e retorna log-probabilidades dos **tokens que foram de fato selecionados**. Um decodificador causal pode calcular esses valores numa única passagem pela sequência salva: a máscara de atenção impede que uma posição de previsão veja seu token-alvo antecipadamente.

Não é necessário amostrar uma resposta substituta nesta passagem. A amostragem já ocorreu, os tokens são dados e suas probabilidades sob os parâmetros treináveis continuam diferenciáveis. O estimador on-policy original exige que os parâmetros e a distribuição de amostragem correspondam à política que coletou a resposta. Reutilizar os dados depois de uma mudança de parâmetros é outro caso, discutido adiante.

Se um verificador retorna uma única recompensa $R(x,y)$ para a resposta completa, uma estimativa prática com máscara é

$$
\widehat g
=
(R-b(x))
\sum_{t=1}^{T}
m_t\,
\nabla_\theta
\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Defina $m_t=1$ para tokens gerados da resposta, incluindo um token EOS gerado quando presente, e $m_t=0$ para tokens do prompt, preenchimento e posições após EOS. Num modelo de linguagem causal, os logits na posição $k$ predizem o token na posição $k+1$; portanto, rótulos, log-probabilidades selecionadas e máscara da resposta precisam ser deslocados em conjunto. Um erro de uma posição pode treinar silenciosamente em tokens do prompt ou remover o primeiro token da resposta.

**Aprofundamento opcional sobre a interface do modelo:** tokenização, tokens especiais e alinhamento causal entre entrada e rótulos são desenvolvidos em *LLMs modernos*, Módulo 2, “Tokenização e embeddings” ([abrir módulo](/courses/modern-llms/module-02/)). A explicação presente basta para implementar a máscara da resposta; a referência cruzada fornece o contexto mais amplo dos modelos de linguagem.

![Alinhando tokens de prompt, tokens de resposta, EOS e máscara da perda](assets/rl-for-llm/en/module-04/M4_response_mask_EN.png)

Quando o lote coletado é reutilizado por PPO, uma razão local pode ser formada em cada token válido da resposta:

$$
r_t(\theta)
=
\exp\!\left[
\log\pi_\theta(y_t\mid x,y_{<t})
-
\log\pi_{\mathrm{old}}(y_t\mid x,y_{<t})
\right].
$$

Com uma única vantagem $A(y)$ para a resposta completa, um objetivo substituto token a token comum é

$$
L_{\mathrm{token\text{-}clip}}(\theta)
=
\frac{1}{\sum_t m_t}
\sum_t m_t\,
\min\!\left(
r_t(\theta)A(y),
\operatorname{clip}(r_t(\theta),1-\varepsilon,1+\varepsilon)A(y)
\right).
$$

Este é um **objetivo substituto local de PPO**, não a razão exata de probabilidades da trajetória inteira. A razão exata da sequência é o produto $\prod_t r_t$; aplicar clipping a cada fator e aplicá-lo ao produto são operações diferentes. Portanto, uma implementação precisa nomear sua unidade de redução: todos os tokens válidos do lote, média dos tokens dentro de cada resposta ou média das respostas depois de somar os tokens. Essas escolhas ponderam o comprimento de maneiras distintas e, em geral, definem objetivos diferentes.

Uma recompensa não diferenciável não é obstáculo: os gradientes passam pelas log-probabilidades do modelo. Porém, o mesmo coeficiente continua ponderando a resposta inteira. Ele indica que a resposta como um todo ficou acima ou abaixo da linha de base; não identifica qual token forneceu a prova, causou o erro ou gerou uma chamada útil à ferramenta.

A normalização precisa ser explícita. Somar os tokens, calcular a média dentro de cada resposta e calcular a média de todos os tokens não mascarados de um lote atribuem pesos diferentes a respostas curtas e longas. Um EOS amostrado naturalmente e um corte forçado por `max_tokens` também têm semânticas diferentes: neste último caso, a resposta poderia ter continuado, então a regra de recompensa e o tratamento da incompletude pertencem à especificação da tarefa.

A regularização deve ser montada do objetivo matemático para o grafo computacional. Para uma penalidade dependente da política, a identidade estendida da Etapa 4.1.2 separa a mudança na distribuição das respostas da mudança direta na penalidade para uma resposta fixa. Em geral, ambas as contribuições são necessárias. Incluir duas contribuições distintas obrigatórias não é contagem dupla; somar duas vezes a mesma contribuição é.

Interromper o gradiente através de um coeficiente de recompensa especifica um caminho computacional. Não escolhe por nós o objetivo pretendido. Em particular, em construções com KL, uma contribuição pode ter esperança zero ou já estar representada por uma expressão equivalente. Isso precisa ser estabelecido para a direção de KL, a distribuição de amostragem e o nível de agregação escolhidos. Nem diferenciar uma estimativa KL amostrada arbitrária nem interromper todas as suas derivadas é uma solução universal. O Módulo 6 desenvolve os detalhes; a regra aqui é identificar onde cada parte necessária da derivada é calculada.

---

### Etapa 4.5.2 — RLOO para várias respostas a um prompt

Gere $G$ respostas $y_1,\ldots,y_G$ para um prompt, com recompensas $R_1,\ldots,R_G$. RLOO define

$$
A_i
=
R_i-\frac{1}{G-1}\sum_{j\ne i}R_j.
$$

Sua estimativa de gradiente é

$$
\widehat g_{\mathrm{RLOO}}
=
\frac{1}{G}
\sum_{i=1}^{G}
A_i\nabla_\theta\log\pi_\theta(y_i\mid x).
$$

As vantagens são medidas em relação às outras respostas do mesmo prompt, reduzindo a sensibilidade a diferenças de nível da recompensa de referência entre prompts. Não é necessário um crítico separado. Isso é atraente quando os prompts podem ser repetidos e as respostas geradas em paralelo.

O custo é de $G$ gerações por prompt. Se todas as respostas receberem a mesma recompensa, o termo RLOO/REINFORCE tem vantagens zero e não fornece direção de atualização. É uma resposta correta à ausência de sinal dentro do grupo, mas não prova que a política seja ótima: talvez o verificador seja simplesmente grosseiro demais. Termos separados da perda total — como regularização KL, bônus de entropia ou objetivo auxiliar — ainda podem mudar os parâmetros.

Variantes off-policy acrescentam razões de sequência ou outras correções. Sua estabilidade depende do comprimento da resposta e da distância entre as políticas de coleta e alvo.

---

### Etapa 4.5.3 — Onde a otimização de política relativa a grupos coincide com este quadro

A otimização de política relativa a grupos (GRPO) também amostra várias respostas para um prompt e forma vantagens relativas sem um crítico separado. RLOO e GRPO, portanto, compartilham uma ideia importante: comparar respostas dentro de um grupo.

Eles não são idênticos.

A formulação canônica de GRPO introduzida no DeepSeekMath usa razões de probabilidades no estilo PPO, um objetivo substituto com clipping, centralização e normalização das recompensas do grupo e regularização em direção a uma política de referência. Variantes posteriores mudam o denominador, a agregação de tokens, o estimador KL, o número de atualizações e a construção das vantagens.

RLOO básico é um estimador REINFORCE com a resposta atual excluída da média da linha de base. Ele não precisa incluir clipping PPO, divisão pelo desvio padrão do grupo nem uma penalidade KL separada.

O mapa correto é:

- **ideia compartilhada:** várias respostas por prompt e um sinal relativo;
- **RLOO:** linha de base leave-one-out para REINFORCE de resposta completa;
- **GRPO:** família de métodos sem crítico, no estilo PPO, que usam estimativas relativas ao grupo;
- **Módulo 9 deste curso:** “RLVR e GRPO: recompensa verificável, estimativa relativa ao grupo e estabilidade” ([abrir módulo](/courses/rl-for-llm/module-09/)) — escolhas de denominador, termos KL, agregação de tokens e modos de falha.

Um mapa mais amplo da arquitetura de RLHF, DPO, RLOO e GRPO também está disponível em *LLMs modernos*, Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)). Este módulo é autossuficiente e é a derivação canônica da série para gradientes de política e PPO.

![De gradientes de política a RLOO, PPO e GRPO](assets/rl-for-llm/en/module-04/M4_llm_bridge_EN.png)

Para que este mapa não fique apenas algébrico, o código do módulo treina uma pequena política autorregressiva GRU em três classes de prompt. As respostas têm comprimentos variáveis, `EOS` é de fato amostrado pela política, as posições de prompt e preenchimento são removidas pela máscara, as vantagens RLOO são construídas dentro de cada grupo de prompt e épocas PPO repetidas usam log-probabilidades antigas dos tokens congeladas com um objetivo substituto com clipping. A figura apresenta medianas e intervalos interquartis de três execuções fixas. Melhorar a recompensa verificável confere concordância entre esses contratos de implementação; não é um benchmark de qualidade linguística nem demonstra comportamento em escala de LLMs grandes.

![Treinamento de uma pequena política autorregressiva com recompensa verificável](assets/rl-for-llm/en/module-04/M4_sequence_training_EN.png)

---

### Etapa 4.5.4 — Um coeficiente para cada token não resolve a atribuição de crédito

Suponha que uma resposta receba vantagem $A(y)$. A implementação mais simples cria uma matriz de tokens

$$
A_t=A(y)
$$

para cada token válido da resposta e a multiplica pela máscara de tokens. É conveniente e produz a contribuição correspondente ao gradiente de função escore da resposta completa:

$$
A(y)\sum_t\nabla\log\pi(y_t\mid x,y_{<t}).
$$

Mas isso não resolve a atribuição de crédito. Cada token amostrado recebe o mesmo sinal e escala, embora a causa verdadeira da recompensa possa ser local. Algumas extensões possíveis:

- recompensas verificáveis intermediárias;
- modelos de recompensa de processo;
- funções de valor de prefixo;
- decomposição de ações em níveis mais altos;
- estimativas contrafactuais ou baseadas em busca;
- recompensas por chamadas de ferramentas e estados do ambiente.

Cada extensão acrescenta hipóteses. Uma recompensa de processo pode ser mais densa, mas estar errada; uma função de valor pode reduzir a variância e introduzir viés; rótulos automáticos de etapas podem recompensar características superficiais.

A afirmação adequadamente modesta é condicional. Sob amostragem on-policy, tratando a recompensa como fixa em relação aos parâmetros de otimização e com uma soma explicitamente definida sobre os tokens da resposta corretamente mascarados, REINFORCE de resposta inteira estima o gradiente da recompensa esperada da resposta inteira. Ainda assim, não fornece uma explicação local dessa recompensa. Reutilizar respostas off-policy exige correções de mudança de distribuição; calcular médias por comprimento, aplicar clipping ou usar penalidades dependentes dos parâmetros define outro objetivo.

---

### Etapa 4.5.5 — Mapa final do módulo

O módulo construiu uma cadeia contínua:

1. a identidade da derivada do logaritmo transforma o gradiente de uma esperança numa esperança que contém uma função escore;
2. a dependência direta de $\theta$ acrescenta a derivada do próprio integrando ao termo da função escore;
3. a fatoração da trajetória deixa apenas os componentes parametrizados na derivada explícita;
4. a causalidade substitui o retorno completo pelo retorno a partir do instante atual;
5. REINFORCE fornece um estimador simples, mas ruidoso;
6. uma linha de base independente da ação preserva o gradiente esperado e pode reduzir o ruído quando bem escolhida;
7. um crítico aproxima o valor do estado, enquanto GAE combina horizontes e exige máscaras separadas para bootstrap e recursão;
8. PPO reutiliza um lote de rollout por meio de um objetivo substituto local pessimista;
9. RLOO usa as outras respostas ao mesmo prompt como grupo de referência;
10. GRPO compartilha a ideia de grupo, mas pertence a uma família mais ampla de métodos no estilo PPO.

Os limites são igualmente importantes:

- remover a dinâmica do ambiente da derivada explícita não remove o ambiente do resultado;
- omitir o fator externo $\gamma^t$ pode alterar a ponderação temporal relativa, em vez de apenas reescalar o gradiente;
- $V^\pi$ é útil, mas não minimiza universalmente a variância;
- a média do mesmo grupo traz o fator de amostra finita $(G-1)/G$;
- término verdadeiro, truncamento do ambiente e limite do rollout respondem a perguntas distintas;
- clipping PPO não é uma região de confiança rígida;
- uma recompensa no nível da resposta não resolve a atribuição de crédito por token;
- uma máscara correta inclui EOS gerado, exclui o prompt e acompanha o deslocamento causal dos rótulos;
- uma curva de aprendizado bem-sucedida não estabelece robustez da implementação.

[O Módulo 5](/courses/rl-for-llm/module-05/) muda a próxima hipótese. Até aqui, a política podia coletar experiência nova depois de uma atualização. Temporariamente proibiremos novas interações e perguntaremos o que pode ser melhorado a partir de demonstrações e registros existentes — e o que eles não permitem concluir.

Módulos posteriores usarão esta base para treinamento por preferências, recompensas verificáveis e interação com ambientes externos. O tratamento completo de GRPO fica deliberadamente para o Módulo 9, “RLVR e GRPO: recompensa verificável, estimativa relativa ao grupo e estabilidade” ([abrir módulo](/courses/rl-for-llm/module-09/)), para que este módulo mantenha um percurso claro das funções escore a PPO.

**Aprofundamento matemático opcional:** *Teoria da informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)) — derivação variacional de políticas regularizadas por KL, forma de Gibbs e constante de normalização.

**Contexto de arquitetura:** *LLMs modernos*, Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)) — como esses métodos se encaixam num pipeline completo de pós-treinamento de LLM. Nenhuma referência é necessária para entender este módulo.

---

## Percurso prático

1. variância de REINFORCE e efeito das linhas de base;
2. telescopagem de GAE e máscaras distintas para términos, truncamentos e limites de buffer;
3. ciclo PPO completo num ambiente CartPole autossuficiente;
4. avaliação com várias sementes, em vez de uma única trajetória favorável;
5. exemplo autorregressivo com máscaras de resposta, EOS, vantagens de grupo e objetivo com clipping.

A plataforma de aprendizagem acrescenta 32 exercícios — 20 no percurso principal e 12 extensões opcionais — com soluções comentadas reveladas após uma tentativa.

Uma CPU é suficiente. `smoke` executa uma validação curta de ponta a ponta; `full` aumenta as contagens de rollouts e sementes. As curvas resultantes são cálculos feitos pelo código do curso sob o protocolo declarado, não benchmarks externos.

---

## Fontes e percurso de leitura adicional

1. [Williams, “Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning”](https://doi.org/10.1007/BF00992696) — artigo original de REINFORCE; fundamenta o relato histórico e algorítmico da Aula 4.1, mas não promete baixa variância.
2. [Sutton, McAllester, Singh e Mansour, “Policy Gradient Methods for Reinforcement Learning with Function Approximation”](https://proceedings.neurips.cc/paper/1999/hash/464d828b85b0bed98e80ade0a5c43b0f-Abstract.html) — teorema do gradiente de política com aproximação funcional; as constantes dependem do objetivo e da convenção de ocupação.
3. [Schulman et al., “High-Dimensional Continuous Control Using Generalized Advantage Estimation”](https://arxiv.org/abs/1506.02438) — GAE e sua lógica de viés e variância. A discussão de máscaras neste módulo também usa a semântica moderna da API de ambientes.
4. [Schulman et al., “Trust Region Policy Optimization”](https://arxiv.org/abs/1502.05477) — motivação de região de confiança e limites da garantia teórica.
5. [Schulman et al., “Proximal Policy Optimization Algorithms”](https://arxiv.org/abs/1707.06347) — especificação primária de PPO e objetivo substituto com clipping; clipping não é apresentado como garantia estrita de KL.
6. [Engstrom et al., “Implementation Matters in Deep Policy Gradients”](https://arxiv.org/abs/2005.12729) — evidência empírica de que o protocolo de implementação faz parte da especificação experimental; as conclusões se restringem aos benchmarks estudados.
7. [Farama Foundation, “Handling Time Limits”](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/) — semântica oficial de `terminated` e `truncated`; este módulo separa também os limites do buffer de rollout.
8. [Ahmadian et al., “Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs”](https://arxiv.org/abs/2402.14740) — RLOO e REINFORCE de sequência para pós-treinamento de LLMs.
9. [Shao et al., “DeepSeekMath”](https://arxiv.org/abs/2402.03300) — formulação primária de GRPO; variantes posteriores não devem ser projetadas retroativamente em cada detalhe do artigo.
10. [Tang e Munos, “On a Few Pitfalls in KL Divergence Gradient Estimation for RL”](https://arxiv.org/abs/2506.09477) — distribuição de amostragem e derivadas diretas na regularização KL; a análise detalhada dos estimadores fica para o Módulo 6.
11. [OpenAI Spinning Up, “Intro to Policy Optimization”](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) — como amostras salvas, log-probabilidades e uma perda diferenciável se encaixam. O valor da perda substituta não mede, por si só, a qualidade da política atualizada.

O pacote original do curso inclui `Module_4_Sources.md`, registro do estado e das limitações das afirmações. As fontes primárias públicas desta aula estão listadas acima.

