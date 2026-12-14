# Módulo 8. Máxima entropia, modelos exponenciais e regularização KL

> **Como ler este módulo.** O percurso principal abrange as seções 8.1–8.9. As seções 8.1–8.5 constroem o princípio MaxEnt desde o problema de modelagem até modelos condicionais log-lineares; as seções 8.6–8.9 mostram o mesmo mecanismo variacional em softmax, modelos baseados em energia e pós-treinamento de LLMs. A seção 8.10 é um aprofundamento matemático autossuficiente sobre famílias exponenciais, suas principais distribuições e estatísticas suficientes; pode ficar para uma segunda leitura.

## 8.1. Do conhecimento parcial a uma distribuição

Até agora, uma distribuição geralmente aparecia no enunciado do problema. Recebíamos $P$ e calculávamos sua entropia; dados $P$ e $Q$, avaliávamos KL; dado um canal, estudávamos sua capacidade. Agora a própria distribuição precisa se tornar a resposta.

Considere um dado comum de seis faces. Ainda não observamos seus lançamentos, mas sabemos que sua média é 4,5. Isso claramente não basta para recuperar as seis probabilidades. Por exemplo,

$$q_A=(0,0,0,\tfrac12,\tfrac12,0)$$

e
$$q_B=(0,0,\tfrac14,\tfrac14,\tfrac14,\tfrac14)$$

ambas têm média 4,5. Há infinitas outras distribuições entre elas. A restrição reduz o simplex, mas não seleciona um ponto único.

Essa situação aparece em todo o ML:

- conhecemos médias empíricas de características e queremos uma distribuição condicional de classes;
- uma rede produziu logits, e precisamos transformar um conjunto de pontuações em probabilidades;
- temos uma política de referência e uma função de recompensa; queremos melhorar o comportamento sem destruir tudo o que o modelo já aprendeu;
- um modelo baseado em energia consegue pontuar estados, mas ainda precisa reconciliar essas pontuações numa distribuição normalizada.

Em cada caso, **parte da estrutura** é conhecida, mas ainda precisamos completar a lei de probabilidade.

O princípio da máxima entropia (`MaxEnt`), formulado por Edwin Jaynes como regra de inferência a partir de informações incompletas, oferece uma resposta simples: entre as distribuições que satisfazem as restrições declaradas explicitamente, escolha a de maior entropia.

Num espaço de estados finito,

$$q^*=\arg\max_{q\in\Delta}H(q)\quad\text{sujeito a}\quad\mathbb E_q[f_j(X)]=\mu_j.$$

A essência do princípio não é o slogan “escolha a distribuição mais aleatória”. É uma disciplina mais cuidadosa:

> **Não introduza distinções entre estados admissíveis sem fundamento no enunciado do problema.**

Se já existe uma distribuição de referência $m$, a pergunta muda. Não devemos voltar à uniformidade; devemos modificar a referência apenas na medida exigida pelas novas restrições. Isso leva à forma relativa de MaxEnt:

$$\boxed{q^*=\arg\min_{q\in\mathcal C}D_{\mathrm{KL}}(q\|m)},$$

onde $\mathcal C$ é o conjunto de distribuições compatíveis com os momentos conhecidos. Se $m$ é uniforme num conjunto finito, então $D_{\mathrm{KL}}(q\|m)=-H(q)+\log|\mathcal X|$, logo minimizar KL e maximizar entropia comum dão a mesma solução.

![](assets/information-theory-for-ml/en/module-08/M8_reference_tilt_EN.png)

Essa formulação relativa é especialmente útil em ML. A referência pode ser um modelo de linguagem pré-treinado, uma distribuição a priori, uma política anterior ou uma medida natural no espaço de estados, em vez de uma lei uniforme abstrata.

Antes de derivar qualquer resultado, porém, é preciso nomear três escolhas de modelagem:

1. **Espaço de estados.** O que conta como resultado elementar: uma contagem de sucessos, uma configuração binária, uma classe ou uma sequência inteira de tokens?
2. **Referência.** Em relação a qual distribuição ou medida avaliamos o afastamento?
3. **Restrições.** Quais médias são realmente conhecidas e por que são relevantes?

MaxEnt não adivinha a “distribuição verdadeira” para além dessas escolhas. Faz algo mais modesto e útil: uma vez fixado o modelo do problema, remove a arbitrariedade do preenchimento.

Uma construção reaparecerá ao longo deste módulo:

$$\text{referência}\quad\xrightarrow{\text{inclinação exponencial}}\quad\text{nova distribuição}.$$

Em MaxEnt, a inclinação é determinada pelas restrições de momentos. Na softmax, por logits e temperatura. Num modelo baseado em energia, pela energia negativa. Numa política regularizada por KL, pela recompensa em relação ao modelo de referência. Não são quatro nomes para um único teorema: são quatro problemas de otimização cujos ótimos são construídos pela mesma operação matemática.

## 8.2. Inclinação exponencial e projeção informacional

Considere um espaço finito $\mathcal X$ e uma referência estritamente positiva, $m(x)>0$ e $\sum_xm(x)=1$. Suponha que as médias das funções $f_1,\ldots,f_k$ sejam conhecidas:

$$\mathbb E_q[f_j(X)]=\mu_j,\qquad j=1,\ldots,k.$$

Resolvemos

$$\min_qD_{\mathrm{KL}}(q\|m)$$

sujeito à normalização e a essas restrições lineares.

### Derivação por multiplicadores de Lagrange

O lagrangiano pode ser escrito como

$$\mathcal L(q,\lambda,\nu)=\sum_xq(x)\log\frac{q(x)}{m(x)}-\lambda^\top\!\left(\sum_xq(x)f(x)-\mu\right)+\nu\left(\sum_xq(x)-1\right).$$

Num ótimo interior, com $q(x)>0$,

$$\frac{\partial\mathcal L}{\partial q(x)}=\log\frac{q(x)}{m(x)}+1-\lambda^\top f(x)+\nu=0.$$

Reorganizando e lendo o resultado na escala de log-probabilidade,

$$\log q(x)-\log m(x)=\lambda^\top f(x)-\log Z(\lambda).$$

As restrições alteram a log-probabilidade de forma **linear**. Exponenciando,

$$\boxed{q_\lambda(x)=\frac{m(x)\exp(\lambda^\top f(x))}{Z(\lambda)}},$$

onde $Z(\lambda)=\sum_xm(x)\exp(\lambda^\top f(x))$ é a função de partição.

Esse é todo o mecanismo da inclinação exponencial. A referência preserva a massa relativa original dos estados, enquanto $e^{\lambda^\top f(x)}$ a amplifica ou suprime conforme as restrições. Com uma referência uniforme, $q_\lambda(x)\propto e^{\lambda^\top f(x)}$.

A convenção de sinal depende da linguagem do problema. A estatística costuma usar uma pontuação positiva $\lambda^\top f(x)$; a física introduz energia $E(x)$ e escreve $q(x)\propto e^{-\beta E(x)}$. A distribuição é a mesma; muda a interpretação da função no expoente.

### A função de partição como objeto computacional

Seja $A(\lambda)=\log Z(\lambda)$. Então

$$\boxed{\nabla A(\lambda)=\mathbb E_{q_\lambda}[f(X)]},\qquad\boxed{\nabla^2A(\lambda)=\operatorname{Cov}_{q_\lambda}(f(X))\succeq0}.$$

Essas duas linhas transformam uma forma elegante de distribuição num método operacional. Para satisfazer as restrições, resolva $\nabla A(\lambda)=\mu$. O gradiente informa os momentos atuais do modelo, e a Hessiana descreve como eles mudam com os parâmetros. Como a Hessiana é uma matriz de covariância, $A$ é convexa. Se as características forem linearmente redundantes, $\lambda$ pode não ser único; depois de remover as direções redundantes, a convexidade correspondente é estrita.

A forma já deve parecer familiar. Na softmax, $A$ vira `logsumexp`; numa família exponencial, é a log-partição; numa política regularizada por KL, torna-se um valor suavizado da política de referência. A mesma função normaliza a distribuição e armazena seus momentos em suas derivadas.

### Lacuna exata de KL

Seja $q^*$ uma distribuição que satisfaz as restrições e tem a forma acima. Para qualquer outra distribuição viável $q$,

$$\boxed{D_{\mathrm{KL}}(q\|m)=D_{\mathrm{KL}}(q\|q^*)+D_{\mathrm{KL}}(q^*\|m)}.$$

Esta é a identidade pitagórica da projeção informacional (`I-projection`). A prova curta mostra por que o resultado é mais forte que uma condição de estacionariedade. Como

$$\log\frac{q^*(x)}{m(x)}=\lambda^\top f(x)-\log Z,$$

segue que

$$D_{\mathrm{KL}}(q\|m)-D_{\mathrm{KL}}(q\|q^*)=\mathbb E_q\!\left[\log\frac{q^*(X)}{m(X)}\right]=\lambda^\top\mu-\log Z.$$

A mesma expressão resulta para $q=q^*$, pois as duas distribuições têm as mesmas médias das características. Logo, a diferença é $D_{\mathrm{KL}}(q^*\|m)$.

Em palavras: **qualquer outra maneira de satisfazer as mesmas restrições se afasta da referência por uma distância KL adicional exata em relação ao ótimo**. A solução MaxEnt não é apenas viável; é o ponto viável mais próximo da referência nessa direção KL.

### Por que máxima entropia não é uma receita arbitrária

Também é possível entender o resultado por combinatória. Sob uma referência uniforme, o número de sequências de comprimento $n$ com distribuição empírica $q$ é da ordem de $\exp\{nH(q)+o(n)\}$. Tipos de alta entropia são realizados por mais sequências microscópicas. Sob uma referência i.i.d. geral $m$, a probabilidade de observar o tipo $q$ tem ordem exponencial $\exp\{-nD_{\mathrm{KL}}(q\|m)+o(n)\}$. Depois de condicionar às restrições, domina o tipo de KL mínima em relação à referência. A mesma projeção informacional aparece como a configuração macroscópica mais provável de uma amostra longa.

### Condições que devem acompanhar a fórmula

O resultado principal é forte, mas não incondicional:

- as restrições precisam ser compatíveis;
- se $\mu$ está na fronteira do fecho convexo dos valores das características, o ótimo pode conter zeros e alguns componentes de $\lambda$ podem divergir;
- em espaços contínuos, é preciso escolher uma medida-base e garantir que $Z(\lambda)$ seja finita;
- restrições de desigualdade exigem as condições de Karush–Kuhn–Tucker.

Essas ressalvas não alteram o mecanismo. Identificam quando a fórmula suave de interior descreve diretamente o ótimo e quando é necessário um argumento de limite ou análise convexa mais geral.

## 8.3. Espaço de estados e medida de referência

MaxEnt tem uma propriedade útil, ainda que incômoda: obriga-nos a notar escolhas que outro modelo talvez chamasse silenciosamente de “neutras”. Mesmo uma otimização perfeitamente resolvida dá respostas diferentes quando mudamos o que conta como estado elementar.

Seja $K$ o número de sucessos em $n$ tentativas binárias e suponha que só conhecemos $\mathbb E[K]=\mu$. Considere dois modelos.

### Modelo A: o estado elementar é a contagem

Se o espaço de estados é $\{0,1,\ldots,n\}$ e a referência é uniforme sobre os valores de $K$, MaxEnt dá

$$q_A(k)=\frac{e^{\lambda k}}{\sum_{j=0}^ne^{\lambda j}}.$$

Esta é uma distribuição geométrica truncada. Cada contagem $k$ é tratada como um estado, independentemente de quantas configurações binárias a produzem.

### Modelo B: o estado elementar é uma configuração binária

Agora o estado é o vetor completo $x=(x_1,\ldots,x_n)\in\{0,1\}^n$, com $K(x)=\sum_ix_i$, e a referência é uniforme sobre todos os $2^n$ microestados. Então

$$q_B(x)\propto\exp\left(\lambda\sum_ix_i\right)=\prod_ie^{\lambda x_i}.$$

O fator de normalização se fatoriza; assim, as coordenadas se tornam variáveis Bernoulli independentes, com

$$p=\frac{e^\lambda}{1+e^\lambda}=\frac\mu n.$$

Consequentemente, $K\sim\operatorname{Binomial}(n,p)$.

Por que as respostas diferem? A contagem $K=k$ corresponde a $\binom nk$ configurações binárias. Uma referência uniforme sobre microestados induz, portanto, nos valores de contagem uma medida proporcional a $\binom nk$, não uma uniforme:

$$q_B(k)\propto\binom nk e^{\lambda k}.$$

![](assets/information-theory-for-ml/en/module-08/M8_state_space_EN.png)

A diferença fica clara numericamente. Para $n=10$ e $\mathbb E[K]=7$, o Modelo A tem $\lambda\approx0.2187$ e mantém massa substancial por toda a faixa; em particular, $q_A(10)\approx0.216$. O Modelo B dá $p=0.7$ e uma binomial concentrada perto de sete; aqui $q_B(10)=0.7^{10}\approx0.028$.

Os dois modelos satisfazem exatamente a mesma média. Eles respondem a perguntas diferentes.

Isso não é uma armadilha exótica restrita à mecânica estatística. Escolhas do espaço de estados aparecem em todo o ML: se uma saída multilabel é uma categoria ou um conjunto de decisões binárias; se uma sequência é um objeto único ou é fatorizada token a token; se permutações de um conjunto contam como estados diferentes; se a referência é uniforme entre classes ou herdada de um modelo pré-treinado; e se duas parametrizações da mesma função contam como hipóteses diferentes.

A regra prática, portanto, é:

> **Antes de dizer “escolha a distribuição de maior incerteza”, nomeie o espaço de estados, a referência e as restrições.**

A questão é mais aguda para variáveis contínuas. Entropia diferencial muda sob transformações de coordenadas e mudanças de unidades. Entropia relativa a uma medida de referência explícita torna o pressuposto de modelagem visível e costuma ser o ponto de partida mais confiável.

## 8.4. Distribuições MaxEnt clássicas e canal AWGN

Depois de fixar o espaço de estados, distribuições conhecidas deixam de parecer um menu arbitrário de livro-texto. Surgem como respostas a diferentes conjuntos de informações.

### Distribuição uniforme

Num conjunto finito de $K$ estados, se só conhecemos a normalização, $q^*(x)=1/K$. É o mesmo resultado que apareceu no Módulo 2 como $H(q)\le\log K$. Agora sua leitura é outra: uniformidade não é uma lei universal para a priori, mas a resposta MaxEnt num espaço finito simétrico sem restrições adicionais.

### Distribuição exponencial

Em $[0,\infty)$, entre densidades com média positiva fixa $\mathbb E[X]=\mu$, a densidade de máxima entropia diferencial é

$$q^*(x)=\frac1\mu e^{-x/\mu},\qquad x\ge0.$$

O suporte faz parte da informação. Na reta real inteira, uma restrição apenas sobre a média é insuficiente: é possível espalhar a distribuição sem alterar a média, aumentando indefinidamente a entropia diferencial.

### Distribuição gaussiana

Em $\mathbb R$, entre densidades com média e variância fixas, $\mathbb E[X]=\mu$ e $\operatorname{Var}(X)=\sigma^2$, a gaussiana tem entropia diferencial máxima:

$$q^*(x)=\frac1{\sqrt{2\pi\sigma^2}}\exp\left[-\frac{(x-\mu)^2}{2\sigma^2}\right].$$

Em nats,

$$h(X)=\frac12\log(2\pi e\sigma^2).$$

![](assets/information-theory-for-ml/en/module-08/M8_three_maxent_EN.png)

Esta propriedade caracteriza a gaussiana: nenhuma outra densidade com a mesma covariância tem entropia diferencial maior. Ela não substitui o teorema central do limite. Versões entrópicas do TCL têm hipóteses e provas próprias; dizer “a soma fica gaussiana porque a entropia aumenta” junta resultados distintos depressa demais.

### Por que uma entrada gaussiana alcança a capacidade AWGN

Voltemos ao canal do Módulo 7:

$$Y=X+N,\qquad N\sim\mathcal N(0,\sigma_N^2),\qquad\mathbb E[X^2]\le P,$$

com $X$ e $N$ independentes. Em bits, $I(X;Y)=h_2(Y)-h_2(N)$. O termo do ruído é fixo; portanto, precisamos maximizar a entropia da **saída**. Sua variância satisfaz

$$\operatorname{Var}(Y)=\operatorname{Var}(X)+\sigma_N^2\le P+\sigma_N^2.$$

Pela propriedade MaxEnt da gaussiana,

$$h_2(Y)\le\frac12\log_2\bigl(2\pi e(P+\sigma_N^2)\bigr).$$

Subtraindo $h_2(N)=\tfrac12\log_2(2\pi e\sigma_N^2)$, obtemos

$$I(X;Y)\le\frac12\log_2\left(1+\frac{P}{\sigma_N^2}\right).$$

A igualdade é atingida por $X\sim\mathcal N(0,P)$, pois então a saída também é gaussiana e usa toda a variância permitida.

É tentador resumir isso como “a entrada gaussiana maximiza entropia, logo maximiza informação mútua”. A cadeia correta é um pouco mais longa e informativa: **a entrada gaussiana torna gaussiana a saída; a entropia máxima da saída é o que maximiza a informação mútua quando o ruído está fixo.**

## 8.5. MaxEnt condicional e modelos log-lineares

Antes dos Transformers, muitos sistemas de PLN eram construídos com características projetadas manualmente: a palavra atual começa com letra maiúscula; a etiqueta anterior era `B-PER`; o sufixo é `-ing`; ou o token aparece num léxico de organizações. A tarefa era familiar e continua relevante: combinar muitos sinais parciais numa distribuição condicional normalizada.

Seja $\widehat p(x)$ a distribuição empírica das entradas, $y$ o rótulo e $f_j(x,y)$ características do par entrada-resposta. Exigimos que o modelo reproduza suas médias empíricas:

$$\sum_{x,y}\widehat p(x)q(y\mid x)f_j(x,y)=\widehat\mu_j.$$

Entre todas as distribuições condicionais que satisfazem essas restrições, maximizamos a entropia condicional:

$$H_q(Y\mid X)=-\sum_{x,y}\widehat p(x)q(y\mid x)\log q(y\mid x).$$

O mesmo argumento com multiplicadores de Lagrange dá um modelo condicional log-linear:

$$\boxed{q_\theta(y\mid x)=\frac{\exp(\theta^\top f(x,y))}{Z_\theta(x)}},$$

onde $Z_\theta(x)=\sum_{y'}\exp(\theta^\top f(x,y'))$.

Cada característica contribui aditivamente para um logit, e a função de partição transforma a pontuação total numa distribuição sobre respostas. Se $f(x,y)$ é produzido pela última camada oculta e $\theta$ é uma cabeça linear, trata-se de um classificador softmax comum. O que mudou foi a origem das características: antes projetadas manualmente, hoje em geral são aprendidas por uma rede profunda.

![](assets/information-theory-for-ml/en/module-08/M8_conditional_maxent_EN.png)

### Máxima verossimilhança e correspondência de momentos

Para dados $(x_i,y_i)_{i=1}^n$, a log-verossimilhança condicional é

$$\ell(\theta)=\sum_{i=1}^n[\theta^\top f(x_i,y_i)-\log Z_\theta(x_i)].$$

Seu gradiente é

$$\boxed{\nabla_\theta\ell(\theta)=\sum_i f(x_i,y_i)-\sum_i\mathbb E_{Y\sim q_\theta(\cdot\mid x_i)}[f(x_i,Y)]}.$$

Leia a fórmula antes de prosseguir. O primeiro termo conta as características de fato observadas nos dados. O segundo pergunta quantas vezes o modelo atual espera as mesmas características. O treinamento fecha a lacuna entre essas duas descrições da amostra.

Se existir um máximo finito interior da verossimilhança sem regularização, gradiente zero implica correspondência exata de momentos:

$$\sum_i f(x_i,y_i)=\sum_i\mathbb E_{q_\theta(\cdot\mid x_i)}[f(x_i,Y)].$$

Não é uma analogia decorativa com MaxEnt. Numa família exponencial condicional, máxima verossimilhança e MaxEnt condicional são dois lados da mesma dualidade convexa.

### Onde termina a afirmação exata

O alcance pode ser resumido:

- regularização acrescenta seu próprio termo à equação dos momentos;
- características linearmente dependentes podem tornar os parâmetros não identificáveis mesmo quando a distribuição é única;
- em dados separáveis, a MLE finita pode não existir: as normas dos parâmetros divergem enquanto a verossimilhança se aproxima de seu supremo;
- numa rede profunda, logits dependem de milhões de pesos de forma não linear. O treinamento por entropia cruzada continua sendo máxima verossimilhança para o modelo condicional, mas não transforma a rede inteira num único problema MaxEnt simples com restrições explícitas sobre características internas.

O resultado positivo continua forte: para uma cabeça log-linear, o gradiente realmente compara médias empíricas de características com as médias previstas pelo modelo.

### A linha histórica no PLN

**Classificadores de máxima entropia** usavam esses modelos condicionais para etiquetagem e classificação. **Modelos de Markov de máxima entropia** (MEMMs) normalizavam localmente as transições para cada estado. **Campos aleatórios condicionais** (CRFs) deslocaram a normalização para a sequência completa de saídas:

$$q_\theta(y_{1:T}\mid x_{1:T})=\frac{\exp(\theta^\top F(x_{1:T},y_{1:T}))}{Z_\theta(x_{1:T})}.$$

Arquiteturas modernas podem construir características muito mais ricas, mas a normalização exponencial permanece. A conexão histórica com MaxEnt é substantiva: mudou a máquina que produz as pontuações, mas sobreviveu o mecanismo que as transforma numa distribuição condicional.

O passo seguinte é isolar a própria softmax. Todo engenheiro de ML conhece a chamada de API, mas essa linha esconde um problema variacional completo.

## 8.6. Softmax como otimização de pontuação mais entropia

O ML moderno usa softmax tão frequentemente que ela quase deixou de parecer uma ideia. Em geral é apresentada como procedimento: a rede emite logits, aplicamos exponencial, normalizamos a soma em 1 e obtemos probabilidades. Está correto, mas deixa sem resposta uma pergunta mais interessante: **por que exatamente essa normalização reaparece em classificação, geração e aprendizado de políticas?**

Uma resposta forte é: **softmax é uma solução MaxEnt**. A frase contém uma verdade importante, mas precisa ser tornada exata. Softmax não maximiza entropia “em geral”, nem decorre de restrições que já fixem as probabilidades desejadas. Ela resolve um conflito específico: queremos favorecer escolhas com pontuação alta, mas não queremos concentrar a distribuição mais do que as pontuações justificam.

Sejam $z=(z_1,\ldots,z_K)\in\mathbb R^K$ logits, $q\in\Delta_K$ uma distribuição sobre $K$ escolhas e entropia medida em nats: $H(q)=-\sum_{k=1}^Kq_k\log q_k$. Para temperatura $\tau>0$, considere

$$\boxed{\max_{q\in\Delta_K}\{q^\top z+\tau H(q)\}.}$$

Os dois termos têm funções diferentes:

- $q^\top z$ é a pontuação esperada e puxa massa para logits maiores;
- $H(q)$ resiste à concentração prematura e favorece distribuições que preservam incerteza;
- $\tau$ é a taxa de troca entre os requisitos: quanto de pontuação esperada estamos dispostos a trocar por uma unidade adicional de entropia.

A solução é a softmax:

$$\boxed{q_k^*=\frac{\exp(z_k/\tau)}{\sum_{j=1}^K\exp(z_j/\tau)}}.$$

O valor ótimo é

$$\boxed{\max_{q\in\Delta_K}\{q^\top z+\tau H(q)\}=\tau\log\sum_{k=1}^Ke^{z_k/\tau}}.$$

Assim, `logsumexp` não é um substituto suave arbitrário para o máximo. É o **valor ótimo da troca entre pontuação e entropia**.

### Lacuna exata de KL

Defina $s_k=e^{z_k/\tau}/Z$, onde $Z=\sum_je^{z_j/\tau}$. Para todo $q\in\Delta_K$,

$$\begin{aligned}q^\top z+\tau H(q)&=\tau\sum_kq_k\log\frac{e^{z_k/\tau}}{q_k}\\&=\tau\sum_kq_k\log\frac{Zs_k}{q_k}\\&=\tau\log Z-\tau D_{\mathrm{KL}}(q\|s).\end{aligned}$$

Como KL é não negativa, o ótimo único é $q=s$. Mais importante, a derivação fornece a lacuna exata:

$$\boxed{\tau\log Z-(q^\top z+\tau H(q))=\tau D_{\mathrm{KL}}(q\|q^*).}$$

Toda diferença em relação à distribuição softmax custa uma divergência KL exata até o ótimo. Já não é metáfora sobre “escolha suave”; é a geometria completa do objetivo.

### Em que sentido softmax é MaxEnt

Podemos recuperar a afirmação forte sem substituição lógica. Seja $q^*=\operatorname{softmax}(z/\tau)$ e $\mu_\tau=(q^*)^\top z$. Entre todas as distribuições com a mesma logit esperada, $q^\top z=\mu_\tau$, $q^*$ tem entropia máxima. Nesse conjunto de restrições, a pontuação esperada é fixa; logo, maximizar $q^\top z+\tau H(q)$ equivale a maximizar $H(q)$.

Há, portanto, duas interpretações equivalentes:

1. **regularizada:** softmax maximiza pontuação esperada mais $\tau$ vezes a entropia;
2. **MaxEnt:** softmax maximiza entropia no nível de pontuação esperada escolhido por $\tau$.

Em contrapartida, restrições como $\mathbb E_q[\mathbf 1\{Y=k\}]=\pi_k$ não derivam a softmax: já afirmam $q_k=\pi_k$ e codificam antecipadamente a resposta. É um exemplo útil de uma intuição correta prejudicada pela formalização errada.

### Temperatura como parâmetro de troca

Para $z=(2,1,0)$:

| $\tau$ | $q^*=\operatorname{softmax}(z/\tau)$ | $H(q^*)$, nats |
|---:|---:|---:|
| 0,5 | $(0.867,\ 0.117,\ 0.016)$ | 0,441 |
| 1 | $(0.665,\ 0.245,\ 0.090)$ | 0,832 |
| 2 | $(0.506,\ 0.307,\ 0.186)$ | 1,020 |

Em baixa temperatura, uma unidade extra de logit importa muito e a distribuição se concentra depressa. Em alta temperatura, a mesma diferença de logits tem menos influência sobre as probabilidades, então a entropia cresce.

![](assets/information-theory-for-ml/en/module-08/M8_softmax_temp_EN.png)

Os regimes-limite também são exatos:

- quando $\tau\to0$, a massa se concentra nos máximos de $z$; se houver empates, a softmax-limite é uniforme entre eles;
- quando $\tau\to\infty$, a distribuição tende à uniforme nas $K$ escolhas;
- somar uma constante a todos os logits não altera a softmax;
- multiplicar logits por $c>0$ equivale a dividir a temperatura por $c$.

A função $F_\tau(z)=\tau\log\sum_ke^{z_k/\tau}$ suaviza o máximo:

$$\max_kz_k\le F_\tau(z)\le\max_kz_k+\tau\log K,$$

e seu gradiente retorna a distribuição ótima: $\nabla_zF_\tau(z)=\operatorname{softmax}(z/\tau)$. Softmax desempenha, portanto, três papéis: transforma pontuações em distribuição; resolve um problema de otimização regularizado por entropia; e é o gradiente de um máximo suave.

### Alcance da afirmação

Softmax não é a única forma “honesta” de transformar pontuações em probabilidades. É única como solução **deste** problema, com entropia de Shannon e termo linear de pontuação esperada. Mudar o regularizador muda o mapeamento; algumas alternativas, por exemplo, produzem distribuições esparsas com zeros exatos.

Não é preciso enfraquecer a conclusão principal. Ela já é forte:

> **Softmax é o ótimo exato de um problema em que logits votam nas escolhas e entropia impede que os votos produzam uma distribuição mais confiante do que justifica a temperatura selecionada.**

Num conjunto finito de classes, a normalização é barata. Substitua as classes por todas as imagens, configurações ou sequências de tokens possíveis, e a mesma ideia vira um modelo baseado em energia.

## 8.7. Modelos baseados em energia e função de partição

Softmax é o menor modelo baseado em energia. Defina o estado como $x=k$, a energia como $E(k)=-z_k/\tau$ e normalize $e^{-E(k)}$ sobre as classes. O resultado é a mesma softmax.

Com alguns milhares de estados, essa normalização parece quase gratuita. Se o estado for uma imagem, molécula ou sequência inteira de tokens, somar sobre todos os $x$ torna-se astronômico. O passo familiar de normalização passa a ser o obstáculo computacional central.

Um modelo baseado em energia (`EBM`) define

$$\boxed{q_\theta(x)=\frac{m(x)e^{-E_\theta(x)}}{Z_\theta}},\qquad Z_\theta=\int m(x)e^{-E_\theta(x)}\,dx.$$

Aqui, $E_\theta(x)$ é a energia: energia menor significa probabilidade não normalizada maior; $m(x)$ é uma densidade ou medida-base; e $Z_\theta$ é a função de partição.

A energia responde a uma pergunta local: “quão compatível é este estado com o modelo?”. A função de partição obriga todas as respostas locais a concordarem globalmente. **$Z_\theta$ é o custo de transformar um sistema de pontuações numa distribuição probabilística.**

### Conexão com MaxEnt

É fácil exagerar na afirmação atraente “todo EBM é MaxEnt”. A conexão exata depende da energia.

Se $E_\theta(x)=-\theta^\top f(x)$, então $q_\theta(x)\propto m(x)e^{\theta^\top f(x)}$ é uma família exponencial. Essa forma surge de MaxEnt relativa sob restrições sobre os momentos $\mathbb E[f(X)]$. As características representam diretamente as quantidades macroscópicas restritas, e $\theta$ tem o papel de multiplicador de Lagrange.

Se $E_\theta$ é uma rede profunda arbitrária, a forma de Gibbs continua válida, mas não é necessário haver um conjunto explícito de restrições de MaxEnt conhecidas. **A forma de Gibbs é mais abrangente que a história inferencial específica que talvez a tenha motivado.** Isso não torna menos significativo um EBM neural; significa que sua energia é definida por um modelo, e não por uma lista interpretável de momentos.

### Gradiente da log-verossimilhança

Para uma observação $x$,

$$-\log q_\theta(x)=E_\theta(x)+\log Z_\theta-\log m(x).$$

Se $m$ não depende de $\theta$,

$$\nabla_\theta\log Z_\theta=-\mathbb E_{X\sim q_\theta}[\nabla_\theta E_\theta(X)],$$

logo

$$\boxed{\nabla_\theta[-\log q_\theta(x)]=\nabla_\theta E_\theta(x)-\mathbb E_{X\sim q_\theta}[\nabla_\theta E_\theta(X)]}.$$

Leia isso como dinâmica de treinamento. O primeiro termo pede ao modelo que reduza a energia do exemplo observado. Se fosse o único, o modelo poderia reduzir a energia de todos os estados e não aprender nada. O segundo compara os dados com amostras do modelo atual e impede essa solução trivial.

Os dois termos costumam ser chamados de fases positiva e negativa:

- os dados reduzem a própria energia;
- amostras do modelo recebem pressão compensatória;
- o aprendizado altera a **paisagem** que separa dados de alternativas, não o nível absoluto de energia.

![](assets/information-theory-for-ml/en/module-08/M8_ebm_gradient_EN.png)

Para uma energia linear $E_\theta(x)=-\theta^\top f(x)$,

$$\nabla_\theta[-\log q_\theta(x)]=-f(x)+\mathbb E_{q_\theta}[f(X)].$$

Depois de calcular a média nos dados, estacionariedade exige $\mathbb E_{dados}[f(X)]=\mathbb E_{q_\theta}[f(X)]$. A correspondência de momentos reaparece dentro do treinamento por máxima verossimilhança. É o mesmo mecanismo dos modelos MaxEnt clássicos, agora visível diretamente no gradiente da verossimilhança.

### Dificuldade computacional

O termo dos dados é fácil de calcular. A esperança sob o modelo não é. Estimá-la exige amostras de $q_\theta$ ou outra aproximação suficientemente precisa. Para uma energia complexa, isso pode ser mais difícil que avaliar a própria energia.

Por isso, o treinamento de EBMs leva a métodos como Monte Carlo por cadeias de Markov, divergência contrastiva, estimação por ruído contrastivo, score matching e amostradores aprendidos. Eles não alteram a definição de Gibbs; mudam como a esperança intratável do modelo é aproximada ou evitada.

Modelos generativos baseados em score conectam-se a esse quadro por $\nabla_x\log q_t(x)$, o score de uma distribuição ruidosa dependente do tempo. Para uma densidade de Gibbs, o score é o gradiente espacial da log-densidade e, portanto, contém o gradiente da energia. Mas modelos de difusão costumam aprender scores em vários níveis de ruído, em vez de ajustar por verossimilhança exata um único EBM estático normalizado. “Difusão é MaxEnt sem função de partição” é, portanto, um slogan atraente, mas incompleto.

A lição central sobre EBMs é exata e já é suficientemente útil: energias locais definem preferência relativa; normalização global as transforma em probabilidades; e o termo de normalização é o que torna o aprendizado por verossimilhança difícil computacionalmente.

A próxima seção troca um estado genérico por uma resposta de modelo de linguagem e troca energia negativa por recompensa. A mesma forma de Gibbs se torna o ótimo exato de um problema de política regularizada por KL.

## 8.8. Política regularizada por KL e seu ótimo de Gibbs

Fixe um contexto $x$, uma política de referência $\pi_{ref}(y\mid x)$, uma recompensa $r(x,y)$ e $\beta>0$. Considere

$$J_x(\pi)=\mathbb E_{y\sim\pi(\cdot\mid x)}[r(x,y)]-\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\|\pi_{ref}(\cdot\mid x)).$$

O primeiro termo pede à política que favoreça respostas de alta recompensa. O segundo cobra pelo deslocamento de massa em relação à referência. Não é apenas uma instrução qualitativa de “ficar perto”; é um problema variacional totalmente solucionável.

Supondo uma função de partição finita e otimizando sobre todas as distribuições cujo suporte esteja contido no da política de referência, o ótimo é

$$\boxed{\pi^*(y\mid x)=\frac{\pi_{ref}(y\mid x)\exp(r(x,y)/\beta)}{Z(x)}},$$

onde

$$Z(x)=\mathbb E_{Y\sim\pi_{ref}(\cdot\mid x)}[e^{r(x,Y)/\beta}].$$

Vale ler a fórmula devagar. A recompensa não substitui a política de referência; ela a **inclina**. Uma resposta rara sob a referência continua em desvantagem, a menos que a recompensa compense essa raridade. Uma resposta fora do suporte da referência não pode receber probabilidade positiva por este objetivo de KL direta.

![](assets/information-theory-for-ml/en/module-08/M8_policy_tilt_EN.png)

### Lacuna exata do objetivo

Tome uma política admissível qualquer $\pi$. Pela definição de $\pi^*$,

$$\log\frac{\pi(y\mid x)}{\pi^*(y\mid x)}=\log\frac{\pi(y\mid x)}{\pi_{ref}(y\mid x)}-\frac{r(x,y)}\beta+\log Z(x).$$

Calculando a esperança sob $\pi$,

$$D_{\mathrm{KL}}(\pi\|\pi^*)=D_{\mathrm{KL}}(\pi\|\pi_{ref})-\frac1\beta\mathbb E_\pi[r]+\log Z.$$

Reorganizando,

$$\boxed{J_x(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi\|\pi^*)}.$$

Assim, $J_x(\pi^*)=\beta\log Z(x)$, e a subotimalidade exata de qualquer outra política é

$$\boxed{J_x(\pi^*)-J_x(\pi)=\beta D_{\mathrm{KL}}(\pi\|\pi^*)}.$$

Esta é a mesma geometria que apareceu na softmax e na projeção informacional. O ótimo não é apenas estacionário: a lacuna do objetivo é exatamente uma divergência KL. Três fatos decorrem imediatamente:

1. $\pi^*$ é ótimo global, não apenas local;
2. no suporte da política de referência, é único;
3. a perda de qualquer outra política é medida pela KL até ele.

Este é o **princípio variacional de Gibbs**, ou MaxEnt relativa. Com uma referência uniforme, reduz-se ao problema conhecido de “recompensa mais entropia”. Com referência não uniforme, o termo de entropia torna-se relativo: a política não é penalizada por se concentrar em si, mas por se afastar da distribuição que o modelo já sabia produzir.

### Um exemplo numérico

Seja a política de referência distribuída entre três respostas como $\pi_{ref}=(0.7,\ 0.2,\ 0.1)$ e a recompensa $r=(0,\ 1,\ 2)$:

| $\beta$ | $\pi^*$ |
|---:|---:|
| 2 | $(0.538,\ 0.253,\ 0.209)$ |
| 1 | $(0.353,\ 0.274,\ 0.373)$ |
| 0,5 | $(0.092,\ 0.193,\ 0.715)$ |

A terceira resposta começou com probabilidade 0,1, mas uma recompensa alta vai puxando massa para ela. A inclinação não esquece a referência: duas respostas com a mesma recompensa mantêm exatamente a razão de probabilidades dada por $\pi_{ref}$.

Isso é mais importante do que pode parecer. A fórmula não soma “probabilidade de referência” e “recompensa”. Ela as soma **no espaço logarítmico**:

$$\log\pi^*(y\mid x)=\log\pi_{ref}(y\mid x)+\frac{r(x,y)}\beta-\log Z(x).$$

A recompensa atua como incremento da log-probabilidade; depois, todo o sistema é renormalizado. Diferenças aditivas de recompensa tornam-se razões de probabilidades: essa atualização multiplicativa define a inclinação de Gibbs.

### Interpretar $\beta$

Só a razão $r/\beta$ importa. Multiplicar toda recompensa por $c$ produz o mesmo efeito que dividir $\beta$ por $c$.

- $\beta$ grande torna caro o afastamento da referência, então $\pi^*$ permanece próxima de $\pi_{ref}$;
- $\beta$ pequeno deixa a recompensa dominar e concentra massa perto dos máximos de recompensa;
- somar uma constante dependente do contexto $c(x)$ a toda recompensa não altera $\pi^*$, pois o fator $e^{c(x)/\beta}$ se cancela na normalização.

O problema penalizado é a forma lagrangiana de

$$\max_\pi\mathbb E_\pi[r]\quad\text{sujeito a}\quad D_{\mathrm{KL}}(\pi\|\pi_{ref})\le\varepsilon.$$

Sob condições usuais, valores na fronteira do orçamento KL correspondem a valores de $\beta$. O coeficiente pode, portanto, ser lido como temperatura, preço por unidade de afastamento da referência ou multiplicador de Lagrange de uma região de confiança distributiva.

### Conexão com DPO

A forma de Gibbs pode ser reorganizada para expressar recompensa pela política ótima:

$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{ref}(y\mid x)}+\beta\log Z(x).$$

Um modelo de preferência Bradley–Terry usa diferenças de recompensa entre duas respostas. O termo que depende só do contexto se cancela:

$$\begin{aligned}r(x,y_w)-r(x,y_l)=\beta\Bigg[&\log\frac{\pi^*(y_w\mid x)}{\pi_{ref}(y_w\mid x)}\\-&\log\frac{\pi^*(y_l\mid x)}{\pi_{ref}(y_l\mid x)}\Bigg].\end{aligned}$$

Substituir essa diferença na verossimilhança logística das preferências dá a perda DPO. Nesse sentido preciso, DPO usa a forma analítica da política ótima regularizada por KL e evita a sequência separada “ajustar um modelo de recompensa e depois executar um laço de RL”.

É igualmente importante declarar o que não foi provado. A fórmula de $\pi^*$ descreve um ótimo irrestrito entre distribuições para $r$ e $\pi_{ref}$ fixas. Um LLM real é limitado pela parametrização, dados finitos e otimização. PPO aproxima seu objetivo de treinamento por meio de um algoritmo de RL; DPO estima uma política a partir de pares de preferência sob um modelo adicional de preferências. Seus vetores de parâmetros finais, e até suas políticas finais, não precisam coincidir.

A fórmula, ainda assim, remove boa parte da névoa terminológica em torno do pós-treinamento. No centro há uma operação:

> **A recompensa redistribui exponencialmente a massa do modelo de referência, enquanto KL define o preço dessa redistribuição.**

A mesma elegância revela a vulnerabilidade. O ótimo maximiza fielmente exatamente a recompensa escrita. Se ela for uma proxy imperfeita, a matemática também amplificará fielmente seus erros.

## 8.9. Sobre-otimização da recompensa e papel da KL

Uma intuição comum diz: **a âncora KL protege contra a lei de Goodhart**. Como heurística de engenharia, costuma ser útil: permanecer perto da referência restringe a região em que um modelo de recompensa pode ser explorado. Como afirmação matemática, é forte demais.

KL observa duas políticas: a atual e a de referência. Não observa um objetivo verdadeiro desconhecido e não consegue verificar se a recompensa foi especificada corretamente. A pergunta exata é:

> O que é garantido ao longo do caminho de Gibbs conforme a otimização da proxy se intensifica, e onde a relação com a qualidade verdadeira pode falhar?

Defina

$$\pi_\alpha(y)=\frac{\pi_{ref}(y)e^{\alpha r_{proxy}(y)}}{Z(\alpha)},\qquad\alpha=\frac1\beta.$$

O parâmetro $\alpha$ mede a pressão de otimização: valores maiores inclinam mais fortemente a política para a recompensa proxy.

### Identidade de covariância

Para qualquer função integrável $g(y)$,

$$\boxed{\frac{d}{d\alpha}\mathbb E_{\pi_\alpha}[g(Y)]=\operatorname{Cov}_{\pi_\alpha}(g(Y),r_{proxy}(Y))}.$$

Primeiro derivamos a distribuição:

$$\frac{d}{d\alpha}\pi_\alpha(y)=\pi_\alpha(y)\left(r_{proxy}(y)-\mathbb E_{\pi_\alpha}[r_{proxy}]\right).$$

Multiplicar por $g(y)$ e somar produz a covariância.

Esta é a fórmula central da seção. **A inclinação exponencial não aumenta toda quantidade desejável; aumenta as quantidades positivamente correlacionadas com a recompensa proxy sob a política atual.** A palavra “atual” é essencial: quando a política se move, a distribuição sob a qual calculamos a covariância também muda.

### Dinâmica da recompensa proxy

Defina $g=r_{proxy}$:

$$\boxed{\frac{d}{d\alpha}\mathbb E_{\pi_\alpha}[r_{proxy}]=\operatorname{Var}_{\pi_\alpha}(r_{proxy})\ge0}.$$

A menos que a recompensa proxy seja constante no suporte, uma otimização mais forte aumenta sua esperança. O otimizador faz o que lhe foi pedido. A lei de Goodhart não começa com a otimização falhando, mas com a otimização tendo sucesso contra a medida errada.

### Dinâmica da qualidade verdadeira

Agora tome $g=r_{true}$:

$$\boxed{\frac{d}{d\alpha}\mathbb E_{\pi_\alpha}[r_{true}]=\operatorname{Cov}_{\pi_\alpha}(r_{true},r_{proxy})}.$$

Enquanto proxy e recompensa verdadeira permanecerem positivamente relacionadas onde a política concentra massa, a qualidade verdadeira aumenta. Uma inclinação mais forte, porém, seleciona estados cada vez mais extremos. As caudas podem conter erros do modelo de recompensa, artefatos raros ou estratégias que recebem pontuação proxy alta pelo motivo errado. A covariância pode então diminuir, cruzar zero e ficar negativa.

Isso fornece um mecanismo exato para a curva de Goodhart conhecida:

- inicialmente, a proxy ajuda a encontrar respostas realmente melhores;
- depois, o sinal útil se esgota;
- além desse ponto, pressão adicional seleciona sobretudo erros da própria proxy.

Não é um teorema universal de que a recompensa verdadeira primeiro suba e depois caia. Essa forma ocorre quando a covariância troca de sinal. A identidade nos diz precisamente o que verificar.

No experimento numérico do módulo, uma ação explorável rara tem probabilidade 0,001 sob a referência. A proxy lhe dá pontuação alta, mas a recompensa verdadeira é baixa. Com $\alpha$ moderado, ações comuns melhoram; com $\alpha$ alto, o erro raro do modelo de recompensa domina. A recompensa proxy continua subindo enquanto a recompensa verdadeira cai depois de atingir um máximo.

![](assets/information-theory-for-ml/en/module-08/M8_goodhart_EN.png)

Experimentos controlados com modelos de recompensa observaram padrão qualitativo semelhante: uma otimização mais forte pode continuar melhorando a proxy enquanto uma avaliação-ouro fixa se deteriora. É um resultado empírico de protocolo específico, não consequência da fórmula KL abstrata por si só.

### O que KL controla

Ao longo do mesmo caminho de Gibbs,

$$D_{\mathrm{KL}}(\pi_\alpha\|\pi_{ref})=\alpha\mathbb E_{\pi_\alpha}[r_{proxy}]-\log Z(\alpha),$$

logo

$$\boxed{\frac{d}{d\alpha}D_{\mathrm{KL}}(\pi_\alpha\|\pi_{ref})=\alpha\operatorname{Var}_{\pi_\alpha}(r_{proxy})\ge0}.$$

Para uma recompensa proxy fixa, $\beta$ menor afasta mais a política da referência. Esse é o papel exato da âncora: controlar a mudança distributiva em relação ao regime em que a política de referência — e presumivelmente o modelo de recompensa — foi mais bem estudada.

Há também uma consequência operacional. Se $g\in[a,b]$, a desigualdade de Pinsker dá

$$\left|\mathbb E_\pi[g]-\mathbb E_{\pi_{ref}}[g]\right|\le(b-a)\sqrt{\frac12D_{\mathrm{KL}}(\pi\|\pi_{ref})}.$$

KL pequena limita a mudança de toda estatística limitada em relação à referência. Não determina o sinal dessa mudança. Se a política de referência é ruim no objetivo verdadeiro, ficar perto dela não torna a nova política boa; se o modelo de recompensa já está errado nas proximidades, KL não detecta o erro.

Uma frase prática útil é:

> **KL define uma região de confiança no espaço de distribuições, não certifica que a recompensa está correta.**

### Por que não existe uma lei geral de $1/\beta$

Sejam as inclinações ideais de recompensa proxy e verdadeira

$$\pi^*_{proxy}\propto\pi_{ref}e^{r_{proxy}/\beta},\qquad\pi^*_{true}\propto\pi_{ref}e^{r_{true}/\beta}.$$

Então

$$D_{\mathrm{KL}}(\pi^*_{proxy}\|\pi^*_{true})=\frac1\beta\mathbb E_{\pi^*_{proxy}}[r_{proxy}-r_{true}]+\log\frac{Z_{true}}{Z_{proxy}}.$$

O primeiro termo contém $1/\beta$, mas a esperança e ambas as funções de partição também dependem de $\beta$. Não decorrem crescimento linear nem mesmo monotonicidade.

Um contraexemplo com três ações deixa isso claro. Use referência uniforme e $r_{proxy}=(2,1,0)$, $r_{true}=(2,0,1)$. As recompensas discordam sobre a segunda e a terceira ações, mas compartilham o mesmo máximo único. Conforme a pressão de otimização cresce, a KL entre as duas políticas inclinadas primeiro aumenta e depois volta a zero: ambas acabam concentradas na primeira ação. A afirmação “a divergência cresce como $1/\beta$” é falsa até em três estados.

### Consequências práticas

A matemática não proíbe otimização forte; exige disciplina de medição:

- escolha $\beta$ em relação à escala da recompensa e à mudança KL observada, não como constante universal sem dimensão;
- acompanhe uma avaliação humana ou ouro independente, que não seja otimizada pelo mesmo laço;
- meça a qualidade em vários níveis de pressão de otimização e pare antes que a relação entre proxy e verdade se rompa;
- inspecione caudas, regimes raros, perda de diversidade e novas estratégias de exploração da recompensa, não apenas a recompensa média.

É aqui que MaxEnt, EBMs e RLHF se encontram. Inclinação exponencial é uma máquina poderosa para redistribuir probabilidades. Ela amplifica fielmente o sinal fornecido, mas não distingue um objetivo de uma medição imperfeita dele. Essa parte precisa ser tratada pela qualidade da proxy, avaliação independente e controle de mudança distributiva — não delegada à função de partição ou à penalidade KL.

## 8.10. Aprofundamento matemático: famílias exponenciais e suficiência

> Esta seção não é necessária numa primeira leitura do M8. Leia-a como um segundo capítulo independente dentro do módulo: primeiro vamos decompor a estrutura de uma família exponencial, depois escrever as principais distribuições discretas e contínuas na forma canônica e, por fim, retomar suficiência e o teorema de Pitman–Koopman–Darmois.

A esta altura, a mesma estrutura apareceu tantas vezes que já não parece acidental:

$$
\text{base}
\times
\exp\{\text{função linear das estatísticas}\}
\times
\text{normalização}.
$$

A repetição, porém, não torna todas as afirmações equivalentes. É preciso manter separadas três perguntas:

1. Qual distribuição resulta da otimização de entropia sob restrições?
2. Como se organiza uma família paramétrica previamente escolhida?
3. Quando se pode comprimir uma amostra numa estatística de dimensão fixa sem perder informação sobre o parâmetro?

MaxEnt responde à primeira. A definição de família exponencial responde à segunda. A teoria da suficiência e o teorema de Pitman–Koopman–Darmois conectam a segunda pergunta à terceira. As três histórias compartilham uma geometria profunda, mas nenhuma substitui automaticamente as demais.

### Forma canônica: o que é fixo e o que é aprendido

Seja $\nu$ uma medida dominante fixa: a medida de contagem num problema discreto ou, por exemplo, a medida de Lebesgue para uma densidade em $\mathbb R$. Uma família é exponencial quando suas densidades em relação a $\nu$ podem ser escritas como

$$
\boxed{
p(x\mid\eta)=h(x)\exp\bigl(\eta^\top T(x)-A(\eta)\bigr)
}.
$$

Aqui,

$$
A(\eta)=\log\int h(x)e^{\eta^\top T(x)}\,d\nu(x)
$$

é a função log-partição, e o espaço de parâmetros naturais é

$$
\Omega=\{\eta\in\mathbb R^d:A(\eta)<\infty\}.
$$

Quando $\Omega$ é aberto, a família é chamada **regular**. Essa qualificação importa adiante: ela permite perturbar o parâmetro localmente e diferenciar a log-partição sem encontrar imediatamente a fronteira do espaço de parâmetros.

Cada componente tem uma função própria:

- **$\nu$ e $h(x)$ especificam o suporte e a geometria de base.** Indicadores do suporte, fatores combinatórios como $1/x!$ e outros termos independentes do parâmetro ficam aqui.
- **$T(x)$ é o vetor de estatísticas suficientes de uma observação.** A parte do modelo que depende do parâmetro enxerga $x$ apenas por meio desse vetor.
- **$\eta$ é o parâmetro natural ou canônico.** Ele pondera linearmente as estatísticas na escala da log-densidade.
- **$A(\eta)$ normaliza a distribuição.** A mesma função também codifica momentos e geometria local.

![](assets/information-theory-for-ml/en/module-08/M8_exp_family_anatomy_EN.png)

Essa decomposição pode ser usada como procedimento: tome o logaritmo da densidade, agrupe os coeficientes dependentes do parâmetro que multiplicam funções de $x$ e coloque em $A(\eta)$ o termo restante que depende do parâmetro.

#### A representação pode não ser única

O mesmo modelo pode admitir várias representações. É possível adicionar uma coordenada linearmente redundante a $T$, com uma alteração compensatória nos parâmetros, sem mudar a distribuição. Por isso, as famílias exponenciais são chamadas **mínimas** ou sobrecompletas.

Uma família é mínima quando não existem vetor não nulo $a$ e constante $b$ tais que

$$a^\top T(x)=b$$

quase em toda parte. Numa família regular mínima, $A$ é estritamente convexa e o parâmetro natural é identificável. Softmax com $K$ logits livres é o exemplo sobrecompleto conhecido: somar a mesma constante a todos os logits não altera a distribuição. Uma parametrização categórica mínima usa $K-1$ log-odds.

Isso não é apenas uma questão de notação. A redundância cria direções nulas na Hessiana e parâmetros não únicos, mesmo quando a distribuição de probabilidade resultante está perfeitamente definida.

### Por que $A(\eta)$ armazena momentos

As propriedades centrais da função log-partição são mais fáceis de derivar uma vez do que decorar. Pela normalização,

$$1=\int h(x)\exp\bigl(\eta^\top T(x)-A(\eta)\bigr)\,d\nu(x).$$

Derivando em relação à componente $\eta_j$, e supondo que se possa trocar derivação e integração,

$$0=\int p(x\mid\eta)\left(T_j(x)-\frac{\partial A}{\partial\eta_j}\right)\,d\nu(x).$$

Logo,

$$\boxed{\frac{\partial A}{\partial\eta_j}=\mathbb E_\eta[T_j(X)]},$$

ou, em forma vetorial,

$$\boxed{\nabla A(\eta)=\mathbb E_\eta[T(X)]}.$$

Uma segunda derivada fornece

$$
\begin{aligned}
\frac{\partial^2A}{\partial\eta_j\partial\eta_k}
&=\mathbb E_\eta[T_j(X)T_k(X)]-\mathbb E_\eta[T_j(X)]\mathbb E_\eta[T_k(X)]\\
&=\operatorname{Cov}_\eta(T_j(X),T_k(X)).
\end{aligned}
$$

Portanto,

$$\boxed{\nabla^2A(\eta)=\operatorname{Cov}_\eta(T(X))\succeq0}.$$

É por isso que $A$ é convexa. Seu gradiente leva as **coordenadas naturais** $\eta$ às **coordenadas de média**

$$\mu=\mathbb E_\eta[T(X)],$$

enquanto sua curvatura mede a sensibilidade dessas médias às mudanças no parâmetro.

O mesmo mecanismo aparece no escore em relação ao parâmetro natural:

$$\nabla_\eta\log p(X\mid\eta)=T(X)-\nabla A(\eta).$$

Sua esperança é zero, e sua covariância é

$$\mathcal I(\eta)=\operatorname{Cov}_\eta(T(X))=\nabla^2A(\eta),$$

logo a Hessiana da função log-partição também é a informação de Fisher nas coordenadas naturais. O M15 desenvolve a geometria por trás dessa identidade.

Há ainda uma identidade exata. Para dois membros da mesma família exponencial,

$$
\begin{aligned}
D_{\mathrm{KL}}\bigl(p(\cdot\mid\eta)\|p(\cdot\mid\xi)\bigr)
=A(\xi)-A(\eta)-\nabla A(\eta)^\top(\xi-\eta).
\end{aligned}
$$

O lado direito é a divergência de Bregman gerada por $A$, com uma ordem específica dos argumentos. A geometria convexa da função log-partição e a geometria KL da família são, portanto, a mesma fórmula, não apenas uma analogia.

#### Dualidade com MaxEnt

Defina o conjugado convexo

$$A^*(\mu)=\sup_\eta\{\eta^\top\mu-A(\eta)\}.$$

Se $\mu$ estiver no interior do espaço viável de médias e a equação $\nabla A(\eta)=\mu$ tiver solução, então

$$A^*(\mu)=\eta^\top\mu-A(\eta).$$

Por outro lado, a entropia máxima relativa à medida de base $h(x)d\nu(x)$, sob a restrição de momento $\mathbb E_q[T]=\mu$, é

$$
\max_{q:\,\mathbb E_qT=\mu}
\left\{-\int q(x)\log\frac{q(x)}{h(x)}\,d\nu(x)\right\}
=A(\eta)-\eta^\top\mu=-A^*(\mu).
$$

Se $h$ for normalizada e definir a densidade de uma distribuição-base $m$, esse objetivo é $-D_{\mathrm{KL}}(q\|m)$; se $h$ não for normalizada, é melhor interpretá-lo como entropia relativa a uma medida de base.

Este é o ponto exato de encontro entre MaxEnt e famílias exponenciais: as restrições especificam $\mu$, os multiplicadores de Lagrange tornam-se $\eta$, e $A$ traduz entre os dois sistemas de coordenadas. A conexão é profunda, mas não implica que toda subfamília escolhida arbitrariamente resolva todo problema MaxEnt.

### Lendo a forma canônica em distribuições discretas

Uma tabela é menos útil que uma operação repetível: **expanda o logaritmo da probabilidade e agrupe os coeficientes das funções da observação**.

#### Bernoulli: o logit surge da álgebra

Para $X\in\{0,1\}$,

$$p(x\mid p)=p^x(1-p)^{1-x}.$$

Tomando logaritmos,

$$
\begin{aligned}
\log p(x\mid p)&=x\log p+(1-x)\log(1-p)\\
&=x\log\frac{p}{1-p}+\log(1-p).
\end{aligned}
$$

Introduza o parâmetro natural $\eta=\log\frac{p}{1-p}$. Como $p=e^\eta/(1+e^\eta)$, temos $\log(1-p)=-\log(1+e^\eta)$. Assim,

$$\boxed{p(x\mid\eta)=\exp\bigl(\eta x-\log(1+e^\eta)\bigr)}.$$

Portanto, $T(x)=x$, $A(\eta)=\log(1+e^\eta)$, e

$$A'(\eta)=\sigma(\eta)=p,\qquad A''(\eta)=p(1-p).$$

A função logística não foi acrescentada de fora: ela é a aplicação do parâmetro natural de Bernoulli para o parâmetro de média.

#### Categóricas: softmax e redundância dos logits

Seja $X\in\{1,\ldots,K\}$, com probabilidades de classe $\pi_1,\ldots,\pi_K$. Use a classe $K$ como referência e defina

$$T_j(x)=\mathbf1\{x=j\},\qquad \eta_j=\log\frac{\pi_j}{\pi_K},\quad j=1,\ldots,K-1.$$

Então

$$A(\eta)=\log\left(1+\sum_{j=1}^{K-1}e^{\eta_j}\right),$$

$$p(X=j\mid\eta)=\frac{e^{\eta_j}}{1+\sum_{r=1}^{K-1}e^{\eta_r}},\quad j<K,$$

$$p(X=K\mid\eta)=\frac1{1+\sum_{r=1}^{K-1}e^{\eta_r}}.$$

Essa é uma parametrização mínima. A softmax usual com $K$ logits usa a forma sobrecompleta

$$p(X=k\mid z)=\frac{e^{z_k}}{\sum_re^{z_r}},$$

pois $z$ e $z+c\mathbf1$ representam a mesma distribuição. O gradiente de `logsumexp` é o vetor de probabilidades, e sua Hessiana é a matriz de covariância da variável one-hot.

#### Poisson: a medida-base guarda o fatorial

Para $X\in\{0,1,2,\ldots\}$,

$$p(x\mid\lambda)=e^{-\lambda}\frac{\lambda^x}{x!},$$

com log-probabilidade $\log p(x\mid\lambda)=x\log\lambda-\lambda-\log x!$. Portanto,

$$T(x)=x,\quad \eta=\log\lambda,\quad h(x)=\frac1{x!},\quad A(\eta)=e^\eta.$$

Consequentemente, $A'(\eta)=A''(\eta)=e^\eta=\lambda$. A igualdade entre média e variância da Poisson fica visível nas duas primeiras derivadas de $A$. O parâmetro natural $\eta=\log\lambda$ também explica a ligação log usual na regressão de Poisson: o preditor linear pode percorrer todos os reais, enquanto a intensidade $\lambda=e^\eta$ permanece positiva.

Há uma afirmação exagerada que se deve evitar. A MaxEnt comum nos inteiros não negativos, com apenas a restrição $\mathbb E[X]=\lambda$ e medida de contagem como base, produz uma distribuição **geométrica**, não Poisson. A Poisson exige a base relativa $h(x)=1/x!$. Portanto, a estatística $T(x)=x$ sozinha não determina a família: suporte e medida-base importam tanto quanto a restrição de momento.

![](assets/information-theory-for-ml/en/module-08/M8_exp_family_discrete_EN.png)

A lei binomial é a distribuição de uma soma de $n$ variáveis Bernoulli independentes:

$$p(x)=\binom nx\exp\bigl(\eta x-n\log(1+e^\eta)\bigr).$$

O fator combinatório $\binom nx$ passa para $h(x)$, enquanto o parâmetro natural continua sendo o logit de sucesso. A lei multinomial funciona de maneira semelhante, com o vetor de contagens de classes como estatística suficiente.

### Famílias contínuas: o suporte altera o domínio natural

Num modelo contínuo, não se deve perder o suporte de vista. Ele aparece na medida-base ou num indicador dentro de $h(x)$ e determina para quais valores de $\eta$ a integral normalizadora é finita.

#### Distribuição exponencial

Para taxa $\lambda>0$,

$$p(x\mid\lambda)=\lambda e^{-\lambda x}\mathbf1\{x\ge0\}.$$

Defina $T(x)=x$, $\eta=-\lambda<0$ e $h(x)=\mathbf1\{x\ge0\}$. Então $A(\eta)=-\log(-\eta)$, para $\eta<0$, e

$$A'(\eta)=-\frac1\eta=\frac1\lambda,\qquad A''(\eta)=\frac1{\eta^2}=\frac1{\lambda^2}.$$

O espaço de parâmetros naturais não é todo $\mathbb R$: para $\eta\ge0$, a integral em $[0,\infty)$ diverge. É um exemplo simples de que o domínio $A(\eta)<\infty$ faz parte do modelo, não é um apêndice.

#### Distribuição Gamma

Usando forma $\alpha>0$ e taxa $\beta>0$,

$$p(x\mid\alpha,\beta)=\frac{\beta^\alpha}{\Gamma(\alpha)}x^{\alpha-1}e^{-\beta x}\mathbf1\{x>0\}.$$

Agrupando as funções de $x$,

$$T(x)=\begin{pmatrix}\log x\\x\end{pmatrix},\qquad
\eta=\begin{pmatrix}\alpha-1\\-\beta\end{pmatrix}.$$

Com $h(x)=\mathbf1\{x>0\}$,

$$A(\eta)=\log\Gamma(\eta_1+1)-(\eta_1+1)\log(-\eta_2),$$

onde $\eta_1>-1$ e $\eta_2<0$. O gradiente devolve mais que a média usual:

$$\frac{\partial A}{\partial\eta_1}=\mathbb E[\log X]=\psi(\alpha)-\log\beta,$$

$$\frac{\partial A}{\partial\eta_2}=\mathbb E[X]=\frac\alpha\beta,$$

em que $\psi$ é a função digama. A exponencial é a fatia unidimensional da família Gamma com $\alpha=1$.

Este exemplo é importante para o aprendizado: “correspondência de momentos” numa família exponencial significa igualar esperanças de **estatísticas suficientes**. Uma dessas estatísticas pode ser $\log X$, não uma potência usual de $X$.

#### Família Gaussiana com média e variância desconhecidas

Expandindo o quadrado na log-densidade,

$$
\begin{aligned}
\log p(x\mid\mu,\sigma^2)
&=-\frac12\log(2\pi\sigma^2)-\frac{(x-\mu)^2}{2\sigma^2}\\
&=\frac\mu{\sigma^2}x-\frac1{2\sigma^2}x^2-\left(\frac{\mu^2}{2\sigma^2}+\frac12\log(2\pi\sigma^2)\right).
\end{aligned}
$$

Podemos escolher $T(x)=\begin{pmatrix}x\\x^2\end{pmatrix}$, $\eta_1=\mu/\sigma^2$, $\eta_2=-1/(2\sigma^2)<0$, e

$$A(\eta)=-\frac{\eta_1^2}{4\eta_2}+\frac12\log\left(-\frac\pi{\eta_2}\right).$$

Suas derivadas são

$$\frac{\partial A}{\partial\eta_1}=\mu,\qquad
\frac{\partial A}{\partial\eta_2}=\mu^2+\sigma^2=\mathbb E[X^2].$$

Logo, as coordenadas de média são os primeiros e segundos momentos, não $\mu$ e $\sigma^2$ diretamente. Recupera-se a variância por $\sigma^2=\mathbb E[X^2]-\mathbb E[X]^2$. Se a variância for fixada de antemão, o modelo vira uma fatia exponencial unidimensional com estatística suficiente $T(x)=x$.

#### Distribuições Beta e Dirichlet

Para $0<x<1$,

$$p(x\mid\alpha,\beta)=\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)}.$$

Seus componentes canônicos são

$$T(x)=\begin{pmatrix}\log x\\log(1-x)\end{pmatrix},\quad
\eta=\begin{pmatrix}\alpha-1\\beta-1\end{pmatrix},$$

$$A(\eta)=\log B(\eta_1+1,\eta_2+1),\quad \eta_1,\eta_2>-1.$$

As coordenadas de média são

$$\mathbb E[\log X]=\psi(\alpha)-\psi(\alpha+\beta),$$

$$\mathbb E[\log(1-X)]=\psi(\beta)-\psi(\alpha+\beta).$$

A média usual $\alpha/(\alpha+\beta)$ é importante para interpretação, mas as esperanças das estatísticas logarítmicas são as quantidades igualadas quando os dois parâmetros são estimados na forma canônica. A distribuição Dirichlet estende a mesma construção a um simplex: $T_k(x)=\log x_k$ e $\eta_k=\alpha_k-1$. Por isso, modelos Beta e Dirichlet aparecem naturalmente quando o objeto aleatório é uma probabilidade, proporção ou vetor de probabilidades.

![](assets/information-theory-for-ml/en/module-08/M8_exp_family_continuous_EN.png)

#### Como essas famílias se tornam distribuições de saída em ML

Para praticar, ajuda traduzir a forma canônica para a linguagem de uma cabeça de modelo. Para uma observação, a log-verossimilhança negativa de qualquer família na forma canônica é

$$-\log p(y\mid\eta)=A(\eta)-\eta^\top T(y)-\log h(y),$$

com gradiente em relação ao parâmetro natural

$$\nabla_\eta[-\log p(y\mid\eta)]=\mathbb E_\eta[T(Y)]-T(y).$$

Mais uma vez, o modelo compara as médias previstas das estatísticas suficientes ao que ocorreu nos dados. A distribuição escolhida determina quais estatísticas e restrições estão por trás dessa fórmula comum.

| Tipo de alvo | Distribuição comum | Saída conveniente da rede | Perda típica |
|---|---|---|---|
| rótulo binário | Bernoulli | logit natural $\eta$ | entropia cruzada binária |
| classe ou próximo token | categórica | logits $z_k$ | entropia cruzada multiclasse |
| alvo real | Gaussiana | média e, às vezes, variância | MSE com variância fixa ou NLL Gaussiana |
| contagem de eventos | Poisson | $\log\lambda$ | NLL de Poisson |
| quantidade positiva | Gamma | forma e taxa, ou média e variância | NLL Gamma |
| proporção em $(0,1)$ | Beta | $\alpha,\beta$ positivos | NLL Beta |
| vetor aleatório de probabilidades | Dirichlet | concentrações $\alpha_k$ | NLL Dirichlet ou objetivo especializado |

A tabela não determina uma única parametrização. A rede pode emitir diretamente um parâmetro natural, transformar uma saída irrestrita usando `softplus` ou usar coordenadas interpretáveis como média e variância. O requisito essencial é que a transformação produza valores no espaço paramétrico legal e que a perda corresponda à hipótese probabilística que realmente pretendemos assumir.

Não é necessário decorar as funções normalizadoras. A habilidade reutilizável é expandir a log-densidade, identificar o suporte, encontrar as funções $T(x)$, reunir seus coeficientes em $\eta$ e verificar em que domínio a integral normalizadora é finita.

### Amostras i.i.d. e estatísticas suficientes

Para observações independentes $x_{1:n}$,

$$
\begin{aligned}
p(x_{1:n}\mid\eta)
&=\prod_{i=1}^nh(x_i)\exp\bigl(\eta^\top T(x_i)-A(\eta)\bigr)\\
&=\left[\prod_{i=1}^nh(x_i)\right]\exp\left(\eta^\top\sum_{i=1}^nT(x_i)-nA(\eta)\right).
\end{aligned}
$$

Toda a dependência do parâmetro passa por

$$\boxed{T_n=\sum_{i=1}^nT(X_i)}.$$

Pelo teorema da fatoração, $T_n$ é suficiente. A compressão concreta depende da família:

- Bernoulli: número de uns, $\sum_iX_i$.
- Categórica: vetor das contagens por classe.
- Poisson: contagem total, $\sum_iX_i$.
- Gaussiana com $\mu$ e $\sigma^2$ desconhecidos: $(\sum_iX_i,\sum_iX_i^2)$.
- Gamma com forma e taxa desconhecidas: $(\sum_i\log X_i,\sum_iX_i)$.
- Beta com $\alpha$ e $\beta$ desconhecidos: $(\sum_i\log X_i,\sum_i\log(1-X_i))$.

![](assets/information-theory-for-ml/en/module-08/M8_sufficient_statistics_EN.png)

Suficiência tem um significado preciso: condicionada a $T_n$, a distribuição da amostra original não depende de $\eta$. Depois de calcular a estatística, as observações brutas não contêm informação adicional sobre o parâmetro **dentro do modelo assumido**.

A frase final importa. Ordem, valores atípicos, multimodalidade ou dependência sistemática podem ser irrelevantes para estimar um parâmetro dentro da família e, ainda assim, constituir exatamente a evidência de que a hipótese i.i.d. está mal especificada. Uma estatística suficiente comprime dados em relação a uma pergunta inferencial definida; não é uma representação universalmente sem perda do conjunto de dados.

### Máxima verossimilhança como correspondência das estatísticas médias

A log-verossimilhança média é

$$\frac1n\log p(x_{1:n}\mid\eta)=\eta^\top\overline T-A(\eta)+\frac1n\sum_i\log h(x_i),$$

onde $\overline T=\frac1n\sum_iT(x_i)$. A menos de um termo independente de $\eta$, a log-verossimilhança negativa média é $\mathcal L_n(\eta)=A(\eta)-\eta^\top\overline T$. Seu gradiente é

$$\boxed{\nabla\mathcal L_n(\eta)=\mathbb E_\eta[T(X)]-\overline T},$$

e sua Hessiana é $\nabla^2\mathcal L_n(\eta)=\operatorname{Cov}_\eta(T(X))\succeq0$.

Se a família for mínima e existir uma estimativa de máxima verossimilhança finita e interior, então

$$\boxed{\mathbb E_{\widehat\eta}[T(X)]=\overline T}.$$

Esse é o alcance exato da correspondência de momentos. Aqui, “momentos” significa esperanças das estatísticas suficientes:

- Bernoulli: $\widehat p=\overline x$;
- Poisson: $\widehat\lambda=\overline x$;
- categórica: probabilidades iguais às frequências de classe;
- família Gaussiana completa: correspondência dos primeiros e segundos momentos empíricos;
- Beta e Gamma: estimativas igualam médias que envolvem logaritmos e geralmente são obtidas numericamente.

#### Quando não existe solução finita

A forma convexa não garante que o ótimo esteja num ponto finito do espaço dos parâmetros naturais.

- Se toda observação Bernoulli for igual a um, a MLE tem $\widehat p=1$, enquanto $\widehat\eta\to+\infty$.
- Se uma classe não aparecer numa amostra categórica, sua probabilidade estimada fica na fronteira e os log-odds mínimos correspondentes tendem a $-\infty$.
- Com separabilidade linear, a regressão logística condicional sem regularização pode não ter MLE finita.
- A regularização altera a condição de estacionariedade; a correspondência exata entre momentos empíricos e do modelo passa a ser deslocada pelo gradiente da penalidade.
- Numa **família exponencial curvada**, em que $\eta$ está restrito a uma variedade não linear de dimensão menor, nem todas as coordenadas de $T$ precisam ser igualadas de forma independente.

Esses casos não refutam a geometria. Eles distinguem a existência de uma distribuição de probabilidade, a existência de um parâmetro natural finito e a existência de uma MLE interior.

### O teorema de Pitman–Koopman–Darmois

Até aqui, partimos da forma exponencial e obtivemos uma estatística suficiente. Sob condições usuais de regularidade, o teorema de Pitman–Koopman–Darmois percorre o caminho inverso:

> Para uma família i.i.d. regular, dominada e com suporte comum independente do parâmetro, a existência de uma estatística suficiente cuja dimensão permanece limitada à medida que $n$ cresce restringe fortemente o modelo e conduz a uma forma exponencial de dimensão finita.

Esse é um teorema estrutural, não uma receita de seleção de modelos. Suas hipóteses fazem trabalho real. Por exemplo, $X_i\sim\operatorname{Uniform}(0,\theta)$ possui a estatística suficiente unidimensional $\max_iX_i$, mas seu suporte $[0,\theta]$ depende do parâmetro. Portanto, o teorema PKD padrão não se aplica.

Outros casos não regulares — suporte dependente do parâmetro, degenerescência, certas situações discretas ou falhas de suavidade — também exigem formulação mais cuidadosa. A lição correta não é que “qualquer estatística suficiente prova que a família é exponencial”, mas que, num problema i.i.d. regular, **comprimir amostras de todos os tamanhos em um número fixo de coordenadas é uma propriedade excepcionalmente forte**.

### Três conexões, não um único teorema

![](assets/information-theory-for-ml/en/module-08/M8_cascade_EN.png)

Podemos agora reunir o quadro sem confundir afirmações distintas:

1. **MaxEnt / projeção informacional.** Otimizar sobre todas as distribuições sob restrições nas médias de $T(X)$ produz uma inclinação exponencial da distribuição-base.
2. **Família exponencial.** Uma classe paramétrica é especificada de antemão como $h(x)e^{\eta^\top T(x)-A(\eta)}$; $A$ leva parâmetros naturais a médias e determina a geometria KL da classe.
3. **Suficiência / PKD.** Numa amostra i.i.d., $\sum_iT(X_i)$ é suficiente; sob regularidade, a existência de uma estatística suficiente de dimensão fixa está intimamente ligada à forma exponencial.

A mesma estatística $T(x)$ realmente ocupa o centro das três histórias. Por isso, a conexão é tão produtiva em ML: unifica cabeças probabilísticas de saída, perdas convexas, correspondência de estatísticas e resumos compactos dos dados para estimação de parâmetros.

Os limites também importam. MaxEnt não prova PKD; PKD não afirma que toda distribuição conveniente para ML foi escolhida por máxima entropia; e uma cabeça de saída de família exponencial não torna a rede profunda inteira uma família exponencial em seus pesos.

A habilidade reutilizável depois desta seção é simples:

> **Não decore a família exponencial como uma lista de distribuições. Aprenda a ler uma log-densidade: suporte e base, estatísticas suficientes, parâmetros naturais, função log-partição e o domínio em que ela é finita.**

## 8.12. Conclusão

Começamos num cenário em que algumas médias conhecidas não bastavam para recuperar uma distribuição. MaxEnt não forneceu fatos ausentes nem adivinhou uma verdade oculta. Fez algo mais modesto e útil: entre as distribuições realmente compatíveis com as restrições, selecionou aquela mais próxima de uma referência.

A construção central do módulo é

$$\boxed{q^*(x)\propto m(x)e^{s(x)}}.$$

O significado dos dois componentes mudou entre as seções:

| Problema | Referência $m$ | Inclinação $s$ |
|---|---|---|
| MaxEnt com momentos | medida-base ou referência uniforme | $\lambda^\top f(x)$ |
| softmax | referência uniforme entre escolhas | $z_i/\tau$ |
| modelo baseado em energia | medida-base | $-E_\theta(x)$ |
| política regularizada por KL | $\pi_{\mathrm{ref}}$ | $r(x,y)/\beta$ |

Esta tabela explica a unidade do módulo melhor do que qualquer slogan. Restrições, pontuações, energias e recompensas entram de forma aditiva na **log-probabilidade**; a exponenciação redistribui massa multiplicativamente; a função de partição concilia preferências locais numa única distribuição.

A álgebra compartilhada não apaga as diferenças entre os problemas. Em MaxEnt, otimizamos sobre distribuições sob momentos especificados. Num EBM, a energia pode ser uma rede neural arbitrária, sem sistema explícito de restrições físicas. Em DPO, a forma analítica de Gibbs entra na derivação da perda, enquanto uma política real continua limitada pela parametrização e pelos dados. KL mantém uma distribuição perto de uma referência, mas não verifica se a recompensa é verdadeira.

Esse é o equilíbrio necessário para os próximos módulos: enxergar a construção comum com clareza suficiente para transferir a intuição, mantendo as condições que impedem que essa transferência vire apenas metáfora.

O Módulo 9 muda o objeto da otimização. Em vez de perguntar “qual distribuição devemos escolher?”, perguntamos “qual representação devemos preservar?”. Information Bottleneck, taxa-distorção e autoencoders variacionais voltam a transformar aprendizado numa troca — desta vez entre informação retida e custo de representá-la.

## Fontes principais

1. E. T. Jaynes, [*Information Theory and Statistical Mechanics*](https://doi.org/10.1103/PhysRev.106.620), 1957, e [Parte II](https://doi.org/10.1103/PhysRev.108.171), *Physical Review* 108, 171.
2. A. Berger, S. Della Pietra e V. Della Pietra, [*A Maximum Entropy Approach to Natural Language Processing*](https://aclanthology.org/J96-1002/), 1996.
3. J. Lafferty, A. McCallum e F. Pereira, [*Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data*](https://repository.upenn.edu/entities/publication/c9aea099-b5c8-4fdd-901c-15b6f889e4a7), ICML 2001.
4. M. Wainwright e M. Jordan, [*Graphical Models, Exponential Families, and Variational Inference*](https://doi.org/10.1561/2200000001), 2008.
5. Y. LeCun et al., [*A Tutorial on Energy-Based Learning*](http://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006.
6. Y. Song et al., [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456), 2021.
7. J. Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017.
8. R. Rafailov et al., [*Direct Preference Optimization: Your Language Model Is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290), 2023.
9. L. Gao, J. Schulman e J. Hilton, [*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760), 2022.
10. Y. Polyanskiy e Y. Wu, [*Information Theory: From Coding to Learning*](https://www.cambridge.org/highereducation/books/information-theory/CFF2F02ED54398148B7D8AA26E55B2BC), 2025, seções sobre famílias exponenciais e projeção informacional.
11. L. D. Brown, [*Fundamentals of Statistical Exponential Families*](https://projecteuclid.org/ebooks/institute-of-mathematical-statistics-lecture-notes-monograph-series/Fundamentals-of-statistical-exponential-families-with-applications-in-statistical-decision/toc/10.1214/lnms/1215466757), 1986.
