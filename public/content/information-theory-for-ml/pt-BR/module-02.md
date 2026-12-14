# Módulo 2. Entropia

> **Como ler este módulo.** O percurso principal abrange as seções 2.1–2.4. Provas curtas das propriedades básicas fazem parte do núcleo: revelam o mecanismo e serão usadas adiante. Dois trechos são marcados como aprofundamentos matemáticos — a derivação da taxa de entropia e a derivada da entropia em relação à temperatura. Podem ficar para uma segunda leitura. A observação de engenharia sobre decodificação especulativa também é opcional.

## 2.1. Entropia: a conta média da incerteza

Considere dois classificadores que escolhem a mesma classe. O primeiro retorna

$$q_A=(0.97,0.01,0.01,0.01),$$

enquanto o segundo retorna

$$q_B=(0.40,0.30,0.20,0.10).$$

As decisões `argmax` são indistinguíveis: a classe 1 vence nos dois casos. As distribuições, porém, não são iguais. A primeira concentra quase toda a massa de probabilidade num único ponto; a segunda mantém várias alternativas plausíveis. A entropia detecta exatamente essa diferença:

$$H(q_A)\approx0.242\ \text{bits},\qquad H(q_B)\approx1.846\ \text{bits}.$$

Esta é a primeira interpretação da entropia em ML: ela vai além do vencedor e mede o **formato da distribuição inteira**.

O Módulo 1 explicou por que a surpresa de um resultado deve ser logarítmica. Agora damos o passo seguinte. Seja $X$ uma variável aleatória discreta com distribuição $P$ e probabilidades $p(x)$. Salvo indicação em contrário, os alfabetos deste módulo são finitos, os logaritmos usam base 2 e a informação é medida em bits.

A surpresa, ou informação própria, de um resultado específico $x$ é

$$i_P(x)=-\log_2p(x).$$

A **entropia de Shannon** é a surpresa esperada:

$$H_P(X)=\mathbb E_{X\sim P}[i_P(X)]=-\sum_{x\in\mathcal X}p(x)\log_2p(x).$$

A convenção $0\log0:=0$ é definida por continuidade, pois $u\log u\to0$ quando $u\to0^+$.

Uma forma simples de interpretar a fórmula é imaginar que a fonte cobra uma conta por cada resultado observado: $-\log_2p(x)$ bits. Um resultado raro custa caro, mas ocorre raramente; um resultado comum custa pouco, mas aparece muitas vezes. Entropia é a **conta média antes de conhecermos o resultado**.

Outra escala pode ser útil. A quantidade

$$N_{efetivo}=2^{H(P)}$$

indica quantos resultados igualmente prováveis corresponderiam à mesma entropia. Para uma distribuição geral, é uma quantidade efetiva: não precisa ser inteira e não é o tamanho literal do suporte. Por exemplo, entropia de 3 bits corresponde à incerteza de oito escolhas equiprováveis.

### Propriedade 1. Da certeza à distribuição uniforme

Para uma distribuição sobre $n$ resultados possíveis,

$$0\le H(X)\le\log_2n.$$

O limite inferior é atingido quando o resultado está praticamente determinado. O superior, quando os $n$ resultados são equiprováveis. Assim, a entropia coloca a certeza e a simetria completa entre alternativas em extremos opostos da escala.

*Não negatividade.* Para cada resultado com $p(x)>0$,

$$-\log_2p(x)\ge0.$$

Logo, cada parcela não nula da esperança é não negativa. A igualdade $H(X)=0$ só é possível quando um resultado tem probabilidade 1. $\blacksquare$

*Máximo.* Probabilidades nulas exigem um pequeno cuidado. Seja o suporte positivo

$$\mathcal S=\{x:p(x)>0\},\qquad m=|\mathcal S|\le n.$$

Para o logaritmo côncavo, a desigualdade de Jensen diz que

$$\sum_xw_x\log_2a_x\le\log_2\!\left(\sum_xw_xa_x\right).$$

Portanto,

$$
\begin{aligned}
H(X)&=\sum_{x\in\mathcal S}p(x)\log_2\frac1{p(x)}\\
&\le\log_2\!\left(\sum_{x\in\mathcal S}p(x)\frac1{p(x)}\right)=\log_2m\le\log_2n.
\end{aligned}
$$

A primeira desigualdade vira igualdade somente quando $p(x)$ é constante no suporte. Para alcançar $\log_2n$, também é preciso que todos os $n$ resultados pertençam ao suporte. Portanto, a distribuição uniforme no alfabeto completo é o único maximizador. $\blacksquare$

![](assets/information-theory-for-ml/en/module-02/M2_simplex_EN.png)

Este é o **princípio da máxima entropia em sua forma mais simples**: quando só conhecemos o conjunto de resultados possíveis, a distribuição uniforme não introduz preferências sem fundamento entre eles. No Módulo 8, acrescentaremos restrições de momentos e veremos como o mesmo princípio produz distribuições exponenciais não uniformes e a softmax.

Os limites também são um teste útil de engenharia. Se um código que recebe uma distribuição sobre um vocabulário de tamanho $n$ retorna entropia negativa ou acima de $\log_2n$, não se trata de uma interpretação sutil: o cálculo está errado.

### Propriedade 2. Concavidade: esquecer o componente da mistura aumenta a incerteza

Suponha que temos duas distribuições $p$ e $q$. Antes de gerar uma observação, escolhemos a primeira com probabilidade $\lambda$ e a segunda com probabilidade $1-\lambda$. Se depois esquecermos qual componente foi escolhido, a distribuição observada é a mistura

$$r=\lambda p+(1-\lambda)q.$$

A entropia satisfaz

$$H(r)\ge\lambda H(p)+(1-\lambda)H(q).$$

Perder a informação sobre **qual componente gerou o exemplo** não pode reduzir a incerteza média. Esse resultado reaparecerá em misturas, modelos de variáveis latentes, ensembles e informação mútua.

*Prova.* A função

$$\varphi(u)=-u\log_2u$$

para $u>0$ tem

$$\varphi''(u)=-\frac1{u\ln2}<0.$$

Com a extensão contínua $\varphi(0)=0$, ela é estritamente côncava em $[0,1]$. Como $H(p)=\sum_i\varphi(p_i)$, a entropia é côncava no simplex de probabilidades. Para $0<\lambda<1$, há igualdade somente quando $p=q$. $\blacksquare$

É fácil afirmar um pouco mais do que a desigualdade permite. A entropia da mistura não é menor do que a **entropia média** dos componentes, mas não precisa superar cada componente. Misturar uma distribuição uniforme com uma massa pontual ainda produz uma distribuição menos entrópica do que o componente uniforme.

## 2.2. Regra da cadeia: dividir a conta entre tokens

Uma sequência pode receber uma única conta pelo resultado inteiro, ou a conta pode ser paga em etapas. A regra da cadeia diz que, com o condicionamento correto, o total não muda.

Sejam $X$ e $Y$ variáveis com distribuição conjunta $p(x,y)$. A **entropia conjunta** é

$$H(X,Y)=-\sum_{x,y}p(x,y)\log_2p(x,y).$$

A **entropia condicional** de $Y$ depois de observar $X$ é

$$H(Y\mid X)=\sum_{x:p(x)>0}p(x)H(Y\mid X=x)=-\sum_{x,y}p(x,y)\log_2p(y\mid x).$$

A palavra-chave é **média**. $H(Y\mid X)$ calcula a incerteza residual média sobre os valores possíveis de $X$. Não é o mesmo objeto que $H(Y\mid X=x_0)$ para um evento específico. Para valores de $x$ com $p(x)=0$, a distribuição condicional pode ser definida arbitrariamente, pois recebe peso zero.

### A regra da cadeia

$$H(X,Y)=H(X)+H(Y\mid X).$$

Leia a equação antes da prova. Em média, pagamos $H(X)$ bits para conhecer $X$. Depois de conhecido $X$, restam em média $H(Y\mid X)$ bits para $Y$. Juntos, formam exatamente a mesma conta de descrever diretamente o par $(X,Y)$.

*Prova.* No suporte positivo,

$$p(x,y)=p(x)p(y\mid x).$$

O logaritmo transforma o produto em soma:

$$
\begin{aligned}
H(X,Y)&=-\sum_{x,y}p(x,y)\log_2\bigl(p(x)p(y\mid x)\bigr)\\
&=-\sum_{x,y}p(x,y)\log_2p(x)-\sum_{x,y}p(x,y)\log_2p(y\mid x)\\
&=H(X)+H(Y\mid X).\qquad\blacksquare
\end{aligned}
$$

A ordem pode ser invertida:

$$H(X,Y)=H(Y)+H(X\mid Y).$$

![](assets/information-theory-for-ml/en/module-02/M2_chain_rule_EN.png)

Aplicando a regra indutivamente a uma sequência,

$$H(X_1,\ldots,X_n)=\sum_{i=1}^nH(X_i\mid X_1,\ldots,X_{i-1})=\sum_{i=1}^nH(X_i\mid X_{<i}).$$

Uma forma memorável de dizer isso é: **a regra da cadeia é a contabilidade da autorregressão**. A incerteza conjunta de uma sequência se decompõe na incerteza residual de cada próximo elemento depois de conhecido o prefixo. Se `q` quase sempre é seguido de `u`, o contexto torna o segundo caractere barato. Se a continuação é realmente aberta, a conta continua alta.

### Fonte e modelo: uma fatoração, duas contas diferentes

A frase “a regra da cadeia descreve literalmente o que um modelo de linguagem faz” está quase certa, mas exige uma distinção crucial.

Suponha que os dados sejam gerados por uma distribuição $P$:

$$p(x_{1:n})=\prod_{i=1}^np(x_i\mid x_{<i}).$$

Então a regra da cadeia decompõe a **entropia da própria fonte**:

$$H_P(X_{1:n})=\sum_{i=1}^nH_P(X_i\mid X_{<i}).$$

Um modelo autorregressivo define sua própria distribuição $Q_\theta$:

$$q_\theta(x_{1:n})=\prod_{i=1}^nq_\theta(x_i\mid x_{<i}).$$

Para uma sequência observada, a conta do modelo também se decompõe token a token:

$$-\log_2q_\theta(x_{1:n})=\sum_{i=1}^n-\log_2q_\theta(x_i\mid x_{<i}).$$

Depois de calcular a média sobre dados de $P$, porém, não obtemos automaticamente $H(P)$. Obtemos a **entropia cruzada da fonte em relação ao modelo**:

$$H(P,Q_\theta)=\mathbb E_{X\sim P}[-\log_2q_\theta(X)].$$

As duas quantidades coincidem somente quando as condicionais do modelo são iguais às condicionais da fonte, quase certamente sob $P$. O Módulo 3 mostrará a diferença numa linha:

$$H(P,Q)=H(P)+D_{\mathrm{KL}}(P\|Q).$$

Por enquanto, guarde esta interpretação: a regra da cadeia realmente explica por que a perda de um modelo de linguagem soma os tokens. Ela não diz que toda perda assim já é a entropia intrínseca da fonte.

### O condicionamento reduz a entropia — mas somente em média

Em média, o contexto ajuda:

$$H(Y\mid X)\le H(Y),$$

com igualdade se, e somente se, $X$ e $Y$ forem independentes.

*Prova.* A distribuição marginal de $Y$ é uma mistura de distribuições condicionais:

$$p_Y=\sum_xp(x)p_{Y\mid X=x}.$$

Pela concavidade da entropia,

$$H(Y)=H\!\left(\sum_xp(x)p_{Y\mid X=x}\right)\ge\sum_xp(x)H(Y\mid X=x)=H(Y\mid X).$$

A concavidade estrita implica que só há igualdade quando todas as condicionais com peso positivo são idênticas a $p_Y$, o que equivale à independência. $\blacksquare$

A subaditividade decorre imediatamente:

$$H(X,Y)\le H(X)+H(Y),$$

com igualdade exatamente quando há independência.

O limite desta afirmação é compacto, mas importante. Para um valor particular $x_0$, pode ocorrer

$$H(Y\mid X=x_0)>H(Y).$$

Uma observação específica pode revelar um regime mais ambíguo, embora observar $X$ reduza a incerteza em média. O Exercício 3 constrói um exemplo assim sem truques.

## 2.3. Da moeda à linguagem: taxa de entropia

### Uma moeda como laboratório

Para uma moeda com probabilidade $p$ de dar cara, a entropia é

$$h_2(p)=-p\log_2p-(1-p)\log_2(1-p).$$

A letra minúscula $h_2$ é a notação usual da função de entropia binária e também ajuda a distingui-la da entropia de Rényi de ordem 2, frequentemente denotada $H_2$.

![](assets/information-theory-for-ml/en/module-02/M2_binary_entropy_EN.png)

O gráfico conta a história toda. Se $p=0$ ou $p=1$, o próximo lançamento já é conhecido e a entropia é zero. Se $p=1/2$, nenhum resultado é favorecido e a incerteza é máxima, de um bit. O Exercício 1 pede que você verifique as derivadas e a concavidade estrita.

Texto, porém, não é um conjunto de caracteres sorteados independentemente. Se contarmos as frequências dos caracteres e depois embaralharmos uma sequência, preservamos a entropia de caracteres isolados, mas destruímos palavras, sintaxe e assunto. A linguagem precisa, portanto, de uma quantidade que considere a dependência do contexto.

### Resultado principal para uma fonte com memória

Seja $(X_t)_{t\ge1}$ um processo estacionário sobre um alfabeto finito: a distribuição de cada bloco finito é invariante a deslocamentos no tempo. Denotemos por

$$h_n=H(X_n\mid X_1,\ldots,X_{n-1}),\qquad h_1=H(X_1)$$

a incerteza residual do próximo símbolo dado um contexto de comprimento $n-1$. A incerteza média não aumenta com contextos mais longos, e o limite

$$\boxed{h=\lim_{n\to\infty}H(X_n\mid X_1,\ldots,X_{n-1})=\lim_{n\to\infty}\frac1nH(X_1,\ldots,X_n)}$$

existe. Ele é a **taxa de entropia** da fonte.

Esta é a versão precisa de “quantos bits realmente novos o próximo símbolo acrescenta, em média, quando todo o passado está disponível”. A entropia de um símbolo pergunta sobre um caractere sem contexto; a taxa de entropia pergunta pelo resíduo irredutível depois de aproveitar as dependências da fonte.

> **Aprofundamento matemático: por que o limite existe.** Na primeira leitura, você pode seguir diretamente para o experimento de Shannon abaixo.
>
> Pela propriedade de que o condicionamento reduz a entropia e pela estacionariedade,
>
> $$\begin{aligned}h_{n+1}&=H(X_{n+1}\mid X_1,\ldots,X_n)\\&\le H(X_{n+1}\mid X_2,\ldots,X_n)\\&=H(X_n\mid X_1,\ldots,X_{n-1})=h_n.\end{aligned}$$
>
> Assim, $(h_n)$ é não crescente e limitada inferiormente por zero; logo, converge. A regra da cadeia fornece
>
> $$\frac1nH(X_1,\ldots,X_n)=\frac1n\sum_{i=1}^nh_i.$$
>
> As médias de Cesàro de uma sequência convergente têm o mesmo limite da sequência, o que produz as duas expressões da caixa.

A expressão “bits por caractere” agora tem um objeto rigoroso por trás, mas também exige condições: é preciso especificar a fonte, o alfabeto, a hipótese de estacionariedade e as regras de pré-processamento. Sem isso, “a entropia do inglês” parece ter sentido, mas não designa uma constante universal única.

### Shannon pede a uma pessoa que aja como modelo de linguagem

Em seu artigo de 1951, [*Prediction and Entropy of Printed English*](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf), Shannon usou um alfabeto de 27 símbolos: 26 letras mais o espaço. Aproximações sucessivas mostraram como o contexto elimina incerteza:

| Aproximação | bits/símbolo |
|---|---:|
| Fonte uniforme de 27 símbolos, $F_0$ | 4,76 |
| Frequências de caracteres isolados, $F_1$ | 4,03 |
| Frequências condicionais de segunda ordem, $F_2$ | 3,32 |
| Frequências condicionais de terceira ordem, $F_3$ | 3,10 |
| Aproximação por frequências de palavras, $F_{\text{word}}$ | 2,14 |

A parte mais interessante começa quando tabelas curtas de n-gramas deixam de bastar. Uma pessoa recebia o texto anterior e tentava adivinhar o próximo caractere. Se a primeira tentativa falhasse, tentava uma segunda, depois uma terceira, até acertar. A posição do palpite correto transformava conhecimento humano de palavras, gramática, expressões e assunto em restrições quantitativas sobre a entropia condicional.

Com contextos da ordem de cem caracteres anteriores, a tabela final de Shannon produziu aproximadamente **1,3 bit/símbolo como limite superior e 0,6 bit/símbolo como limite inferior**. Sua conclusão foi deliberadamente cautelosa: para o inglês literário comum, efeitos de longo alcance reduzem a entropia a uma ordem de grandeza de um bit por letra.

![](assets/information-theory-for-ml/en/module-02/M2_english_entropy_EN.png)

Por que o experimento ainda impressiona? Uma escolha uniforme entre 27 símbolos custa 4,76 bits. Um preditor humano, usando estrutura de muitas posições anteriores, descobre que boa parte dessa conta é previsível. Sintaxe, expressões fixas e assunto deixam de ser um “significado” abstrato e se tornam restrições estatísticas à continuação.

A força do resultado não exige transformar 1 bit numa constante física. A amostra de Shannon era pequena; posições raras de palpite eram difíceis de estimar; uma pessoa não é um preditor ótimo; textos jornalísticos, científicos e poesia são fontes diferentes. O intervalo 0,6–1,3 é uma estimativa histórica num experimento específico, não um limite inferior para todo arquivo escrito em inglês.

Sob as hipóteses padrão do teorema de codificação de fontes, a taxa de entropia define o limite assintótico da compressão sem perdas. Esse teorema será assunto do Módulo 6. Por ora, observe o objeto do teorema: uma **fonte estocástica especificada**, não a palavra “linguagem” sem um modelo de dados.

### Um modelo de linguagem moderno como compressor

Um LLM autorregressivo executa uma tarefa estreitamente relacionada ao experimento de Shannon: dado um prefixo, atribui probabilidades a continuações possíveis. Se fornecermos essas probabilidades a um codificador aritmético ou de faixa, a NLL do modelo se torna, descontada uma pequena sobrecarga de codificação, um comprimento comprimido alcançável.

Isso oferece uma imagem precisa e útil:

- um modelo melhor num corpus de teste geralmente paga menos bits e funciona como compressor melhor;
- sua entropia cruzada continua sendo um **limite superior** para a entropia da fonte sob a mesma configuração;
- aproximar-se da estimativa histórica de Shannon é interessante, mas números iguais obtidos em corpora, alfabetos e protocolos diferentes não provam nada por si só.

Se $Q$ atribui probabilidade positiva a toda sequência que pode ocorrer sob $P$, então, para todo $n$,

$$H_P(X_{1:n})\le\mathbb E_P[-\log_2q(X_{1:n})].$$

Após dividir por $n$, a taxa de codificação do modelo pode se aproximar da taxa de entropia por cima. A diferença é o custo da incompatibilidade entre modelo e fonte; no próximo módulo, ela receberá o nome de divergência KL.

A desigualdade trata de uma esperança sobre a fonte. Por exemplo, para $P=Q=\operatorname{Bernoulli}(0.9)$, a entropia é cerca de 0,469 bit, enquanto um corpus com um único resultado 1 tem NLL de apenas $-\log_2 0.9\approx0.152$ bit. Esse corpus ocorre com probabilidade 0,9: uma medição pode ficar abaixo da entropia sem violar o teorema.

## 2.4. Como interpretar a entropia num modelo de linguagem

Em ML, a palavra “entropia” é usada para vários números relacionados que respondem a perguntas diferentes. Antes de interpretar um deles, pergunte duas coisas: **qual distribuição aparece dentro do logaritmo e sob qual distribuição a média é calculada?**

| Quantidade | O que é promediado | O que informa |
|---|---|---|
| Entropia preditiva $H(Q_\theta(\cdot\mid c))$ | resultados amostrados do próprio modelo num contexto fixo | quão difusa está agora a distribuição do modelo |
| Entropia cruzada $H(P,Q_\theta)$ ou NLL empírica | observações reais de $P$, avaliadas pelo modelo | quantos bits o modelo paga pelas continuações observadas |
| Entropia ou taxa de entropia $H(P),h(P)$ | resultados da fonte segundo suas próprias probabilidades | quanta incerteza a própria fonte contém |

Muitas conclusões exageradas surgem da passagem silenciosa entre essas linhas.

### Entropia preditiva: quão amplo é o menu do modelo?

Para um contexto fixo $c=x_{<t}$, o modelo retorna uma distribuição $q_\theta(v\mid c)$ sobre o vocabulário $\mathcal V$. Sua entropia é

$$H_\theta(c)=-\sum_{v\in\mathcal V}q_\theta(v\mid c)\log_2q_\theta(v\mid c).$$

Um valor baixo significa que a massa de probabilidade está concentrada em poucos tokens. Um valor alto significa que muitas continuações têm massa não desprezível. A quantidade $2^{H_\theta(c)}$ é um “tamanho efetivo do menu” útil: é literalmente o número de alternativas para uma distribuição uniforme e, numa distribuição geral, o número equivalente em entropia.

É um diagnóstico local útil. Pode revelar um ponto de ramificação abrupta, concentração excessiva, mudança de comportamento após o ajuste fino ou um trecho incomum da sequência. Mas a entropia responde a uma pergunta sobre **concentração**, não sobre verdade factual. Um modelo pode estar confiantemente errado; entropia alta pode refletir multiplicidade real, não confusão. Calibração e separação entre incerteza epistêmica e aleatória exigem estrutura e dados adicionais.

Em particular, não confunda entropia preditiva com NLL de teste. Um modelo pode tornar sua distribuição mais concentrada, reduzir $H(Q_\theta(\cdot\mid c)$ e, ao mesmo tempo, aumentar a perda no token observado, caso a massa tenha sido movida na direção errada.

### Temperatura: um caso em que a direção é exata

Sejam $z_v$ logits fixos e

$$q_T(v)=\frac{\exp(z_v/T)}{\sum_u\exp(z_u/T)},\qquad T>0.$$

Aqui podemos fazer uma afirmação sem ressalvas empíricas: **com logits fixos, aumentar a temperatura não diminui a entropia**. Temperatura baixa amplia as diferenças entre logits e concentra a massa perto dos máximos; temperatura alta os suaviza.

![](assets/information-theory-for-ml/en/module-02/M2_llm_entropy_EN.png)

Se um token é o único com logit máximo, a entropia tende a zero quando $T\to0$. Se $r$ tokens compartilham o máximo, o limite é $\log_2r$. Quando $T\to\infty$, a distribuição tende à uniforme sobre o vocabulário e

$$H(q_T)\to\log_2|\mathcal V|.$$

Assim, quando os logits não são todos iguais, cada entropia-alvo estritamente entre os dois valores-limite determina uma temperatura única.

> **Aprofundamento matemático: derivada em relação à temperatura.** Seja $\beta=1/T$ e, por enquanto, meçamos a entropia em nats. Para $Z(\beta)=\sum_v e^{\beta z_v}$,
>
> $$H(q_T)=\log Z(\beta)-\beta\,\mathbb E_{q_T}[z].$$
>
> Como
>
> $$\frac{d}{d\beta}\mathbb E_{q_T}[z]=\operatorname{Var}_{q_T}(z),$$
>
> obtemos
>
> $$\frac{dH}{d\beta}=-\beta\operatorname{Var}_{q_T}(z),\qquad \frac{d\beta}{dT}=-\frac1{T^2},$$
>
> e, portanto,
>
> $$\frac{d}{dT}H(q_T)=\frac{\operatorname{Var}_{q_T}(z)}{T^3}\ge0.$$
>
> Para entropia em bits, divida o lado direito por $\ln2$.

A monotonicidade se aplica especificamente à escala pura de temperatura com logits fixos. Top-k, top-p, min-p e outros filtros primeiro alteram o suporte ou os pesos relativos e depois renormalizam. São transformações diferentes; não herdam o resultado da temperatura sem uma demonstração separada.

### Pós-treinamento: hipótese útil, não lei universal

A afirmação popular “o ajuste por instruções reduz a entropia” tem uma base empírica plausível: SFT, RLHF ou DPO ensinam o modelo a preferir formatos específicos de resposta. Num conjunto particular de prompts de seguimento de instruções, isso pode concentrar a massa de probabilidade, reduzir a entropia preditiva média e diminuir a diversidade. O modelo fica menos propenso a continuar o prompt como um trecho arbitrário da web e mais propenso a assumir o papel esperado de assistente.

Essa conclusão não decorre do rótulo `instruct`. O pós-treinamento altera os logits de forma dependente do contexto. Pode aumentar a entropia onde o modelo-base estava confiante demais numa continuação indesejável e reduzi-la onde as preferências impõem um formato estreito. Colapso de modos é uma possível falha sob otimização agressiva, não a definição de RLHF.

A pergunta correta de engenharia, portanto, não é “modelos instruct têm entropia menor?”, mas:

> Num conjunto fixo de prompts, com o mesmo tokenizador e antes dos filtros de amostragem, como mudaram as distribuições de tokens após o pós-treinamento?

Isso é um experimento mensurável, não uma disputa entre slogans.

### Observação de engenharia: por que entropia sozinha não basta para decodificação especulativa

Considere duas distribuições sobre tokens `a` e `b`:

$$p=(0.9,0.1),\qquad q_1=(0.9,0.1),\qquad q_2=(0.1,0.9).$$

$q_1$ e $q_2$ têm a mesma entropia. Ainda assim, a primeira coincide com $p$, enquanto a segunda quase inverte sua massa. Para decodificação especulativa exata, essa diferença é decisiva.

Na construção básica de uma etapa da [decodificação especulativa exata](https://proceedings.mlr.press/v202/leviathan23a.html), a probabilidade média de aceitação de um token rascunho é

$$\alpha=\sum_v\min\{p(v),q(v)\}=1-\operatorname{TV}(p,q),$$

onde

$$\operatorname{TV}(p,q)=\frac12\sum_v|p(v)-q(v)|.$$

Para $q_1$, $\alpha=1$; para $q_2$, é somente 0,2, apesar de as entropias serem iguais. A lição vale além deste algoritmo: entropia comprime uma distribuição num único número e descarta a informação sobre **onde está sua massa**. Quando um problema de engenharia depende da concordância entre duas distribuições, é necessária uma medida de distância ou sobreposição, não a entropia isolada de cada uma.

### Entropia cruzada e perplexidade: a conta do modelo sobre os dados

Para uma sequência de teste tokenizada $x_{1:n}$, definimos a perda média com logaritmo de base $b$:

$$\widehat L_b=-\frac1n\sum_{i=1}^n\log_bq_\theta(x_i\mid x_{<i}).$$

Esta é a entropia cruzada empírica, ou NLL média por token sob a normalização escolhida. A perplexidade é

$$\operatorname{PPL}=b^{\widehat L_b}.$$

Se a perda é medida em nats, $\operatorname{PPL}=e^{\widehat L}$; se em bits, $\operatorname{PPL}=2^{\widehat L_2}$. Interpretar perplexidade como “número efetivo de alternativas equiprováveis” é exato para distribuição uniforme e uma escala equivalente útil em geral. Isso não significa que o modelo literalmente escolha entre um número inteiro de candidatos em cada etapa.

A perplexidade depende da tokenização: tokenizadores diferentes dividem o mesmo texto em eventos diferentes. Portanto, é mais seguro comparar PPL no mesmo corpus, com o mesmo tokenizador e protocolo de avaliação. Bits por caractere ou por byte usam uma unidade externa de normalização e facilitam comparações, mas não removem a dependência do modelo, do contexto, do pré-processamento e da composição dos dados.

A mesma distinção importa para leis de escala. Elas descrevem reduções empíricas da **entropia cruzada de teste** nas faixas de escala estudadas. É uma afirmação forte sobre modelos e dados, mas não uma prova de que uma assíntota extrapolada precise igualar uma entropia universal da linguagem.

Neste ponto, vale condensar o módulo numa pergunta. Quando encontrar “entropia” num artigo ou painel de ML, pergunte: **a distribuição do modelo está avaliando a si própria, o modelo está sendo avaliado nos dados ou estamos falando da fonte desconhecida?** As fórmulas se relacionam; as conclusões científicas não são intercambiáveis.

## 2.6. Referências e fontes primárias

1. C. E. Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), 1948 — formulação original de entropia, codificação e canais ruidosos.
2. C. E. Shannon, [*Prediction and Entropy of Printed English*](https://www.princeton.edu/~wbialek/rome/refs/shannon_51.pdf), 1951 — fonte primária dos experimentos de adivinhação do inglês.
3. T. M. Cover e J. A. Thomas, [*Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X), 2.ª ed., 2006 — propriedades da entropia, regra da cadeia e taxa de entropia.
4. D. J. C. MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itprnn/book.pdf), 2003 — tratamento intuitivo voltado a ML.
5. Y. Polyanskiy e Y. Wu, [*Information Theory: From Coding to Learning*](https://www.cambridge.org/highereducation/books/information-theory/CFF2F02ED54398148B7D8AA26E55B2BC), 2025 — tratamento rigoroso moderno.
6. A. Holtzman et al., [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751), 2019 — temperatura, decodificação por truncamento e formato das distribuições de modelos de linguagem.
7. Y. Leviathan, M. Kalman e Y. Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://proceedings.mlr.press/v202/leviathan23a.html), ICML 2023 — decodificação especulativa exata e aceitação de tokens rascunho.
8. G. Delétang et al., [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668), ICLR 2024 — entropia cruzada de modelos de linguagem como custo de codificação.
9. J. Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361), 2020 — leis empíricas de escala para entropia cruzada de teste.
