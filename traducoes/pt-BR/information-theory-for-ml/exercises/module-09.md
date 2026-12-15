# Módulo 9 — Exercícios

## Exercício 1. Distorção taxa de Bernoulli

Seja $X\sim\operatorname{Bernoulli}(p)$, $p\le1/2$, com distorção de Hamming $d(x,\hat x)=\mathbf1\{x\ne\hat x\}$.

1. Prove $I(X;\hat X)\ge h_2(p)-h_2(D)$ para $0\le D\le p$.
2. Construa um canal de teste que atinja a igualdade.
3. Explique por que $R(D)=0$ para $D\ge p$.

**Solução.** Como $H(X\mid\hat X)\le h_2(P[X\ne\hat X])\le h_2(D)$ nesse intervalo, $I(X;\hat X)=H(X)-H(X\mid\hat X)\ge h_2(p)-h_2(D)$. A igualdade é atingida por um canal em que $\hat X\sim\operatorname{Bernoulli}(p-D)$ e $X=\hat X\oplus E$, com $E\sim\operatorname{Bernoulli}(D)$ independente; a marginal resultante de $X$ é Bernoulli$(p)$. Para $D\ge p$, reproduzir sempre zero causa distorção média $p$ e requer taxa nula.

## Exercício 2. Distorção do Information Bottleneck preditivo

Para a cadeia de Markov $Y\to X\to T$, prove

$$I(X;Y)-I(T;Y)=\mathbb E_{X,T}D_{\mathrm{KL}}(P_{Y\mid X}\|P_{Y\mid T}).$$

Mostre que minimizar $I(X;T)-\beta I(T;Y)$ equivale a uma Lagrangiana de taxa-distorção com essa distorção.

**Solução.** Pela propriedade de Markov, $P(Y\mid X,T)=P(Y\mid X)$. Expanda a esperança da KL como $\mathbb E[\log P(Y\mid X)-\log P(Y\mid T)]$; os dois termos são $-H(Y\mid X)$ e $+H(Y\mid T)$, portanto a diferença é $I(X;Y)-I(T;Y)$. Como $I(X;Y)$ é constante em relação ao codificador, minimizar $I(X;T)-\beta I(T;Y)$ equivale a minimizar $I(X;T)+\beta\mathbb E d(X,T)$, com $d(X,T)=D_{KL}(P_{Y\mid X}\|P_{Y\mid T})$.

## Exercício 3. Limites variacionais de VIB

1. Prove $I(T;Y)\ge H(Y)+\mathbb E[\log r_\psi(Y\mid T)]$.
2. Prove $\mathbb E_XD_{\mathrm{KL}}(q(T\mid X)\|r(T))=I(X;T)+D_{\mathrm{KL}}(q(T)\|r(T))$.
3. Explique quando os dois limites ficam justos simultaneamente.

**Solução.** A diferença entre $I(T;Y)$ e o limite inferior é $\mathbb E_TD_{KL}(P(Y\mid T)\|r_\psi(Y\mid T))\ge0$. Para a segunda identidade, escreva $\log[q(t\mid x)/r(t)]=\log[q(t\mid x)/q(t)]+\log[q(t)/r(t)]$ e tome a esperança conjunta. O primeiro termo é $I(X;T)$ e o segundo é $D(q(T)\|r(T))$. Os limites são justos quando o decodificador variacional coincide com a posterior verdadeira e o prior $r(T)$ coincide com a marginal agregada $q(T)$.

## Exercício 4. VAE: a verossimilhança define a distorção

Considere $p_\theta(x\mid z)=\mathcal N(\mu_\theta(z),\sigma^2I)$.

1. Derive a log-verossimilhança negativa e sua relação com o erro quadrático médio.
2. Explique por que alterar $\sigma^2$ muda o peso relativo de distorção e taxa, mesmo com $\beta=1$.
3. Derive $\mathcal R=I(X;Z)+D_{\mathrm{KL}}(q(Z)\|p(Z))$.

**Solução.** Para dimensão $d$, $-\log p_\theta(x\mid z)=\frac d2\log(2\pi\sigma^2)+\frac{\|x-\mu_\theta(z)\|^2}{2\sigma^2}$. Assim, a distorção quadrática é ponderada por $1/(2\sigma^2)$. Mudar a variância altera essa escala em relação ao termo KL da taxa, ainda que o coeficiente externo $\beta$ seja 1. Para a decomposição, expanda $\mathbb E_XD_{KL}(q(Z\mid X)\|p(Z))$, introduza a marginal $q(Z)$ no logaritmo e separe $\log[q(Z\mid X)/q(Z)]$ de $\log[q(Z)/p(Z)]$; as esperanças são MI e mismatch do prior.

## Exercício 5. Quantização: qual problema taxa-distorção está sendo formulado?

Para quantização apenas dos pesos, liste (1) o alfabeto da fonte; (2) tudo que entra na taxa real; (3) três medidas de distorção possíveis; (4) por que o limite gaussiano de erro quadrático médio não pode ser convertido diretamente em um limite para a acurácia posterior.

**Resposta.** A fonte é o conjunto de tensores de pesos do checkpoint, com seus tipos, formatos e distribuição empírica. A taxa real inclui pesos codificados, escalas, metadados, tabelas, alinhamento e cabeçalhos do formato. Distorções possíveis incluem erro quadrático nos pesos, erro de logits ou perda de validação. O limite MSE trata erro de reconstrução sob hipóteses específicas; a acurácia depende da arquitetura, dos dados, das margens de decisão e da propagação do erro, portanto não decorre diretamente desse limite.

## Exercício 6. Python: IB discreto e decomposição da taxa do VAE

Execute `M9_ib_rate_distortion_experiments.py`. O script plota curvas teóricas de taxa-distorção, resolve um problema toy de Information Bottleneck por iterações autoconsistentes e verifica a decomposição exata da taxa VAE entre informação mútua e mismatch do prior. Explique: por que a representação IB é trivial para $\beta$ pequeno; por que $I(T;Y)$ satura antes de $I(X;T)$; e como um prior ruim aumenta a taxa KL sem acrescentar informação sobre a entrada.

**Orientação.** Um gargalo forte penaliza a informação guardada em $T$; quando essa penalidade domina, a solução pode deixar de codificar informação útil. Uma vez preservada a informação relevante para $Y$, codificar mais detalhes de $X$ pode elevar $I(X;T)$ sem aumentar $I(T;Y)$. Um prior incompatível cobra KL adicional mesmo quando essa informação mútua não cresce.

## Bônus. I–MMSE para entrada gaussiana

Para $X\sim\mathcal N(0,1)$, derive a média posterior, $\operatorname{mmse}(\gamma)$ e $I(X;Y_\gamma)$. Verifique a identidade e explique por que a integral até infinito diverge embora a entropia diferencial seja finita.

**Solução.** No canal $Y_\gamma=\sqrt\gamma X+Z$, com $Z\sim\mathcal N(0,1)$ independente, $X\mid Y=y$ é gaussiana com média $\frac{\sqrt\gamma}{1+\gamma}y$ e variância $1/(1+\gamma)$. Logo $\operatorname{mmse}(\gamma)=1/(1+\gamma)$ e $I(X;Y_\gamma)=\frac12\log(1+\gamma)$ nats. Sua derivada é $\frac12\operatorname{mmse}(\gamma)$; a integral diverge logaritmicamente quando $\gamma\to\infty$, pois a informação sobre uma variável contínua sem ruído cresce sem limite.
