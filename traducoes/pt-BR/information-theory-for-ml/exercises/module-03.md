# Módulo 3 — Exercícios

## Exercício 1. Probabilidade zero e suavização

Considere $P=(0{,}9,0{,}1)$ e $Q=(1,0)$.

1. Calcule $H(P,Q)$ e $D_{\mathrm{KL}}(P\|Q)$.
2. Substitua $Q$ por $Q_\varepsilon=(1-\varepsilon,\varepsilon)$, com $0<\varepsilon<1$, e escreva as duas quantidades.
3. Determine o crescimento dominante quando $\varepsilon\to0^+$.
4. Explique por que limitar probabilidades elimina numericamente `inf`, mas também altera a distribuição avaliada.

**Solução.** Como $P$ atribui probabilidade positiva ao segundo resultado e $Q$ atribui zero a ele, tanto a entropia cruzada quanto a KL são infinitas. Para $Q_\varepsilon$,

$$H(P,Q_\varepsilon)=-0{,}9\log(1-\varepsilon)-0{,}1\log\varepsilon,$$

$$D_{\mathrm{KL}}(P\|Q_\varepsilon)=0{,}9\log\frac{0{,}9}{1-\varepsilon}+0{,}1\log\frac{0{,}1}{\varepsilon}.$$

Em ambas, o termo dominante é $0{,}1\log(1/\varepsilon)$; diverge logaritmicamente. Recortar uma probabilidade para um valor mínimo positivo evita o infinito computacional, mas equivale a modificar $Q$ e, portanto, muda o problema matemático.

## Exercício 2. Gradiente da entropia cruzada com softmax

Seja

$$q_j=\frac{e^{z_j}}{\sum_k e^{z_k}},\qquad \ell(z;r)=-\sum_jr_j\log q_j.$$

Derive $\frac{\partial\ell}{\partial z_j}=q_j-r_j$ e $\nabla_z^2\ell=\operatorname{diag}(q)-qq^\top$. Mostre que a Hessiana é semidefinida positiva e explique por que isso não torna convexa em seus pesos uma rede profunda.

**Solução.** Como $\log q_i=z_i-\log\sum_ke^{z_k}$ e $\sum_i r_i=1$,

$$\ell=-\sum_i r_i z_i+\log\sum_ke^{z_k}.$$

Derivando em relação a $z_j$, obtemos $q_j-r_j$. A derivada de $q_i$ em relação a $z_j$ é $q_i(\mathbf1_{i=j}-q_j)$; isso produz a Hessiana indicada. Para qualquer vetor $v$,

$$v^\top(\operatorname{diag}(q)-qq^\top)v=\sum_jq_jv_j^2-\left(\sum_jq_jv_j\right)^2=\operatorname{Var}_{j\sim q}(v_j)\ge0.$$

Logo, a perda é convexa nos logits. Os logits de uma rede profunda dependem de modo não linear e composto dos pesos, e a composição não preserva essa convexidade em geral.

## Exercício 3. KL condicional para um modelo de linguagem

Derive

$$\mathbb E_P[-\log q_\theta(Y\mid C)]=H_P(Y\mid C)+\mathbb E_{C\sim P}D_{\mathrm{KL}}(P(\cdot\mid C)\|Q_\theta(\cdot\mid C)).$$

Depois, prove a regra da cadeia

$$D_{\mathrm{KL}}(P_{1:T}\|Q_{1:T})=\sum_{t=1}^T\mathbb E_{P(X_{<t})}D_{\mathrm{KL}}(P(\cdot\mid X_{<t})\|Q(\cdot\mid X_{<t})).$$

Em duas ou três frases, explique por que a perda de validação com `teacher forcing` não caracteriza por completo o comportamento nos prefixos gerados pelo próprio modelo.

**Solução.** Condicione em $C$ e some e subtraia $\log P(Y\mid C)$:

$$\mathbb E_P[-\log Q_\theta(Y\mid C)]=\mathbb E_P[-\log P(Y\mid C)]+\mathbb E_P\left[\log\frac{P(Y\mid C)}{Q_\theta(Y\mid C)}\right].$$

O primeiro termo é a entropia condicional; o segundo é a KL condicional média. Para a sequência, fatoramos $P(x_{1:T})=\prod_tP(x_t\mid x_{<t})$ e o mesmo para $Q$. O logaritmo da razão vira uma soma; a esperança sob $P$ de cada parcela é a KL condicional esperada sobre os prefixos de referência.

Com `teacher forcing`, cada próximo token é avaliado em prefixos verdadeiros do conjunto de dados. Durante a geração, o modelo condiciona em tokens que ele próprio produziu; erros anteriores podem levar a prefixos fora da distribuição de validação, cujo comportamento não é medido diretamente por essa perda.

## Aprofundamento matemático opcional

### Exercício 4. KL direta e reversa para uma família restrita

Considere $p(x)=\tfrac12\mathcal N(x;-3,1)+\tfrac12\mathcal N(x;3,1)$ e $q_{\mu,\sigma}(x)=\mathcal N(x;\mu,\sigma^2)$.

1. Encontre analiticamente o ótimo da KL direta.
2. Minimize numericamente a KL reversa com quadratura de Gauss–Hermite.
3. Inicialize o otimizador em vários pontos e recupere os dois mínimos próximos aos modos individuais e o mínimo local amplo no centro.
4. Plote $p$ e três distribuições $q$ representativas.

Não discretize densidades como vetores não normalizados nem substitua zeros por recorte arbitrário dentro da função objetivo: isso pode definir outro problema de otimização.

**Solução.** Para $D_{\mathrm{KL}}(p\|q)$, minimizar a divergência equivale a maximizar a log-verossimilhança gaussiana esperada sob $p$. O ótimo coincide com média e variância de $p$: $\mu=0$ e $\sigma^2=1+3^2=10$. A KL reversa, $D_{\mathrm{KL}}(q\|p)$, penaliza fortemente a massa entre os dois modos; seus mínimos globais ficam próximos de cada modo, enquanto a simetria também permite um mínimo local mais amplo no centro. Use quadratura para avaliar a esperança sob $q$ e múltiplas inicializações para revelar a dependência do ponto inicial.

## Bônus de engenharia — Audite a perda do PyTorch

Em um lote pequeno, verifique que (1) `F.cross_entropy(logits, target)` coincide com `F.nll_loss(F.log_softmax(logits, dim=-1), target)`; (2) o autograd retorna o gradiente $q-e_y$ com a redução escolhida; (3) alvos em forma de probabilidades implementam entropia cruzada com rótulos suaves; e (4) `label_smoothing`, `weight`, `ignore_index` e `reduction` alteram o significado da média reportada. Especifique qual perda pode ser exponenciada para informar perplexidade por token.

**Orientação.** Compare numericamente as duas formas equivalentes no caso padrão, derive o gradiente antes de qualquer média e documente todas as opções. A perplexidade por token é a exponencial da entropia cruzada média por token, com a convenção de redução e os tokens incluídos claramente especificados; perdas ponderadas ou com suavização não devem ser confundidas com a NLL padrão.
