# Módulo 11 — Exercícios

## Exercício 1. Geradores e normalizações

1. Mostre que adicionar $a(t-1)$ a um gerador não altera a divergência $f$.
2. Derive da tabela as formas explícitas de KL direta, KL reversa, TV e distância de Hellinger quadrática padrão.
3. Verifique que o gerador escolhido para JS resulta em $\frac12D_{KL}(P\|M)+\frac12D_{KL}(Q\|M)$, com $M=(P+Q)/2$.
4. Explique por que divergência de potência e divergência de Rényi não devem ser tratadas como a mesma família sem qualificações.

**Solução.** A contribuição adicional integra $a\int(t-1)q\,d\mu=a(\int p\,d\mu-\int q\,d\mu)=0$. Os geradores usuais são $t\log t$ para KL direta, $-\log t$ para KL reversa, $|t-1|/2$ para TV e $(\sqrt t-1)^2$ (com a normalização adotada) para Hellinger. Para JS, substituir $M=(P+Q)/2$ e desenvolver as duas KLs produz o integrando correspondente à média de Jensen–Shannon. As famílias de potência e Rényi usam parametrizações e normalizações diferentes; há relações entre elas em certas ordens, mas não identidade geral sem especificar convenções.

## Exercício 2. DPI via Jensen condicional

Para $P\ll Q$ e um canal comum $K(dy\mid x)$, prove

$$\frac{dP_Y}{dQ_Y}(Y)=\mathbb E_Q\left[\frac{dP}{dQ}(X)\middle|Y\right]$$

e derive $D_f(P_Y\|Q_Y)\le D_f(P\|Q)$. Explique o significado para uma representação $Z=T(X)$ e um classificador que distingue dois grupos de dados.

**Solução.** Para qualquer função limitada $g$, $\mathbb E_P[g(Y)]=\mathbb E_Q[(dP/dQ)(X)g(Y)]$. Pela definição de esperança condicional, a densidade marginal $dP_Y/dQ_Y$ é essa esperança condicional. Aplicando Jensen à função convexa $f$ e tomando esperança sob $Q_Y$, obtemos a desigualdade de processamento de dados. Uma transformação comum não pode aumentar a divergência entre grupos nem tornar mais fácil distingui-los por qualquer classificador baseado apenas em $Z$.

## Exercício 3. Discriminador ótimo e JS

Suponha probabilidades a priori iguais para amostras reais e do modelo. Minimize a entropia cruzada binária ponto a ponto para obter $D^*(x)=p(x)/(p(x)+q(x))$; mostre que $\operatorname{logit}D^*(x)=\log(p(x)/q(x))$; substitua $D^*$ na função valor GAN e obtenha $-\log4+2D_{JS}(P,Q)$. Explique por que isso não implica que o GAN alternado siga o gradiente exato de JS em cada etapa.

**Solução.** Para cada $x$, minimize $-p(x)\log D-q(x)\log(1-D)$; a derivada nula dá $D^*=p/(p+q)$ e a log-razão é o logit. Substituindo no valor GAN e agrupando os termos com $M=(P+Q)/2$, o resultado é $-\log4+2D_{JS}(P,Q)$. No treinamento, o discriminador é aproximado e atualizado alternadamente, e o gerador usa gradientes através dessa solução aproximada; portanto, a trajetória não é em geral o gradiente exato do objetivo minimizado analiticamente.

## Exercício 4. Da KL de Fenchel a Donsker–Varadhan

1. Calcule a conjugada de $f(t)=t\log t$: $f^*(s)=e^{s-1}$.
2. Derive $D_{KL}(P\|Q)=\sup_T\{\mathbb E_PT-\mathbb E_Qe^{T-1}\}$, a forma NWJ.
3. Defina $T=G+c$ e maximize analiticamente em $c$.
4. Recupere a forma DV e explique por que apenas deslocar $T\mapsto T+1$ não basta.

**Solução.** A conjugada é $f^*(s)=\sup_{t\ge0}[st-t\log t]=e^{s-1}$. A representação variacional de $f$ aplicada à razão de densidades dá a forma NWJ. Substituindo $T=G+c$, o objetivo é $\mathbb E_PG+c-e^{c-1}\mathbb E_Qe^G$; a derivada nula implica $e^{c-1}=1/\mathbb E_Qe^G$. Substituir esse valor resulta em $\mathbb E_PG-\log\mathbb E_Qe^G$, a forma DV. O deslocamento fixo por 1 não escolhe a constante que normaliza $\mathbb E_Qe^G$.

## Exercício 5. InfoNCE: teto e interpretação

1. De $\mathcal L_{NCE}\ge0$, mostre que $\log K-\mathcal L_{NCE}$ não pode ultrapassar $\log K$.
2. Para $K=32$ e perda 1,2 nats, calcule o limite inferior numérico.
3. Explique por que uma estimativa numérica MINE não precisa ter o mesmo teto.
4. Dê dois mecanismos pelos quais mais negativos podem prejudicar representações downstream apesar de elevar o teto do limite.

**Solução.** Como a perda é não negativa, a expressão não excede $\log K$. Numericamente, $\log32-1{,}2\approx2{,}266$ nats. MINE usa outro estimador variacional e não o mesmo limite finito de candidatos. Mais negativos podem enfatizar falsos negativos (amostras semanticamente iguais tratadas como negativas) e alterar o foco do objetivo para distinguir detalhes irrelevantes ou aumentar variância/instabilidade do treinamento.

## Exercício 6. Python: crítico, InfoNCE e geometria do suporte

Execute `M11_divergence_experiments.py`. Ele compara KL exata com objetivos NWJ e DV otimizados em alfabeto finito; verifica que o logit do classificador ótimo recupera $\log(p/q)$; confere a identidade GAN original; calcula limites InfoNCE-oráculo para gaussianas correlacionadas; e compara JS, TV e $W_1$ entre medidas de Dirac deslocadas.

Explique por que o crítico NWJ difere de $\log(p/q)$ exatamente por 1; por que o crítico DV só é determinado até constante aditiva; por que InfoNCE fica muito abaixo da MI verdadeira para $\rho=0{,}99$ e $K$ pequeno; e por que $W_1$ varia com $|\theta|$, enquanto JS e TV não.

**Orientação.** A constante de 1 vem da conjugada $e^{T-1}$; DV é invariante a deslocamentos constantes após normalização log-sum-exp. Com poucos candidatos, $\log K$ limita InfoNCE. Para suportes singulares e deslocados, JS e TV podem saturar, enquanto Wasserstein mede distância geométrica.

## Bônus. Variação total como divergência f e IPM

Mostre ambas as identidades:

$$\operatorname{TV}(P,Q)=\frac12\int|p-q|,$$

$$\operatorname{TV}(P,Q)=\sup_{0\le h\le1}|\mathbb E_Ph-\mathbb E_Qh|.$$

Encontre uma função ótima $h$ usando $A=\{x:p(x)\ge q(x)\}$.

**Solução.** Defina $h=\mathbf1_A$. Então $\mathbb E_Ph-\mathbb E_Qh=\int_A(p-q)=\frac12\int|p-q|$, pois $\int(p-q)=0$ e os excessos positivos e negativos têm a mesma magnitude. Nenhuma função entre 0 e 1 pode exceder essa integral positiva; logo o supremo é atingido pelo indicador de $A$.
