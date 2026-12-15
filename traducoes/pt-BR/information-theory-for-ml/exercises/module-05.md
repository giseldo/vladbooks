# Módulo 5 — Exercícios

## Exercício 1. Dependência não linear sem correlação

Seja $X$ uniforme em $\{-2,-1,1,2\}$ e $Y=X^2$.

1. Calcule $\mathbb E[X]$, $\mathbb E[Y]$ e $\operatorname{Cov}(X,Y)$.
2. Calcule $H(Y)$ e $I(X;Y)$ em bits.
3. Explique por que isso não contradiz $I(X;Y)=0\Leftrightarrow X\perp Y$.

**Solução.** Pela simetria, $\mathbb E[X]=0$; $\mathbb E[Y]=(4+1+1+4)/4=2{,}5$. Como $XY=X^3$ tem média zero, a covariância é zero. Ainda assim, $Y$ determina se $|X|=1$ ou $2$; ambas as possibilidades têm probabilidade $1/2$, então $H(Y)=1$ bit e, como $Y$ é função de $X$, $I(X;Y)=H(Y)=1$ bit. Covariância zero só exclui dependência linear, não independência.

## Exercício 2. XOR e a falha da seleção univariada de atributos

Sejam $X_1,X_2$ bits justos e independentes e $Y=X_1\oplus X_2$.

1. Mostre que $I(X_1;Y)=I(X_2;Y)=0$.
2. Calcule $I((X_1,X_2);Y)$ e $I(X_1;Y\mid X_2)$.
3. Explique a falha de ordenar atributos por $I(X_i;Y)$.

**Solução.** Condicionado a qualquer valor de $X_1$, o XOR ainda é um bit justo; assim $X_1$ e $Y$ são independentes, e o mesmo vale para $X_2$. O par determina $Y$, logo $I((X_1,X_2);Y)=H(Y)=1$ bit. Conhecendo $X_2$, $X_1$ determina $Y$, então $I(X_1;Y\mid X_2)=1$ bit. A avaliação individual descarta cada atributo apesar de a informação estar na interação entre eles.

## Exercício 3. Remover um fator irrelevante sem perder informação sobre o alvo

Sejam $Y$ e $N$ bits justos independentes e $X=(Y,N)$. Considere $T_1=X$, $T_2=Y$ e $T_3=Y\oplus E$, onde $E\sim\operatorname{Bern}(0{,}1)$ é independente.

1. Calcule $I(Y;X)$, $I(Y;T_1)$, $I(Y;T_2)$ e $I(Y;T_3)$.
2. Qual representação remove o fator irrelevante sem perder informação sobre o alvo?
3. Por que uma compressão útil deve reduzir $I(X;T)$ em vez de reduzir deliberadamente $I(Y;T)$?

**Solução.** Como $X$ contém $Y$, $I(Y;X)=I(Y;T_1)=1$ bit. Também $I(Y;T_2)=1$ bit. No canal binário simétrico de taxa de erro $0{,}1$, $I(Y;T_3)=1-h_2(0{,}1)\approx0{,}531$ bit. $T_2$ elimina $N$ sem perder informação do alvo. Reduzir $I(X;T)$ remove detalhes da entrada; reduzir $I(Y;T)$ descarta informação preditiva desejada.

## Exercício 4. Python: correlação, estimador de MI e referência por permutação

Gere três conjuntos: $Y_{lin}=X+0{,}5\varepsilon$, $Y_{não\ linear}=X^2+0{,}3\varepsilon$ e $Y_{ind}=\varepsilon$, com $X,\varepsilon\sim\mathcal N(0,1)$ independentes. Para vários tamanhos de amostra: (1) calcule a correlação de Pearson; (2) estime a MI com um método de $k$ vizinhos mais próximos; (3) permute aleatoriamente $Y$ para obter uma referência; (4) repita com várias sementes.

O objetivo é observar dependência não linear com correlação próxima de zero, uma referência positiva causada por amostra finita e instabilidade quando a amostra é pequena.

**Orientação.** Compare as distribuições das estimativas entre sementes, e não apenas uma execução. A permutação quebra a dependência mantendo as distribuições marginais observadas; sua estimativa serve como referência de viés finito, não como valor populacional de MI.

## Exercício 5. Python: limite InfoNCE em um canal conhecido

Seja $X$ uniforme em $K$ classes. Com probabilidade $1-\varepsilon$, $Y=X$; caso contrário, escolha uniformemente uma das outras $K-1$ classes.

1. Derive $I(X;Y)=\log K-h_2(\varepsilon)-\varepsilon\log(K-1)$.
2. Use o escore ideal $s^*(x,y)=\log\frac{p(y\mid x)}{p(y)}$ e estime a perda InfoNCE por Monte Carlo para $N\in\{4,16,64,256\}$.
3. Compare $\log N-\widehat{\mathcal L}_{NCE}$ com a MI exata.
4. Verifique que $\log N$ limita esse estimador, e não a MI em si nem a qualidade da representação.

**Solução.** A marginal de $Y$ é uniforme. A entropia condicional é $h_2(\varepsilon)+\varepsilon\log(K-1)$: primeiro se escolhe se ocorreu erro e, no erro, uma das demais classes. Como $H(Y)=\log K$, a fórmula segue por $I(X;Y)=H(Y)-H(Y\mid X)$. A estimativa InfoNCE fornece um limite inferior que não pode exceder $\log N$; aumentar $N$ pode elevar o limite estimado, sem impor esse teto à MI verdadeira.

## Aprofundamento matemático — Desigualdade de Fano

Se $Y$ assume $M$ valores e $\widehat Y$ é construído a partir de $X$, então

$$H(Y\mid X)\le h_2(P_e)+P_e\log(M-1),\qquad P_e=\Pr(\widehat Y\ne Y).$$

Use a desigualdade para relacionar a incerteza residual $H(Y\mid X)$ a um limite informacional sobre o erro alcançável. Explique também por que o limite pode ser frouxo e não substitui a construção do classificador Bayesiano ótimo.

**Solução.** A desigualdade limita a incerteza sobre a classe a partir da probabilidade de erro. Em sentido inverso, ela fornece um limite inferior para erro compatível com uma entropia condicional dada: se o alvo continua muito incerto mesmo conhecendo $X$, nenhum classificador pode eliminá-la. Fano pode ser frouxa porque não incorpora toda a estrutura da distribuição conjunta e usa uma cota geral; não identifica, por si só, a regra de decisão que minimiza o erro. Para isso, é preciso construir o classificador Bayesiano com as probabilidades posteriores.
