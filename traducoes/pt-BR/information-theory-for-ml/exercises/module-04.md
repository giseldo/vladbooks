# Módulo 4 — Exercícios

## Exercício 1. Observe a diferença de Jensen

Seja $X\in\{0,2\}$, com probabilidade $1/2$ para cada valor.

1. Para $\phi(x)=x^2$, calcule $\phi(\mathbb E X)$ e $\mathbb E\phi(X)$.
2. Mostre que a diferença é $\operatorname{Var}(X)$.
3. Repita para $\phi(x)=e^x$.
4. Explique por que as duas desigualdades são estritas.

**Solução.** Temos $\mathbb EX=1$. Para $x^2$, $\phi(\mathbb EX)=1$ e $\mathbb E\phi(X)=(0+4)/2=2$; a diferença, 1, é $\operatorname{Var}(X)$. Para a exponencial, $e^{\mathbb EX}=e$ e $\mathbb Ee^X=(1+e^2)/2>e$. Ambas são estritas porque $X$ não é constante e as funções são estritamente convexas nos valores considerados.

## Exercício 2. Duas formas de montar um ensemble

Dois modelos preveem $q_1=(0{,}7,0{,}2,0{,}1)$ e $q_2=(0{,}2,0{,}3,0{,}5)$; a classe observada é a primeira.

1. Calcule a NLL média dos modelos.
2. Calcule a NLL da mistura aritmética de probabilidades.
3. Construa a média geométrica normalizada e calcule sua NLL.
4. Verifique as duas desigualdades de Jensen.
5. Explique por que isso não implica maior acurácia top-1 em um conjunto de dados.

**Solução.** A NLL média dos membros é $[-\ln(0{,}7)-\ln(0{,}2)]/2\approx0{,}983$. A mistura aritmética é $(0{,}45,0{,}25,0{,}30)$ e sua NLL é $-\ln(0{,}45)\approx0{,}799$, menor que a média das NLLs. A média geométrica não normalizada é $(\sqrt{0{,}14},\sqrt{0{,}06},\sqrt{0{,}05})$; normalizando, a primeira probabilidade é aproximadamente $0{,}506$, e a NLL é cerca de $0{,}681$. Essas comparações são para um exemplo e para a perda logarítmica. A acurácia top-1 depende apenas da classe de maior probabilidade por exemplo, e não é uma função linear ou convexa da NLL; por isso, uma perda melhor não garante mais acertos top-1.

## Exercício 3. ELBO em um modelo gaussiano

Seja $z\sim\mathcal N(0,1)$, $x\mid z\sim\mathcal N(z,1)$, e observe $x=1$.

1. Encontre a marginal $p(x)$.
2. Encontre a posterior exata $p(z\mid x)$.
3. Para $q(z\mid x)=\mathcal N(0,1)$, calcule $D_{\mathrm{KL}}(q(z\mid x)\|p(z\mid x))$.
4. Use a diferença exata para obter a ELBO.
5. Indique a escolha de $q$ que torna o limite justo.

**Solução.** Como $x=z+\epsilon$ com $z,\epsilon$ gaussianos padrão independentes, $p(x)=\mathcal N(0,2)$; em $x=1$, $\log p(x)=-\tfrac12\log(4\pi)-\tfrac14$. A conjugação gaussiana dá $z\mid x\sim\mathcal N(x/2,1/2)$, portanto em $x=1$ a posterior é $\mathcal N(1/2,1/2)$. A KL de $\mathcal N(0,1)$ para essa posterior é $\tfrac12[\ln(1/2)+(1+1/4)/(1/2)-1]=\tfrac12(\ln(1/2)+1{,}5)$. Pela identidade $\log p(x)=\mathrm{ELBO}+D_{\mathrm{KL}}(q\|p(z\mid x))$, subtraia essa KL de $\log p(x)$. O limite fica justo quando $q(z\mid x)=p(z\mid x)$.

## Exercício 4. Log-sum e agrupamento

Para $P=(0{,}4,0{,}3,0{,}2,0{,}1)$ e $Q=(0{,}1,0{,}2,0{,}3,0{,}4)$, agrupe os resultados em $\{1,2\}$ e $\{3,4\}$.

1. Calcule $D(P\|Q)$.
2. Calcule a KL das distribuições agrupadas.
3. Mostre como a desigualdade decorre de duas aplicações de log-sum.
4. Indique a condição de igualdade em termos das distribuições condicionais dentro de cada grupo.

**Solução.** A KL original, em nats, é $0{,}4\ln4+0{,}3\ln1{,}5+0{,}2\ln(2/3)+0{,}1\ln(1/4)\approx0{,}4564$. As distribuições agrupadas são $(0{,}7,0{,}3)$ e $(0{,}3,0{,}7)$; sua KL é $0{,}7\ln(7/3)+0{,}3\ln(3/7)\approx0{,}3389$. Agrupar não pode aumentar a KL: aplicar log-sum aos dois termos de cada grupo produz a divergência agregada como limite inferior. Há igualdade quando, em cada grupo, as distribuições condicionais normalizadas de $P$ e $Q$ coincidem.

## Bônus. A diferença de Jensen como divergência de Bregman

Prove que, para $\phi$ convexa e diferenciável,

$$\mathbb E\phi(X)-\phi(\mathbb EX)=\mathbb E D_\phi(X,\mathbb EX).$$

Verifique a identidade para $\phi(x)=x^2/2$.

**Solução.** Pela definição $D_\phi(x,y)=\phi(x)-\phi(y)-\phi'(y)(x-y)$. Tome $y=\mathbb EX$ e a esperança: o termo linear desaparece, pois $\mathbb E(X-\mathbb EX)=0$. Para $\phi(x)=x^2/2$, $D_\phi(x,y)=(x-y)^2/2$, de modo que ambos os lados são $\operatorname{Var}(X)/2$.
