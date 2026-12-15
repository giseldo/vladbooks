# Módulo 8 — Exercícios

## Exercício 1. Um dado de máxima entropia

Em $\mathcal X=\{1,2,3,4,5,6\}$, encontre a distribuição de máxima entropia sujeita a $\mathbb E[X]=4{,}5$.

1. Mostre que $q_\lambda(x)=\frac{e^{\lambda x}}{\sum_{j=1}^6e^{\lambda j}}$.
2. Prove que a média cresce estritamente com $\lambda$.
3. Encontre numericamente $\lambda$, as probabilidades e a entropia.
4. Mostre que $\log_2 6-H_2(q^*)=D_{\mathrm{KL},2}(q^*\|U_6)$.

**Solução.** A maximização de entropia com normalização e média fixa, via multiplicadores de Lagrange, dá a família exponencial indicada. A derivada da média em relação a $\lambda$ é $\operatorname{Var}_{q_\lambda}(X)>0$, portanto a média cresce estritamente. Resolva $\sum_x xq_\lambda(x)=4{,}5$ numericamente; por simetria das seis faces, $\lambda>0$. Para a identidade final, expanda $D(q^*\|U_6)=\sum_xq^*(x)\log_2(6q^*(x))=\log_2 6-H_2(q^*)$.

## Exercício 2. Uma média, dois espaços de estados

Seja $n=10$ e $\mathbb E[K]=7$.

1. Encontre a forma de máxima entropia em $K\in\{0,\ldots,10\}$ com referência uniforme.
2. Encontre a distribuição de máxima entropia em $\{0,1\}^{10}$ sujeita a $\mathbb E[\sum_iX_i]=7$.
3. Derive a distribuição induzida para a quantidade de uns.
4. Explique o papel de $\binom{10}{k}$ e por que os resultados não se contradizem.

**Solução.** Se o estado é diretamente $K$, o MaxEnt é uma distribuição geométrica truncada, $q(k)\propto e^{\lambda k}$, com $\lambda$ escolhido para média 7. Se o estado são os dez bits, a simetria e a restrição de soma dão uma Bernoulli independente com $p=0{,}7$ em cada posição. A contagem de uns tem então distribuição binomial $\operatorname{Binomial}(10,0{,}7)$, proporcional a $\binom{10}{k}0{,}7^k0{,}3^{10-k}$. O fator binomial conta quantos estados de bits correspondem ao mesmo $k$; as referências e os espaços amostrais são diferentes.

## Exercício 3. Fórmula variacional do softmax

Para $\tau>0$, prove

$$\tau\log\sum_ie^{z_i/\tau}=\max_{q\in\Delta}\{q^\top z+\tau H(q)\}.$$

Mostre também que a diferença para um $q$ qualquer é $\tau D_{\mathrm{KL}}(q\|\operatorname{softmax}(z/\tau))$.

**Solução.** Defina $s_i=e^{z_i/\tau}/Z$, com $Z=\sum_ie^{z_i/\tau}$. Então $\tau D(q\|s)=\tau\sum_iq_i\log q_i-q^\top z+\tau\log Z$. Rearranjando, $\tau\log Z=q^\top z+\tau H(q)+\tau D(q\|s)$. Como KL é não negativa, o máximo ocorre em $q=s$ e a diferença é a KL escalada.

## Exercício 4. MaxEnt condicional e correspondência de momentos

Para o modelo log-linear condicional

$$q_\theta(y\mid x)=\frac{e^{\theta^\top f(x,y)}}{\sum_{y'}e^{\theta^\top f(x,y')}},$$

derive o gradiente da log-verossimilhança condicional e indique as condições exatas para que gradiente zero implique igualdade entre as médias empírica e do modelo das características.

**Solução.** Para observações $(x_i,y_i)$,

$$\nabla_\theta\sum_i\log q_\theta(y_i\mid x_i)=\sum_i\left[f(x_i,y_i)-\mathbb E_{q_\theta(\cdot\mid x_i)}f(x_i,Y)\right].$$

Gradiente zero iguala as somas das características observadas e esperadas para o conjunto de covariáveis empírico. A conclusão requer que o objetivo seja a log-verossimilhança condicional não regularizada, que as somas sejam calculadas sobre as mesmas observações e que se considerem todas as coordenadas do vetor de características. Regularização, pesos ou restrições mudam a condição estacionária.

## Exercício 5. Política ótima de Gibbs

Seja $\pi_{ref}=(0{,}6,0{,}3,0{,}1)$, $r=(0,1,3)$ e $\beta=1$.

1. Encontre $\pi^*$.
2. Calcule $Z$ e o valor ótimo $J(\pi^*)$.
3. Para $\pi=(1/3,1/3,1/3)$, verifique $J(\pi^*)-J(\pi)=\beta D_{\mathrm{KL}}(\pi\|\pi^*)$.
4. Explique o que ocorre com uma ação à qual a política de referência atribui probabilidade zero.

**Solução.** A distribuição ótima é $\pi_i^*=\pi_{ref,i}e^{r_i/\beta}/Z$, onde $Z=\sum_i\pi_{ref,i}e^{r_i}=0{,}6+0{,}3e+0{,}1e^3$. O valor ótimo é $J(\pi^*)=\beta\log Z$. Para qualquer política com suporte permitido, $J(\pi^*)-J(\pi)=\beta D_{KL}(\pi\|\pi^*)$, que pode ser conferido substituindo a uniforme. Se a referência atribui probabilidade zero a uma ação, a política ótima também lhe atribui zero; a penalização KL impede introduzi-la.

## Exercício 6. Python: MaxEnt, softmax e sobreotimização da recompensa

Execute `M8_maxent_softmax_policy.py`. O script reproduz quatro experimentos: resolve o problema do dado MaxEnt com média 4,5; compara distribuições geométrica truncada e binomial sob a mesma restrição de média; verifica numericamente a fórmula variacional do softmax; e acompanha a regularização para uma recompensa proxy deliberadamente mal especificada que inclui uma ação de exploração da métrica.

Explique por que o último experimento demonstra uma **possibilidade**, e não uma inevitabilidade universal, de queda na qualidade real.

**Orientação.** O resultado depende da recompensa proxy e do conjunto de ações construídos no experimento; alterar esses elementos pode eliminar ou mudar o efeito.

## Bônus. MaxEnt gaussiana via KL

Se $p$ é uma densidade com entropia diferencial finita, média $\mu$ e variância $\sigma^2$, use $D_{\mathrm{KL}}(p\|\mathcal N(\mu,\sigma^2))\ge0$ para provar $h(p)\le\frac12\log(2\pi e\sigma^2)$ e identificar a igualdade.

**Solução.** Expanda a KL: $D=-h(p)-\mathbb E_p[\log\mathcal N(X;\mu,\sigma^2)]$. A esperança do logaritmo gaussiano depende apenas da média e variância dadas e vale $-\frac12\log(2\pi\sigma^2)-\frac12$. A não negatividade resulta na cota. A igualdade ocorre se, e somente se, $p$ é a gaussiana $\mathcal N(\mu,\sigma^2)$ quase em toda parte.
