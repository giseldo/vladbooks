# Módulo 15 — Exercícios

## Exercício 1. Geometria de Fisher para Bernoulli

Para $X\sim\operatorname{Bernoulli}(p)$: (1) derive $G_p(p)=1/[p(1-p)]$; (2) mude para o logit e obtenha $G_z(z)=p(1-p)$; (3) mostre que $u(p)=2\arcsin\sqrt p$ transforma o elemento de linha em $ds^2=du^2$; (4) calcule a distância de Fisher–Rao entre $p_1=0{,}1$ e $p_2=0{,}9$.

**Solução.** O score em $p$ é $(X-p)/[p(1-p)]$, cuja variância é $1/[p(1-p)]$. Como $dp/dz=p(1-p)$, a métrica na coordenada $z$ é $G_z=G_p(dp/dz)^2=p(1-p)$. Além disso, $du/dp=1/\sqrt{p(1-p)}$, então $ds^2=G_pdp^2=du^2$. A distância é $|u(0{,}9)-u(0{,}1)|=4\arcsin\sqrt{0{,}9}-\pi\approx1{,}855$.

## Exercício 2. Passo natural a partir de uma região de confiança

Seja $g=\nabla L(\theta)$ e $G\succ0$. Resolva

$$\min_\delta g^\top\delta\quad\text{sujeito a}\quad\frac12\delta^\top G\delta\le\varepsilon.$$

Encontre a direção e o fator de normalização. O que muda quando $G$ é singular?

**Solução.** Por multiplicadores de Lagrange, $\delta$ é proporcional a $-G^{-1}g$. A restrição fixa a escala:

$$\delta^*=-\sqrt{\frac{2\varepsilon}{g^\top G^{-1}g}}\,G^{-1}g.$$

Se $G$ é singular, não há inversa; é preciso restringir ao subespaço identificável, usar pseudoinversa ou regularização e verificar se o gradiente tem componentes em direções nulas.

## Exercício 3. Famílias exponenciais e divergência de Bregman

Para $p_\theta(x)=h(x)e^{\theta^\top T(x)-A(\theta)}$, mostre que $\nabla A(\theta)=\mathbb E_\theta[T(X)]$, $\nabla^2A(\theta)=G(\theta)$ e $D_{KL}(p_{\theta_1}\|p_{\theta_2})=B_A(\theta_2,\theta_1)$.

**Solução.** Diferencie a condição de normalização $\int p_\theta(x)dx=1$: a primeira derivada dá $\nabla A=\mathbb E[T]$ e a segunda dá a covariância de $T$, que é a Fisher da família. A KL esperada simplifica para $(\theta_1-\theta_2)^\top\nabla A(\theta_1)-A(\theta_1)+A(\theta_2)$, exatamente $B_A(\theta_2,\theta_1)$ pela convenção de Bregman.

## Exercício 4. Fisher do modelo e Fisher empírica

Para $Y\sim\operatorname{Bernoulli}(q)$ e modelo $p=\sigma(z)$: (1) derive a Fisher do modelo $p(1-p)$; (2) calcule $\mathbb E_{Y\sim q}[(Y-p)^2]$; (3) determine quando coincidem; (4) explique por que a coincidência no ótimo não torna a Fisher empírica uma matriz de curvatura universal.

**Solução.** O score é $Y-p$; sob o modelo, sua variância é $p(1-p)$. Sob dados com taxa $q$, o segundo momento é $q(1-p)^2+(1-q)p^2=q(1-2p)+p^2$. Igualando a $p(1-p)$, obtemos $q=p$ (para o caso não degenerado). Fora do ótimo, a segunda média é determinada pela distribuição de dados e não coincide em geral com a curvatura esperada do modelo; mesmo no ótimo, a igualdade local não torna essas matrizes intercambiáveis em modelos mal especificados ou fora do ponto ótimo.

## Exercício 5. TRPO, PPO e KL de referência

1. Indique a orientação da KL usada na prática do TRPO.
2. Construa um exemplo em que as razões PPO nos dados amostrados não mudem, mas a KL global cresça muito.
3. Compare KL por etapa e KL para uma referência fixa em RLHF.
4. Explique por que DPO não é uma atualização de gradiente natural.

**Solução.** O TRPO usual limita uma KL média entre a política antiga e a nova, frequentemente $D_{KL}(\pi_{old}\|\pi_{new})$ sob estados amostrados. Uma política pode manter probabilidades nos estados observados e mudar drasticamente em estados raros ou não observados, aumentando a divergência global sem alterar as razões no lote. KL por etapa restringe cada atualização em relação à política imediatamente anterior; KL de referência penaliza distância acumulada em relação a uma política fixa. DPO otimiza uma perda de preferência parametrizada, não precondiciona o gradiente pela inversa da matriz Fisher como o gradiente natural.

## Exercício 6. Flow Matching e acoplamentos

Sejam $X_0\sim\mathcal N(\mu_0,\sigma_0^2)$ e $X_1\sim\mathcal N(\mu_1,\sigma_1^2)$. Compare (1) ruído compartilhado, $X_0=\mu_0+\sigma_0Z$, $X_1=\mu_1+\sigma_1Z$; (2) $X_0$ e $X_1$ independentes. Para $X_t=(1-t)X_0+tX_1$, encontre média, variância e ação cinética. Mostre que o acoplamento compartilhado dá a geodésica $W_2$ unidimensional.

**Solução.** A média é $(1-t)\mu_0+t\mu_1$. Com ruído compartilhado, a variância é $[(1-t)\sigma_0+t\sigma_1]^2$; com ruídos independentes, é $(1-t)^2\sigma_0^2+t^2\sigma_1^2$. O acoplamento compartilhado casa os quantis correspondentes e minimiza o custo quadrático em uma dimensão. A ação cinética ótima é $(\mu_1-\mu_0)^2+(\sigma_1-\sigma_0)^2$, constante ao longo da interpolação linear de média e desvio padrão; a interpolação independente, em geral, tem ação maior.

## Exercício 7. Python

Execute `M15_information_geometry_experiments.py`. O script compara KL Bernoulli exata com aproximação quadrática de Fisher; demonstra dependência de coordenadas do gradiente comum e consistência do fluxo de gradiente natural; compara Fisher do modelo com o segundo momento do gradiente nos dados; constrói o contraexemplo PPO; e compara acoplamentos ótimo e independente para uma trajetória gaussiana.

## Bônus. ODE de fluxo de probabilidade

Para $dX_t=f(X_t,t)dt+g(t)dW_t$, derive Fokker–Planck e mostre que a ODE $\frac{dX_t}{dt}=f(X_t,t)-\frac12g(t)^2\nabla\log p_t(X_t)$ produz as mesmas marginais $p_t$. Por que as trajetórias são diferentes?

**Solução.** A equação de Fokker–Planck é $\partial_t p=-\nabla\cdot(fp)+\frac12g^2\Delta p$. A velocidade da ODE satisfaz $vp=fp-\frac12g^2p\nabla\log p=fp-\frac12g^2\nabla p$; então $-\nabla\cdot(vp)$ coincide com o lado direito da Fokker–Planck. As marginais coincidem, mas o processo estocástico inclui incrementos Brownianos e a ODE é determinística dado o estado inicial; acoplamentos e trajetórias individuais diferem.
