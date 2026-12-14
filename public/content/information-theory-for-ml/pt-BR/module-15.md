# Módulo 15. Geometria da informação: Fisher, gradiente natural e fluxos de distribuições

> **Como ler este módulo.** Este é o módulo bônus final do curso. O percurso principal é §§15.1–15.8: por que descida de gradiente comum depende de coordenadas; como a informação de Fisher define a geometria local das distribuições; de onde vem o gradiente natural; quais aproximações de curvatura são usadas de fato em redes profundas; como essa geometria aparece em TRPO, PPO e RLHF; e por que mover massa de probabilidade exige outra geometria — a geometria de Wasserstein. §15.9 aprofunda geometria-$\alpha$, geodésicas exatas e teorema de Chentsov. Pode ficar para uma segunda leitura.

## 15.1. O que significa uma “pequena etapa” para um modelo probabilístico?

Um otimizador move parâmetros. O que geralmente nos importa, porém, não é o vetor de parâmetros em si, mas a distribuição, função ou política que ele representa.

Comece pelo menor modelo probabilístico possível: uma distribuição Bernoulli. Podemos parametrizar diretamente a probabilidade do evento como $p\in(0,1)$ ou pelo logit $z=\log\frac p{1-p}$, com $p=\sigma(z)$. São dois sistemas de coordenadas para o mesmo objeto estatístico. Se dermos um passo de gradiente comum em $p$ e depois resolvermos o mesmo problema em $z$, as trajetórias de probabilidade resultantes em geral diferem. O algoritmo mudou simplesmente porque renomeamos a coordenada.

Há também uma questão mais física. O mesmo incremento numérico de probabilidade não representa a mesma alteração distributiva em todo lugar. A transição $0.50\to0.51$ tem custo KL $D_{\mathrm{KL}}(\operatorname{Bern}(0.50)\|\operatorname{Bern}(0.51))\approx2.00\cdot10^{-4}$ nats. A transição $0.01\to0.02$ tem o mesmo comprimento de passo Euclidiano, $0.01$, mas seu custo KL é aproximadamente $3.12\cdot10^{-3}$ nats — mais de quinze vezes maior. O primeiro passo perturba ligeiramente uma moeda quase maximamente incerta. O segundo dobra a probabilidade de um evento raro.

Numa rede profunda, o mesmo problema se esconde em milhões de coordenadas: permutar neurônios pode deixar a função representada inalterada; escalas de camadas adjacentes podem se compensar; softmax não muda quando se soma a mesma constante a todos os logits; o mesmo passo Euclidiano no espaço dos pesos pode quase não afetar a distribuição de saída ou remodelá-la radicalmente.

A pergunta central da geometria da informação é:

> **Como medir a mudança de modelo em termos do próprio objeto probabilístico, e não de um sistema arbitrário de coordenadas?**

Não existe uma única “geometria correta para todo ML”. Três construções aparecerão neste módulo:

1. **Geometria Fisher–Rao e KL local** medem a distinguibilidade de modelos probabilísticos próximos.
2. **Divergências de Bregman e mirror descent** definem geometrias de atualização úteis no simplex e em famílias exponenciais.
3. **Geometria de Wasserstein** mede o custo de transportar massa pelo espaço de observações.

![](assets/information-theory-for-ml/en/module-15/M15_big_picture_EN.png)

Uma formulação compacta útil é:

> **Uma geometria é um contrato sobre quais mudanças contam como pequenas.**

Para uma política, pequena mudança pode significar KL média pequena entre distribuições de ações. Para um modelo que transporta ruído em dados, pode significar deslocamento pequeno no espaço de pixels ou atributos. Para regressão determinística comum, Fisher talvez nem seja o objeto relevante.

Começamos pela geometria de distribuições vizinhas.

## 15.2. Informação de Fisher e a forma local da KL

Seja um modelo que define uma família suave de distribuições $\mathcal M=\{p_\theta(x):\theta\in\Theta\subseteq\mathbb R^d\}$. O vetor $s_\theta(x)=\nabla_\theta\log p_\theta(x)$ é a função score do parâmetro. Sob condições usuais de regularidade, sua média é zero: $\mathbb E_{p_\theta}[s_\theta(X)]=\int\nabla_\theta p_\theta(x)dx=\nabla_\theta1=0$.

A matriz de informação de Fisher é

$$\boxed{G(\theta)=\mathbb E_{X\sim p_\theta}[s_\theta(X)s_\theta(X)^\top]}.$$

Para qualquer direção $v$, sua forma quadrática tem interpretação transparente:

$$v^\top G(\theta)v=\operatorname{Var}_{p_\theta}[v^\top s_\theta(X)].$$

Se esse número for grande, mover-se ao longo de $v$ altera perceptivelmente as log-probabilidades de observações típicas. Modelos vizinhos ficam mais fáceis de distinguir nessa direção. Se for zero, um pequeno movimento em $v$ não altera em primeira ordem a distribuição representada.

### Por que Fisher aparece a partir de KL

Considere um modelo vizinho $p_{\theta+d\theta}$. Expanda sua log-densidade em torno de $\theta$:

$$\log p_{\theta+d\theta}(x)=\log p_\theta(x)+s_\theta(x)^\top d\theta+\frac12d\theta^\top\nabla_\theta^2\log p_\theta(x)d\theta+o(\|d\theta\|^2).$$

Insira essa expansão em $D_{\mathrm{KL}}(p_\theta\|p_{\theta+d\theta})=\mathbb E_{p_\theta}[\log p_\theta(X)-\log p_{\theta+d\theta}(X)]$. O termo linear desaparece porque o score tem média zero. Quando se pode trocar derivação e integração, $-\mathbb E_{p_\theta}[\nabla_\theta^2\log p_\theta(X)]=G(\theta)$. Logo,

$$\boxed{D_{\mathrm{KL}}(p_\theta\|p_{\theta+d\theta})=\frac12d\theta^\top G(\theta)d\theta+o(\|d\theta\|^2)}.$$

Em palavras:

> **Informação de Fisher é o custo de segunda ordem de uma pequena mudança distributiva medida por KL.**

KL direta e reversa compartilham o mesmo termo quadrático. Sua assimetria aparece em ordens superiores. Fisher define, portanto, uma geometria Riemanniana local, mas não transforma a própria KL numa métrica global: KL continua assimétrica e não satisfaz desigualdade triangular.

![](assets/information-theory-for-ml/en/module-15/M15_local_kl_natural_EN.png)

### Por que o comprimento independe das coordenadas

Suponha que o mesmo modelo seja escrito em novas coordenadas $\phi$, com $\theta=\theta(\phi)$ e $J=\partial\theta/\partial\phi$. Então $G_\phi=J^\top G_\theta J$, enquanto $d\theta=Jd\phi$. Portanto, $d\theta^\top G_\theta d\theta=d\phi^\top G_\phi d\phi$.

Os elementos da matriz mudam, mas o comprimento estatístico local não. Isso significa que Fisher se transforma como tensor métrico, não como pré-condicionador arbitrário.

### Exemplo exato: Bernoulli

Para $X\sim\operatorname{Bernoulli}(p)$ na coordenada $p$, $G_p(p)=1/[p(1-p)]$. Em coordenadas logit, $G_z(z)=p(1-p)$. As expressões parecem opostas: uma diverge perto da borda do simplex, enquanto a outra tende a zero. Ainda assim, o elemento de linha é o mesmo:

$$\frac{dp^2}{p(1-p)}=p(1-p)\,dz^2.$$

A coordenada $u(p)=2\arcsin\sqrt p$ endireita essa geometria unidimensional: $ds^2=du^2$. Assim, a distância exata de Fisher–Rao entre duas distribuições Bernoulli é

$$\boxed{d_{\mathrm{FR}}(p_1,p_2)=2\left|\arcsin\sqrt{p_2}-\arcsin\sqrt{p_1}\right|}.$$

Para $p_1=0.1$ e $p_2=0.9$, $d_{\mathrm{FR}}\approx1.85459$.

![](assets/information-theory-for-ml/en/module-15/M15_bernoulli_geometry_EN.png)

### A mesma matriz limita a precisão da estimação

Para $n$ observações independentes e estimador não viesado, sob as condições usuais de regularidade, o limite de Cramér–Rao dá $\operatorname{Cov}(\widehat\theta)\succeq\frac1nG(\theta)^{-1}$.

Este é outro aspecto da mesma ideia. Se distribuições vizinhas são fáceis de distinguir, o parâmetro pode ser estimado com mais precisão. Se valores paramétricos diferentes quase não alteram a lei das observações, nenhum estimador não viesado pode recuperá-los com alta precisão a partir dos mesmos dados.

### Onde termina o quadro local

Três limites importam:

- a aproximação quadrática só é confiável para passos suficientemente pequenos;
- positividade definida exige identificabilidade local; simetrias e parâmetros redundantes frequentemente tornam Fisher singular em redes profundas;
- Fisher depende da distribuição das observações e do modelo condicional declarados como objeto estatístico. “A matriz de Fisher da rede” é uma descrição incompleta até que as esperanças sejam especificadas.

O último ponto será central na §15.4. Primeiro derivamos a atualização induzida por medir o tamanho do passo com Fisher.

## 15.3. Gradiente natural: descida mais íngreme sob pequena mudança do modelo

Suponha que minimizamos $L(\theta)$ e escrevemos $g=\nabla_\theta L$. O gradiente comum é a direção de descida mais íngreme sob uma restrição Euclidiana. Se a pequenez for medida por KL local, o problema de otimização torna-se

$$\min_\delta g^\top\delta\qquad\text{sujeito a}\qquad\frac12\delta^\top G\delta\le\varepsilon.$$

O Lagrangiano fornece a direção $\boxed{\widetilde\nabla_\theta L=G(\theta)^\dagger g}$, em que $G^\dagger$ é inversa ou pseudoinversa. Se $G$ for não singular, o passo que usa todo o orçamento é

$$\boxed{\delta^*=-\sqrt{\frac{2\varepsilon}{g^\top G^{-1}g}}G^{-1}g}.$$

Considere $G=\begin{pmatrix}100&0\\0&1\end{pmatrix}$ e $g=\begin{pmatrix}1\\1\end{pmatrix}$. O gradiente Euclidiano se move igualmente nas duas coordenadas. A direção do gradiente natural é $G^{-1}g=\begin{pmatrix}0.01\\1\end{pmatrix}$. A primeira coordenada é cem vezes mais sensível no espaço distributivo, então o mesmo orçamento estatístico permite um deslocamento muito menor nela.

![](assets/information-theory-for-ml/en/module-15/M15_natural_gradient_EN.png)

### Invariância de coordenadas no exemplo Bernoulli

Se o objetivo depende da probabilidade, $L=L(p)$, o fluxo do gradiente natural na coordenada $p$ é $\frac{dp}{dt}=-p(1-p)\frac{dL}{dp}$. Nas coordenadas logit, $\frac{dL}{dz}=\frac{dL}{dp}p(1-p)$ e $G_z=p(1-p)$, então $\frac{dz}{dt}=-G_z^{-1}\frac{dL}{dz}=-\frac{dL}{dp}$. Transformando de volta, $\frac{dp}{dt}=p(1-p)\frac{dz}{dt}=-p(1-p)\frac{dL}{dp}$.

Os dois sistemas de coordenadas descrevem o mesmo fluxo contínuo de distribuições. O fluxo de gradiente comum não tem essa propriedade.

Este é o resultado positivo forte do gradiente natural: **o campo vetorial transforma corretamente sob uma reparametrização suave e bijetiva do modelo estatístico**.

### Por que um passo finito ainda depende da implementação

Um algoritmo prático não dá deslocamento infinitesimal; dá um passo de Euler: $\theta_{t+1}=\theta_t-\rho G(\theta_t)^{-1}g_t$. Depois de uma mudança não linear de coordenadas, os pontos finais finitos só coincidem em primeira ordem em $\rho$. Invariância exata de passo finito exigiria integração geodésica ou retração compatível.

Implementações práticas dependem, portanto, de passos pequenos ou adaptativos, verificação da KL realizada depois da atualização, busca linear, amortecimento e aproximação adequada da matriz de curvatura.

O passo amortecido $(G+\lambda I)^{-1}g$ é frequentemente essencial numericamente. Porém, o $\lambda I$ acrescentado introduz componente Euclidiana e altera a geometria original. É um compromisso útil de engenharia, não detalhe neutro.

### Gradiente natural não é método de Newton

O método de Newton usa a Hessiana do objetivo: $\delta_{\mathrm N}=-H_L^{-1}g$. Gradiente natural usa a matriz de Fisher do modelo estatístico: $\delta_{\mathrm{NG}}=-G^{-1}g$.

Eles podem coincidir em configurações especiais de verossimilhança — por exemplo, para log-verossimilhança negativa esperada sob especificação apropriada do modelo. Em redes neurais, Fisher também tem relação próxima com Gauss–Newton generalizada para várias distribuições de saída de família exponencial. Mas Hessiana empírica, Fisher do modelo e GGN diferem em geral. Martens apresenta detalhadamente essas relações e consequências para otimização. ([Martens, 2020](https://jmlr.org/papers/v21/17-678.html))

> **A Fisher inversa não é acelerador mágico. Ela muda as unidades do passo para que orçamentos iguais correspondam aproximadamente a mudanças iguais na distribuição do modelo.**

## 15.4. Que “curvatura” é realmente usada numa rede profunda?

A matriz de Fisher completa de um modelo com bilhões de parâmetros não pode ser armazenada nem invertida diretamente. Antes de discutir aproximações, porém, é preciso decidir qual matriz se está aproximando.

### Fisher do modelo

Para um modelo condicional $p_\theta(y\mid x)$ e distribuição de entrada $\rho(x)$,

$$\boxed{G_{\mathrm{model}}(\theta)=\mathbb E_{x\sim\rho}\mathbb E_{y\sim p_\theta(\cdot\mid x)}[g_\theta(x,y)g_\theta(x,y)^\top]},$$

onde $g_\theta(x,y)=\nabla_\theta\log p_\theta(y\mid x)$. O detalhe crucial é que a esperança interna sorteia rótulos **do modelo atual**.

### Fisher empírica

Num conjunto de dados, calcula-se frequentemente $\widehat G_{\mathrm{emp}}=\frac1n\sum_{i=1}^ng_\theta(x_i,y_i)g_\theta(x_i,y_i)^\top$. Aqui os rótulos vêm dos dados, não de $p_\theta(\cdot\mid x_i)$. Essa matriz é o segundo momento dos gradientes por exemplo observados, mas em geral não é estimador não viesado da Fisher do modelo e não precisa aproximar a Hessiana. Kunstner, Balles e Hennig analisam essa distinção e suas patologias em detalhe. ([Kunstner et al., 2019](https://arxiv.org/abs/1905.12558))

Um exemplo pequeno mostra a dimensão da diferença. Para modelo Bernoulli em coordenadas logit, $G_{\mathrm{model}}=p(1-p)$. Se os dados têm taxa positiva verdadeira $q$, o segundo momento populacional do gradiente observado é $G_{\mathrm{data}}=q(1-p)^2+(1-q)p^2$. Para $q=0.8$ e $p=0.2$, temos $G_{\mathrm{model}}=0.16$ e $G_{\mathrm{data}}=0.52$. Ambas são construídas com gradientes ao quadrado, mas respondem a perguntas diferentes.

### Gauss–Newton generalizada

Se a saída da rede é $f_\theta(x)$ e a perda é $\ell(f,y)$, a matriz GGN é $G_{\mathrm{GGN}}=\mathbb E[J_f^\top H_{\ell,f}J_f]$, onde $J_f$ é o Jacobiano da saída em relação aos parâmetros e $H_{\ell,f}$ a Hessiana da perda em relação à saída. Se $\ell$ for convexa em $f$, GGN é semidefinida positiva. Para alguns modelos de saída probabilísticos ela coincide com a Fisher apropriada, mas isso requer parametrização de saída e perda específicas.

### K-FAC, Adam e Shampoo

**K-FAC** aproxima grandes blocos de Fisher ou GGN por produtos de Kronecker: $G_{\mathrm{layer}}\approx A\otimes B$. O fator $A$ descreve estatísticas das ativações de entrada; $B$, estatísticas dos gradientes retropropagados. Isso torna bem mais barata a aplicação de uma inversa aproximada, mas retém apenas parte da estrutura de correlações e ainda exige amortecimento. K-FAC foi introduzido explicitamente como aproximação eficiente à descida de gradiente natural. ([Martens e Grosse, 2015](https://arxiv.org/abs/1503.05671))

**Adam** acompanha primeiros e segundos momentos coordenadais de gradientes estocásticos e escala as atualizações aproximadamente por $1/(\sqrt{v_t}+\epsilon)$. É um pré-condicionador diagonal adaptativo. Gradientes ao quadrado podem lembrar uma estatística diagonal de Fisher empírica, mas Adam não inverte a Fisher do modelo nem herda invariância completa do gradiente natural.

**Shampoo** constrói matrizes estruturadas de segundos momentos ao longo dos eixos de tensores. Relaciona-se a AdaGrad matricial completo e preserva mais estrutura que métodos coordenadais, mas não é automaticamente uma aproximação de Fisher.

![](assets/information-theory-for-ml/en/module-15/M15_curvature_zoo_EN.png)

| Método | Objeto usado | Estrutura preservada | O que não garante automaticamente |
|---|---|---|---|
| Newton | Hessiana do objetivo | curvatura local do objetivo | invariância estatística por reparametrização |
| Gradiente natural | Fisher do modelo | geometria KL local | região de confiança global exata |
| GGN | curvatura da perda de saída | semidefinição positiva para perdas convexas de saída | igualdade com Fisher em toda tarefa |
| Fisher empírica | segundo momento de gradientes observados | disponibilidade direta nos dados | geometria Fisher correta fora de regimes especiais |
| Adam | momentos coordenadais dos gradientes | escala adaptativa barata | invariância de gradiente natural |
| K-FAC | blocos Kronecker de Fisher/GGN | correlações entre coordenadas dentro da camada | inversão exata da matriz completa |
| Shampoo | segundos momentos estruturados por tensor | estrutura entre eixos dos parâmetros | interpretação Fisher sem hipóteses adicionais |

## 15.5. Geometria de políticas: NPG, TRPO, PPO e KL em RLHF

Uma política é uma distribuição condicional, $\pi_\theta(a\mid s)$. A ideia de medir uma pequena mudança distributiva é, portanto, especialmente natural. Para uma distribuição de estados $d(s)$ escolhida, a matriz de Fisher da política é

$$G_\pi(\theta)=\mathbb E_{s\sim d,a\sim\pi_\theta}[\nabla_\theta\log\pi_\theta(a\mid s)\nabla_\theta\log\pi_\theta(a\mid s)^\top].$$

O gradiente natural da política é $\widetilde\nabla J=G_\pi^\dagger\nabla J$. Ele reescala a atualização para que direções sensíveis na distribuição de ações se movam com mais cautela.

### TRPO: região de confiança no espaço de políticas

TRPO começa com um objetivo substituto local e restringe a mudança média da política:

$$\boxed{\mathbb E_{s\sim d^{\pi_{\mathrm{old}}}}D_{\mathrm{KL}}(\pi_{\mathrm{old}}(\cdot\mid s)\|\pi_\theta(\cdot\mid s))\le\delta}.$$

Linearizar o objetivo e aproximar quadraticamente a KL produz o mesmo problema restrito da §15.3, logo, uma direção de gradiente natural. TRPO prático usa gradientes conjugados e busca linear, não uma geodésica exata. O artigo original deriva explicitamente o método prático por aproximações sucessivas a uma atualização de região de confiança motivada teoricamente. ([Schulman et al., 2015](https://arxiv.org/abs/1502.05477))

É preciso separar dois níveis: limites teóricos de melhoria usam controle mais forte da mudança distributiva; o algoritmo prático controla uma KL média empírica e confere numericamente o passo.

### PPO: substituto útil, não região de confiança rígida

PPO usa a razão de probabilidades $r_t=\pi_\theta(a_t\mid s_t)/\pi_{\mathrm{old}}(a_t\mid s_t)$ e a função substituta com clipping

$$L^{\mathrm{clip}}=\mathbb E\left[\min\left(r_tA_t,\operatorname{clip}(r_t,1-\varepsilon,1+\varepsilon)A_t\right)\right].$$

Isso permite várias épocas de atualizações em minibatches e frequentemente estabiliza a otimização. Ainda assim, o clipping controla razões para ações observadas na amostra, não a política inteira.

Um contraexemplo com três ações deixa isso explícito. Seja $\pi_{\mathrm{old}}=(0.50,0.49,0.01)$ e suponha que o lote contenha apenas a primeira ação. Considere $\pi_q=(0.50,q,0.50-q)$. A razão da ação amostrada é sempre um, então o substituto amostrado correspondente não muda. Mas $D_{\mathrm{KL}}(\pi_{\mathrm{old}}\|\pi_q)\supset0.49\log(0.49/q)\to\infty$ quando $q\to0$. Portanto, clipping não é restrição KL global. Implementações costumam monitorar KL aproximada, parar cedo ou acrescentar penalidade explícita. PPO foi proposto como método mais simples de primeira ordem, com benefícios práticos de TRPO, não como solução exata ao mesmo problema restrito. ([Schulman et al., 2017](https://arxiv.org/abs/1707.06347))

![](assets/information-theory-for-ml/en/module-15/M15_policy_geometry_EN.png)

### Dois termos KL diferentes em RLHF

O treinamento no estilo RLHF pode conter duas restrições distintas:

1. **KL por etapa** compara a política atual com o snapshot que gerou os dados da atualização atual. Limita o tamanho de um passo de otimização.
2. **KL à referência fixa** compara o modelo atual com um modelo SFT ou de referência fixo. Limita a deriva acumulada ao longo de toda a execução.

Uma forma compacta de lembrar:

> **TRPO pergunta “quanto nos movemos nesta etapa?”. A KL de referência pergunta “quanto nos afastamos do modelo inicial?”.**

Para um contexto fixo, o problema idealizado $\max_\pi\{\mathbb E_\pi[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\}$ tem ótimo de Gibbs exato $\boxed{\pi^*(y)\propto\pi_{\mathrm{ref}}(y)e^{r(y)/\beta}}$.

O Módulo 8 apresentou a derivação completa. Aqui importa a leitura geométrica: KL cobra afastamento da distribuição de referência e a inclinação exponencial é a solução proximal exata do objetivo idealizado.

DPO usa essa relação analítica para expressar preferências por razões logarítmicas entre política e referência. Não executa uma etapa de gradiente natural ou TRPO a cada minibatch. Álgebra KL compartilhada não torna os algoritmos idênticos.

Mais um limite: KL PAC-Bayes no Módulo 12 compara distribuições sobre hipóteses; KL de política em RLHF compara distribuições de respostas. A mesma fórmula não transfere uma garantia de generalização de um cenário para outro.

## 15.6. Geometria de Wasserstein e fluxos de distribuições

Geometria Fisher responde quão distinguíveis são modelos vizinhos. Às vezes, porém, a estrutura crucial está no próprio espaço das observações.

Considere duas massas pontuais, $P=\delta_0$ e $Q_\varepsilon=\delta_\varepsilon$. Para todo $\varepsilon\ne0$, os suportes são disjuntos. Ambas as direções KL são infinitas, variação total é um e Jensen–Shannon é $\log2$, quer o segundo ponto esteja a $10^{-6}$ ou $10^6$ unidades.

Wasserstein enxerga a estrutura relevante: $W_2(P,Q_\varepsilon)=|\varepsilon|$. Usa a geometria do espaço de dados.

### Definição por plano de transporte

Com custo quadrático,

$$\boxed{W_2^2(P,Q)=\inf_{\gamma\in\Pi(P,Q)}\mathbb E_{(X,Y)\sim\gamma}\|X-Y\|^2}.$$

Um acoplamento $\gamma$ especifica qual massa de $P$ é pareada com qual massa de $Q$. A métrica de base faz parte do problema. Reescalar uma coordenada muda o custo de transporte.

![](assets/information-theory-for-ml/en/module-15/M15_two_geometries_EN.png)

### Forma dinâmica

A fórmula de Benamou–Brenier exprime a mesma distância como ação cinética mínima:

$$W_2^2(P_0,P_1)=\inf_{p_t,v_t}\int_0^1\int\|v_t(x)\|^2p_t(x)\,dx\,dt$$

sujeita à equação de continuidade $\partial_tp_t+\nabla\cdot(p_tv_t)=0$. O ponto no espaço agora é uma distribuição completa $p_t$, e o campo vetorial $v_t$ transporta sua massa. Nem todo caminho entre $P_0$ e $P_1$ é geodésico; uma geodésica minimiza a ação.

### Fluxos normais contínuos

Se uma partícula segue a EDO $dx_t/dt=v_t(x_t)$, então sua densidade evolui ao longo da trajetória segundo

$$\boxed{\frac{d}{dt}\log p_t(x_t)=-\nabla\cdot v_t(x_t)}.$$

Esse é o análogo contínuo da fórmula de mudança de variáveis e fundamenta fluxos normais contínuos. Neural ODEs mostraram como treinar tais modelos e calcular verossimilhanças pela divergência integrada. ([Chen et al., 2018](https://arxiv.org/abs/1806.07366))

### Flow Matching: o caminho é escolhido primeiro

Flow Matching não começa avaliando uma log-densidade indisponível. Escolhe uma família de distribuições intermediárias ou caminhos de probabilidade condicionais e treina um campo vetorial neural por regressão à velocidade que realiza a evolução escolhida.

Há duas liberdades centrais de projeto: o acoplamento entre pontos iniciais e finais; e o caminho entre cada par acoplado. As mesmas marginais terminais admitem muitos acoplamentos e, portanto, muitos campos vetoriais e trajetórias. Flow Matching é compatível tanto com caminhos de difusão como com caminhos baseados em interpolação de deslocamento de transporte ótimo. Essa flexibilidade faz parte do método original. ([Lipman et al., 2022](https://arxiv.org/abs/2210.02747))

![](assets/information-theory-for-ml/en/module-15/M15_flow_paths_EN.png)

No transporte Gaussiano unidimensional, o papel do acoplamento fica especialmente claro. Sejam $X_0=\mu_0+\sigma_0Z$ e $X_1=\mu_1+\sigma_1Z$, compartilhando $Z\sim\mathcal N(0,1)$. A interpolação $X_t=(1-t)X_0+tX_1$ é a geodésica de Wasserstein entre as marginais Gaussianas. Se $X_0$ e $X_1$ forem amostrados independentemente, os extremos continuam corretos, mas a ação cinética é maior. O acoplamento não é mera contabilidade; determina a geometria do caminho.

### Rectified Flow

Rectified Flow treina uma EDO para seguir linhas retas entre pares retirados de um acoplamento escolhido e pode repetidamente “retificar” o transporte resultante. O trabalho original mostra que a retificação não aumenta custos de transporte convexos do acoplamento induzido e pode produzir trajetórias mais fáceis de simular com discretização grosseira. ([Liu, Gong e Liu, 2022](https://arxiv.org/abs/2209.03003))

Isso não implica que todo fluxo retificado treinado seja o mapa de transporte ótimo exato ou uma geodésica global de Wasserstein. Linearidade do caminho, qualidade do acoplamento, erro de regressão e erro de integração numérica são questões distintas.

### EDO de fluxo de probabilidade e difusão

Para a EDE $dX_t=f(X_t,t)dt+g(t)dW_t$ com coeficiente de difusão escalar independente do estado, a EDO de fluxo de probabilidade correspondente tem deriva

$$\boxed{\frac{dX_t}{dt}=f(X_t,t)-\frac12g(t)^2\nabla_x\log p_t(X_t)}.$$

Com score exato, EDE e EDO têm as mesmas marginais de tempo único $p_t$. Suas trajetórias e acoplamentos diferem: uma é estocástica e outra determinística. Essa EDO neural equivalente é derivada na estrutura de EDEs baseadas em score. ([Song et al., 2021](https://arxiv.org/abs/2011.13456))

Por fim, distinga dois scores: $\nabla_x\log p_t(x)$ é gradiente no espaço de observações usado em difusão; $G(\theta)^{-1}\nabla_\theta L$ é gradiente natural no espaço de parâmetros transformado pela geometria Fisher. Ambos envolvem distribuições e gradientes, mas vivem em espaços diferentes.

## 15.7. Famílias exponenciais, coordenadas duais e mirror descent

O Módulo 8 derivou a forma de família exponencial $p_\theta(x)=h(x)\exp(\theta^\top T(x)-A(\theta))$. Podemos agora lê-la geometricamente.

Os parâmetros de esperança são $\eta=\nabla A(\theta)=\mathbb E_\theta[T(X)]$, e a matriz de Fisher é

$$\boxed{G(\theta)=\nabla^2A(\theta)=\operatorname{Cov}_\theta(T(X))}.$$

A KL entre dois membros da família é divergência de Bregman da função log-partição:

$$\boxed{D_{\mathrm{KL}}(p_{\theta_1}\|p_{\theta_2})=B_A(\theta_2,\theta_1)}.$$

A ordem importa: a tangente a $A$ é tomada em $\theta_1$ e avaliada em $\theta_2$. Em coordenadas duais, $D_{\mathrm{KL}}(p_{\theta_1}\|p_{\theta_2})=B_{A^*}(\eta_1,\eta_2)$.

![](assets/information-theory-for-ml/en/module-15/M15_dual_coordinates_EN.png)

Coordenadas naturais $\theta$ e coordenadas de esperança $\eta$ formam dois sistemas afins relacionados pela dualidade de Legendre. Esse é o significado de estrutura duplamente plana. “Plana” se refere ao par de conexões afins e/m; não implica curvatura Riemanniana zero para a conexão Levi–Civita de Fisher–Rao. A família Gaussiana da §15.9 é um contraexemplo explícito.

### Mirror descent

Uma etapa de mirror descent tem a forma

$$w_{t+1}=\arg\min_w\left\{\rho g_t^\top w+D_\psi(w,w_t)\right\},$$

em que $D_\psi$ é a divergência de Bregman gerada por função convexa $\psi$.

No simplex de probabilidades, a escolha natural $\psi(p)=\sum_i p_i\log p_i$ produz $D_\psi(p,q)=D_{\mathrm{KL}}(p\|q)$. A atualização é

$$\boxed{p_{t+1,i}=\frac{p_{t,i}e^{-\rho g_{t,i}}}{\sum_jp_{t,j}e^{-\rho g_{t,j}}}}.$$

É a mesma inclinação exponencial do Módulo 8. Lá surgiu como ótimo MaxEnt ou regularizado por KL; aqui surge como atualização proximal no simplex.

Localmente, uma divergência de Bregman tem forma quadrática:

$$D_\psi(w+dw,w)=\frac12dw^\top\nabla^2\psi(w)dw+o(\|dw\|^2).$$

Mirror descent e gradiente natural são, portanto, intimamente relacionados pela métrica local correspondente; em famílias exponenciais a relação é especialmente clara nas coordenadas duais. Globalmente, não são o mesmo algoritmo para $\psi$ arbitrária e passo finito. Mirror descent usa a divergência de Bregman assimétrica completa; gradiente natural usa sua métrica quadrática local. Raskutti e Mukherjee analisam essa equivalência na variedade Riemanniana dual de famílias exponenciais. ([Raskutti e Mukherjee, 2013](https://arxiv.org/abs/1310.7780))

## 15.8. Mapa prático: escolha o objeto antes da geometria

Depois de todas essas fórmulas, é tentador exagerar e chamar Fisher de “geometria verdadeira do aprendizado de máquina”, ou substituí-la por Wasserstein em toda parte. O mapa útil é mais modesto.

| Tarefa | Ponto no espaço | Significado de pequena mudança | Construção útil |
|---|---|---|---|
| modelo de verossimilhança | $p_\theta$ | distribuições vizinhas são difíceis de distinguir | Fisher / KL local |
| atualização de política | $\pi_\theta(a\mid s)$ | distribuições de ações mudam pouco nos estados relevantes | KL / Fisher da política, média nos estados |
| pesos no simplex | distribuição $p$ | pequeno custo Bregman desde o ponto atual | mirror descent / KL |
| transporte de amostras | distribuição no espaço de dados | massa se move por pouca distância | Wasserstein / transporte ótimo |
| regressão determinística | parâmetros ou saídas | pequeno erro funcional específico da tarefa | Hessiana, GGN ou métrica da tarefa |
| rede grande | blocos estruturados de parâmetros | curvatura útil aproximada dentro do orçamento | K-FAC, Shampoo, pré-condicionadores adaptativos |

![](assets/information-theory-for-ml/en/module-15/M15_decision_map_EN.png)

Antes de usar linguagem geométrica, faça cinco perguntas:

1. **Qual objeto está sendo atualizado?** Parâmetros, distribuições de resposta, representações ou trajetórias de amostras?
2. **O que deve contar como pequeno?** KL, custo de transporte, mudança de logit ou erro da tarefa?
3. **A aproximação é local?** Em caso afirmativo, o passo realizado é realmente pequeno o bastante?
4. **Que matriz ou divergência o código calcula?** Fisher do modelo, Fisher empírica, GGN ou apenas momento diagonal?
5. **O que se confere depois da atualização?** KL realizada, qualidade da tarefa, custo de integração ou deriva da política?

A síntese central é:

> **A geometria não escolhe o objetivo de aprendizado. Determina quais movimentos são considerados próximos enquanto se otimiza esse objetivo.**

Gradiente natural não corrige recompensa mal especificada. Wasserstein não garante caminho conveniente para uma rede neural finita. K-FAC não torna convexo um problema não convexo. Porém, uma geometria adequada pode remover dependência artificial das coordenadas, dar significado a uma região de confiança e identificar que estrutura de curvatura vale preservar.

## 15.9. Aprofundamento matemático: geometria-$\alpha$ e exemplos exatos

> **Opcional numa primeira leitura.** O percurso principal de ML está completo. Aqui examinamos como uma métrica Fisher pode coexistir com várias conexões assimétricas e escrevemos duas geodésicas em forma fechada.

### Divergências-$\alpha$ na convenção de Amari

Para $\alpha\ne\pm1$,

$$\boxed{D^{(\alpha)}(P\|Q)=\frac4{1-\alpha^2}\left[1-\int p^{(1-\alpha)/2}q^{(1+\alpha)/2}\right]}.$$

Os limites são $\alpha\to-1$: $D^{(\alpha)}(P\|Q)\to D_{\mathrm{KL}}(P\|Q)$; $\alpha\to+1$: $D^{(\alpha)}(P\|Q)\to D_{\mathrm{KL}}(Q\|P)$. Em $\alpha=0$, obtém-se múltiplo constante da distância de Hellinger ao quadrado.

Esse $\alpha$ é o parâmetro geométrico de Amari, não a ordem da divergência de Rényi. Existem convenções de sinal e escala diferentes; por isso, os limites devem ser lidos junto com a definição.

Todas as divergências-$\alpha$ suaves dessa família induzem a mesma métrica de Fisher em segunda ordem. Suas diferenças aparecem em terceira ordem e determinam conexões afins diferentes: $\alpha=+1$, conexão e; $\alpha=-1$, conexão m; $\alpha=0$, conexão Levi–Civita da métrica Fisher.

![](assets/information-theory-for-ml/en/module-15/M15_alpha_geometry_EN.png)

Este é o ponto conceitual-chave: **uma métrica descreve comprimento local, mas sozinha não recupera a assimetria de uma divergência nem sua noção de linha reta**.

### Distribuições categóricas como parte de uma esfera

Para uma distribuição categórica interior $p=(p_1,\ldots,p_K)$, o elemento de linha Fisher é $ds^2=\sum_{i=1}^Kdp_i^2/p_i$, com $\sum_i dp_i=0$. Defina $\psi_i=2\sqrt{p_i}$. Então $\sum_i\psi_i^2=4$ e $ds^2=\sum_i d\psi_i^2$.

Assim, o interior do simplex é mapeado ao ortante positivo de uma esfera de raio 2. A distância exata é

$$\boxed{d_{\mathrm{FR}}(P,Q)=2\arccos\left(\sum_i\sqrt{p_iq_i}\right)}.$$

Para $K=2$, isso se reduz à fórmula Bernoulli da §15.2. O coeficiente $\sum_i\sqrt{p_iq_i}$ já apareceu no Módulo 11 como coeficiente de Bhattacharyya e na distância de Hellinger. Aqui torna-se o cosseno de um ângulo esférico.

### Geodésica Bernoulli

Na coordenada $u=2\arcsin\sqrt p$, a geodésica é uma linha comum: $u(t)=(1-t)u(p_0)+tu(p_1)$. Transformando de volta,

$$\boxed{p(t)=\sin^2\left(\frac{u(t)}2\right)}.$$

Não é a interpolação linear de probabilidades $(1-t)p_0+tp_1$.

### Família Normal e plano hiperbólico

Para $X\sim\mathcal N(\mu,\sigma^2)$, a matriz Fisher nas coordenadas $(\mu,\sigma)$ é $G(\mu,\sigma)=\begin{pmatrix}1/\sigma^2&0\\0&2/\sigma^2\end{pmatrix}$. Seja $x=\mu/\sqrt2$ e $y=\sigma$. Então $ds^2=2(dx^2+dy^2)/y^2$. Essa é uma métrica escalada do semiplano superior de Poincaré, com curvatura Gaussiana constante $K=-1/2$.

![](assets/information-theory-for-ml/en/module-15/M15_gaussian_geometry_EN.png)

Assim, a família Normal é uma família exponencial e é duplamente plana, mas não é plana em sentido Riemanniano para a conexão Levi–Civita de Fisher–Rao. Os dois usos de “plana” se referem a conexões diferentes.

### Teorema de Chentsov

Na estatística clássica de dimensão finita, o teorema de Chentsov diz, grosso modo, que, a menos de escala global, a métrica Fisher–Rao é a única métrica Riemanniana nos simplexes de probabilidade compatível com estatísticas suficientes e mapeamentos estocásticos adequados.

É uma justificativa poderosa para Fisher como geometria estatística. Não implica que Fisher seja o custo correto para mover imagens, coordenadas físicas ou estados latentes. A métrica de base do espaço de dados não aparece no teorema. Wasserstein responde a outra pergunta; as duas construções não competem.

## 15.11. Conclusão

Ao final do curso, grandezas informacionais conhecidas adquiriram outro papel. Entropia e KL começaram como custos de incerteza e incompatibilidade de modelos. Seu comportamento de segunda ordem agora define a forma local do espaço de distribuições e muda o significado de um passo de gradiente.

Três perguntas mantêm o mapa claro:

- **Fisher–Rao:** quão distinguíveis são modelos probabilísticos vizinhos?
- **Geometria de Bregman e mirror descent:** como atualizar uma distribuição restrita em relação ao ponto atual?
- **Wasserstein:** quanto custa mover fisicamente massa de probabilidade pelo espaço de dados?

Essas geometrias não podem ser substituídas mecanicamente umas pelas outras. Juntas, porém, organizam vários métodos modernos de ML:

$$\boxed{\begin{array}{c}\text{distinguibilidade local}\longrightarrow\text{gradiente natural e regiões de confiança}\\[1mm]\text{custo proximal assimétrico}\longrightarrow\text{atualizações mirror e exponenciais}\\[1mm]\text{custo de transporte de massa}\longrightarrow\text{CNFs, Flow Matching e trajetórias de difusão}\end{array}}.$$

A lição principal não é que todo algoritmo popular seja “na verdade” um teorema geométrico. É esta:

> **Primeiro defina o objeto, depois defina o significado de proximidade e só então escolha uma geometria e uma aproximação computável.**

Geometria da informação encerra o curso não com mais um slogan universal, mas com uma disciplina de formulação do problema. Uma fórmula se torna mais forte quando sabemos exatamente o que mede — e onde sua promessa termina.

## Fontes principais

1. S.-I. Amari, [*Information Geometry and Its Applications*](https://link.springer.com/book/10.1007/978-4-431-55978-8), Springer, 2016.
2. S.-I. Amari, [*Natural Gradient Works Efficiently in Learning*](https://doi.org/10.1162/089976698300017746), 1998.
3. J. Martens, [*New Insights and Perspectives on the Natural Gradient Method*](https://jmlr.org/papers/v21/17-678.html), 2020.
4. J. Martens e R. Grosse, [*Optimizing Neural Networks with Kronecker-factored Approximate Curvature*](https://arxiv.org/abs/1503.05671), 2015.
5. F. Kunstner, L. Balles e P. Hennig, [*Limitations of the Empirical Fisher Approximation*](https://arxiv.org/abs/1905.12558), 2019.
6. S. Kakade, [*A Natural Policy Gradient*](https://proceedings.neurips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html), NeurIPS 2001.
7. J. Schulman et al., [*Trust Region Policy Optimization*](https://arxiv.org/abs/1502.05477), 2015.
8. J. Schulman et al., [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347), 2017.
9. R. Rafailov et al., [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290), 2023.
10. R. T. Q. Chen et al., [*Neural Ordinary Differential Equations*](https://arxiv.org/abs/1806.07366), 2018.
11. Y. Lipman et al., [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747), 2022.
12. X. Liu, C. Gong e Q. Liu, [*Flow Straight and Fast*](https://arxiv.org/abs/2209.03003), 2022.
13. Y. Song et al., [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456), 2021.
14. G. Raskutti e S. Mukherjee, [*The Information Geometry of Mirror Descent*](https://arxiv.org/abs/1310.7780), 2013.
