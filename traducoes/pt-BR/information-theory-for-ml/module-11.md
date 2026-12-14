# Módulo 11. Comparação de distribuições: divergências f, críticos variacionais e distância de Wasserstein

> **Como ler este módulo.** O percurso principal é formado pelas seções 11.1–11.9. Primeiro construímos a família de divergências f, depois mostramos como classificadores e críticos variacionais recuperam razões de densidade a partir de amostras. O mesmo mecanismo leva a GANs, f-GAN, MINE e InfoNCE. A seção 11.8 muda a perspectiva e acrescenta geometria por meio de IPMs, distância de Wasserstein e MMD. A seção 11.10 é um aprofundamento matemático opcional sobre componentes de medidas singulares, convexidade conjunta e condições exatas da representação dual.

## 11.1. De dois conjuntos de amostras a um problema de comparação de distribuições

KL foi a ferramenta de trabalho dos módulos anteriores. Ela apareceu em entropia cruzada, informação mútua, ELBO, Information Bottleneck, políticas regularizadas por KL e MDL. O ML moderno costuma apresentar, porém, uma situação mais difícil: **podemos amostrar de duas distribuições, mas não avaliar suas densidades**.

Esse é o cenário comum de um gerador implícito. Ele pode produzir rapidamente $X=G_\theta(Z)$, enquanto o valor pontual $q_\theta(x)$ normalmente não está disponível. A expressão $D_{\mathrm{KL}}(P\|Q_\theta)=\mathbb E_P\log\frac{p(X)}{q_\theta(X)}$ continua matematicamente bem definida, mas não se transforma diretamente numa perda computável.

Considere um exemplo bem menor. Uma primeira fonte emite $a$ e $b$ com probabilidades $P=(0.8,0.2)$; uma segunda fonte emite esses símbolos com probabilidades $Q=(0.2,0.8)$. Se as duas fontes forem a priori igualmente prováveis, o classificador ótimo de fonte devolve $\Pr(P\mid a)=0.8$ e $\Pr(P\mid b)=0.2$. Seus logits são $\log4$ e $-\log4$. Isso já sugere o mecanismo central: um classificador ideal faz mais do que distinguir dois conjuntos de amostras; ele codifica **a razão entre suas probabilidades**. Derivamos a afirmação exata na seção 11.4.

O mesmo padrão aparece em muitos problemas de ML:

- a distribuição dos dados $P_{\mathrm{data}}$ é comparada à distribuição do gerador $Q_\theta$;
- a distribuição conjunta $P_{XY}$ é comparada ao produto $P_X\otimes P_Y$ na estimação de informação mútua;
- distribuições de representações são comparadas antes e depois de uma mudança de distribuição;
- dois conjuntos de amostras são comparados num teste de duas amostras;
- uma política de referência é comparada a uma política atualizada.

Esses cenários levantam três perguntas distintas:

1. **O que deve contar como erro de distribuição?** Massa ausente, massa extra e deslocamento geométrico não são a mesma falha.
2. **Como estimar a discrepância a partir de amostras?** É aqui que entram classificadores e críticos variacionais.
3. **O próprio espaço amostral carrega geometria útil?** Divergências f usam razões de probabilidade, enquanto Wasserstein também usa distâncias entre pontos.

![](assets/information-theory-for-ml/en/module-11/M11_big_picture_EN.png)

A construção principal deste módulo é:

> **Um crítico variacional transforma uma razão de densidades inacessível num problema treinável baseado em amostras.**

É útil ver a sequência toda antes de estudar os passos:

$$\text{discrepância populacional}\longrightarrow\text{melhor crítico numa classe escolhida}\longrightarrow\text{crítico ajustado em dados finitos}.$$

A primeira seta pode deixar uma **lacuna variacional** se a classe de funções for pequena demais. A segunda acrescenta erro estatístico e de otimização. Isso não torna os críticos inúteis; informa precisamente qual quantidade o treinamento produziu.

Salvo indicação em contrário, os logaritmos são naturais e as grandezas logarítmicas são medidas em nats.

## 11.2. Divergências f: um modelo, diferentes penalidades

Sejam $P$ e $Q$ distribuições com densidades $p$ e $q$ em relação a uma medida-base comum. No percurso principal, suponha por enquanto que $P\ll Q$. Defina a razão de densidades $r(x)=p(x)/q(x)$. Ela tem interpretação direta:

- $r(x)=1$: as distribuições atribuem a mesma massa relativa em $x$;
- $r(x)>1$: $Q$ aloca menos massa que $P$;
- $r(x)<1$: $Q$ aloca mais massa que $P$.

Escolha uma função convexa $f:(0,\infty)\to\mathbb R$, com $f(1)=0$. Ela especifica quão custoso deve ser cada valor da razão de densidades. A divergência f correspondente é

$$\boxed{D_f(P\|Q)=\int q(x)f\!\left(\frac{p(x)}{q(x)}\right)dx=\mathbb E_Q[f(r(X))]}.$$

Nesse sentido, $f$ é um **esquema de penalidade para erros na razão de densidades**. Esquemas diferentes geram discrepâncias diferentes.

### Por que a divergência é não negativa

Como $\mathbb E_Q[r]=\int q\frac pq=1$, a desigualdade de Jensen fornece

$$D_f(P\|Q)=\mathbb E_Q[f(r)]\ge f(\mathbb E_Qr)=f(1)=0.$$

Há uma sutileza útil. A própria função geradora $f(t)$ não precisa ser não negativa em todo $t$. O que é não negativo é sua **pontuação média** sob a restrição $\mathbb E_Qr=1$. Por isso, geradores equivalentes podem assumir valores negativos sem produzir uma divergência negativa.

A igualdade sempre vale quando $P=Q$. Para que a igualdade inversa implique $P=Q$, $f$ precisa ser suficientemente estritamente convexa no intervalo realmente assumido por $r$.

### Exemplos principais

Usamos a seguinte normalização no curso:

| Discrepância | Gerador $f(t)$ | Forma explícita |
|---|---|---|
| KL direta $D_{\mathrm{KL}}(P\|Q)$ | $t\log t$ | $\int p\log(p/q)$ |
| KL reversa $D_{\mathrm{KL}}(Q\|P)$ | $-\log t$ | $\int q\log(q/p)$ |
| $\chi^2$ de Pearson $\chi^2(P\|Q)$ | $(t-1)^2$ | $\int q(p/q-1)^2$ |
| distância de Hellinger ao quadrado | $\frac12(\sqrt t-1)^2$ | $\frac12\int(\sqrt p-\sqrt q)^2$ |
| variação total (TV) | $\frac12|t-1|$ | $\frac12\int|p-q|$ |
| Jensen–Shannon | $\frac12[t\log\frac{2t}{1+t}+\log\frac{2}{1+t}]$ | $\frac12D_{\mathrm{KL}}(P\|M)+\frac12D_{\mathrm{KL}}(Q\|M)$, $M=(P+Q)/2$ |

Com essa normalização, $0\le H^2(P,Q)\le1$, $0\le\operatorname{TV}(P,Q)\le1$ e $0\le D_{\mathrm{JS}}(P,Q)\le\log2$.

![](assets/information-theory-for-ml/en/module-11/M11_f_generators_EN.png)

### O gerador não é único

Substituir $f$ por $\widetilde f(t)=f(t)+a(t-1)$ não altera a divergência, pois $\mathbb E_Q[a(r-1)]=a(\mathbb E_Qr-1)=0$. Logo, $D_{\widetilde f}(P\|Q)=D_f(P\|Q)$.

É por isso que tabelas às vezes exibem fórmulas aparentemente diferentes para a mesma discrepância: as expressões diferem por um termo linear que desaparece na média.

### Uma família vizinha: divergências de potência e de Rényi

Para $\alpha\ne0,1$, o gerador convexo

$$f_\alpha(t)=\frac{t^\alpha-\alpha t+\alpha-1}{\alpha(\alpha-1)}$$

define uma família de divergências f de potência. Os limites $\alpha\to1$ e $\alpha\to0$ dão geradores afins-equivalentes a KL direta e reversa.

Para $\alpha>0$, $\alpha\ne1$, a divergência de Rényi,

$$D_\alpha^{\mathrm R}(P\|Q)=\frac1{\alpha-1}\log\int p^\alpha q^{1-\alpha},$$

é uma transformação monotônica da divergência f de potência correspondente e, portanto, induz a mesma ordenação de pares de distribuições para $\alpha$ fixo, mas **em geral não tem a forma** $\mathbb E_Q[f(p/q)]$. Não se pode transferir propriedades de todas as divergências f à divergência de Rényi só porque a notação parece semelhante.

## 11.3. O que as divergências f conseguem enxergar

Uma divergência f acompanha como uma medida de probabilidade repondera outra. A construção explica tanto sua força quanto seu limite natural.

### O processamento não pode aumentar a distinguibilidade

Aplique o mesmo canal estocástico $K(dy\mid x)$ a $P$ e $Q$, e denote as distribuições de saída por $P_Y$ e $Q_Y$. Então

$$\boxed{D_f(P_Y\|Q_Y)\le D_f(P\|Q)}.$$

Essa é a desigualdade de processamento de dados. A demonstração curta expõe o mecanismo. Seja $r(X)=\frac{dP}{dQ}(X)$. A razão de densidades de saída é a média condicional da razão de entrada:

$$\frac{dP_Y}{dQ_Y}(Y)=\mathbb E_Q[r(X)\mid Y].$$

A desigualdade de Jensen condicional fornece

$$\begin{aligned}D_f(P_Y\|Q_Y)&=\mathbb E_{Q_Y}f\bigl(\mathbb E_Q[r(X)\mid Y]\bigr)\\&\le\mathbb E_Q[f(r(X))]\\&=D_f(P\|Q).\end{aligned}$$

Esse é todo o mecanismo: o canal substitui a razão exata $r(X)$ por uma média condicional. A média suaviza distinções, e a convexidade impede que a penalidade média aumente.

Para uma representação $Z=T(X)$, a conclusão é que um codificador fixo não pode tornar dois grupos **mais distinguíveis no nível de distribuições populacionais** do que eram na entrada. Uma sonda linear restrita ainda pode ter desempenho muito melhor em $Z$ do que em $X$: o codificador pode tornar uma distinção existente mais acessível à classe de leitura escolhida.

![](assets/information-theory-for-ml/en/module-11/M11_dpi_EN.png)

### Invariância sob reparametrização invertível

Se $T$ for uma bijeção mensurável com inversa mensurável, então $D_f(T_\#P\|T_\#Q)=D_f(P\|Q)$. Numa mudança suave de coordenadas, os fatores Jacobianos se cancelam na razão de densidades. Assim, uma divergência f não muda quando os mesmos objetos são descritos nas coordenadas originais, normalizadas ou em qualquer outra representação invertível.

Essa invariância é poderosa e também revela uma limitação: divergências f **não usam geometria externa**. Sabem como as probabilidades se comparam, mas não se dois pontos distintos estão próximos segundo distância Euclidiana, cosseno ou perceptual.

### O que a escolha de $f$ altera

Para uma direção fixa $D_f(P\|Q)$, valores grandes de $r=p/q$ marcam regiões onde $Q$ subestima $P$. Valores pequenos marcam regiões onde $Q$ atribui mais massa que $P$.

Geradores diferentes ponderam esses dois erros de forma distinta. Numa **família de modelos restrita**, podem selecionar projeções diferentes da mesma distribuição-alvo:

- KL direta penaliza fortemente regiões com massa substancial de $P$ que recebem probabilidade ínfima sob $Q$;
- KL reversa penaliza fortemente massa de $Q$ em regiões onde $P$ quase não existe;
- divergências limitadas como JS, Hellinger e TV saturam gradualmente sob incompatibilidade severa.

Daí vem a heurística conhecida de cobertura de modos versus busca de modos. O Módulo 3 a mostrou quando uma única Gaussiana aproximava uma mistura. A afirmação precisa trata de projeção numa família restrita, não de uma lei universal para todo otimizador cuja perda contém a mesma sigla.

### Suportes disjuntos

Suponha que $P$ e $Q$ sejam mutuamente singulares. Divergências f comuns atingem seus valores de fronteira: $D_{\mathrm{JS}}(P,Q)=\log2$, $\operatorname{TV}(P,Q)=1$ e $H^2(P,Q)=1$, enquanto KL direta e $\chi^2$ de Pearson tornam-se infinitas nas direções correspondentes.

Os valores são diferentes. O que compartilham é que deixam de informar **quão distantes estão os suportes**. Suportes separados por $10^{-3}$ e por $10^3$ podem receber o mesmo valor de JS. A seção 11.8 recupera essa geometria ausente com a distância de Wasserstein.

## 11.4. Classificação como estimação da razão de densidades

Voltamos ao jogo de classificação de fontes da abertura e o derivamos exatamente. Monte uma amostra binária: com probabilidade $\pi$, sorteie $X\sim P$ e defina $C=1$; com probabilidade $1-\pi$, sorteie $X\sim Q$ e defina $C=0$. A regra de Bayes dá o classificador probabilístico ótimo:

$$D^*(x)=\Pr(C=1\mid X=x)=\frac{\pi p(x)}{\pi p(x)+(1-\pi)q(x)}.$$

Tomando as chances,

$$\frac{D^*(x)}{1-D^*(x)}=\frac{\pi p(x)}{(1-\pi)q(x)},$$

logo

$$\boxed{\operatorname{logit}D^*(x)=\log\frac{p(x)}{q(x)}+\log\frac\pi{1-\pi}}.$$

Com priors de classe iguais, o termo das chances prévias desaparece: $\operatorname{logit}D^*(x)=\log\frac{p(x)}{q(x)}$.

![](assets/information-theory-for-ml/en/module-11/M11_classifier_ratio_EN.png)

No exemplo de dois pontos da seção 11.1, $D^*(a)=0.8$ e $D^*(b)=0.2$, portanto $\operatorname{logit}D^*(a)=\log4$ e $\operatorname{logit}D^*(b)=-\log4$. O classificador ideal recupera exatamente a razão logarítmica necessária para KL e muitas divergências relacionadas.

Essa é uma ferramenta central em inferência sem verossimilhança: em vez de estimar duas densidades separadamente, estimamos uma função que distingue suas amostras.

Ainda assim, é preciso separar duas tarefas: **classificação da fonte** exige a decisão ou ordenação correta; **estimação da razão de densidades** também exige probabilidades calibradas. Com classes quase separáveis, a acurácia pode ser perfeita enquanto os logits têm confiança excessiva arbitrária. Alta acurácia confirma que as amostras são distinguíveis, mas sozinha não fornece uma estimativa numérica precisa de $p/q$.

## 11.5. Forma variacional: tornando uma discrepância treinável

A classificação ofereceu uma rota para a razão de densidades. Agora derivamos um mecanismo que funciona para toda a família de divergências f.

### Da desigualdade de Fenchel a um limite inferior

Para convexa $f$, defina o conjugado convexo

$$\boxed{f^*(s)=\sup_{t>0}\{st-f(t)\}}.$$

A definição implica a desigualdade de Fenchel, $f(t)\ge st-f^*(s)$, para todo $s$ admissível. Escolha $s=T(x)$ ponto a ponto e defina $t=p(x)/q(x)$:

$$f\!\left(\frac pq\right)\ge T\frac pq-f^*(T).$$

Multiplique por $q$ e integre:

$$\begin{aligned}D_f(P\|Q)&=\mathbb E_Qf\!\left(\frac pq\right)\\&\ge\mathbb E_Q\left[T\frac pq-f^*(T)\right]\\&=\mathbb E_P[T]-\mathbb E_Q[f^*(T)].\end{aligned}$$$

Assim, **toda** função admissível $T$ fornece um limite inferior:

$$\boxed{\mathbb E_P[T]-\mathbb E_Q[f^*(T)]\le D_f(P\|Q)}.$$

Com uma classe de funções suficientemente rica e as condições de regularidade apropriadas, o supremo fornece

$$\boxed{D_f(P\|Q)=\sup_T\{\mathbb E_P[T(X)]-\mathbb E_Q[f^*(T(X))]\}}.$$

Para uma $f$ diferenciável e estritamente convexa, o crítico ótimo ponto a ponto satisfaz

$$\boxed{T^*(x)=f'\!\left(\frac{p(x)}{q(x)}\right)}.$$

Se $f'$ for invertível, o crítico ideal recupera a razão de densidades: $p(x)/q(x)=(f')^{-1}(T^*(x))$.

![](assets/information-theory-for-ml/en/module-11/M11_variational_critic_EN.png)

O papel do crítico agora é exato. Ele não precisa emitir uma probabilidade de classe; em geral, aprende a transformação da razão de densidades determinada por $f$.

### Do teorema a uma execução de treinamento neural

Seja $\mathcal T$ uma classe restrita de críticos, como uma arquitetura neural fixa. Então

$$\sup_{T\in\mathcal T}\{\mathbb E_PT-\mathbb E_Qf^*(T)\}\le D_f(P\|Q).$$

Uma execução prática acrescenta mais três aproximações: as esperanças populacionais são substituídas por médias de amostras finitas; a otimização pode não encontrar o melhor crítico nem mesmo dentro de $\mathcal T$; e muitas vezes os mesmos dados são usados para ajustar o crítico e relatar seu valor.

O terceiro ponto é especialmente importante. Para um $T$ **fixo**, o objetivo populacional é um limite inferior. O máximo do objetivo empírico numa classe flexível pode sobreajustar e exceder a divergência populacional. Um protocolo sólido separa treinamento do crítico e avaliação em dados reservados e inclui uma referência de permutação.

### KL: formas NWJ e Donsker–Varadhan

Para KL direta, tome $f(t)=t\log t$. Seu conjugado é $f^*(s)=e^{s-1}$. A fórmula geral torna-se

$$\boxed{D_{\mathrm{KL}}(P\|Q)=\sup_T\{\mathbb E_P[T]-\mathbb E_Q[e^{T-1}]\}}.$$

Na literatura de estimação de informação mútua, essa forma é frequentemente chamada Nguyen–Wainwright–Jordan, ou NWJ. Seu crítico ótimo é $T^*(x)=1+\log\frac{p(x)}{q(x)}$.

Outra representação exata é a de Donsker–Varadhan:

$$\boxed{D_{\mathrm{KL}}(P\|Q)=\sup_G\{\mathbb E_P[G]-\log\mathbb E_Q[e^G]\}}.$$

A relação é mais fácil de derivar do que decorar. Substitua $T=G+c$ no objetivo NWJ: $\mathbb E_P[G]+c-e^{c-1}\mathbb E_Q[e^G]$. O ótimo em relação ao deslocamento livre $c$ é $c^*=1-\log\mathbb E_Q[e^G]$. Substituí-lo deixa o objetivo DV. Consequentemente, o crítico DV ótimo é definido a menos de uma constante aditiva: $G^*(x)=\log\frac{p(x)}{q(x)}+\text{const}$.

As duas fórmulas são exatas no nível populacional, mas seus estimadores de amostra finita se comportam de maneira diferente. A exponencial e o logaritmo de uma média de normalização tornam o objetivo DV especialmente sensível a valores grandes e raros do crítico.

## 11.6. GAN e f-GAN

O jogo adversarial deixa de parecer um truque isolado. É uma maneira de ajustar um crítico variacional enquanto se move simultaneamente a distribuição comparada com os dados.

### A GAN minimax original

Goodfellow et al. usam o objetivo

$$\max_D\{\mathbb E_{P_{\mathrm{data}}}[\log D(X)]+\mathbb E_{Q_\theta}[\log(1-D(X))]\}.$$

Para um gerador fixo, o ótimo ponto a ponto é

$$D^*(x)=\frac{p_{\mathrm{data}}(x)}{p_{\mathrm{data}}(x)+q_\theta(x)}.$$

Seja $M=\frac12(P_{\mathrm{data}}+Q_\theta)$. Substituir o discriminador ótimo resulta em

$$\boxed{\max_DV(D,Q_\theta)=-\log4+2D_{\mathrm{JS}}(P_{\mathrm{data}},Q_\theta)}.$$

![](assets/information-theory-for-ml/en/module-11/M11_gan_js_EN.png)

Essa é uma afirmação forte e exata: **o jogo minimax idealizado com discriminador ótimo compara as distribuições de dados e gerador pela divergência de Jensen–Shannon**.

O treinamento real resolve o problema interno apenas aproximadamente. O gerador pertence a uma família paramétrica restrita, e a perda não saturante comum $-\mathbb E_{Q_\theta}\log D(X)$ substitui o objetivo saturante original para fornecer gradiente inicial mais forte. O ponto fixo desejado $P_{\mathrm{data}}=Q_\theta$ permanece, mas uma atualização isolada do gerador já não é literalmente descida de gradiente na JS exata.

### f-GAN

A representação variacional geral substitui JS por outra divergência f:

$$\boxed{\min_\theta\max_\phi\{\mathbb E_{P_{\mathrm{data}}}[T_\phi(X)]-\mathbb E_{Q_\theta}[f^*(T_\phi(X))]\}}.$$

Se a classe de críticos for suficientemente rica e o máximo interno for resolvido, seu valor será $D_f(P_{\mathrm{data}}\|Q_\theta)$. Alguns conjugados $f^*$ têm domínios restritos. Por isso, f-GAN transforma a saída irrestrita da rede $V_\phi$ por $T_\phi(x)=g_f(V_\phi(x))$, de modo que $T_\phi(x)\in\operatorname{dom}f^*$.

![](assets/information-theory-for-ml/en/module-11/M11_f_gan_EN.png)

A escolha de $f$ altera vários aspectos do problema: a projeção escolhida dentro de uma família de geradores restrita; o formato e a curvatura da perda do crítico; o intervalo permitido para a saída do crítico; a sensibilidade a diferentes regimes da razão de densidades; e a troca entre viés e variância do estimador.

É útil separar dois níveis. **No problema populacional idealizado, a divergência define o destino. Numa GAN real, a dinâmica de ponto de sela determina se o treinamento se aproxima dele.** Colapso de modos, oscilações e instabilidade dependem não só de $f$, mas também da arquitetura, regularização, taxas de aprendizado relativas e perda substituta do gerador.

## 11.7. MINE e InfoNCE

Informação mútua já é um problema de comparação de distribuições:

$$I(X;Y)=D_{\mathrm{KL}}(P_{XY}\|P_X\otimes P_Y).$$

A distribuição conjunta fornece pares **genuínos** $(X,Y)$. O produto das marginais fornece pares montados de forma independente. Portanto, estimar MI pode ser transformado em distinguir pares associados de pares embaralhados.

### MINE: um crítico DV para conjunta versus produto

MINE substitui essas distribuições na representação de Donsker–Varadhan:

$$\boxed{I(X;Y)\ge\mathbb E_{P_{XY}}[T_\phi(X,Y)]-\log\mathbb E_{P_X\otimes P_Y}[e^{T_\phi(X,Y)}]}.$$

Os pares positivos vêm da distribuição conjunta. Amostras do produto das marginais podem ser formadas reamostrando $X$ e $Y$ independentemente; embaralhar $Y$ dentro de um minibatch é uma aproximação comum.

A expressão populacional é simples, mas a estimação com amostras finitas é difícil por causa da exponencial. Valores raros e grandes do crítico podem dominar o termo de normalização e gerar alta variância. O MINE original usou uma média móvel para estabilizar o gradiente desse termo.

Um protocolo útil separa três passos: treinar o crítico em pares de treino; avaliar o objetivo em pares reservados; e usar um experimento de permutação para verificar se a estimativa retorna ao nível nulo quando a dependência é destruída.

### InfoNCE: escolher o candidato positivo

InfoNCE usa outro jogo. Para cada $X$, um candidato $Y_1$ é sorteado de $P(Y\mid X)$, enquanto $Y_2,\ldots,Y_K\overset{\mathrm{iid}}\sim P_Y$ são candidatos negativos. O crítico deve identificar o par positivo:

$$\mathcal L_{\mathrm{NCE}}=-\mathbb E\log\frac{e^{s(X,Y_1)}}{\sum_{j=1}^{K}e^{s(X,Y_j)}}.$$

Sob esse esquema de amostragem,

$$\boxed{I(X;Y)\ge\log K-\mathcal L_{\mathrm{NCE}}}.$$

A pontuação ótima tem a forma $s^*(x,y)=\log\frac{p(y\mid x)}{p(y)}+c(x)$; a mesma razão de densidades aparece novamente.

![](assets/information-theory-for-ml/en/module-11/M11_mine_infonce_EN.png)

Por exemplo, $K=32$ e perda $1.2$ nats dão $\log32-1.2\approx2.266$ nats, ou cerca de $3.27$ bits. Isso é um limite inferior para MI sob o esquema de amostragem especificado, não uma medida independente de toda informação na representação.

### Uma razão de densidades, objetivos amostrais diferentes

MINE e InfoNCE convergem a funções de pontuação ótimas relacionadas, mas constroem problemas variacionais diferentes:

- MINE usa a funcional DV com uma esperança exponencial;
- InfoNCE resolve uma classificação de $K$ candidatos, um dos quais é positivo.

Chamar InfoNCE de “MINE com um pequeno viés” esconde a distinção real.

InfoNCE tem um teto explícito: $\log K-\mathcal L_{\mathrm{NCE}}\le\log K$. Aumentar $K$ eleva o teto e pode tornar o limite mais justo para um crítico ideal. O aprendizado de representações, porém, depende de mais do que o limite relatado: falsos negativos, aumentações, custo computacional e dificuldade de otimização podem alterar a qualidade posterior.

Isso leva a uma distinção importante:

> **Um limite variacional pode ser um sinal de treinamento útil mesmo quando seu valor numérico é uma medida absoluta ruim de MI.**

Quando a MI verdadeira é grande, limites inferiores neurais enfrentam a troca entre viés e variância. Mais amplamente, sem hipóteses adicionais, um limite inferior de alta confiança independente da distribuição, baseado em $N$ observações, não pode crescer confiavelmente muito mais rápido que a ordem de $\log N$. Isso limita a certificação estatística; não impede o uso de um objetivo contrastivo como sinal de aprendizado.

## 11.8. Métricas integrais de probabilidade: distância de Wasserstein e MMD

Divergências f quantificam reponderação de probabilidades. Algumas tarefas também precisam distinguir uma incompatibilidade **próxima** de uma **distante**.

### Duas massas pontuais em movimento

Sejam $P=\delta_0$ e $Q_\theta=\delta_\theta$. Para todo $\theta\ne0$, os suportes são disjuntos, então $D_{\mathrm{JS}}(P,Q_\theta)=\log2$, $\operatorname{TV}(P,Q_\theta)=1$ e ambas as direções de KL são infinitas. Esses valores não mudam quando $\theta$ passa de $10^{-3}$ a $10^3$.

Wasserstein-1 enxerga o deslocamento: $\boxed{W_1(P,Q_\theta)=|\theta|}$.

![](assets/information-theory-for-ml/en/module-11/M11_support_geometry_EN.png)

O exemplo motiva outra linguagem: em vez de partir de uma razão de densidades, partimos de uma classe de funções-teste sensível à geometria relevante.

### Métricas integrais de probabilidade

Para uma classe simétrica de funções $\mathcal F$, defina

$$\boxed{\operatorname{IPM}_{\mathcal F}(P,Q)=\sup_{h\in\mathcal F}|\mathbb E_P[h(X)]-\mathbb E_Q[h(X)]|}.$$

A classe $\mathcal F$ determina quais discrepâncias o crítico pode observar. Uma classe simples demais não detecta diferenças; uma classe muito rica é mais difícil de estimar e otimizar.

### Wasserstein-1

Se o espaço amostral tem uma métrica $d$ e $P,Q$ têm primeiros momentos finitos, a dualidade de Kantorovich–Rubinstein para a classe de todas as funções 1-Lipschitz fornece

$$\boxed{W_1(P,Q)=\sup_{\|h\|_{\mathrm{Lip}}\le1}(\mathbb E_Ph-\mathbb E_Qh)}.$$

A mesma quantidade tem a forma de transporte

$$\boxed{W_1(P,Q)=\inf_{\gamma\in\Pi(P,Q)}\mathbb E_{(X,Y)\sim\gamma}[d(X,Y)]}.$$

Aqui, $\Pi(P,Q)$ é o conjunto de acoplamentos cujas marginais são $P$ e $Q$. A primeira fórmula descreve o melhor crítico 1-Lipschitz; a segunda descreve o custo médio mínimo de transportar massa de probabilidade.

A distância de Wasserstein depende da métrica de base. Multiplicar todas as coordenadas por cem altera o custo de transporte. Isso não é um defeito: a métrica declara quais deslocamentos o problema considera pequenos.

### WGAN

A Wasserstein GAN treina um crítico com o objetivo

$$\max_{\|h_\phi\|_{\mathrm{Lip}}\le1}\{\mathbb E_{P_{\mathrm{data}}}[h_\phi(X)]-\mathbb E_{Q_\theta}[h_\phi(X)]\}.$$

O máximo interno é $W_1$ no problema ideal. O principal desafio de engenharia é impor a condição Lipschitz.

A WGAN original usava recorte de pesos. WGAN-GP substituiu o recorte pela penalidade $\lambda\mathbb E_{\widehat X}(\|\nabla_{\widehat x}h_\phi(\widehat X)\|_2-1)^2$ em pontos interpolados. Isso frequentemente produz treinamento mais bem comportado, mas não certifica globalmente que o crítico neural seja 1-Lipschitz em toda parte.

O resultado positivo da WGAN não é uma promessa de convergência para toda execução. É uma discrepância populacional com geometria mais informativa para suportes disjuntos próximos. O desempenho prático continua dependendo da classe do crítico, do mecanismo de controle Lipschitz e da dinâmica de otimização.

### MMD: classe de críticos definida por kernel

Se $\mathcal F$ for a bola unitária de um espaço de Hilbert de kernel reprodutor (RKHS) $\mathcal H_k$, a IPM vira discrepância média máxima:

$$\operatorname{MMD}_k(P,Q)=\sup_{\|h\|_{\mathcal H_k}\le1}|\mathbb E_Ph-\mathbb E_Qh|.$$

Seu quadrado pode ser calculado sem otimização neural interna:

$$\boxed{\begin{aligned}\operatorname{MMD}_k^2(P,Q)&=\mathbb E_{X,X'\sim P}k(X,X')-2\mathbb E_{X\sim P,Y\sim Q}k(X,Y)\\&\quad+\mathbb E_{Y,Y'\sim Q}k(Y,Y').\end{aligned}}$$

Para um kernel característico, MMD$=0$ se, e somente se, $P=Q$. O kernel Gaussiano $k_\sigma(x,y)=\exp(-\|x-y\|^2/(2\sigma^2))$ é característico no espaço Euclidiano. Sua largura de banda $\sigma$ determina a escala de diferenças visíveis: uma largura pequena demais detecta apenas coincidências locais; uma grande demais suaviza a estrutura.

MMD é útil para testes de duas amostras e detecção de mudança. Sua estimativa empírica é construída com avaliações de kernel par a par e não exige um laço adversarial interno. A troca é que o kernel precisa codificar uma noção significativa de similaridade, e o estimador ingênuo tem custo quadrático em tempo no número de amostras.

### As famílias se sobrepõem

Divergências f e IPMs não são categorias disjuntas. Variação total tem ambas as representações:

$$\operatorname{TV}(P,Q)=\frac12\int|p-q|=\sup_{0\le h\le1}|\mathbb E_Ph-\mathbb E_Qh|.$$

A distinção útil está no mecanismo: uma divergência f obtém sua geometria da **razão de densidades e da função $f$**; uma IPM obtém sua geometria da **classe de funções-teste $\mathcal F$**.

## 11.9. Escolhendo uma discrepância na prática

Não existe discrepância universalmente melhor. A escolha começa pelo que o sistema consegue observar e pelo que deve contar como erro.

| Cenário | Primeiro candidato natural | O que verificar |
|---|---|---|
| Verossimilhança normalizada disponível | KL / NLL / MLE | direção da KL, suporte e especificação inadequada do modelo |
| Só há amostras de $P$ e $Q$ | estimação de razão por classificador ou limite f variacional | capacidade e calibração do crítico; avaliação reservada |
| Treino de gerador implícito | GAN/f-GAN ou IPM | substituto do gerador e dinâmica de ponto de sela |
| Proximidade geométrica entre suportes importa | Wasserstein | métrica de base e controle Lipschitz |
| Necessário um teste de duas amostras | MMD ou teste de classificador | escolher kernel ou crítico sem vazamento do conjunto de teste |
| MI usada como objetivo de treino | InfoNCE, NWJ, DV ou limites relacionados | amostragem de negativos, viés-variância e limite versus MI |

Quatro perguntas oferecem um procedimento útil de decisão.

### 1. O que pode ser calculado?

$p(x)$ e $q(x)$ estão disponíveis ou apenas amostras? Os gradientes podem fluir pelo gerador? O problema fornece naturalmente pares positivos e negativos?

### 2. Qual erro importa?

O objetivo deve penalizar fortemente massa ausente, massa extra, deslocamento geométrico, momentos selecionados ou qualquer distinção visível a uma classe de funções-teste escolhida?

### 3. O que está sendo otimizado de fato?

Uma discrepância exata, um limite inferior variacional, um estimador de amostra finita e um substituto para o gerador são objetos diferentes. Podem compartilhar um ótimo ideal, mas ter trajetórias de treinamento e comportamento estatístico distintos.

### 4. Como o resultado será conferido?

Um valor do crítico deve ser acompanhado por evidências independentes: objetivo em dados reservados, métrica posterior, inspeção específica do domínio, referência de permutação ou sensibilidade a kernels e classes de críticos.

O princípio prático é mais útil do que um slogan sobre a “melhor distância”:

> **Uma boa discrepância alinha o significado do erro, o estimador que se consegue executar e a geometria do espaço amostral do modelo.**

## 11.10. Aprofundamento matemático: medidas gerais e dualidade exata

> **Opcional numa primeira leitura.** Esta seção formaliza os pontos em que o percurso principal supôs densidades com $P\ll Q$.

### Divergência f geral e parte singular

Sejam $P$ e $Q$ dominadas por uma medida $\mu$: $p=\frac{dP}{d\mu}$ e $q=\frac{dQ}{d\mu}$. Defina os valores de fronteira

$$f(0)=\lim_{t\downarrow0}f(t),\qquad f'_\infty=\lim_{t\to\infty}\frac{f(t)}t.$$

A divergência f estendida é

$$\boxed{D_f(P\|Q)=\int_{\{q>0\}}qf\!\left(\frac pq\right)d\mu+f'_\infty P\{q=0\}}.$$

O valor não depende da medida dominante escolhida. Se $P\perp Q$, então $D_f(P\|Q)=f(0)+f'_\infty$. Isso fornece imediatamente os valores de fronteira: TV, $1$; distância de Hellinger ao quadrado na nossa normalização, $1$; JS, $\log2$; KL direta e $\chi^2$ de Pearson, $+\infty$.

### Convexidade conjunta

A função de duas variáveis $\psi(p,q)=qf(p/q)$ é a perspectiva da função convexa $f$ e é convexa conjuntamente em $(p,q)$. Integrando, para $0\le\lambda\le1$,

$$\begin{aligned}&D_f(\lambda P_1+(1-\lambda)P_2\|\lambda Q_1+(1-\lambda)Q_2)\\&\qquad\le\lambda D_f(P_1\|Q_1)+(1-\lambda)D_f(P_2\|Q_2).\end{aligned}$$

Isso formaliza uma ideia simples: misturar dois problemas de comparação não cria mais discrepância que a pontuação média antes da mistura.

### Quando o supremo variacional é exato

A identidade $D_f(P\|Q)=\sup_T\{\mathbb E_PT-\mathbb E_Qf^*(T)\}$ exige convexidade e semicontinuidade inferior de $f$, domínio correto para $f^*$, classe de funções mensuráveis suficientemente rica e condições que justifiquem o otimizador ponto a ponto e a troca entre integral e supremo.

Para $f$ diferenciável, $T^*(x)=f'(p(x)/q(x))$. Para geradores não diferenciáveis, como TV, a derivada é substituída por uma condição de subgradiente: $T^*(x)\in\partial f(p(x)/q(x))$.

Uma classe de críticos neurais quase sempre é menor que a classe de todas as funções mensuráveis. Portanto, a expressão otimizada no código deve ser chamada de **limite inferior variacional**, a menos que se tenha estabelecido que a arquitetura e o procedimento escolhidos atingem o valor exato.

## 11.12. Conclusão

KL nos trouxe a este módulo, mas o quadro resultante é mais amplo que uma única divergência.

As divergências f reúnem uma grande classe de discrepâncias numa expressão:

$$D_f(P\|Q)=\mathbb E_Qf\!\left(\frac pq\right).$$

A função $f$ determina como são cobrados diferentes erros na razão de densidades. O processamento de dados explica por que uma transformação fixa não aumenta a distinguibilidade populacional, enquanto a saturação em suportes disjuntos mostra onde a visão por razão de densidades perde a geometria externa.

A dualidade de Fenchel transforma uma discrepância inacessível num problema treinável:

$$D_f(P\|Q)=\sup_T\{\mathbb E_PT-\mathbb E_Qf^*(T)\}.$$

Idealmente, o crítico recupera uma transformação de $p/q$. Numa execução real, opera numa classe restrita, com dados finitos e otimização finita. O valor do crítico é útil na medida em que esse protocolo esteja claramente declarado.

O mesmo mecanismo conecta vários métodos que inicialmente parecem não relacionados: um classificador probabilístico estima uma razão logarítmica de densidades; a GAN minimax original está ligada a JS sob discriminador ótimo; f-GAN troca $f$ e a perda conjugada do crítico; MINE compara pares conjuntos e embaralhados pela representação DV; InfoNCE resolve um problema de classificação de múltiplos candidatos cuja pontuação ótima contém a mesma razão.

Quando distâncias entre pontos importam por si mesmas, a linguagem muda. Wasserstein usa custo de transporte numa métrica de base, enquanto MMD mede distinguibilidade por uma classe de funções-teste definida por kernel.

A conclusão de engenharia é:

> **Escolha uma discrepância pelo erro que ela torna custoso, pelo estimador que realmente consegue executar e pela geometria de que sua tarefa precisa — não pela reputação do nome.**

O Módulo 12 usará o mesmo aparato variacional com outra função. KL medirá o quanto uma posterior dependente dos dados se afasta de uma prior, e PAC-Bayes transformará esse custo num limite de generalização.

## Referências principais

1. X. Nguyen, M. Wainwright e M. Jordan, [*Estimating Divergence Functionals and the Likelihood Ratio by Convex Risk Minimization*](https://arxiv.org/abs/0809.0853), 2010.
2. S. Nowozin, B. Cseke e R. Tomioka, [*f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization*](https://arxiv.org/abs/1606.00709), 2016.
3. I. Goodfellow et al., [*Generative Adversarial Nets*](https://arxiv.org/abs/1406.2661), 2014.
4. M. Belghazi et al., [*MINE: Mutual Information Neural Estimation*](https://arxiv.org/abs/1801.04062), 2018.
5. A. van den Oord, Y. Li e O. Vinyals, [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748), 2018.
6. B. Poole et al., [*On Variational Bounds of Mutual Information*](https://arxiv.org/abs/1905.06922), 2019.
7. D. McAllester e K. Stratos, [*Formal Limitations on the Measurement of Mutual Information*](https://arxiv.org/abs/1811.04251), 2020.
8. M. Arjovsky, S. Chintala e L. Bottou, [*Wasserstein GAN*](https://arxiv.org/abs/1701.07875), 2017.
9. I. Gulrajani et al., [*Improved Training of Wasserstein GANs*](https://arxiv.org/abs/1704.00028), 2017.
10. A. Gretton et al., [*A Kernel Two-Sample Test*](https://www.jmlr.org/papers/v13/gretton12a.html), 2012.
