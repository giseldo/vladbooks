# Módulo 12. Limites de generalização informacionais: PAC-Bayes e informação mútua

> **Como ler este módulo.** As seções 12.1–12.9 formam o percurso principal. Primeiro examinamos por que escolher o melhor modelo numa amostra torna seu escore quase inevitavelmente otimista. Depois desenvolvemos duas maneiras de pagar por essa adaptatividade: um certificado PAC-Bayes via $D_{\mathrm{KL}}(Q\|P)$ e um limite esperado de generalização via $I(W;S)$. Na seção 12.7, as duas contas se encontram numa identidade exata. A seção 12.10 aprofunda priors dependentes dos dados, MI de amostra individual e MI condicional; pode ficar para uma segunda leitura.

## 12.1. Por que o melhor erro de treino quase inevitavelmente parece bom demais

Imagine 32 classificadores. Todos têm o mesmo erro populacional: $L(w_j)=0.2$, para $j=1,\ldots,32$. Nenhum é realmente melhor. Avaliamos os 32 na mesma amostra de 80 observações e escolhemos o classificador com menor erro empírico. No experimento reprodutível deste módulo, o erro médio do vencedor fica em torno de $0.113$, embora seu erro populacional continue sendo $0.2$.

O algoritmo não descobriu um modelo superior oculto. Descobriu uma **flutuação aleatória favorável**. Quanto mais candidatos examinamos, maior a chance de que um pareça excepcionalmente bom nesta amostra por acaso.

O mesmo mecanismo aparece num pipeline grande de ML: escolhemos arquitetura; executamos várias inicializações; selecionamos época por uma métrica; ajustamos hiperparâmetros; comparamos variantes de pré-processamento; às vezes consultamos repetidamente o mesmo conjunto de validação.

Cada escore individual pode ser uma estimativa honesta para um modelo fixo. Mas o vencedor é escolhido **depois de observar os escores**. Seu número relatado inclui, portanto, viés de seleção.

Escreva o aprendizado como um mapeamento aleatório $S\longrightarrow W=A(S)$, em que $S=(Z_1,\ldots,Z_n)\sim\mathcal D^n$ é a amostra de treino e $W$ é um índice de hipótese, vetor de parâmetros da rede ou modelo aleatório produzido pelo algoritmo.

Para uma perda com $0\le\ell(w,z)\le1$, defina o risco populacional e empírico por

$$L(w)=\mathbb E_{Z\sim\mathcal D}[\ell(w,Z)],\qquad\widehat L_S(w)=\frac1n\sum_{i=1}^n\ell(w,Z_i).$$

A diferença $\operatorname{gen}(w,S)=L(w)-\widehat L_S(w)$ é a lacuna de generalização. Uma lacuna positiva significa que a estimativa de treino foi mais otimista que o risco populacional.

Salvo indicação em contrário, os logaritmos deste módulo são naturais; divergências KL e informações mútuas são medidas em nats.

O problema não é que um algoritmo esteja proibido de consultar os dados. Aprender sem dados não teria sentido. A questão é mais precisa:

> **É preciso pagar pela adaptatividade: quanto mais a saída depender de detalhes aleatórios da amostra, maior o preço estatístico que deve ser acrescentado ao erro de treino.**

Este módulo desenvolve duas contas. **PAC-Bayes** compara a distribuição de modelos dependente dos dados $Q_S$ com uma referência $P$ escolhida previamente, cobrando $D_{\mathrm{KL}}(Q_S\|P)$. **O limite por informação mútua** trata aprendizado como canal $S\to W$ e mede $I(W;S)$.

![](assets/information-theory-for-ml/en/module-12/M12_big_picture_EN.png)

Ambas as quantidades podem ser mais locais que uma contagem pessimista de toda a classe de hipóteses. Mas respondem a perguntas diferentes e fornecem tipos distintos de garantia. PAC-Bayes normalmente dá um certificado de alta probabilidade para uma amostra realizada. O limite MI básico controla a lacuna esperada sobre a amostra aleatória e a aleatoriedade do algoritmo. Essa distinção importa ao longo de todo o módulo.

## 12.2. De um modelo fixo à seleção adaptativa

### Um modelo fixo

Suponha que $w$ seja escolhido antes de observar a amostra $S$. A desigualdade de Hoeffding dá

$$\Pr(|L(w)-\widehat L_S(w)|\ge\varepsilon)\le2e^{-2n\varepsilon^2}.$$

A situação é simples: uma média de variáveis aleatórias independentes e limitadas concentra-se em torno da esperança.

Mas um modelo aprendido $W=A(S)$ não é fixo de antemão. Foi selecionado justamente porque pareceu bom em $S$. Não podemos inserir $W$ no limite para $w$ fixo: a dependência da amostra é precisamente a quantidade que precisamos contabilizar.

### Convergência uniforme

A solução clássica pede uma estimativa válida simultaneamente para todo modelo numa classe $\mathcal H$. Para uma classe finita, uma união de limites fornece

$$\Pr\left(\sup_{w\in\mathcal H}|L(w)-\widehat L_S(w)|\ge\varepsilon\right)\le2|\mathcal H|e^{-2n\varepsilon^2}.$$

Portanto, com probabilidade de pelo menos $1-\delta$,

$$\sup_{w\in\mathcal H}|L(w)-\widehat L_S(w)|\le\sqrt{\frac{\ln(2|\mathcal H|/\delta)}{2n}}.$$

O custo de escolher entre $|\mathcal H|$ alternativas aparece como $\ln|\mathcal H|$. Já é uma pista informacional: nomear um vencedor entre $M$ candidatos custa da ordem de $\log M$ bits. Para classes infinitas, o tamanho é substituído por dimensão VC, complexidade de Rademacher, controles de norma e margem, entre outras medidas.

É fácil tirar daqui uma conclusão forte demais. Limites uniformes não estão “errados para redes neurais”. São afirmações corretas de pior caso para toda uma classe. A dificuldade é que uma medida global grosseira para uma rede enorme costuma produzir um limite numericamente vazio — maior que um, para risco em $[0,1]$.

Um algoritmo real não explora igualmente cada ponto do espaço de parâmetros. SGD, arquitetura, pré-treinamento, regularização e os próprios dados o guiam a uma região muito menor. É natural perguntar não apenas “quão grande é a classe inteira?”, mas também “quão complexa é a saída específica produzida por este algoritmo nesta amostra?”.

### Seleção adaptativa em miniatura

Volte às 32 hipóteses igualmente boas. A regra de seleção rígida $W=\arg\min_j\widehat L_S(w_j)$ é conduzida quase inteiramente por diferenças aleatórias entre erros empíricos. No experimento, $I(W;S)\approx3.24$ nats, $\mathbb E[\operatorname{gen}]\approx0.087$, enquanto o limite informacional derivado na seção 12.6 vale cerca de $0.142$.

Substitua o mínimo rígido por uma regra de Gibbs temperada, $\Pr(W=j\mid S)\propto\exp[-\widehat L_S(w_j)/\tau]$. À medida que a temperatura $\tau$ aumenta, a escolha fica menos sensível às flutuações específicas da amostra. Tanto $I(W;S)$ quanto o viés de seleção diminuem.

![](assets/information-theory-for-ml/en/module-12/M12_adaptive_selection_EN.png)

Este exemplo de brinquedo não prova que acrescentar ruído sempre melhora o aprendizado. Isola um mecanismo mais estreito: a aleatorização pode limitar a quantidade de informação específica da amostra usada para escolher a saída.

## 12.3. PAC-Bayes: uma distribuição antes dos dados e outra depois do aprendizado

PAC-Bayes muda o objeto analisado. Em vez de uma única hipótese aprendida, estuda distribuições sobre hipóteses ou parâmetros. $P$ é uma **prior**, fixada independentemente da amostra certificadora $S$; $Q_S$ é uma **posterior**, que pode depender da amostra completa; na predição, sorteia-se um modelo $W$ de $Q_S$.

Os termos `prior` e `posterior` vêm da estatística Bayesiana, mas PAC-Bayes não exige que $Q_S$ seja uma posterior Bayesiana comum. Podem ser medidas de probabilidade quaisquer que satisfaçam as condições do teorema.

Defina os riscos do preditor de Gibbs:

$$L(Q)=\mathbb E_{W\sim Q}[L(W)],\qquad\widehat L_S(Q)=\mathbb E_{W\sim Q}[\widehat L_S(W)].$$

![](assets/information-theory-for-ml/en/module-12/M12_pac_bayes_setup_EN.png)

O objeto certificado precisa permanecer explícito. O limite básico vale para um **preditor de Gibbs**: sorteia-se um modelo de $Q$ e calcula-se o risco médio sobre esse sorteio. Isso não é o mesmo que uma rede com pesos médios $\mathbb E_Q[W]$, um ensemble que calcula média de logits ou probabilidades, uma votação majoritária ou o melhor modelo individual do suporte de $Q$. Resultados adicionais às vezes conectam esses preditores, mas não se pode trocar o risco de Gibbs pelo risco do modelo médio apenas chamando os dois de ensemble.

### O que o termo KL contabiliza

A quantidade $D_{\mathrm{KL}}(Q_S\|P)$ mede quanto a distribuição pós-aprendizado se afastou da referência escolhida antes da certificação. Se $P$ já atribuir massa substancial perto de boas soluções, a posterior não precisa se mover muito. Se $Q_S$ se concentrar numa região à qual $P$ atribui quase nenhuma massa, o custo será alto.

Isso não é simplesmente a distância entre pesos iniciais e finais. KL depende das distribuições completas, suas variâncias, suportes e parametrização.

### Por que a prior não pode ser treinada de graça na mesma amostra certificadora

O teorema PAC-Bayes valerá simultaneamente para todo $Q$, portanto a posterior pode ser escolhida depois de ver os dados. A prior, porém, entra no argumento de concentração como distribuição independente de $S$.

Se treinarmos $P$ com a amostra certificadora completa, escolhermos $Q_S$ perto dela e inserirmos a pequena KL resultante na fórmula padrão, usamos os dados duas vezes: primeiro para escolher o ponto de referência e depois para escolher a posterior. A segunda utilização é cobrada pela KL; a primeira, não.

Há alternativas válidas: separação de amostras, priors hierárquicas, seleção diferencialmente privada e teoremas PAC-Bayes especializados para dados dependentes. Mas a dependência precisa aparecer em algum lugar da garantia.

## 12.4. PAC-Bayes-kl: um certificado para uma amostra realizada

Para $a,b\in[0,1]$, defina a divergência KL binária

$$\operatorname{kl}(a\|b)=a\ln\frac ab+(1-a)\ln\frac{1-a}{1-b}.$$

O uso de `kl` minúsculo é intencional: é a divergência KL entre distribuições Bernoulli de parâmetros $a$ e $b$.

### O teorema

Suponha que $S\sim\mathcal D^n$ i.i.d., $0\le\ell\le1$, $P$ seja independente de $S$ e $n\ge2$. Então, com probabilidade de pelo menos $1-\delta$ sobre $S$, **simultaneamente para toda** posterior $Q$,

$$\boxed{\operatorname{kl}(\widehat L_S(Q)\|L(Q))\le\frac{D_{\mathrm{KL}}(Q\|P)+\ln\frac{2\sqrt n}{\delta}}{n}}.$$

Isso é comumente chamado limite PAC-Bayes-kl; o fator $2\sqrt n$ vem da estimativa de momento exponencial refinada de Maurer.

![](assets/information-theory-for-ml/en/module-12/M12_pac_bayes_kl_EN.png)

Em palavras: o lado esquerdo compara o risco de Gibbs observado ao risco populacional desconhecido; o primeiro termo à direita paga pelo deslocamento da posterior em relação à prior; o segundo define o nível de confiança; a divisão por $n$ distribui esse custo pela amostra.

Seja $c(Q,S)=\frac{D_{\mathrm{KL}}(Q\|P)+\ln(2\sqrt n/\delta)}n$. O certificado superior é obtido invertendo numericamente a KL binária: $L(Q)\le\operatorname{kl}^{-1}_+(\widehat L_S(Q),c(Q,S))$. Essa notação não é cosmética. A inversão exata é especialmente valiosa quando o risco empírico é pequeno.

### Por que o corolário de raiz quadrada perde informação

A desigualdade de Pinsker fornece $\operatorname{kl}(a\|b)\ge2(a-b)^2$. Portanto, PAC-Bayes-kl implica o limite mais simples

$$L(Q)\le\widehat L_S(Q)+\sqrt{\frac{D_{\mathrm{KL}}(Q\|P)+\ln(2\sqrt n/\delta)}{2n}}.$$

É fácil de ler, mas substitui a geometria exata da KL binária por uma parábola. Se $\widehat L_S(Q)=0$, então $\operatorname{kl}(0\|L)=-\ln(1-L)$ e $L(Q)\le1-e^{-c}\approx c$ para $c$ pequeno. O limite exato escala como $1/n$, enquanto o corolário de raiz quadrada fornece apenas $1/\sqrt n$.

Por exemplo, para $c=0.01$, $1-e^{-c}\approx0.00995$, enquanto Pinsker dá $\sqrt{c/2}\approx0.0707$. A diferença já não é cosmética.

### Por que o teorema vale: quatro passos

A demonstração completa fica no percurso principal porque revela o mecanismo central PAC-Bayes: transferir concentração de uma prior independente dos dados para uma posterior dependente dos dados.

**Passo 1. Momento exponencial para uma hipótese fixa.** Para cada $w$ fixo,

$$\mathbb E_S\exp[n\operatorname{kl}(\widehat L_S(w)\|L(w))]\le2\sqrt n.$$

É uma estimativa de concentração refinada para médias de variáveis aleatórias limitadas.

**Passo 2. Média sob a prior.** Como $P$ é independente de $S$, podemos trocar as esperanças:

$$\mathbb E_S\mathbb E_{W\sim P}\exp[n\operatorname{kl}(\widehat L_S(W)\|L(W))]\le2\sqrt n.$$

**Passo 3. Converter uma afirmação média em evento de alta probabilidade.** A desigualdade de Markov implica que, com probabilidade de pelo menos $1-\delta$,

$$\mathbb E_{W\sim P}\exp[n\operatorname{kl}(\widehat L_S(W)\|L(W))]\le\frac{2\sqrt n}{\delta}.$$

**Passo 4. Trocar a medida.** Para qualquer $Q$ e $F$ mensurável, a desigualdade de Donsker–Varadhan dá $\mathbb E_Q[F(W)]\le D_{\mathrm{KL}}(Q\|P)+\ln\mathbb E_Pe^{F(W)}$. Tome $F(w)=n\operatorname{kl}(\widehat L_S(w)\|L(w))$. No evento do passo 3,

$$\mathbb E_Q\operatorname{kl}(\widehat L_S(W)\|L(W))\le\frac{D_{\mathrm{KL}}(Q\|P)+\ln(2\sqrt n/\delta)}n.$$

Por fim, a convexidade conjunta da KL binária fornece $\operatorname{kl}(\widehat L_S(Q)\|L(Q))\le\mathbb E_Q\operatorname{kl}(\widehat L_S(W)\|L(W))$. Segue o teorema.

Esse é todo o mecanismo: **a concentração para um modelo fixo é transferida a uma distribuição pós-dados ao custo de uma KL**. Note onde entrou a independência de $P$: passo 2. Se $P=P_S$, a troca de esperanças já não tem a mesma forma e é preciso um termo adicional.

## 12.5. De um certificado a uma distribuição treinável

PAC-Bayes pode ser aplicado depois do treinamento, mas sua estrutura também sugere um objetivo. Para $\lambda>0$, considere

$$\mathcal F_\lambda(Q)=\widehat L_S(Q)+\frac1{\lambda n}D_{\mathrm{KL}}(Q\|P).$$

O princípio variacional de Gibbs fornece o otimizador exato

$$\boxed{Q_\lambda(dw)=\frac{P(dw)e^{-\lambda n\widehat L_S(w)}}{\mathbb E_{W\sim P}[e^{-\lambda n\widehat L_S(W)}]}}.$$

Equivalentemente, $Q_\lambda=\arg\min_Q\mathcal F_\lambda(Q)$.

![](assets/information-theory-for-ml/en/module-12/M12_gibbs_objective_EN.png)

É a mesma inclinação exponencial encontrada em máxima entropia e políticas regularizadas por KL: o risco empírico desloca massa para modelos bons; a prior define a geometria de referência; KL cobra afastamentos grandes; $\lambda$ define a taxa de troca entre ajuste e complexidade.

### Nem sempre é uma posterior Bayesiana comum

Se $\lambda n\widehat L_S(w)=-\log p(S\mid w)$ a menos de uma constante independente de $w$, então $Q_\lambda$ coincide com a posterior Bayesiana. Para uma perda arbitrária, é uma **posterior de Gibbs generalizada**, não uma atualização por verossimilhança comum.

Além disso, $Q_\lambda$ minimiza exatamente $\mathcal F_\lambda$, mas não é automaticamente o minimizador exato de todo limite PAC-Bayes possível. Métodos práticos podem minimizar um certificado diferenciável, sua inversão numérica ou um substituto conveniente. O padrão comum é risco empírico mais um preço informacional.

### Distribuições Gaussianas sobre pesos

Se $P=\mathcal N(\mu_P,\operatorname{diag}(\sigma_P^2))$ e $Q=\mathcal N(\mu_Q,\operatorname{diag}(\sigma_Q^2))$, então

$$\begin{aligned}D_{\mathrm{KL}}(Q\|P)=\frac12\sum_j\Bigg[&\frac{\sigma_{Q,j}^2}{\sigma_{P,j}^2}+\frac{(\mu_{Q,j}-\mu_{P,j})^2}{\sigma_{P,j}^2}-1\\&+\ln\frac{\sigma_{P,j}^2}{\sigma_{Q,j}^2}\Bigg].\end{aligned}$$

O termo quadrático nas médias lembra regularização $L_2$, mas é apenas um componente da KL. Uma configuração PAC-Bayes completa também controla variâncias e certifica uma distribuição de preditores.

A formulação correta é:

> **Um termo de complexidade PAC-Bayes Gaussiano contém um componente semelhante a $L_2$, mas decaimento de pesos determinístico comum não é o mesmo que treinamento PAC-Bayes completo.**

A mesma cautela vale para dropout. Ele introduz aleatoriedade, mas uma garantia PAC-Bayes específica ainda exige escolhas explícitas de $P$, $Q$, risco e procedimento de certificação.

### Por que um modelo pontual costuma ter KL infinita

Se $P$ tem densidade contínua e $Q=\delta_{w_*}$, então $D_{\mathrm{KL}}(\delta_{w_*}\|P)=\infty$. A massa pontual não é absolutamente contínua em relação à prior contínua.

Por isso, certificados práticos costumam usar uma distribuição estocástica em torno dos pesos, discretização ou quantização, uma prior com componente atômico adequado, ou resultados específicos para votos majoritários e preditores determinísticos.

Aleatorização não é uma fonte mágica de generalização. Ela torna o objeto certificado bem definido e cria uma troca entre robustez preditiva e custo KL.

## 12.6. Limites MI: aprendizado como canal da amostra ao modelo

Agora removemos a prior escolhida manualmente e vemos o algoritmo de aprendizado inteiro como um canal $S\longrightarrow W$. O algoritmo pode ser aleatório por causa da inicialização, ordem dos minibatches, dropout, ruído injetado ou sorteio explícito de uma distribuição posterior.

A informação mútua $I(W;S)=D_{\mathrm{KL}}(P_{W,S}\|P_W\otimes P_S)$ mede quanto a distribuição de saída muda quando a amostra específica de treino é conhecida. É próximo da ideia informal de “quanto o modelo memorizou”, mas a leitura mais precisa é:

> **$I(W;S)$ mede a dependência estatística entre a saída do algoritmo e a amostra de treino completa.**

Não informa diretamente quais exemplos podem ser reconstruídos, se houve violação de privacidade ou se fatos semanticamente importantes foram retidos. Isso exige critérios operacionais separados.

### Teorema de Xu–Raginsky

Suponha que, para todo $w$ fixo, a perda centrada $\ell(w,Z)-L(w)$ seja sub-Gaussiana com parâmetro $\sigma$:

$$\ln\mathbb E_Z\exp[\lambda(\ell(w,Z)-L(w))]\le\frac{\lambda^2\sigma^2}{2},\quad\forall\lambda\in\mathbb R.$$

Então

$$\boxed{|\mathbb E[L(W)-\widehat L_S(W)]|\le\sqrt{\frac{2\sigma^2I(W;S)}n}}.$$

![](assets/information-theory-for-ml/en/module-12/M12_mi_generalization_EN.png)

Se $0\le\ell\le1$, o lema de Hoeffding permite $\sigma^2=1/4$, obtendo-se $|\mathbb E\operatorname{gen}|\le\sqrt{I(W;S)/(2n)}$.

### De onde vem a fórmula

Sob a distribuição produto $P_S\otimes P_W$, o modelo $W$ é independente da amostra. Para $W$ fixo, o risco empírico se concentra ao redor do risco populacional com parâmetro sub-Gaussiano $\sigma/\sqrt n$.

O aprendizado real usa a distribuição conjunta $P_{S,W}$. A desigualdade de troca de medida do Módulo 11 compara esperanças sob a conjunta e sob o produto das marginais. Seu custo é $D_{\mathrm{KL}}(P_{S,W}\|P_S\otimes P_W)=I(W;S)$. Otimizar o parâmetro do momento exponencial produz a raiz quadrada. Como em PAC-Bayes, transfere-se concentração de um cenário independente para um dependente. Aqui o custo não é KL a uma prior escolhida, mas a informação mútua do próprio algoritmo.

### Exemplo numérico de seleção adaptativa

Na seleção rígida entre 32 hipóteses igualmente boas, o experimento fornece $I(W;S)\approx3.235$ nats e, para $n=80$, $\sqrt{I(W;S)/(2n)}\approx0.142$, enquanto a lacuna esperada observada é cerca de $0.087$.

O limite não é exato, mas acompanha o mecanismo correto: conforme aumenta a temperatura da seleção Gibbs, diminui a dependência das flutuações específicas da amostra e diminui também o viés de seleção.

### Que tipo de garantia obtivemos?

O resultado MI básico controla $\mathbb E_{S,W}[L(W)-\widehat L_S(W)]$. É um **limite em esperança**. Não é automaticamente um certificado de alta probabilidade para um modelo treinado e uma amostra realizada.

Também diz respeito à perda escolhida. Uma pequena lacuna esperada em entropia cruzada não garante uma pequena lacuna em correção factual, segurança ou preferência humana.

### Por que um modelo determinístico de valores reais pode ter MI infinita

Se $W$ assume um número finito de valores e é função determinística de $S$, então $I(W;S)=H(W)<\infty$. Mas se $W$ for um vetor real exato, calculado deterministicamente a partir de uma amostra contínua, a lei conjunta $(S,W)$ costuma ser singular em relação a $P_S\otimes P_W$. Nesse caso, $I(W;S)=\infty$.

O algoritmo pode generalizar bem enquanto o limite básico continua vazio. Isso é limitação da medida informacional escolhida, não prova de generalização ruim. Acrescentar ruído pode tornar MI finita, mas muda o algoritmo e seu risco. Não se pode inserir ruído somente na prova e certificar o preditor determinístico original sem argumento adicional.

### MI de amostras individuais

Uma estimativa mais local usa as dependências $I(W;Z_i)$:

$$|\mathbb E\operatorname{gen}|\le\frac1n\sum_{i=1}^n\sqrt{2\sigma^2I(W;Z_i)}.$$

Ela pode ser muito mais justa que o limite global: cada exemplo pode influenciar pouco a saída, mesmo quando a dependência total $I(W;S)$ é grande ou infinita.

## 12.7. A decomposição exata que conecta PAC-Bayes e MI

Seja a distribuição condicional do algoritmo $Q_S=P_{W\mid S}$ e seja $P_W$ a distribuição marginal da saída sobre amostras de treino aleatórias. Para qualquer prior fixa $P$ com divergências relevantes finitas,

$$\boxed{\mathbb E_SD_{\mathrm{KL}}(Q_S\|P)=I(W;S)+D_{\mathrm{KL}}(P_W\|P)}.$$

![](assets/information-theory-for-ml/en/module-12/M12_kl_decomposition_EN.png)

É uma contabilidade exata, não uma analogia. $I(W;S)$ é o custo médio inevitável da dependência em relação à amostra; $D_{\mathrm{KL}}(P_W\|P)$ é o custo extra de uma referência que não combina com a distribuição típica de saídas do algoritmo.

### Demonstração

Some e subtraia a log-densidade de $P_W$:

$$\begin{aligned}\mathbb E_{S,W}\ln\frac{dQ_S}{dP}(W)&=\mathbb E_{S,W}\ln\frac{dQ_S}{dP_W}(W)+\mathbb E_{S,W}\ln\frac{dP_W}{dP}(W)\\&=I(W;S)+D_{\mathrm{KL}}(P_W\|P).\end{aligned}$$

### A prior-oráculo

A quantidade $\mathbb E_SD_{\mathrm{KL}}(Q_S\|P)$ é minimizada por $P=P_W$. O termo de incompatibilidade desaparece e a complexidade PAC-Bayes média iguala a informação mútua.

Por que não usar simplesmente $P_W$? Em princípio, se a distribuição dos dados $\mathcal D$ e o algoritmo forem totalmente conhecidos, $P_W$ fica fixada antes da amostra atual e é uma referência válida. Na prática, depende da distribuição desconhecida de **todas as amostras de treino possíveis** e geralmente não está disponível. Se $P_W$ for estimada usando a mesma amostra certificadora, a prior passa a depender dos dados e o teorema padrão exige correção.

### O que se unifica e o que continua diferente

A identidade explica por que PAC-Bayes e MI sugerem regularizadores semelhantes. As garantias continuam distintas.

| PAC-Bayes | Limite MI |
|---|---|
| Em geral, afirmação de alta probabilidade sobre $S$ | Em geral, afirmação sobre a lacuna esperada |
| Certifica todo $Q$ num evento favorável | Analisa o canal $P_{W\mid S}$ |
| Exige uma prior escolhida $P$ | Usa implicitamente a marginal de saída $P_W$ |
| Pode ser computável para um $Q$ específico | $I(W;S)$ costuma ser difícil de estimar |

Assim, “MI é PAC-Bayes em média” é um primeiro mapa útil, mas não substitui nenhum dos dois teoremas.

## 12.8. Conexões com MDL, Information Bottleneck e políticas regularizadas por KL

As construções informacionais de módulos anteriores estão realmente relacionadas. A forma mais segura de ver a relação é explicitar variáveis aleatórias e significado operacional de cada KL.

![](assets/information-theory-for-ml/en/module-12/M12_connections_EN.png)

### PAC-Bayes e MDL

Suponha que a classe seja discreta e $Q=\delta_w$, com $P(w)>0$. Então $D_{\mathrm{KL}}(\delta_w\|P)=-\ln P(w)$, ou, em bits, $-\log_2P(w)$: o comprimento de código ideal da hipótese sob a codificação da prior.

É uma ponte exata: PAC-Bayes cobra pela descrição do modelo selecionado em relação a um código declarado. Mas MDL é mais amplo que uma única fórmula. Inclui códigos de duas partes, de mistura e prequential; parâmetros contínuos exigem convenção de precisão ou código estocástico; e o código dos dados pode ser organizado de várias maneiras.

### Limites MI de generalização e Information Bottleneck

Information Bottleneck estuda $I(X;T)$, em que $X$ é uma entrada individual e $T$ sua representação. A teoria de generalização estuda $I(W;S)$, em que $S$ é a amostra de treino inteira e $W$ a saída do algoritmo.

Ambas as quantidades penalizam dependência de detalhes de um objeto de entrada, mas os objetos e tarefas diferem: IB pergunta quanta informação uma representação retém sobre uma entrada; o limite MI pergunta quanto a saída aprendida depende da amostra de treino realizada.

$ I(X;T)$ pequeno não prova por si só que $I(W;S)$ seja pequeno e não produz automaticamente um limite de generalização. O antigo slogan de que limites MI “provam estritamente IB” era forte demais. Melhor dizer que ambas as teorias usam um princípio de limitação informacional; uma implicação direta exige modelo adicional do aprendizado.

### KL PAC-Bayes e a âncora KL em RLHF

Em PAC-Bayes, $D_{\mathrm{KL}}(Q_{\mathrm{modelos}}\|P_{\mathrm{modelos}})$ compara distribuições sobre modelos ou pesos. Em RLHF com regularização KL, $D_{\mathrm{KL}}(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x))$ compara distribuições de saída das políticas num contexto fixo.

A álgebra parece semelhante porque ambos os problemas usam uma inclinação exponencial relativa a uma medida de referência. Os objetos aleatórios não são os mesmos.

Um segundo limite importa depois do Módulo 8: PAC-Bayes controla a passagem de risco empírico a populacional **para uma perda especificada**. Se uma recompensa proxy estiver sistematicamente desalinhada ao objetivo verdadeiro, uma pequena lacuna de generalização para a proxy não corrige esse viés.

## 12.9. Construindo um certificado PAC-Bayes prático

O teorema vira ferramenta de engenharia apenas quando todo objeto aleatório está definido sem ambiguidade.

![](assets/information-theory-for-ml/en/module-12/M12_certification_pipeline_EN.png)

### Passo 1. Fixar o preditor certificado e a perda

Decida o que será realmente implantado: preditor Gibbs, ensemble posterior, votação majoritária ou rede determinística. O limite básico vale para risco de Gibbs. Outro preditor exige uma conexão separada.

A perda também precisa ser limitada e explícita. Não se pode treinar com entropia cruzada, avaliar erro 0–1 e trocar uma pela outra silenciosamente num teorema.

### Passo 2. Fixar uma prior válida

A escolha mais simples é uma prior definida antes dos dados certificadores. Uma opção prática mais forte é separar amostras: usar $S_0$ para construir uma prior informativa e um subconjunto independente $S_1$ para treinar $Q$ e certificar condicionalmente a $S_0$. A troca é imediata: a prior melhora, mas a amostra efetiva de certificação fica menor.

### Passo 3. Treinar uma distribuição, não apenas um ponto

Para $Q$ Gaussiana diagonal, otimizam-se tanto médias quanto variâncias. Variâncias pequenas demais preservam ajuste, mas incorrem em KL grande. Variâncias grandes demais reduzem alguns termos de complexidade, mas prejudicam previsões.

O certificado busca, portanto, não apenas um “mínimo plano”, mas um compromisso concreto entre robustez do preditor estocástico e custo relativo a $P$.

### Passo 4. Certificar o risco empírico de Gibbs

A esperança em relação a $Q$ costuma ser estimada por Monte Carlo. Um número finito de amostras posteriores introduz outro erro estatístico. Tirar a média de dez redes amostradas e inserir esse número diretamente no teorema não é certificação rigorosa. É necessário um limite de confiança separado para o risco empírico de Gibbs ou uma esperança analítica.

### Passo 5. Calcular KL e inverter a KL binária

Para Gaussianas diagonais, $D_{\mathrm{KL}}(Q\|P)$ é analítica. A relação PAC-Bayes-kl é então invertida numericamente.

No experimento do módulo com classificador linear estocástico, $\widehat L_S(Q)\approx0.227$, $D_{\mathrm{KL}}(Q\|P)\approx12.67$ nats e, para $\delta=0.05$, $L(Q)\le0.272$. O risco de Gibbs no conjunto de teste diagnóstico é aproximadamente $0.225$. O teste não faz parte do certificado; é usado apenas para diagnosticar o experimento.

### O que foi alcançado para redes profundas

Dziugaite e Roy mostraram que a otimização direta de um limite PAC-Bayes pode produzir certificados não triviais para redes profundas estocásticas com milhões de parâmetros. Um método posterior, PAC-Bayes com backpropagation, relatou, em seu protocolo MNIST, erro de teste em torno de $1.4\%$ acompanhado por certificado de aproximadamente $2.3\%$.

É um contraexemplo importante à alegação de que todo limite teórico para rede profunda precisa ultrapassar um. Não é uma explicação universal do aprendizado profundo: o resultado depende da arquitetura, parametrização e prior; o objeto certificado é estocástico; um limite justo no MNIST não se transfere automaticamente a LLMs; e um certificado computável ainda pode ser muito mais frouxo que a avaliação reservada.

A conclusão correta é mais estreita e mais forte: PAC-Bayes pode fornecer uma garantia numérica real para um modelo grande quando o treinamento e o pipeline de certificação são projetados deliberadamente para isso.

## 12.10. Aprofundamento matemático: custos informacionais mais locais

> Esta seção não é necessária para o percurso principal. Mostra como a teoria trata duas fraquezas das fórmulas básicas: é difícil escolher uma prior antes dos dados e $I(W;S)$ pode ser infinita para modelos contínuos determinísticos.

### Priors dependentes dos dados

Há várias estratégias válidas.

**Separação de amostras.** Construa $P$ a partir de $S_0$ e aplique o teorema condicionalmente a um subconjunto independente $S_1$.

**Priors hierárquicas.** A escolha de um membro de uma família de priors é codificada num nível superior e paga com uma KL adicional ou um termo de união de limites.

**Seleção diferencialmente privada.** Se o mecanismo que constrói $P_S$ tiver dependência controlada dos dados, essa dependência pode entrar numa garantia PAC-Bayes.

**Teoremas PAC-Bayes especializados para dados dependentes.** Eles acrescentam explicitamente um termo que mede como a referência usou os dados.

A regra comum permanece:

> **Os dados usados para reduzir o termo de complexidade não podem desaparecer da contabilidade sem custo.**

### MI de amostras individuais

A quantidade global $I(W;S)$ pode esconder estrutura local. A regra da cadeia fornece $I(W;S)=\sum_{i=1}^nI(W;Z_i\mid Z_{<i})$, mas um limite com $\sqrt{I(W;S)}$ soma primeiro todas as contribuições e só depois toma uma raiz.

Um limite de amostras individuais usa, em vez disso, $\frac1n\sum_{i=1}^n\sqrt{I(W;Z_i)}$. Quando cada exemplo tem apenas um efeito fraco, essa agregação local pode ser bem menor.

### Informação mútua condicional

Construa uma **superamostra** $\widetilde S=(\widetilde Z_{i,0},\widetilde Z_{i,1})_{i=1}^n$ com dois candidatos independentes para cada posição. Seja $U=(U_1,\ldots,U_n)$, com $U_i\sim\operatorname{Bernoulli}(1/2)$, e forme a amostra de treino real $S_U=(\widetilde Z_{i,U_i})_{i=1}^n$. O algoritmo retorna $W=A(S_U)$.

A complexidade informacional condicional mede $I(W;U\mid\widetilde S)$. Seu significado operacional é claro: conhecendo os dois candidatos a amostra em cada posição, quanto a saída aprendida revela sobre os bits $U_i$ que identificam quais exemplos foram de fato usados no treino?

Para um algoritmo determinístico, essa quantidade ainda é finita: $I(W;U\mid\widetilde S)\le H(U)=n\ln2$. Por isso, CMI pode continuar significativa quando a MI ordinária $I(W;S)$ é infinita para pesos reais exatos.

CMI conecta a visão informacional à dimensão VC, esquemas de compressão e privacidade diferencial. Não é automaticamente uma métrica fácil de calcular para uma grande rede neural. É um objeto teórico mais preciso, não um número pronto para um painel.

## 12.12. O que levar adiante

A amostra de treino cumpre dois papéis: é usada para escolher o modelo e estimar seu desempenho. Essa reutilização torna otimista a estimativa do vencedor.

PAC-Bayes paga pela adaptatividade em relação a uma distribuição de referência declarada:

$$\operatorname{kl}(\widehat L_S(Q)\|L(Q))\lesssim\frac{D_{\mathrm{KL}}(Q\|P)+\ln(1/\delta)}n.$$

O limite MI paga pela dependência média da saída do algoritmo em relação à amostra:

$$|\mathbb E\operatorname{gen}|\lesssim\sqrt{\frac{I(W;S)}n}.$$

Eles se conectam pela identidade exata

$$\mathbb E_SD_{\mathrm{KL}}(Q_S\|P)=I(W;S)+D_{\mathrm{KL}}(P_W\|P).$$

Mas o quadro completo importa mais do que um slogan isolado:

- PAC-Bayes normalmente fornece um certificado de alta probabilidade para um preditor de Gibbs;
- o limite MI básico normalmente controla a lacuna esperada do algoritmo;
- uma prior treinada nos dados certificadores exige um custo informacional separado;
- $I(W;S)$ não é o $I(X;T)$ de Information Bottleneck;
- KL sobre pesos não é KL entre políticas de RLHF;
- uma pequena lacuna de generalização da perda proxy não remove o viés da própria proxy;
- um limite não trivial prova algo relevante, mas talvez não seja justo o suficiente para seleção de modelos.

Isto não é uma lista de ressalvas defensivas. É uma disciplina de trabalho. Limites de generalização informacionais tornam-se úteis quando nomeamos com precisão: (1) a amostra aleatória; (2) a saída do algoritmo; (3) o preditor certificado; (4) a perda; (5) o tipo de garantia probabilística; (6) o custo de adaptatividade que pode ser realmente calculado.

Essa disciplina será ainda mais importante no Módulo 13. Ali, as palavras canal, compressão, busca e informação serão aplicadas ao raciocínio de LLMs, e cada ponte deve ser distinguida de um teorema direto.

## Referências principais

1. D. McAllester, [*Some PAC-Bayesian Theorems*](https://dl.acm.org/doi/10.1145/279943.279989), COLT 1998; [*PAC-Bayesian Stochastic Model Selection*](https://link.springer.com/article/10.1023/A%3A1021840411064), 2003.
2. A. Maurer, [*A Note on the PAC Bayesian Theorem*](https://arxiv.org/abs/cs/0411099), 2004.
3. O. Catoni, [*PAC-Bayesian Supervised Classification*](https://arxiv.org/abs/0712.0248), 2007.
4. D. Russo e J. Zou, [*Controlling Bias in Adaptive Data Analysis Using Information Theory*](https://proceedings.mlr.press/v51/russo16.html), 2016.
5. A. Xu e M. Raginsky, [*Information-Theoretic Analysis of Generalization Capability of Learning Algorithms*](https://arxiv.org/abs/1705.07809), 2017.
6. G. K. Dziugaite e D. M. Roy, [*Computing Nonvacuous Generalization Bounds for Deep (Stochastic) Neural Networks*](https://arxiv.org/abs/1703.11008), 2017.
7. G. K. Dziugaite e D. M. Roy, [*Data-Dependent PAC-Bayes Priors via Differential Privacy*](https://arxiv.org/abs/1802.09583), 2018.
8. O. Rivasplata, V. M. Tankasali e C. Szepesvári, [*PAC-Bayes with Backprop*](https://arxiv.org/abs/1908.07380), 2019.
9. Y. Bu, S. Zou e V. V. Veeravalli, [*Tightening Mutual Information Based Bounds on Generalization Error*](https://arxiv.org/abs/1901.04609), 2019.
10. T. Steinke e L. Zakynthinou, [*Reasoning About Generalization via Conditional Mutual Information*](https://proceedings.mlr.press/v125/steinke20a.html), 2020.
