# Módulo 5. Informação mútua: quanto um objeto nos conta sobre outro

> **Como ler este módulo.** O percurso principal abrange as seções 5.1–5.12. Começamos com uma pergunta familiar de predição probabilística em ML e seguimos para informação mútua condicional, representações, rótulos ruidosos, InfoNCE e estimação de IM com amostras finitas. A desigualdade forte de processamento de dados na seção 5.5 e a desigualdade de Fano nos exercícios são aprofundamentos matemáticos para uma segunda leitura.

## 5.1. Uma característica só é útil em relação a um alvo

Seja o alvo $Y$ um bit equilibrado. Antes de o modelo ver qualquer característica, sua melhor predição probabilística é $q(y)=1/2$. A perda logarítmica esperada dessa predição é um bit:

$$\mathbb E[-\log_2q(Y)]=1.$$

Agora introduza uma característica $X$ que coincide com $Y$ com probabilidade 0,9 e é invertida com probabilidade 0,1. O preditor ótimo já não precisa responder 50/50: depois de observar $X$, atribui probabilidade 0,9 ao valor correspondente de $Y$. Sua perda esperada passa a ser

$$h_2(0.1)=-0.1\log_2 0.1-0.9\log_2 0.9\approx0.469$$

bit. A característica economiza

$$1-h_2(0.1)\approx0.531$$

bit de log-loss por observação. Essa economia é a informação mútua:

$$\boxed{I(X;Y)=H(Y)-H(Y\mid X)}.$$

> **Informação mútua é a redução esperada da log-loss ótima ao observar uma variável para prever outra.**

Essa interpretação conecta diretamente a teoria clássica da informação ao ML. A informação mútua não responde à pergunta vaga “essa característica é boa em geral?”. Responde a uma questão precisa: quanto a característica reduz a incerteza irredutível do alvo sob predição probabilística ideal na distribuição escolhida?

A palavra *ideal* importa. Um modelo finito pode não extrair toda a informação disponível; uma amostra finita pode não permitir uma estimativa confiável; e a distribuição em produção pode diferir da distribuição de treinamento. IM descreve uma relação entre variáveis aleatórias no nível populacional, não o desempenho automático de um classificador treinado específico.

A pergunta aparece em todo o ML: quão útil é uma característica para um alvo; o que uma nova característica acrescenta às já selecionadas; quanta informação relevante para o alvo um codificador reteve; se uma imagem e uma legenda combinam mais do que um par aleatório; se houve vazamento do alvo no pipeline de características; e qual conteúdo comum duas aumentações do mesmo objeto preservam.

Correlação é uma candidata natural inicial, mas detecta principalmente associação linear. Considere $X\sim\operatorname{Unif}\{-2,-1,1,2\}$ e $Y=X^2$. Pela simetria, $\operatorname{Cov}(X,Y)=0$. Ainda assim, $Y$ é totalmente determinada por $X$ e assume dois valores equiprováveis, portanto $I(X;Y)=H(Y)=1$ bit. Correlação zero aqui significa ausência de tendência linear, não ausência de dependência.

Salvo indicação em contrário, os exemplos discretos usam logaritmos de base 2 e são medidos em bits. Perdas de ML costumam usar logaritmos naturais; a unidade correspondente é o nat.

![](assets/information-theory-for-ml/en/module-05/M5_logloss_gain_EN.png)

## 5.2. Uma quantidade, três interpretações

A informação mútua tem várias formas equivalentes. Cada uma responde a uma pergunta diferente; por isso, é mais útil transitar entre elas do que escolher uma única definição “principal”.

### Ganho na predição

Suponha que prevemos uma variável discreta $Y$ com log-loss. Sem acesso a $X$, a previsão ótima populacional é a distribuição marginal $P_Y$ e a perda esperada mínima é $H(Y)$. Com acesso a $X=x$, a previsão ótima é $P_{Y\mid X=x}$ e a perda mínima média é $H(Y\mid X)$. Portanto,

$$\boxed{I(X;Y)=H(Y)-H(Y\mid X)}.$$

A mesma identidade pode ser lida na direção oposta: $I(X;Y)=H(X)-H(X\mid Y)$. É por isso que IM é simétrica. Prever $Y$ a partir de $X$ e prever $X$ a partir de $Y$ são tarefas distintas, mas a redução média da incerteza logarítmica é a mesma.

### Distância em relação ao mundo independente

A formulação mais geral usa divergência KL:

$$\boxed{I(X;Y)=D_{\mathrm{KL}}(P_{XY}\|P_X\otimes P_Y)}.$$

$P_X\otimes P_Y$ é a distribuição conjunta obtida ao quebrar a dependência, mantendo as duas marginais. Portanto, IM mede o custo médio de substituir o mundo conjunto real por um modelo independente.

Para variáveis discretas,

$$I(X;Y)=\sum_{x,y}p(x,y)\log\frac{p(x,y)}{p(x)p(y)}.$$

As propriedades básicas da KL implicam $I(X;Y)\ge0$ e

$$I(X;Y)=0\quad\Longleftrightarrow\quad X\perp Y.$$

Essa é uma distinção fundamental em relação à correlação: IM igual a zero significa independência estatística completa, não apenas o desaparecimento de um momento.

### Sobreposição de incerteza

Pela regra da cadeia,

$$\boxed{I(X;Y)=H(X)+H(Y)-H(X,Y)}.$$

Para variáveis discretas, isso implica $0\le I(X;Y)\le\min\{H(X),H(Y)\}$. Se $Y=g(X)$ é uma função discreta determinística, então $I(X;Y)=H(Y)$. Isso não precisa ser igual a $H(X)$: uma função não invertível pode apagar distinções entre valores de $X$. Uma bijeção preserva toda a entropia: $I(X;Y)=H(X)=H(Y)$.

![](assets/information-theory-for-ml/en/module-05/M5_venn_EN.png)

O diagrama de áreas sobrepostas é uma boa lembrança para duas variáveis discretas, mas não é geometria euclidiana literal. Com três ou mais variáveis, surgem redundância, sinergia e informação de interação; círculos simples deixam rapidamente de ser um mapa confiável.

**Onde terminam as fórmulas seguras.** A definição por KL continua sendo fundamental para variáveis contínuas. Expressões escritas como diferenças de entropias diferenciais exigem que as quantidades relevantes estejam bem definidas e devem evitar formas indeterminadas como $\infty-\infty$. Para uma variável contínua não atômica, $I(X;X)$ costuma ser infinito. Além disso, *informação própria* normalmente significa a surpresa de um resultado individual, $-\log p(x)$, não a entropia da distribuição.

## 5.3. PMI: razão logarítmica local de associação

A IM faz a média da dependência sobre todos os pares. Para um par específico de resultados, usamos a **informação mútua pontual** (PMI):

$$\operatorname{pmi}(x;y)=\log\frac{p(x,y)}{p(x)p(y)}=\log\frac{p(y\mid x)}{p(y)}.$$

É o logaritmo do fator pelo qual observar $x$ altera a probabilidade de $y$ em relação à frequência de base. Por exemplo, sejam $p(x)=0.01$, $p(y)=0.02$ e $p(x,y)=0.001$. Sob independência, a probabilidade conjunta seria 0.0002. O par real ocorre cinco vezes mais frequentemente, logo $\operatorname{pmi}(x;y)=\log_2 5\approx2.32$ bits.

O sinal tem interpretação direta:

- $\operatorname{pmi}(x;y)>0$: o par ocorre mais do que prevê a independência;
- $\operatorname{pmi}(x;y)=0$: este par específico concorda com o modelo independente;
- $\operatorname{pmi}(x;y)<0$: o par ocorre menos do que prevê a independência.

Ao contrário da IM, um valor individual de PMI pode ser negativo. A informação mútua é sua esperança sob a distribuição conjunta verdadeira:

$$I(X;Y)=\mathbb E_{(X,Y)\sim P_{XY}}[\operatorname{pmi}(X;Y)].$$

Em PLN, PMI e variantes medem associação entre palavras e contextos. A mesma fórmula cria uma armadilha conhecida de engenharia: um par observado uma ou duas vezes pode receber uma pontuação enorme porque o denominador é minúsculo. Limites de frequência, suavização, referências por permutação e outras verificações de estabilidade são essenciais. Um logaritmo grande ainda não constitui evidência forte.

## 5.4. IM condicional: o que uma nova característica acrescenta ao que já sabemos

A informação marginal $I(X;Y)$ pergunta se $X$ é útil por si só. Num modelo com muitas características, isso não basta. Precisamos saber se $X$ acrescenta algo depois de já conhecermos outra variável $Z$.

Definimos informação mútua condicional por

$$\boxed{I(X;Y\mid Z)=\mathbb E_ZD_{\mathrm{KL}}\bigl(P_{XY\mid Z}\|P_{X\mid Z}P_{Y\mid Z}\bigr)}.$$

Para variáveis discretas,

$$\boxed{I(X;Y\mid Z)=H(Y\mid Z)-H(Y\mid X,Z)}.$$

É a redução esperada da log-loss ótima obtida ao acrescentar $X$ a um $Z$ já disponível.

A regra da cadeia é

$$\boxed{I(X;Y,Z)=I(X;Y)+I(X;Z\mid Y)}.$$

Na seleção de características, essa identidade explica dois efeitos opostos.

### Redundância

Uma nova característica pode ter grande $I(X_i;Y)$, mas quase zero $I(X_i;Y\mid X_S)$ porque repete informação que já está no conjunto selecionado. Temperaturas em Celsius e Fahrenheit podem ser igualmente informativas sobre uma etiqueta meteorológica, enquanto a segunda acrescenta quase nada depois da primeira.

### Sinergia

A informação pode surgir apenas na combinação. Sejam $X_1,X_2$ bits justos independentes e $Y=X_1\oplus X_2$. Então $I(X_1;Y)=I(X_2;Y)=0$, mas $I((X_1,X_2);Y)=1$ bit. Além disso, $I(X_1;Y\mid X_2)=1$ bit.

Antes de conhecer $X_2$, o primeiro bit é inútil; depois de conhecer $X_2$, determina o rótulo. Este é um modelo claro de interações que árvores, redes neurais e combinações de características podem explorar, embora um filtro univariado baseado em $I(X_i;Y)$ não consiga detectá-las.

IM condicional é a linguagem adequada para valor incremental, mas não fornece um algoritmo gratuito. Em alta dimensão, é ainda mais difícil estimá-la do que a IM marginal. Métodos práticos usam aproximações, critérios gulosos ou avaliação direta da métrica-alvo em dados retidos.

## 5.5. DPI: um codificador pode reorganizar informação, mas não inventar bits sobre o alvo

Seja $Y\to X\to T$ uma cadeia de Markov: a representação $T$ é construída a partir da entrada $X$ e não recebe outro caminho até o alvo $Y$. Então

$$\boxed{I(Y;T)\le I(Y;X)}.$$

Esta é a **Desigualdade de Processamento de Dados** (DPI).

> **Uma transformação fixa pode preservar, descartar ou reorganizar informação sobre o alvo, mas não criar informação que não estava na entrada.**

A prova curta revela a origem da perda. Pela regra da cadeia,

$$I(Y;X,T)=I(Y;X)+I(Y;T\mid X)$$

e também

$$I(Y;X,T)=I(Y;T)+I(Y;X\mid T).$$

A propriedade de Markov dá $I(Y;T\mid X)=0$; logo,

$$I(Y;X)=I(Y;T)+I(Y;X\mid T)\ge I(Y;T).$$

O resíduo $I(Y;X\mid T)$ tem significado concreto: é a informação sobre o alvo que estava em $X$, mas não está mais disponível depois da transformação em $T$.

![](assets/information-theory-for-ml/en/module-05/M5_dpi_chain_EN.png)

### Por que a classificação pode ficar mais fácil após um codificador

À primeira vista, a DPI parece contradizer a prática do aprendizado profundo: um bom codificador pode melhorar muito uma sondagem linear. Não há contradição. A DPI limita a informação populacional, não sua acessibilidade a uma classe restrita de modelos.

Um codificador pode tornar a informação relevante para o alvo acessível linearmente; remover fatores irrelevantes que prejudicam o aprendizado com poucas amostras; construir invariâncias úteis; melhorar o condicionamento e a geometria do problema; ou incorporar viés indutivo aprendido durante o pré-treinamento.

A informação talvez já estivesse na entrada, mas codificada de uma forma que uma leitura simples não conseguia explorar. Uma rede não precisa aumentar $I(Y;T)$ para melhorar a acurácia de uma leitura restrita.

### Onde entram os pesos treinados no modelo probabilístico

A DPI se aplica a um canal fixo $X\mapsto T$. Um modelo pré-treinado carrega informação de seu conjunto de treinamento nos parâmetros. Se os parâmetros $\Theta$ forem aleatórios, o diagrama correto deve incluí-los, por exemplo, $Y\to(X,\Theta)\to T$. Depois de fixar os pesos para um novo exemplo, a DPI usual vale sob a distribuição conjunta escolhida. Portanto, “a rede não sabe nada além da entrada atual” é simplificação excessiva: ela não cria informação do nada, mas pode usar conhecimento codificado nos parâmetros.

### Uma representação suficiente para a tarefa

Se $T=f(X)$ e $Y\perp X\mid T$, então $T$ preserva toda a informação sobre $Y$ que estava disponível em $X$:

$$I(Y;T)=I(Y;X).$$

Essa representação é suficiente para a tarefa. Pode descartar cor de fundo, identidade da câmera ou textura exata quando esses detalhes não ajudam a prever o alvo.

É preciso separar dois objetivos:

- manter $I(Y;T)$ próximo de $I(Y;X)$;
- quando útil, reduzir $I(X;T)$ para que a representação não carregue todos os detalhes da entrada.

Essa troca motiva o Gargalo de Informação:

$$\max_{P_{T\mid X}}[I(T;Y)-\beta I(X;T)].$$

O Módulo 9 examinará quando essa formulação é útil e por que ela não deve ser tratada automaticamente como descrição da dinâmica de treinamento de toda rede neural determinística.

### Aprofundamento matemático: DPI forte

> Este trecho pode ser pulado na primeira leitura.

A DPI comum só diz que a informação não aumenta. Para alguns canais ruidosos, é possível obter uma contração quantitativa:

$$I(U;Z)\le\eta I(U;X),\qquad U\to X\to Z,\qquad0\le\eta<1.$$

Uma cascata produz então um limite superior geométrico. Para um canal binário simétrico com probabilidade de inversão $\varepsilon\in[0,1/2]$, o coeficiente global de contração KL é $\eta=(1-2\varepsilon)^2$.

Esta é uma afirmação forte sobre um canal estocástico específico. Não implica automaticamente que a informação em toda rede profunda determinística decaia exponencialmente, nem que uma conexão residual tenha coeficiente de contração exatamente um. Essa transferência exige primeiro uma definição precisa das variáveis aleatórias, do canal e do domínio do supremo. SDPI é uma ferramenta exata, não uma metáfora universal para arquiteturas.

## 5.6. IM, correlação e causalidade respondem a perguntas diferentes

### IM e correlação

A correlação de Pearson mede covariância linear normalizada. IM pergunta se a distribuição conjunta inteira difere do produto das marginais. Portanto, $I(X;Y)=0$ se, e somente se, $X\perp Y$, enquanto $\operatorname{Corr}(X,Y)=0$ não garante independência.

![](assets/information-theory-for-ml/en/module-05/M5_mi_vs_corr_EN.png)

Para um par conjuntamente gaussiano,

$$I(X;Y)=-\frac12\log(1-\rho^2).$$

Logaritmos naturais dão nats; base 2 dá bits. Esta é uma fórmula para a família conjuntamente gaussiana, não uma conversão universal de correlação para IM. Fora dessa família, um único valor de $\rho$ não determina toda a dependência.

### IM e causalidade

Um valor alto de $I(X;Y)$ indica associação estatística entre as variáveis. Não explica a causa: $X$ pode causar $Y$; $Y$ pode causar $X$; ambas podem depender de uma variável comum $Z$; a associação pode surgir de viés de seleção; ou a característica pode vazar informação do futuro ou do pré-processamento.

Uma característica com IM alta pode ser ótima para predição e ruim para intervenção. Informação mútua mede dependência; efeitos causais exigem um modelo causal ou intervencional.

## 5.7. Rótulos ruidosos: quando 100% de erro ainda carrega um bit

Considere um canal binário simétrico (BSC):

$$\widetilde Y=Y\oplus E,\qquad E\sim\operatorname{Bern}(\varepsilon),$$

em que $Y$ é um bit justo e $\widetilde Y$ é o rótulo observado. Com entrada uniforme, o rótulo observado também é uniforme e $H(\widetilde Y\mid Y)=h_2(\varepsilon)$. Portanto,

$$\boxed{I(Y;\widetilde Y)=1-h_2(\varepsilon)}.$$

![](assets/information-theory-for-ml/en/module-05/M5_bsc_mi_EN.png)

A curva contém três regimes:

- $\varepsilon=0$: o rótulo é transmitido perfeitamente e IM vale um bit;
- $\varepsilon=1/2$: o rótulo observado é independente do verdadeiro e IM vale zero;
- $\varepsilon=1$: o rótulo está sempre errado, mas a inversão é determinística e reversível, então IM volta a valer um bit.

O último ponto é especialmente didático. **Informação mútua mede dependência recuperável, não correção semântica de um símbolo.** Se um anotador sempre troca 0 e 1, é fácil corrigir as respostas depois de conhecida a regra. Um anotador que inverte um bit justo aleatoriamente metade das vezes é muito pior.

Para um BSC, a entrada uniforme alcança a capacidade: $C=1-h_2(\varepsilon)$ bit por uso do canal. Em ML, é uma referência clara para ruído simétrico nos rótulos. Erros reais de anotação costumam depender da classe, dificuldade do exemplo, anotador e contexto oculto; nesse caso, um único $\varepsilon$ não basta.

## 5.8. Seleção de características: filtro útil, não oráculo

O filtro mais simples ordena as características por $I(X_i;Y)$. Em comparação com correlação, isso amplia de fato o alcance: dependência não linear pode ser detectada. Mas uma medida universal de dependência não torna universalmente confiável o procedimento resultante.

| Risco | O que acontece | O que verificar |
|---|---|---|
| Redundância | várias características repetem a mesma informação | IM condicional ou ganho em dados retidos ao adicionar a característica |
| Sinergia | características são inúteis separadamente, mas úteis em conjunto | interações, combinações de características e classe de modelos adequada |
| Erro de estimação | o ranking muda com tamanho amostral, dimensão e hiperparâmetros do estimador | bootstrap, divisões repetidas e referência por permutação |
| Vazamento | dados de validação influenciam a seleção de características | fazer a seleção dentro de cada partição de treinamento |

Critérios do tipo mRMR combinam relevância com uma penalidade de redundância. São heurísticas úteis, não soluções exatas para o problema multivariado geral: penalidades pareadas podem não revelar sinergias de ordem superior.

Um protocolo prático mínimo:

1. defina as variáveis aleatórias e a unidade de observação;
2. trate o estimador e seus hiperparâmetros como parte do pipeline de treinamento;
3. faça a seleção apenas na porção de treinamento de cada divisão;
4. compare as estimativas com uma referência por permutação;
5. repita a estimação com diferentes sementes e tamanhos amostrais;
6. tome a decisão final usando o desempenho da tarefa em dados retidos, não um único número de IM.

IM é útil aqui como filtro e sinal de diagnóstico. Não substitui a validação do modelo nem estabelece utilidade causal.

## 5.9. InfoNCE: encontrar o par correspondente entre candidatos aleatórios

Sejam $(X,Y)$ um par correspondente: duas aumentações do mesmo objeto, uma imagem e sua legenda ou um trecho de áudio e seu contexto. Para uma âncora $x$, amostre um candidato positivo $y_1\sim p(y\mid x)$ e $N-1$ candidatos negativos $y_2,\ldots,y_N\overset{\mathrm{iid}}\sim p(y)$. O modelo recebe $N$ candidatos e precisa identificar aquele que forma um par verdadeiro com $x$. Para uma pontuação de compatibilidade $s_\theta(x,y)$, a perda InfoNCE é

$$\mathcal L_{\mathrm{NCE}}=-\mathbb E\!\left[\log\frac{\exp s_\theta(x,y_1)}{\sum_{j=1}^N\exp s_\theta(x,y_j)}\right].$$

É uma entropia cruzada comum de $N$ classes. As classes são incomuns: a correta é a posição do candidato amostrado da distribuição condicional; as demais vêm da marginal.

Sob esse esquema padrão de amostragem,

$$\boxed{I(X;Y)\ge\log N-\mathcal L_{\mathrm{NCE}}}.$$

A base do logaritmo deve coincidir com a da perda. A maioria das implementações usa logaritmos naturais, então o limite é medido em nats.

![](assets/information-theory-for-ml/en/module-05/M5_infonce_EN.png)

### Por que classificação se conecta à IM

O crítico ótimo tem a forma

$$s^*(x,y)=\log\frac{p(y\mid x)}{p(y)}+c(x),$$

em que $c(x)$ se cancela na softmax. Assim, o classificador aprende uma razão logarítmica de densidades:

> quanto mais provável é o candidato $y$ junto a este $x$ do que sob a frequência de base do conjunto de dados?

Essa é a mesma quantidade local que apareceu na PMI. A classificação contrastiva aprende a distinguir a distribuição conjunta do produto das marginais.

O resultado positivo é forte: reduzir a perda InfoNCE **esperada** eleva o limite inferior correspondente para IM. O alcance exato, porém, depende do esquema de amostragem dos candidatos.

### Onde termina a afirmação exata

- $\log N$ é o teto deste limite inferior específico, não da IM verdadeira nem da qualidade da representação;
- a perda InfoNCE não é uma estimativa exata de IM;
- mais negativos não garantem melhor desempenho em tarefas posteriores;
- candidatos do mesmo minibatch podem ser dependentes e não corresponder a amostras independentes de $p(y)$;
- falsos negativos podem afastar objetos semanticamente relacionados;
- temperatura, aumentações, composição do lote e classe do crítico alteram o problema de aprendizado.

SimCLR e CLIP usam objetivos de classificação contrastiva desta família. CLIP simetriza a tarefa: cada imagem recupera seu texto e cada texto recupera sua imagem. A afirmação precisa é que esses objetivos se conectam à IM por meio de um limite contrastivo sob um modelo probabilístico adequado. Dizer que “CLIP mede literalmente a IM verdadeira entre imagens e texto” vai além da matemática.

Nem todo aprendizado auto-supervisionado é InfoNCE. BYOL, SimSiam e DINO usam mecanismos diferentes para evitar colapso e não se reduzem à classificação padrão de um positivo entre negativos independentes.

## 5.10. Por que é difícil estimar IM a partir de amostras

A fórmula da informação mútua é curta. Estimá-la com confiabilidade a partir de dados finitos, não.

### Estimador plug-in discreto

Para alfabetos finitos, frequências empíricas podem ser substituídas diretamente:

$$\widehat I=\sum_{x,y}\widehat p(x,y)\log\frac{\widehat p(x,y)}{\widehat p(x)\widehat p(y)}.$$

Quando a tabela de contingência é pequena e bem preenchida, o método é transparente. Com muitas células, ela fica esparsa: observações isoladas parecem estrutura e contagens nulas exigem suavização.

### Agrupamento de variáveis contínuas em intervalos

Transformar dados contínuos em intervalos os discretiza. O resultado depende da quantidade e localização dos intervalos, dos valores extremos, do tamanho da amostra e da dimensão. Intervalos grossos demais apagam dependência; finos demais memorizam ruído amostral.

### Estimadores por vizinhos mais próximos

Métodos no estilo KSG escolhem uma escala local com base nas distâncias aos $k$ vizinhos mais próximos. Em baixa dimensão, costumam ser mais úteis que intervalos fixos, mas continuam sensíveis à métrica, dimensão, empates e pré-processamento. A escolha de $k$ controla novamente uma troca entre viés e variância.

### Limites variacionais neurais

MINE e métodos relacionados treinam um crítico para um limite inferior variacional de

$$D_{\mathrm{KL}}(P_{XY}\|P_XP_Y).$$

Isso transforma IM num objetivo diferenciável, mas não remove a dificuldade estatística. O crítico pode sobreajustar, e estimativas e gradientes podem ter viés ou variância consideráveis. Há um limite fundamental para limites inferiores: sem pressupostos distributivos, um limite inferior de alta confiança construído com $N$ observações não pode, em geral, crescer de forma confiável muito mais rápido que a ordem de $\log N$.

É preciso separar duas afirmações:

- uma rede neural pode emitir um número arbitrariamente grande;
- esse número é um limite inferior garantido para a IM populacional.

A primeira é possível. A segunda exige um teorema, pressupostos e um argumento de generalização.

![](assets/information-theory-for-ml/en/module-05/M5_estimation_EN.png)

### Um protocolo que dá significado ao número

Antes de informar “IM = 3,7 bits”, pergunte:

1. Quais variáveis aleatórias e qual distribuição populacional estão sendo definidas?
2. As variáveis são discretas ou contínuas?
3. Qual estimador é usado e quais pressupostos ele faz?
4. O estimador foi treinado e avaliado nos mesmos dados ou há avaliação retida?
5. Qual é a referência por permutação?
6. O resultado é estável entre tamanhos amostrais, sementes e hiperparâmetros do estimador?

Em aprendizado de representações, IM costuma ser mais útil como princípio de projeto ou diagnóstico comparativo do que como instrumento de medição absoluta.

## 5.11. Entropia da atenção não é informação mútua

Depois da softmax, os pesos de atenção formam uma distribuição sobre as chaves:

$$\alpha_{ij}\ge0,\qquad\sum_j\alpha_{ij}=1.$$

Para a consulta $i$, podemos calcular $H(\alpha_{i,\cdot})$. Essa quantidade descreve exatamente a concentração dos pesos: entropia baixa indica massa concentrada em poucas posições; entropia alta indica uma distribuição mais ampla.

IM, porém, exige uma distribuição conjunta de duas variáveis aleatórias. Uma única linha de pesos de atenção não fornece esse objeto. Além disso, a saída da camada depende não só de $\alpha_{ij}$, mas também dos vetores de valores, do fluxo residual, das camadas seguintes e das não linearidades.

A entropia da atenção pode ser uma estatística descritiva útil do roteamento, mas não equivale automaticamente a informação transmitida entre tokens, influência causal de uma posição sobre a resposta, explicação completa da decisão do modelo nem evidência de que atenção mais concentrada ou mais difusa seja melhor.

Não é preciso abandonar a linguagem da teoria da informação. Primeiro precisamos definir variáveis aleatórias, um canal e uma distribuição conjunta; só então calculamos IM. O Módulo 7 fará isso para canais de comunicação reais; a atenção voltará como mecanismo cuja interpretação de canal exige um modelo explícito.

## 5.12. O que levar para a prática de ML

A informação mútua unifica problemas que o ML costuma discutir com vocabulários diferentes:

- **dependência:** quanto a distribuição conjunta difere de um modelo independente;
- **valor preditivo:** quanta log-loss ótima uma característica economiza;
- **valor incremental:** o que uma nova característica acrescenta além das já conhecidas;
- **representações:** quanta informação sobre o alvo um codificador preserva;
- **aprendizado contrastivo:** quão bem se encontra um par correspondente entre candidatos aleatórios;
- **limites do processamento:** o que não pode ser recuperado depois de uma transformação irreversível.

A fórmula central já não deve parecer uma diferença abstrata de entropias:

$$I(X;Y)=H(Y)-H(Y\mid X).$$

Ela diz: antes de observar $X$, a log-loss ótima custa $H(Y)$ bits; depois de observá-lo, custa $H(Y\mid X)$; a diferença é o valor informacional de $X$ para $Y$.

Na prática, mantenha três objetos separados:

$$\boxed{\text{IM populacional}\quad\ne\quad\text{sua estimativa em amostra finita}\quad\ne\quad\text{um objetivo proxy de treinamento}}.$$

InfoNCE pode ser um objetivo eficaz sem medir IM com precisão. Um crítico sobreajustado pode produzir uma estimativa grande de IM. Uma característica com IM alta pode ser vazamento. Uma representação pode melhorar uma leitura linear sem violar a DPI nem aumentar a informação verdadeira sobre o alvo.

Essas não são exceções que enfraquecem uma teoria elegante. São o que significa usar a teoria com maturidade: primeiro identificar o resultado positivo exato; depois determinar qual objeto o código realmente calcula.

## 5.14. Fontes e leituras complementares

1. C. E. Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), 1948.
2. T. M. Cover e J. A. Thomas, *Elements of Information Theory*, 2.ª ed., 2006.
3. A. van den Oord, Y. Li e O. Vinyals, [*Representation Learning with Contrastive Predictive Coding*](https://arxiv.org/abs/1807.03748), 2018.
4. B. Poole et al., [*On Variational Bounds of Mutual Information*](https://arxiv.org/abs/1905.06922), 2019.
5. M. I. Belghazi et al., [*MINE: Mutual Information Neural Estimation*](https://arxiv.org/abs/1801.04062), 2018.
6. D. McAllester e K. Stratos, [*Formal Limitations on the Measurement of Mutual Information*](https://arxiv.org/abs/1811.04251), 2020.
7. A. Kraskov, H. Stögbauer e P. Grassberger, [*Estimating Mutual Information*](https://arxiv.org/abs/cond-mat/0305641), 2004.
8. N. Tishby, F. C. Pereira e W. Bialek, [*The Information Bottleneck Method*](https://arxiv.org/abs/physics/0004057), 2000.
9. Y. Polyanskiy e Y. Wu, [*Strong Data-Processing Inequalities for Channels and Bayesian Networks*](https://arxiv.org/abs/1508.06025), 2017.
10. T. Chen et al., [*A Simple Framework for Contrastive Learning of Visual Representations*](https://arxiv.org/abs/2002.05709), 2020.
11. A. Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020), 2021.
12. M. Caron et al., [*Emerging Properties in Self-Supervised Vision Transformers*](https://arxiv.org/abs/2104.14294), 2021.
13. J.-B. Grill et al., [*Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning*](https://arxiv.org/abs/2006.07733), 2020.
14. X. Chen e K. He, [*Exploring Simple Siamese Representation Learning*](https://arxiv.org/abs/2011.10566), 2020.

---

O Módulo 6 passa da dependência à codificação de fontes. A entropia deixa de ser apenas uma medida de incerteza e se torna um limite operacional para o comprimento médio do código.
