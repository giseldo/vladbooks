# Módulo 9. Taxa-distorção e Information Bottleneck: como gerenciar a perda de informação

> **Como ler este módulo.** As seções 9.1–9.8 formam o percurso principal. Começamos pela teoria clássica de taxa-distorção, passamos ao Information Bottleneck, à sua forma variacional, aos VAEs e à compressão e quantização práticas. A seção 9.9 é um aprofundamento matemático sobre I–MMSE e ruído Gaussiano; pode ficar para uma segunda leitura. A seção 9.10 contém os exercícios.

## 9.1. Por que um modelo pode precisar esquecer

O Módulo 6 pode deixar uma intuição correta, porém incompleta: preservar mais informação é sempre melhor. Na compressão sem perdas, esse é exatamente o contrato: o decodificador deve recuperar perfeitamente o objeto de origem.

A maioria dos sistemas de ML resolve outro problema.

Uma imagem de um dígito manuscrito contém a classe do dígito, a identidade de quem escreveu, a largura do traço, a posição na tela, a textura de fundo e ruído do sensor. Um classificador de dígitos pode descartar algumas dessas diferenças. Um sistema de identificação de autoria não pode. A reconstrução exata precisa de ainda mais detalhes.

A mesma informação pode ser sinal útil para uma tarefa, variação incômoda para outra e parte indispensável da fonte para uma terceira. Portanto, a palavra “irrelevante” não faz sentido sem especificar a tarefa.

JPEG pode descartar detalhes finos de alta frequência para gerar um arquivo menor. Um codec neural pode gastar mais bits num rosto do que num fundo uniforme. Um codificador para classificação pode suprimir a iluminação e preservar o formato. Um quantizador de LLM pode arredondar muitos pesos agressivamente, desde que a distribuição preditiva mude pouco.

Todos esses sistemas enfrentam a mesma pergunta:

> **Qual é a quantidade mínima de informação que precisa ser preservada para manter o desempenho aceitável segundo um critério escolhido?**

Um gargalo não é uma instrução para esquecer o máximo possível. É um contrato: **o que pode ser perdido, a que custo e para qual tarefa**.

Este módulo conecta quatro construções:

1. **teoria de taxa-distorção** pergunta quantos bits são necessários para um nível permitido de perda;
2. o **Information Bottleneck (IB)** deriva o custo de esquecer a partir de uma variável que queremos prever;
3. o **Variational Information Bottleneck (VIB)** e o **VAE** substituem quantidades informacionais inacessíveis por objetivos variacionais treináveis;
4. **compressão aprendida e quantização** mostram quando uma “taxa” abstrata vira um número real de bits e quando permanece uma aproximação útil.

![](assets/information-theory-for-ml/en/module-09/M9_big_picture_EN.png)

O par de conceitos que se repete é:

- **taxa**: quanta informação passa pela representação;
- **distorção**: qual qualidade é sacrificada para reduzir essa taxa.

Salvo indicação em contrário, as fórmulas clássicas de taxa-distorção usam bits. Objetivos variacionais de ML costumam ser implementados com logaritmos naturais e medidos em nats. Indicaremos a base do logaritmo sempre que ela alterar um coeficiente numérico.

## 9.2. Teoria de taxa-distorção: quanta informação precisa ser mantida

### De dois códigos extremos a uma curva inteira

Seja $X\sim\operatorname{Bernoulli}(0.25)$, com distorção de Hamming $d(x,\widehat x)=\mathbf1\{x\ne\widehat x\}$. Duas soluções são imediatas.

**Codificação exata.** A recuperação perfeita assintótica exige $H_2(X)=h_2(0.25)\approx0.811$ bits por símbolo.

**Taxa zero.** Não enviamos nada e sempre reconstruímos $\widehat X=0$. A taxa é zero e a distorção média é $P(X=1)=0.25$.

Entre esses pontos há uma família inteira de compromissos. Se aceitarmos distorção média $D=0.1$, a taxa assintótica ótima já é $R(0.1)=h_2(0.25)-h_2(0.1)\approx0.342$ bits por símbolo. A teoria de taxa-distorção descreve essa fronteira: quanta informação é inevitavelmente necessária em cada qualidade de reconstrução permitida.

### Formulação formal

Uma fonte produz $X\sim P_X$ e o decodificador constrói uma reprodução $\widehat X$ num alfabeto $\widehat{\mathcal X}$. Uma função de distorção $d(x,\widehat x)\ge0$ atribui um custo à substituição de $x$ por $\widehat x$. Exemplos comuns:

- distorção de Hamming: $\mathbf1\{x\ne\widehat x\}$;
- erro quadrático: $(x-\widehat x)^2$;
- log-verossimilhança negativa num modelo de reconstrução;
- divergência KL entre as saídas do modelo original e do modelo comprimido;
- distância perceptual num espaço de atributos;
- degradação numa tarefa posterior.

Para uma fonte discreta sem memória, a função taxa-distorção é

$$\boxed{R(D)=\inf_{P_{\widehat X\mid X}:\,\mathbb E[d(X,\widehat X)]\le D}I(X;\widehat X)}.$$

A distribuição condicional $P_{\widehat X\mid X}$ é chamada **canal de teste**. Ela não precisa ser um canal de comunicação físico nem um algoritmo de codificação pronto. Especifica a lei conjunta desejada entre os símbolos de origem e as reproduções: quais substituições são permitidas e com que frequência.

### Por que a informação mútua vira uma taxa em bits

À primeira vista, a definição não contém arquivos nem palavras-código, apenas informação mútua. Seu significado operacional aparece em blocos longos. Sob as hipóteses usuais, o teorema de Shannon afirma que:

- toda taxa acima de $R(D)$ é assintoticamente alcançável com distorção média não superior a $D$;
- toda taxa abaixo de $R(D)$ é insuficiente no limite assintótico.

O codificador não precisa descrever cada símbolo da fonte separadamente. Ele codifica um bloco típico longo e explora a estrutura estatística repetida da fonte. Depois de otimizada a escolha do canal de teste, a informação mútua torna-se o número mínimo de bits por símbolo. É o mesmo movimento conceitual da codificação de fonte sem perdas: probabilidades locais determinam a geometria global de sequências longas.

### Geometria da troca

A função $R(D)$ é não crescente e convexa. Permitir mais distorção não pode aumentar a taxa mínima necessária. A convexidade diz que alternar entre dois regimes de codificação não é pior do que o compromisso médio correspondente.

Taxa zero é atingida em

$$D_{\max}=\min_{\widehat x}\mathbb E[d(X,\widehat x)],$$

pois um decodificador que não recebe mensagem só pode emitir uma reprodução fixa.

A afirmação $R(0)=H(X)$ depende de hipóteses. Vale para uma fonte discreta finita quando distorção zero exige reprodução exata. Para uma fonte contínua com erro quadrático, em geral $R(D)\to\infty$ quando $D\downarrow0$, porque um número real exato exige precisão ilimitada.

Na prática, costuma-se otimizar o Lagrangiano $I(X;\widehat X)+\lambda\mathbb E[d(X,\widehat X)]$. Num ponto diferenciável, $\lambda=-R'(D)$. Assim, $\lambda$ é uma taxa de troca local: quanta taxa adicional aceitamos pagar para reduzir a distorção. A mesma geometria reaparecerá em IB, VAEs e compressão aprendida.

### Duas fontes de referência

Para $X\sim\operatorname{Bernoulli}(p)$, $p\le1/2$, sob distorção de Hamming,

$$R(D)=\begin{cases}h_2(p)-h_2(D),&0\le D\le p,\\0,&D\ge p.\end{cases}$$

Para uma fonte Gaussiana $X\sim\mathcal N(0,\sigma^2)$ sob erro quadrático, usando logaritmos de base 2,

$$\boxed{R(D)=\begin{cases}\dfrac12\log_2\dfrac{\sigma^2}{D},&0<D<\sigma^2,\\0,&D\ge\sigma^2.\end{cases}}$$

Nesse modelo específico, reduzir pela metade o erro quadrático médio custa mais $0.5$ bit por símbolo real da fonte.

![](assets/information-theory-for-ml/en/module-09/M9_rate_distortion_EN.png)

### A distorção não vem determinada pela natureza

É tentador generalizar demais. A teoria encontra o código ótimo **para uma função de distorção especificada**. Ela não decide quais erros importam para uma pessoa ou um sistema posterior.

O erro quadrático médio combina convenientemente com uma verossimilhança Gaussiana e com PSNR, mas pode penalizar muito um pequeno deslocamento da imagem e favorecer uma reconstrução borrada por média. Uma perda perceptual pode preservar melhor a estrutura visual, mas herda as hipóteses da rede de atributos escolhida. Para comprimir um LLM, uma distorção natural pode ser o aumento da NLL ou uma divergência KL entre distribuições preditivas, em vez do erro quadrático dos pesos.

A compressão visual introduz ainda um terceiro objeto: **a plausibilidade perceptual da distribuição de reconstruções**. Baixa distorção esperada e amostras de aparência realista não são objetivos idênticos; acrescentar uma restrição de percepção geralmente eleva a fronteira alcançável de taxa-distorção.

Isso não enfraquece a teoria. Obriga-nos a nomear aquilo que conversas de engenharia costumam esconder na palavra “qualidade”.

## 9.3. Information Bottleneck: preservar o que importa para $Y$

A teoria clássica de taxa-distorção pede que o engenheiro forneça $d(x,\widehat x)$. No aprendizado de representações, porém, muitas vezes não está claro de antemão quais diferenças entre entradas devem importar.

Considere duas imagens do mesmo dígito. Os pixels, o estilo da escrita e o fundo podem diferir. Se suas distribuições condicionais de rótulo forem quase iguais, classificar se beneficia de tratá-las como semelhantes. Se o alvo for a identidade de quem escreveu, as mesmas diferenças tornam-se relevantes.

O Information Bottleneck deixa a própria tarefa de previsão definir o custo de esquecer. Seja $Y$ uma variável relevante e seja $T$ uma representação construída apenas a partir de $X$: $Y\to X\to T$. Queremos reduzir $I(X;T)$, para a representação não carregar todos os detalhes da entrada, e preservar $I(T;Y)$, para reter informação preditiva sobre o alvo.

Uma formulação com restrição é

$$\min_{P_{T\mid X}} I(X;T)\qquad\text{sujeito a}\qquad I(T;Y)\ge J.$$

Sua forma Lagrangiana é

$$\boxed{\mathcal L_{\mathrm{IB}}=I(X;T)-\beta I(T;Y)}.$$

Sob essa convenção, um $\beta$ maior dá mais valor à preservação de informação sobre $Y$. Outros artigos usam a parametrização inversa; por isso, interprete o coeficiente a partir do objetivo, não apenas da letra usada.

![](assets/information-theory-for-ml/en/module-09/M9_ib_tradeoff_EN.png)

### A distorção preditiva emerge da tarefa

A cadeia de Markov $Y\to X\to T$ implica

$$I(X;Y)=I(T;Y)+I(X;Y\mid T).$$

A informação mútua condicional pode ser escrita como esperança de uma divergência KL:

$$I(X;Y\mid T)=\mathbb E_{X,T}D_{\mathrm{KL}}\bigl(P_{Y\mid X}\|P_{Y\mid T}\bigr).$$

Portanto,

$$\boxed{I(X;Y)-I(T;Y)=\mathbb E_{X,T}D_{\mathrm{KL}}\bigl(P_{Y\mid X}\|P_{Y\mid T}\bigr)}.$$

Defina $d_{\mathrm{IB}}(x,t)=D_{\mathrm{KL}}(P_{Y\mid X=x}\|P_{Y\mid T=t})$. Então

$$I(X;T)-\beta I(T;Y)=I(X;T)+\beta\mathbb E[d_{\mathrm{IB}}(X,T)]-\beta I(X;Y).$$

O último termo não depende do codificador. IB é, portanto, um problema de taxa-distorção cuja distorção mede o dano à previsão de $Y$, e não uma distância geométrica entre a entrada e seu código.

Este é um dos resultados centrais do módulo:

> **Duas entradas podem compartilhar um código quando reuni-las quase não altera o que se pode prever sobre o alvo.**

![](assets/information-theory-for-ml/en/module-09/M9_ib_distortion_EN.png)

Se $I(T;Y)=I(X;Y)$, então $I(X;Y\mid T)=0$ e a representação preserva toda a informação sobre o alvo disponível na entrada. Nesse sentido preditivo, ela é suficiente para $Y$. IB busca não apenas uma representação suficiente, mas a mais compacta possível entre as representações suficientes.

### A solução autoconsistente

Para alfabetos finitos, um ponto estacionário do problema IB clássico satisfaz

$$P(t\mid x)=\frac{P(t)}{Z_\beta(x)}\exp\left[-\beta D_{\mathrm{KL}}\bigl(P(Y\mid x)\|P(Y\mid t)\bigr)\right].$$

A forma lembra a do Módulo 8. A massa de base $P(t)$ é inclinada exponencialmente em favor de códigos com baixa distorção preditiva.

A equação é autoconsistente porque $P(t)$ depende de $P(t\mid x)$, $P(Y\mid t)$ também depende de $P(t\mid x)$ e $P(t\mid x)$ é calculada a partir de ambos.

As iterações relacionadas a Blahut–Arimoto encontram um agrupamento suave consistente. Numa grande rede neural, a verdadeira $P(Y\mid x)$ é desconhecida, os espaços são enormes e a informação mútua é diretamente inacessível. O próximo passo é, portanto, variacional.

## 9.4. Information Bottleneck variacional: tornando IB treinável

O objetivo clássico contém três objetos inconvenientes: a verdadeira $P(Y\mid T)$, que é desconhecida; a distribuição agregada da representação $P(T)$; e termos de informação mútua de alta dimensão, difíceis de estimar. VIB substitui cada um deles por um modelo probabilístico treinável.

Seja o codificador uma representação estocástica $q_\phi(t\mid x)$, um classificador um decodificador variacional $r_\psi(y\mid t)$ e escolha-se uma prior simples $r(t)$, como $\mathcal N(0,I)$.

### Relevância: o classificador fornece um limite inferior

Para qualquer $r_\psi(y\mid t)$,

$$\begin{aligned}\mathbb E[-\log r_\psi(Y\mid T)]&=H(Y\mid T)+\mathbb E_TD_{\mathrm{KL}}\bigl(P_{Y\mid T}\|r_\psi(\cdot\mid T)\bigr)\\&\ge H(Y\mid T).\end{aligned}$$

Logo, $I(T;Y)=H(Y)-H(Y\mid T)\ge H(Y)+\mathbb E[\log r_\psi(Y\mid T)]$. Entropia cruzada não é literalmente $-I(T;Y)$. Subtraí-la de $H(Y)$ fornece um limite inferior treinável para relevância. Quanto melhor o decodificador aproximar a verdadeira $P(Y\mid T)$, mais justo será o limite.

### Taxa: KL em relação à prior fornece um limite superior

Defina a distribuição agregada da representação por $q_\phi(t)=\mathbb E_{X\sim P_X}[q_\phi(t\mid X)]$. Então

$$\boxed{\mathbb E_XD_{\mathrm{KL}}\bigl(q_\phi(T\mid X)\|r(T)\bigr)=I_q(X;T)+D_{\mathrm{KL}}\bigl(q_\phi(T)\|r(T)\bigr)}.$$

Portanto, $I_q(X;T)\le\mathbb E_XD_{\mathrm{KL}}(q_\phi(T\mid X)\|r(T))$. A KL média paga duas contas: a informação sobre a entrada específica que realmente passa por $T$ e a discrepância entre a distribuição agregada dos códigos e a prior escolhida. Se $r(t)=q_\phi(t)$, a segunda conta desaparece. Com uma prior fixa simples, em geral ela permanece.

### O objetivo treinável

Um objetivo VIB padrão, a minimizar, é

$$\boxed{\mathcal J_{\mathrm{VIB}}=\mathbb E[-\log r_\psi(Y\mid T)]+\beta\mathbb E_XD_{\mathrm{KL}}\bigl(q_\phi(T\mid X)\|r(T)\bigr)}.$$

O primeiro termo paga pela informação preditiva perdida. O segundo cobra pela capacidade da representação.

![](assets/information-theory-for-ml/en/module-09/M9_vib_bounds_EN.png)

Para um codificador Gaussiano diagonal $q_\phi(t\mid x)=\mathcal N(\mu_\phi(x),\operatorname{diag}\sigma_\phi^2(x))$, com $r(t)=\mathcal N(0,I)$, a KL tem forma analítica:

$$D_{\mathrm{KL}}\bigl(q_\phi(T\mid x)\|r(T)\bigr)=\frac12\sum_j(\mu_j^2+\sigma_j^2-\log\sigma_j^2-1).$$

Essa já é uma perda familiar em ML. Valores grandes de $|\mu_j|$ custam caro; uma distribuição condicional estreita demais também custa, pois pode transmitir muita informação sobre um $x$ específico.

A amostragem usa a reparametrização $T=\mu_\phi(X)+\sigma_\phi(X)\odot\varepsilon$, com $\varepsilon\sim\mathcal N(0,I)$. A estocasticidade é mais do que um truque de diferenciação. Ela torna a capacidade probabilística definível e controlável; a taxa particular é finita quando a KL escolhida é finita.

### O que VIB realmente garante

O resultado positivo já é substancial: uma perda treinável comum agora tem uma origem informacional exata, com um termo para previsão e outro para o custo da representação. Os objetos precisos são:

- o termo de classificação é um limite variacional para relevância;
- o termo KL é um limite superior para $I(X;T)$;
- a diferença de taxa depende da incompatibilidade entre $q_\phi(t)$ e $r(t)$;
- taxa baixa é um viés indutivo, não um certificado universal de generalização ou robustez.

Em experimentos, é útil registrar os termos separadamente: NLL preditiva, KL média, número de dimensões ativas e desempenho em dados de validação. Um único escalar $\beta$ seleciona uma troca, mas não explica automaticamente onde o modelo gastou seu orçamento de informação.

## 9.5. O VAE como sistema de taxa-distorção

VIB preserva informação sobre um alvo externo $Y$. Um VAE não tem esse alvo: o modelo precisa explicar a própria observação $X$ por meio de uma variável latente $Z$.

O modelo generativo é $p_\theta(x,z)=p(z)p_\theta(x\mid z)$, e o codificador aproxima a posterior: $q_\phi(z\mid x)\approx p_\theta(z\mid x)$. Para uma observação,

$$\operatorname{ELBO}(x)=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\|p(z)\bigr).$$

Como vimos no Módulo 4, $\log p_\theta(x)=\operatorname{ELBO}(x)+D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))$. Assim, a ELBO é tanto um limite inferior treinável para a log-verossimilhança quanto um objetivo exato de inferência variacional.

Calculada a média sobre os dados, a ELBO negativa torna-se

$$\boxed{-\mathbb E[\operatorname{ELBO}]=\underbrace{\mathbb E[-\log p_\theta(X\mid Z)]}_{\mathcal D\;\text{— distorção}}+\underbrace{\mathbb E_XD_{\mathrm{KL}}\bigl(q_\phi(Z\mid X)\|p(Z)\bigr)}_{\mathcal R\;\text{— taxa}}}.$$

Vale ler a fórmula em palavras:

> **Um VAE paga pela dificuldade de reconstruir a observação a partir da variável latente e pela quantidade de informação que a variável latente consome em relação à prior.**

### A verossimilhança do decodificador define a distorção

Se $p_\theta(x\mid z)=\mathcal N(\mu_\theta(z),\sigma^2I)$, com $\sigma^2$ fixo, então $-\log p_\theta(x\mid z)=\text{const}+\|x-\mu_\theta(z)\|^2/(2\sigma^2)$. A distorção é proporcional ao MSE. O coeficiente $1/(2\sigma^2)$ importa: mudar o ruído assumido altera a taxa de troca entre reconstrução e taxa, mesmo quando o $\beta$ explícito continua sendo um.

Um decodificador Bernoulli produz entropia cruzada binária. Um decodificador categórico produz NLL multiclasse. Escolher uma verossimilhança significa escolher a geometria dos erros, não apenas selecionar uma camada de saída.

### A taxa contém informação e incompatibilidade com a prior

Seja $q_\phi(z)=\mathbb E_X[q_\phi(z\mid X)]$. Então

$$\boxed{\mathcal R=I_q(X;Z)+D_{\mathrm{KL}}\bigl(q_\phi(Z)\|p(Z)\bigr)}.$$

A KL do VAE paga, portanto, por (1) informação sobre o objeto particular $X$ e (2) incompatibilidade entre a distribuição agregada dos códigos e a prior usada pelo modelo generativo. O segundo termo importa para geração e codificação: o decodificador precisa conseguir obter latentes da distribuição declarada como prior.

![](assets/information-theory-for-ml/en/module-09/M9_vae_rate_distortion_EN.png)

### VAE, $\beta$-VAE e IB: geometria comum, problemas diferentes

Um $\beta$-VAE minimiza $\mathcal D+\beta\mathcal R$. Um $\beta$ maior penaliza mais fortemente o uso do canal latente. Entre modelos bem otimizados, isso costuma deslocar o ponto de operação para menor taxa e maior distorção, embora a otimização não convexa não garanta monotonicidade perfeita entre execuções individuais.

Não se devem misturar as convenções: em $I(X;T)-\beta I(T;Y)$, um $\beta$ maior protege mais a relevância; em $\mathcal D+\beta\mathcal R$, um $\beta$ maior penaliza mais a taxa.

Um VAE padrão é melhor entendido como um **sistema variacional de taxa-distorção para modelagem generativa e reconstrução**. Relaciona-se a IB pela mesma matemática de gargalo, mas não é literalmente IB supervisionado: não há um $Y$ externo, e a utilidade do latente é definida por $p_\theta(x\mid z)$.

### Colapso da posterior

Um decodificador suficientemente poderoso pode modelar bem $X$ quase sem usar $Z$: $q_\phi(z\mid x)\approx p(z)$, $\mathcal R\approx0$. Isso é o **colapso da posterior**. Pela ELBO, o modelo encontrou uma solução barata: deixou de pagar pelo canal latente. Para uma tarefa que precisa de um latente informativo, isso é uma falha.

Maneiras comuns de lidar com esse regime incluem aquecimento gradual da KL, `free bits` (uma pequena capacidade livre por dimensão), uma capacidade-alvo explícita $C$ em vez de pressionar imediatamente a taxa a zero, um decodificador menos dominante, uma prior mais expressiva e monitoramento das dimensões latentes ativas e da taxa alcançada.

### Desentrelaçamento não decorre de um único coeficiente

Uma penalidade de taxa mais forte pode favorecer latentes mais simples e fatorados. O objetivo $\mathcal D+\beta\mathcal R$, porém, não força as coordenadas a se alinharem aos fatores “verdadeiros” dos dados.

Sem hipóteses indutivas sobre dados ou arquitetura, ou alguma supervisão fraca, o desentrelaçamento não supervisionado em geral não é identificável. Um $\beta$-VAE é um mecanismo útil de controle de capacidade, não um extrator automático de eixos semânticos corretos.

### Opcional: IWAE

O IWAE usa $K$ amostras:

$$\mathcal L_K=\mathbb E\log\left[\frac1K\sum_{k=1}^{K}\frac{p_\theta(x,z_k)}{q_\phi(z_k\mid x)}\right].$$

Sob condições usuais, $\mathcal L_1\le\mathcal L_2\le\cdots\le\log p_\theta(x)$. Um limite mais justo para a verossimilhança pode melhorar a estimação de densidade, mas não produz automaticamente uma representação mais interpretável ou útil. Também muda a geometria do gradiente do codificador; “limite melhor” e “latente melhor” são perguntas distintas.

## 9.6. Quando a taxa se torna bits reais

Em VIB e VAEs, “taxa” significava até aqui um custo informacional dentro de um modelo probabilístico. Um arquivo ainda exige um codificador e um protocolo preciso — a mesma lição do Módulo 6. Dois casos são especialmente instrutivos.

### Compressão com perdas aprendida

Um codec neural moderno costuma construir: (1) um latente contínuo $Y=g_a(X)$; (2) um latente quantizado $\widehat Y$; (3) um modelo de entropia $p_\psi(\widehat y)$; (4) uma reconstrução $\widehat X=g_s(\widehat Y)$. Um objetivo típico é

$$\boxed{\widehat R+\lambda\widehat D=\mathbb E[-\log_2p_\psi(\widehat Y)]+\lambda\mathbb E[d(X,\widehat X)]}.$$

Se $p_\psi$ for usado por um codificador aritmético ou ANS compatível, o primeiro termo tem interpretação literal como número esperado de bits, com possíveis diferenças de comprimento finito, arredondamento e metadados.

Um codec com hiperprior transmite latentes principais e laterais:

$$\widehat R\approx\mathbb E[-\log_2p(\widehat Z)-\log_2p(\widehat Y\mid\widehat Z)].$$

O hiperlátente acrescenta seu próprio custo, mas pode melhorar a previsão de $\widehat Y$ o bastante para reduzir a taxa total. É um exemplo útil de como adicionar uma variável pode melhorar a compressão, em vez de piorá-la.

Durante o treinamento, o arredondamento rígido costuma ser trocado por uma aproximação diferenciável, como ruído uniforme, estimativa de gradiente straight-through ou outro substituto. Na avaliação, é preciso voltar ao quantizador verdadeiro e ao fluxo de bits físico.

### ELBO como comprimento de código: bits-back

A ligação entre VAE e codificação pode ser literal. Considere uma observação $x$ e um latente $z$. Um código ingênuo pagaria $-\log p(z)-\log p_\theta(x\mid z)$. O codificador, porém, conhece $q_\phi(z\mid x)$. Num esquema bits-back, alguns bits aleatórios são usados para sortear $z\sim q_\phi(z\mid x)$; após a decodificação, esses bits podem ser recuperados codificando $z$ novamente segundo $q_\phi(z\mid x)$.

O comprimento líquido para o $z$ selecionado é

$$-\log p_\theta(x\mid z)-\log p(z)+\log q_\phi(z\mid x).$$

Com logaritmos de base 2, a média sobre $q_\phi(z\mid x)$ é exatamente $-\operatorname{ELBO}(x)$. Portanto, a ELBO negativa não é apenas uma perda conveniente: numa implementação bits-back apropriada, é o comprimento líquido esperado do código do modelo latente.

O protocolo prático é mais complexo que a fórmula: precisa de bits-semente, ordem sincronizada de operações, precisão finita e um codificador tipo pilha, como ANS. Ainda assim, o mecanismo explica por que a qualidade da inferência variacional afeta a compressão: uma grande lacuna variacional significa que o código não recupera tantos bits quanto poderia.

### Quantizar pesos de LLM: mesma disciplina, código diferente

Se pesos treinados $W$ forem substituídos por $\widehat W$, a expressão “4 bits por parâmetro” especifica somente a precisão nominal. O tamanho real também pode incluir escalas por grupo, pontos zero, codebooks e índices, valores atípicos mantidos em precisão maior, alinhamento, empacotamento e cabeçalhos.

Também é preciso definir a distorção. Possibilidades incluem $\|W-\widehat W\|_2^2$, $\mathbb E\|WX-\widehat WX\|_2^2$, divergência KL média entre as distribuições preditivas do modelo original e quantizado, ou aumento de NLL e erro na tarefa.

O mesmo MSE de pesos em duas direções do espaço de parâmetros pode ter efeitos funcionais radicalmente diferentes. Métodos de quantização procuram, por isso, aproximações melhores para a distorção: GPTQ usa informação aproximada de segunda ordem para compensar erros sequencialmente; AWQ usa estatísticas de ativações para identificar canais importantes; SmoothQuant usa um reescalonamento equivalente para deslocar parte da dificuldade de quantização entre ativações e pesos.

Esses métodos se encaixam naturalmente na linguagem de taxa-distorção: alocam um orçamento limitado de maneira não uniforme onde os erros custam mais. Não provam que se atingiu uma taxa-distorção de Shannon $R(D)$ para uma fonte universal de pesos de modelos.

![](assets/information-theory-for-ml/en/module-09/M9_quantization_EN.png)

## 9.7. Construindo uma curva taxa-distorção honesta

Um modelo num único valor de $\beta$ ou largura de bits não é uma troca; é um ponto isolado, talvez apenas mal otimizado. Um experimento útil constrói uma série:

1. fixe as distribuições de treino e avaliação;
2. defina precisamente a taxa;
3. defina precisamente a distorção;
4. varie $\lambda$, $\beta$, capacidade ou largura de bits;
5. retenha os pontos não dominados — a fronteira de Pareto empírica;
6. meça latência, memória e custo de hardware separadamente.

| Cenário | O que representa a taxa | O que representa a distorção | Bits reais? |
|---|---|---|---|
| VIB | KL média do codificador à prior | NLL preditiva | Em geral, não: é limite superior e regularizador |
| VAE | KL média de $q(z\mid x)$ a $p(z)$ | $-\log p_\theta(x\mid z)$ | Possivelmente, com protocolo bits-back completo |
| codec aprendido | NLL de latentes quantizados no modelo de entropia | MSE, MS-SSIM, perceptual ou outra medida escolhida | Sim, após codificação de entropia |
| LLM quantizado | tamanho físico dos pesos e metadados | aumento de NLL, KL de saídas ou qualidade da tarefa | Sim para tamanho; distorção segue sendo escolha de engenharia |

Antes de publicar uma curva, pergunte: a taxa é por pixel, objeto, parâmetro, token ou coordenada latente? Metadados e parâmetros do modelo de entropia estão incluídos? A distorção é avaliada em dados separados e corresponde à tarefa do usuário? Uma média esconde poucos erros catastróficos?

Há também um limite de engenharia: arquivo menor não garante inferência mais rápida. Desempacotamento difícil, precisão não suportada ou tráfego adicional de memória podem apagar o ganho. A teoria da informação fornece um eixo; o sistema implantado acrescenta o eixo computacional.

> **Taxa-distorção não é o nome de uma única métrica. É uma disciplina para especificar o problema.**

## 9.8. O plano da informação: objetivo ou descrição da dinâmica de treinamento?

Como princípio normativo, Information Bottleneck é preciso: escolhemos um mapa estocástico $P_{T\mid X}$ e otimizamos um objetivo explícito. Uma afirmação mais forte diz outra coisa: uma rede profunda comum, treinada com SGD padrão e sem regularização IB, supostamente seguiria uma trajetória característica no plano $(I(X;T),I(T;Y))$.

Trabalhos iniciais propuseram duas fases: **ajuste**, em que aumenta a informação sobre rótulos; e **compressão**, em que $I(X;T)$ diminui enquanto $I(T;Y)$ permanece quase estável. É uma história atraente: primeiro a rede aprende a prever e depois esquece detalhes da entrada. O debate em torno dela foi útil porque forçou uma pergunta básica: **o que exatamente está desenhado nos eixos?**

Para uma rede determinística $T=f(X)$ há dois regimes. Se $X$ é discreta, $I(X;T)=H(T)$. Se a função é injetiva no suporte, $H(T)=H(X)$; portanto, a informação mútua verdadeira não precisa diminuir durante o treinamento. Se $X$ é contínua e $T=f(X)$ determinístico, a distribuição conjunta costuma estar numa variedade de dimensão menor, e a informação mútua na formulação contínua padrão pode ser infinita.

Para obter uma quantidade finita e variável, o analista acrescenta ruído, quantização ou agrupamento em intervalos. Mas isso define a MI de um **modelo particular com ruído ou quantização**, não uma “informação na camada” abstrata.

Saxe e coautores mostraram que a fase de compressão observada depende das funções de ativação e do estimador. Goldfeld e coautores esclareceram que estimativas anteriores por agrupamento podiam acompanhar o agrupamento geométrico de representações da mesma classe sem estimar a MI literal verdadeira de uma camada determinística.

![](assets/information-theory-for-ml/en/module-09/M9_info_plane_EN.png)

A conclusão correta não é que planos de informação sejam proibidos, mas que há níveis distintos de afirmação: **IB normativo** é um problema preciso de otimização; **VIB** é uma realização variacional treinável específica; **o plano da informação de uma rede com ruído** é significativo depois que ruído e estimador são definidos; **uma trajetória IB espontânea e universal em todas as redes profundas** é hipótese empírica, não consequência da desigualdade de processamento de dados.

Este é um hábito recorrente do curso: primeiro definir as variáveis aleatórias e distribuições, depois interpretar a figura.

## 9.9. Extensão matemática: I–MMSE e adição de ruído Gaussiano

> Esta seção não é necessária para VIB ou VAEs. Ela apresenta outra ligação exata entre informação retida e qualidade de reconstrução.

A taxa-distorção pergunta quanta informação é necessária para um MSE especificado. A identidade I–MMSE faz uma pergunta local inversa:

> **Com que rapidez a informação mútua cresce quando aumentamos um pouco a SNR de uma observação Gaussiana?**

Considere $Y_\gamma=\sqrt\gamma X+N$, com $N\sim\mathcal N(0,1)$ e $\mathbb E[X^2]<\infty$. Defina

$$\operatorname{mmse}(\gamma)=\mathbb E\left[(X-\mathbb E[X\mid Y_\gamma])^2\right].$$

Para informação mútua medida em nats,

$$\boxed{\frac{d}{d\gamma}I(X;Y_\gamma)=\frac12\operatorname{mmse}(\gamma)}.$$

Para bits, o lado direito deve ser dividido adicionalmente por $\ln2$. Para todo $\Gamma$ finito,

$$I(X;Y_\Gamma)=\frac12\int_0^\Gamma\operatorname{mmse}(\gamma)\,d\gamma.$$

A afirmação é literal: a área sob a curva de erro ótimo de reconstrução é igual à informação acumulada pelo canal Gaussiano.

### O exemplo Gaussiano fecha o ciclo

Se $X\sim\mathcal N(0,\sigma^2)$, então $\operatorname{mmse}(\gamma)=\sigma^2/(1+\gamma\sigma^2)$ e $I(X;Y_\gamma)=\frac12\ln(1+\gamma\sigma^2)$. Escreva o erro de reconstrução alcançado como $D=\sigma^2/(1+\gamma\sigma^2)$. Logo, $1+\gamma\sigma^2=\sigma^2/D$ e $I(X;Y_\gamma)=\frac12\ln(\sigma^2/D)$. Em bits, isso é exatamente a função taxa-distorção Gaussiana: $R(D)=\frac12\log_2(\sigma^2/D)$.

Duas partes do módulo se encontram numa única fórmula: o erro de estimação ótimo ao longo de um canal Gaussiano reproduz a fronteira taxa-distorção de uma fonte Gaussiana.

![](assets/information-theory-for-ml/en/module-09/M9_immse_EN.png)

### Por que a integral até SNR infinita exige cuidado

Para $X$ discreta, com entropia finita, geralmente $I(X;Y_\Gamma)\to H(X)$ quando $\Gamma\to\infty$. Para uma variável $X$ absolutamente contínua e não degenerada, a informação mútua em geral cresce sem limite. Portanto, sem renormalização adicional, não se pode escrever $h(X)=\frac12\int_0^\infty\operatorname{mmse}(\gamma)\,d\gamma$. Para entrada Gaussiana padrão, a integral diverge como $\frac12\ln(1+\Gamma)$, embora a entropia diferencial seja finita. Mais uma vez, não se deve transferir a intuição discreta ao caso contínuo sem conferir a medida de referência.

### Ligação com modelos de difusão

O processo direto de adição de ruído num DDPM é

$$X_t=\sqrt{\bar\alpha_t}X_0+\sqrt{1-\bar\alpha_t}\,\varepsilon,\qquad\varepsilon\sim\mathcal N(0,I).$$

Após reescalonamento, isso é um canal Gaussiano com $\gamma_t=\bar\alpha_t/(1-\bar\alpha_t)$. Para a verdadeira distribuição com ruído, a fórmula de Tweedie fornece

$$\boxed{\mathbb E[X_0\mid X_t=x_t]=\frac{x_t+(1-\bar\alpha_t)\nabla_{x_t}\log p_t(x_t)}{\sqrt{\bar\alpha_t}}}.$$

O score exato determina a média posterior, o denoiser ótimo em MSE. Aprender o score pode ser lido como aprender uma família de reconstrutores ótimos em vários níveis de ruído.

I–MMSE, por si só, não determina a ponderação de todo objetivo de treinamento de difusão, um cronograma de ruído perceptualmente ótimo, o número de passos de amostragem ou uma equivalência entre difusão, flow matching e IB. Variational Diffusion Models conecta um limite variacional em tempo contínuo à SNR e estabelece propriedades importantes de invariância do cronograma. Essa estrutura adicional vem de um modelo probabilístico específico, não é consequência automática de I–MMSE.

## 9.11. O que levar adiante

**A perda de informação só é útil em relação a uma tarefa.** Diferenças irrelevantes para um classificador podem ser essenciais para um reconstrutor ou para outro alvo.

**A teoria de taxa-distorção fornece um limite fundamental apenas depois de especificarmos a fonte e o custo do erro:**

$$R(D)=\inf_{P_{\widehat X\mid X}:\,\mathbb E d\le D}I(X;\widehat X).$$

**O Information Bottleneck torna a distorção preditiva:**

$$d_{\mathrm{IB}}(x,t)=D_{\mathrm{KL}}\bigl(P(Y\mid x)\|P(Y\mid t)\bigr).$$

**VIB transforma termos inacessíveis de informação mútua num objetivo treinável**, usando um limite inferior para relevância e um limite superior para taxa.

**Um VAE é naturalmente interpretado nas coordenadas de taxa-distorção:** $-\operatorname{ELBO}=\text{distorção}+\text{taxa}$. Isso torna os VAEs parentes de IB, mas não o mesmo problema de otimização. O VAE não tem um $Y$ externo; sua verossimilhança de reconstrução define que informação é útil.

**Num codec real, a taxa precisa chegar a um fluxo de bits.** NLL dos latentes, regularizador KL, precisão nominal e tamanho físico do arquivo são quantidades relacionadas, porém distintas.

**Um plano da informação só tem significado depois que aleatoriedade e estimador foram definidos.** IB normativo é um teorema e um objetivo; a dinâmica IB espontânea numa rede comum é uma hipótese empírica.

Por fim, I–MMSE oferece outra leitura da informação: a capacidade acumulada de reconstruir um sinal otimamente quando a SNR aumenta. Para uma fonte Gaussiana, essa ligação retorna exatamente à função taxa-distorção e fecha o módulo.

## Fontes principais

1. C. E. Shannon, [*Coding Theorems for a Discrete Source With a Fidelity Criterion*](https://ieeexplore.ieee.org/document/5311476/).
2. N. Tishby, F. Pereira e W. Bialek, [*The Information Bottleneck Method*](https://arxiv.org/abs/physics/0004057).
3. A. Alemi et al., [*Deep Variational Information Bottleneck*](https://arxiv.org/abs/1612.00410).
4. D. P. Kingma e M. Welling, [*Auto-Encoding Variational Bayes*](https://arxiv.org/abs/1312.6114).
5. Y. Burda, R. Grosse e R. Salakhutdinov, [*Importance Weighted Autoencoders*](https://arxiv.org/abs/1509.00519).
6. C. Burgess et al., [*Understanding Disentangling in $\beta$-VAE*](https://arxiv.org/abs/1804.03599); F. Locatello et al., [*Challenging Common Assumptions in the Unsupervised Learning of Disentangled Representations*](https://arxiv.org/abs/1811.12359).
7. J. Ballé et al., [*Variational Image Compression with a Scale Hyperprior*](https://arxiv.org/abs/1802.01436); J. Townsend, T. Bird e D. Barber, [*Practical Lossless Compression with Latent Variables using Bits Back Coding*](https://arxiv.org/abs/1901.04866).
8. Y. Blau e T. Michaeli, [*Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff*](https://arxiv.org/abs/1901.07821).
9. E. Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323); J. Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978); G. Xiao et al., [*SmoothQuant*](https://arxiv.org/abs/2211.10438).
10. A. Saxe et al., [*On the Information Bottleneck Theory of Deep Learning*](https://openreview.net/forum?id=ry_WPG-A-); Z. Goldfeld et al., [*Estimating Information Flow in Deep Neural Networks*](https://arxiv.org/abs/1810.05728).
11. D. Guo, S. Shamai e S. Verdú, [*Mutual Information and Minimum Mean-Square Error in Gaussian Channels*](https://arxiv.org/abs/cs/0412108).
12. J. Ho, A. Jain e P. Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239); D. P. Kingma et al., [*Variational Diffusion Models*](https://arxiv.org/abs/2107.00630).
