# Módulo 10. Teoria da Informação Algorítmica: descrições mais curtas, MDL e previsão universal

> **Como ler este módulo.** As seções 10.1–10.8 formam o percurso principal. Primeiro passamos do número médio de bits exigido por uma fonte ao comprimento de descrição de um objeto específico; depois conectamos essa ideia à entropia de Shannon, previsão universal, MDL e similaridade baseada em compressão. As seções 10.9–10.10 são discussões opcionais, para uma segunda leitura, sobre AIXI e o princípio de Landauer.

## 10.1. De uma distribuição a um objeto específico

Considere três arquivos do mesmo tamanho: um milhão de bits cada.

- O primeiro contém apenas zeros.
- O segundo contém os primeiros um milhão de dígitos binários de $\pi$.
- O terceiro foi obtido de uma fonte física de aleatoriedade.

Como sequências de bits armazenadas, têm o mesmo comprimento. Como descrições, são radicalmente diferentes. O primeiro precisa apenas de uma instrução como “imprima um milhão de zeros”. O segundo precisa de um algoritmo para calcular $\pi$ e da quantidade de dígitos solicitada. O terceiro provavelmente não admite uma descrição muito mais curta que o próprio arquivo.

Isso suscita uma pergunta que não começa por uma fonte probabilística:

> **Quantos bits são necessários para reproduzir este objeto específico?**

A teoria da informação algorítmica (AIT) responde procurando a **descrição efetiva** mais curta: um programa que imprime o objeto e termina.

Ela não substitui a teoria de Shannon; muda o nível de análise.

- A entropia começa com uma distribuição e pergunta qual é o custo médio de codificação entre mensagens possíveis.
- A complexidade algorítmica começa com uma sequência específica e pergunta qual é sua explicação executável mais curta.

![](assets/information-theory-for-ml/en/module-10/M10_big_picture_EN.png)

A distinção é útil em várias situações de ML.

**Seleção de modelos.** Um modelo maior pode reduzir mais a perda dos dados, mas o próprio modelo também precisa ser contabilizado. Isso leva à descrição MDL como “modelo mais dados condicionados ao modelo”.

**Análise de representações.** Alta acurácia de uma sonda não informa quão facilmente uma propriedade pode ser extraída. Um código prequential também cobra pelo número de exemplos e bits preditivos necessários para aprender a regra de extração.

**Similaridade entre objetos.** Se, depois de receber $x$, o receptor precisa apenas de um complemento curto para reconstruir $y$, os objetos compartilham estrutura algorítmica. Uma versão computável dessa ideia leva à NCD.

**Previsão universal.** Dar maior peso prévio a explicações computáveis mais curtas produz um preditor idealizado que compete com todos os modelos computáveis de uma vez.

Também precisamos estabelecer desde já o limite da ideia. Uma descrição curta pode revelar regularidade, mas não mede significado, verdade, utilidade ou beleza. Um programa muito curto pode imprimir uma sequência sem sentido e demorar um tempo astronômico para executá-la. AIT mede **complexidade descritiva**, não toda propriedade interessante de um objeto.

## 10.2. Complexidade de Kolmogorov e linguagem de descrição

### O programa mais curto

Uma descrição só faz sentido em relação a uma linguagem que o decodificador possa executar. Fixe uma máquina prefixal universal $U$. Seus programas que terminam são organizados de modo que nenhum programa válido seja prefixo de outro. Isso torna univocamente decodificável um fluxo de bits de programa e permite que comprimentos de programas se comportem como comprimentos de códigos prefixais.

A **complexidade prefixal de Kolmogorov** de uma sequência $x$ é

$$\boxed{K_U(x)=\min_{p:\,U(p)=x}|p|}.$$

É o comprimento do programa autodelimitado mais curto que imprime $x$ e termina. O subscrito $U$ costuma ser omitido, mas a máquina continua fazendo parte da definição. A pergunta é sempre: com que concisão se descreve o objeto **na linguagem universal escolhida**?

### Uma descrição literal autodelimitada

Para a complexidade simples $C(x)$, um programa pode conter a própria sequência mais uma instrução fixa para imprimir os bits restantes. Assim, $C(x)\le|x|+O(1)$. Um programa prefixal precisa informar ao decodificador onde termina a descrição do comprimento e começa a sequência. Uma construção padrão dá

$$\boxed{K(x)\le|x|+K(|x|)+O(1)}.$$

Para $n=|x|$, o custo $K(n)$ cresce apenas logaritmicamente; para $n$ suficientemente grande, por exemplo,

$$K(n)\le\log_2n+2\log_2\log_2n+O(1).$$

A sobrecarga é pequena diante de uma sequência longa, mas conceitualmente essencial: a autodelimitação é o que torna pesos da forma $2^{-|p|}$ compatíveis com uma soma de probabilidades.

### Teorema da invariância

Uma objeção imediata é que a mesma ideia custa quantidades diferentes de bits em Python, C e numa linguagem de máquina de Turing. A complexidade não mede apenas sintaxe?

Sejam $U$ e $V$ duas máquinas prefixais universais ótimas. Existe uma constante $c_{U,V}$, independente de $x$, tal que

$$\boxed{|K_U(x)-K_V(x)|\le c_{U,V}}.$$

O mecanismo é simples. A máquina $U$ pode conter um interpretador fixo para $V$ e anexar a ele qualquer programa de $V$. O custo do interpretador é pago uma vez e não cresce com o objeto.

### Complexidade condicional

Uma pergunta mais útil para objetos relacionados é: quanto mais é necessário informar sobre $x$ quando $y$ já está disponível? A complexidade prefixal condicional é

$$\boxed{K(x\mid y)=\min_{p:\,U(p,y)=x}|p|}.$$

É o comprimento da menor **descrição adicional** de $x$ quando $y$ está disponível como informação lateral.

Se $x$ e $y$ forem duas versões de um repositório, $K(x\mid y)$ pode ser próximo do tamanho de um patch compacto, mesmo que cada repositório seja grande. Essa ideia mais tarde se tornará uma medida algorítmica de similaridade.

### O que $K(x)$ mede

Sequências de mesmo comprimento podem ocupar pontos muito diferentes na escala de complexidade descritiva:

- um milhão de zeros pode ser especificado por uma contagem de repetições;
- uma sequência periódica, por um padrão e uma contagem de repetições;
- os primeiros $n$ dígitos de $\pi$, por um algoritmo e o valor de $n$;
- uma sequência típica de bits justos independentes exige uma descrição quase literal.

![](assets/information-theory-for-ml/en/module-10/M10_complexity_spectrum_EN.png)

É preciso separar comprimento do programa e tempo de execução. Um programa curto pode demorar muito para calcular sua saída. Inversamente, um arquivo grande de pesos pode produzir saídas rapidamente. Complexidade de Kolmogorov mede comprimento da descrição, não custo computacional.

Há outra surpresa útil. Um fluxo pseudoaleatório gerado por um programa curto e uma semente curta tem uma descrição algorítmica concisa, ainda que gzip não consiga comprimi-lo. Um compressor prático procura uma família restrita de regularidades; $K(x)$ minimiza sobre **todos os programas**.

## 10.3. Incompressibilidade, incomputabilidade e compressores reais

### Por que a maioria das sequências não pode ser muito comprimida

Considere as $2^n$ sequências binárias de comprimento $n$. Há menos de $2^{n-c}$ programas menores que $n-c$. Cada programa que termina imprime no máximo uma sequência. Logo,

$$\#\{x\in\{0,1\}^n:K(x)<n-c\}<2^{n-c}.$$

A fração de sequências que podem ser comprimidas em pelo menos $c$ bits é menor que $\boxed{2^{-c}}$.

![](assets/information-theory-for-ml/en/module-10/M10_compressible_fraction_EN.png)

Por exemplo, menos de aproximadamente uma em um milhão de sequências de qualquer comprimento fixo pode ser comprimida em pelo menos vinte bits. Objetos estruturados ocupam uma parte minúscula do espaço de todas as sequências possíveis.

Essa é uma afirmação de contagem sobre descrições. Não diz que toda sequência incompressível parecerá aleatória a uma pessoa nem informa algo sobre valor semântico.

### Por que o custo ideal não pode ser calculado

Suponha que um algoritmo pudesse calcular $K(x)$ exatamente. Dado um número $m$, poderíamos enumerar sequências e encontrar a primeira $x_m$ que satisfizesse $K(x_m)>m$. Mas o programa “receba $m$, encontre a primeira sequência assim e imprima-a” tem comprimento $K(m)+O(1)=O(\log m)$, muito menor que $m$ para $m$ grande. Teríamos produzido uma descrição curta de um objeto construído para não ter descrição curta. Contradição.

Portanto, $\boxed{K(x)\text{ é incomputável}.}$ Ainda assim, é semicomputável por cima. Podemos intercalar a execução de mais e mais programas e reduzir nosso limite superior atual sempre que um programa mais curto para $x$ terminar. O que não podemos saber é se o candidato atual já é o mais curto: um programa ainda menor pode terminar depois de um tempo desconhecido.

A incomputabilidade não é um problema de desempenho que um processador mais rápido resolverá. Faz parte do próprio objeto definido.

### O que gzip, zstd e LZMA oferecem

Suponha que um compressor produza $C(x)$ e que um descompressor sem perdas fixo reconstrua $x$. Então o programa “execute este descompressor sobre $C(x)$” fornece

$$\boxed{K(x)\le|C(x)|+c_C},$$

em que $c_C$ paga pelo descompressor, formato e convenção de entrada. Um compressor real fornece, portanto, um **limite superior computável** para $K(x)$, sem uma garantia conhecida de aproximação ao valor ideal.

Uma compressão ruim pode ter várias explicações: o objeto é realmente quase incompressível em sentido algorítmico; sua regularidade está fora da classe de modelos do compressor; o arquivo é pequeno demais e os cabeçalhos dominam; ou o formato e o pré-processamento ocultam estrutura útil.

> **Um compressor é uma teoria executável de regularidade. Seu comprimento de código informa quais padrões aquela teoria específica consegue explorar.**

### Nota matemática: aleatoriedade de uma sequência infinita

Para uma sequência infinita, um prefixo longo incompressível não basta. Aleatoriedade de Martin-Löf exige que a sequência passe em todo teste estatístico efetivo de medida zero. O teorema de Levin–Schnorr liga essa definição à complexidade prefixal: uma sequência binária $\omega$ é aleatória de Martin-Löf se, e somente se, existe uma constante $c$ tal que $K(\omega_{1:n})\ge n-c$ para todo $n$. Trabalharemos sobretudo com objetos finitos, mas esse resultado mostra por que aleatoriedade algorítmica não é sinônimo de “um arquivador não encontrou repetições”.

## 10.4. A ponte para a entropia de Shannon

Shannon e Kolmogorov começam de lados opostos. Shannon fixa uma distribuição $P$ e procura o comprimento médio do código. Kolmogorov fixa um objeto $x$ e procura a descrição executável mais curta. Para uma fonte computável, porém, as duas contas coincidem em média.

Seja $P$ uma distribuição computável sobre sequências finitas e seja $K(P)$ o comprimento de um programa que calcula suas probabilidades com a precisão necessária. Então

$$\boxed{H_2(P)\le\mathbb E_{X\sim P}[K(X)]\le H_2(P)+K(P)+O(1)}.$$

![](assets/information-theory-for-ml/en/module-10/M10_shannon_bridge_EN.png)

### O limite inferior

Escolha um programa prefixal mais curto para cada $x$. Esses programas formam um código prefixal. O comprimento esperado de qualquer código prefixal é pelo menos a entropia da fonte, portanto $H_2(P)\le\mathbb E_P K(X)$.

### O limite superior

Podemos transmitir duas coisas: um programa que descreva a distribuição $P$ e um código de $x$ com comprimento aproximado de $-\log_2P(x)$ bits. Assim, $K(x)\le K(P)-\log_2P(x)+O(1)$. A média transforma o segundo termo em entropia.

Para um bloco i.i.d. $X_{1:n}$, uma forma mais explícita é

$$H_2(X_{1:n})\le\mathbb E K(X_{1:n})\le H_2(X_{1:n})+K(P)+K(n)+O(1).$$

Se a fonte for fixa e $H_2(X_{1:n})=nH_2(X)$, então $\frac1n\mathbb E K(X_{1:n})\to H_2(X)$. O custo de especificar a fonte e o comprimento do bloco é distribuído por cada vez mais símbolos e desaparece por símbolo.

Essa é a ponte precisa:

> **Entropia é a complexidade algorítmica média típica de mensagens longas vindas de uma fonte computável conhecida; $K(x)$ permite discutir um objeto quando nenhuma fonte foi fixada previamente.**

A ponte não apaga a distinção. Um único arquivo não determina uma distribuição verdadeira única, e um programa curto que reproduz perfeitamente o conjunto de treino talvez não preveja bem dados novos. A generalização depende de que parte da descrição se transfere para além do objeto observado.

## 10.5. Probabilidade algorítmica e previsão universal

### Programas como hipóteses

A propriedade prefixal permite um experimento conceitual: lance uma moeda justa e leia os bits como um programa. Um programa de comprimento $|p|$ recebe peso $2^{-|p|}$. Pela desigualdade de Kraft, o peso total dos programas que terminam é no máximo um. Programas curtos recebem peso prévio maior, mas os longos não são excluídos.

Para programas que imprimem uma sequência finita $x$ e terminam, defina a probabilidade algorítmica

$$m_U(x)=\sum_{p:\,U(p)=x}2^{-|p|}.$$

Vários programas podem imprimir a mesma sequência, então seus pesos são somados. O teorema de codificação liga essa soma à complexidade prefixal:

$$\boxed{-\log_2m_U(x)=K_U(x)+O(1)},\qquad m_U(x)\asymp2^{-K_U(x)}.$$

O programa mais curto determina a escala exponencial principal; os demais programas acrescentam massa de probabilidade.

### Prevendo uma continuação

Para previsão sequencial, é mais simples usar uma máquina monotônica universal que lê um fluxo infinito de bits aleatórios justos. Defina $M(x)$ como a probabilidade de que sua saída comece pelo prefixo $x$. Equivalentemente, somam-se os pesos dos prefixos mínimos de entrada que já bastam para produzir $x$:

$$\boxed{M(x)=\sum_{p:\,p\text{ mínimo e }U(p)\sqsupseteq x}2^{-|p|}}.$$

Aqui, $U(p)\sqsupseteq x$ significa que a saída começa por $x$; a minimalidade impede que cada extensão do mesmo prefixo suficiente seja contada de novo.

![](assets/information-theory-for-ml/en/module-10/M10_solomonoff_EN.png)

É uma semimedida, não uma medida de probabilidade comum: parte da massa de entrada pode corresponder a programas que param depois de $x$ ou não produzem outro símbolo, portanto $M(x)\ge M(x0)+M(x1)$. As razões $M(xa)/M(x)$ dão pesos condicionais para continuações; quando necessário, normaliza-se a massa de saída numa distribuição para o próximo símbolo.

Vale nomear uma distinção técnica. A probabilidade de saída finita $m_U(x)$ está ligada à complexidade prefixal $K_U(x).$ A semimedida sequencial $M(x)$ é definida naturalmente por uma máquina monotônica e uma complexidade monotônica. O lema informal “probabilidade é aproximadamente $2^{-K}$” comunica a ideia comum, mas teoremas formais devem manter separados os modelos de máquina.

### Dominância universal

Seja $\mu$ uma fonte probabilística computável. A semimedida universal contém um programa que calcula $\mu$, o que implica

$$\boxed{M(x)\ge2^{-K(\mu)-O(1)}\mu(x)}$$

para todo prefixo finito $x$. Tomando logaritmos negativos,

$$-\log_2M(x)\le-\log_2\mu(x)+K(\mu)+O(1).$$

Isso deve ser lido como um custo de codificação:

> **O preditor universal paga por não conhecer uma fonte computável apenas uma vez — pelo comprimento de sua descrição — em vez de pagar uma penalidade linear à medida que os dados se acumulam.**

Nas previsões condicionais sequenciais, a razão de verossimilhanças se decompõe ao longo do tempo. Em esperança, a lacuna KL condicional acumulada entre o preditor verdadeiro $\mu$ e um preditor de Solomonoff normalizado é limitada, em ordem de grandeza, por $K(\mu)$ bits. Consequentemente, para toda fonte computável fixa, a perda logarítmica excedente média por passo tende a zero.

Essa é uma das ideias mais fortes do módulo. Navalha de Occam e média Bayesiana de modelos tornam-se uma única construção: explicações computáveis curtas recebem mais massa inicial, e as observações redistribuem essa massa entre elas.

### Por que isso não é um algoritmo prático

Calcular exatamente $M(x)$ exigiria saber quais programas acabarão imprimindo o prefixo solicitado. Isso volta a encontrar o problema da parada. A semimedida universal é semicomputável por baixo, mas não computável como função ordinária.

Seus pesos prévios também dependem da máquina universal escolhida. O teorema da invariância controla essa dependência por uma constante aditiva na complexidade, mas, para dados curtos e decisões sensíveis à prior, essa constante pode importar.

A indução de Solomonoff, portanto, não é uma arquitetura esperando implementação. É um limite normativo: como seria a previsão Bayesiana sobre todas as explicações computáveis, com preferência algorítmica por programas curtos.

## 10.6. MDL em aprendizado de máquina

A incomputabilidade de $K(x)$ não invalida a ideia da descrição curta. Ela altera a tarefa de engenharia: em vez de uma linguagem ideal indisponível, **projetamos um código concreto** e comparamos modelos dentro dele.

O princípio da **Descrição Mínima (MDL)** diz:

> **Prefira o modelo que produz a descrição completa mais curta dos dados.**

### Código de duas partes: modelo e resíduo

Para uma hipótese $h$ e dados $D$, a descrição mais simples é

$$\boxed{L(D,h)=L(h)+L(D\mid h)}.$$

O primeiro termo paga pelo modelo. O segundo paga pelo que ainda precisa ser transmitido depois que o modelo é conhecido.

Suponha que o modelo A custe 100 bits e codifique os dados em 1200 bits. O modelo B custa 300 bits, mas reduz o código dos dados a 850 bits. Considerando apenas o ajuste, B economiza 350 bits; depois de pagar o modelo, ainda vence: $L_A=1300$, $L_B=1150$.

Se um modelo probabilístico atribui probabilidade $p_h(D)$ e é usado um codificador de entropia correspondente, então $L(D\mid h)\approx-\log_2p_h(D)$. MDL transforma a troca entre ajuste e complexidade em contas numa unidade comum, em vez de deixá-la como metáfora.

### Códigos, priors e regularização

Para uma classe discreta de modelos, uma prior $\pi(h)$ induz comprimentos prefixais $L(h)=-\log_2\pi(h)$. Minimizar $-\log p_h(D)-\log\pi(h)$ coincide então com seleção MAP, a menos da base do logaritmo.

Parâmetros contínuos exigem mais cuidado. Uma densidade prévia depende das coordenadas e da medida de base, e não se pode transmitir um número real exato com um número finito de bits. É preciso especificar precisão paramétrica, integrar os parâmetros num código de uma parte ou usar outra construção de codificação universal.

Isso dá à regularização uma interpretação precisa, porém limitada. Uma prior Gaussiana numa parametrização Euclidiana fixa produz uma penalidade MAP quadrática. É uma conexão útil, não uma prova de que todo uso de decaimento de pesos seja o comprimento canônico da descrição de uma rede neural. O código precisa ser especificado, não presumido.

### Codificação prequential

Não é necessário transmitir o modelo num arquivo separado. Remetente e destinatário podem concordar no mesmo algoritmo de aprendizado e codificar rótulos em blocos:

1. os primeiros rótulos são enviados com um código-base simples;
2. ambos treinam com os exemplos já transmitidos;
3. o próximo bloco é codificado usando as probabilidades preditivas do modelo;
4. depois que o bloco chega, o modelo é retreinado e o processo se repete.

O comprimento total é a soma das perdas logarítmicas sequenciais:

$$\boxed{L_{\mathrm{preq}}=L(y_{1:n_0})+\sum_j-\log_2q_{\theta(D_{<j})}(y_{B_j}\mid x_{B_j})}.$$

![](assets/information-theory-for-ml/en/module-10/M10_mdl_prequential_EN.png)

Esse código mede não apenas o desempenho final, mas também a **velocidade de aprendizado**. Duas representações podem permitir que o mesmo classificador alcance a mesma acurácia final. Se uma exigir cem exemplos e outra mil, a primeira gera uma mensagem prequential mais curta.

Essa é a motivação por trás de sondas MDL. A pergunta “um classificador poderoso consegue extrair esta propriedade?” vira “quantos bits são necessários para transmitir os rótulos usando esta representação e um protocolo de aprendizado fixo?”. Voita e Titov estudam códigos online e variacionais como estimativas práticas desse custo.

### O que um resultado MDL significa

MDL não elimina escolhas de modelagem; torna-as explícitas. Uma comparação depende do código da classe de modelos, precisão dos parâmetros, algoritmo de aprendizado, ordem dos dados e limites dos blocos num código prequential, além dos custos de metadados e protocolo incluídos.

Isso não torna o resultado arbitrário. Se o código e o protocolo forem fixados **antes** da comparação, o comprimento da mensagem é uma quantidade exata e reproduzível para aquela configuração. A conclusão apropriada não é “este modelo é objetivamente mais simples em todos os sentidos”, mas “sob o código especificado, ele oferece uma descrição completa mais curta destes dados”.

## 10.7. Similaridade por compressão conjunta

Se $x$ e $y$ compartilham estrutura, conhecer um deve encurtar a descrição do outro. A complexidade condicional transforma essa ideia numa distância.

A distância de informação normalizada ideal (NID) é

$$\operatorname{NID}(x,y)=\frac{\max\{K(x\mid y),K(y\mid x)\}}{\max\{K(x),K(y)\}},$$

a menos das pequenas correções padrão nas descrições condicionais e na normalização. Ela é pequena quando um objeto pode ser reconstruído concisamente a partir do outro e próxima de um quando compartilham pouca estrutura algorítmica.

Como $K$ é incomputável, aplicações práticas substituem comprimentos de código de uma compressora específica $C$:

$$\boxed{\operatorname{NCD}_C(x,y)=\frac{C(xy)-\min\{C(x),C(y)\}}{\max\{C(x),C(y)\}}}.$$

![](assets/information-theory-for-ml/en/module-10/M10_ncd_EN.png)

Por exemplo, se $C(x)=1000$, $C(y)=900$ e $C(xy)=1300$ bytes, então $\operatorname{NCD}_C(x,y)=(1300-900)/1000=0.4$. Depois de pagar pelo objeto menor, a mensagem conjunta precisa de um complemento relativamente modesto.

Compressores reais podem ser sensíveis à ordem de concatenação; por isso, implementações frequentemente comparam $C(xy)$ e $C(yx)$ e usam o mínimo ou a média. Cabeçalhos e imperfeições do compressor também podem levar uma NCD medida ligeiramente para fora do intervalo ideal $[0,1]$.

### O que a NCD realmente enxerga

A NCD não exige um espaço de atributos projetado manualmente. Se a compressora detectar um dicionário compartilhado, fragmentos repetidos, sintaxe semelhante ou outra regularidade reutilizável, o código conjunto fica menor. O princípio já foi aplicado a textos, genomas, música e outras sequências.

Uma NCD computável herda o viés indutivo da compressora: um codificador de dicionário para texto e um codec de imagem expõem padrões diferentes; arquivos curtos são sensíveis a cabeçalhos; formato e pré-processamento mudam o resultado; a ordem de concatenação pode introduzir assimetria; e NCD computável não herda automaticamente todas as propriedades de universalidade da NID incomputável.

NCD é, portanto, uma linha de base sem atributos projetados e uma ferramenta exploratória útil, mas ainda precisa de validação para a tarefa e comparação com alternativas significativas.

## 10.8. LLMs e previsão universal

Um LLM e um preditor de Solomonoff pertencem ao mesmo mapa conceitual: ambos atribuem probabilidades a continuações de sequências. Ocupam pontos muito diferentes nesse mapa.

![](assets/information-theory-for-ml/en/module-10/M10_llm_compare_EN.png)

### O núcleo comum exato

Para pesos, tokenizador e contexto fixos, um modelo de linguagem define uma distribuição computável $q_\theta(x_t\mid x_{<t})$. Alimentar essas probabilidades a um codificador aritmético ou de intervalo produz um compressor reversível. Portanto,

$$\boxed{\text{previsão probabilística}+\text{codificação de entropia}=\text{compressão sem perdas}}$$

é uma afirmação operacional exata. *Language Modeling Is Compression* demonstra que grandes modelos preditivos podem de fato ser avaliados como compressores em várias modalidades; como discutido no M6, um arquivo independente também precisa pagar pelo modelo e protocolo.

### A conexão conceitual

A indução de Solomonoff faz a média de todas as explicações computáveis, ponderando-as pelo comprimento do programa. Um LLM implementa uma única distribuição finita grande, aprendida de dados finitos por um procedimento de otimização específico.

Mesmo assim, seus parâmetros podem armazenar muitas regularidades, e o contexto pode selecionar entre elas sem alterar os pesos. Em configurações generativas específicas, o aprendizado em contexto pode ser derivado como inferência Bayesiana implícita sobre uma tarefa latente. Xie e colegas demonstram esse mecanismo para uma mistura estruturada de modelos de Markov ocultos.

Uma interpretação útil é que o contexto funciona como dados e a previsão do modelo como uma distribuição preditiva posterior aproximada. O alcance do teorema, contudo, é determinado pela estrutura da distribuição de pré-treinamento e da família de tarefas.

### Onde termina a correspondência

Um LLM padrão tem arquitetura finita e quantidade finita de parâmetros; é treinado num conjunto de dados finito; usa tokenizador específico e contexto limitado; não soma sobre todas as semimedidas computáveis; não herda garantias de dominância universal; e pode estar mal calibrado e errar com confiança sob mudança de distribuição.

A formulação mais precisa é:

> **Um LLM é um preditor sequencial computável e um compressor potencial. A indução de Solomonoff é uma referência universal incomputável para discutir amplitude da prior e adaptação, não uma descrição equivalente de um LLM específico.**

Esse limite não torna a comparação inútil. Ele identifica o núcleo comum exato — probabilidades condicionais e codificação de entropia — e o separa das propriedades que um modelo finito aprendido não recebe automaticamente.

Boa compressão de uma representação de dados escolhida é evidência de boa modelagem probabilística dessa representação. Sozinha, não certifica compreensão, verdade factual ou um modelo causal do mundo.

## 10.9. Aprofundamento matemático: AIXI

Um preditor responde “o que acontecerá em seguida?”. Um agente também precisa decidir **o que fazer**.

AIXI combina (1) uma mistura Bayesiana universal sobre semimedidas cronológicas de ambientes semicomputáveis por baixo, uma classe que inclui ambientes computáveis; e (2) planejamento sequencial que maximiza recompensa esperada. Esquematicamente, após o histórico $h_{<t}$, o agente seleciona

$$a_t\in\arg\max_a\mathbb E_\xi\left[\sum_{k=t}^{\infty}\gamma_kr_k\middle|h_{<t},a_t=a\right],$$

em que $\xi$ é uma mistura universal de ambientes e $\gamma_k$ especifica horizonte ou desconto.

### O que a construção oferece

AIXI separa com clareza três perguntas fáceis de confundir num agente prático: quais mundos são considerados possíveis; como as previsões são atualizadas após observações; e como previsões se tornam ações por meio de uma função de recompensa.

Assim, é um projeto normativo útil para aprendizado por reforço Bayesiano universal. Mostra como a probabilidade algorítmica poderia entrar não só na previsão, mas também na tomada de decisão.

### Por que não é um limite superior de inteligência

AIXI é incomputável. Seu comportamento também depende da máquina universal escolhida, classe de ambientes, especificação da recompensa e horizonte de planejamento. Não há um teorema de invariância de AIXI garantindo que todas as priors universais razoáveis levem a agentes praticamente equivalentes.

Algumas propriedades clássicas de otimalidade são mais fracas do que seus nomes informais sugerem. Na classe de todos os ambientes computáveis, qualquer política pode ser Pareto-ótima num sentido excessivamente amplo; auto-otimização só está disponível em classes de ambiente que admitem políticas auto-otimizadoras. Leike e Hutter mostram que uma escolha infeliz da máquina universal pode alterar drasticamente o comportamento do agente.

AIXI deve ser lido como uma **decomposição matemática idealizada de um agente universal**, não como algoritmo prático nem como máximo de inteligência independente da máquina.

## 10.10. Ponte física opcional: princípio de Landauer

Comprimento de descrição algorítmica e energia física usada por um cálculo são quantidades diferentes. A conexão termodinâmica passa por operações logicamente irreversíveis.

Considere uma memória simétrica de um bit, igualmente provável de conter 0 ou 1 antes do apagamento. Uma operação `erase` mapeia ambas as entradas para o zero padrão: $0\mapsto0$, $1\mapsto0$. Não é possível recuperar a entrada a partir da saída; portanto, a operação é logicamente irreversível. No limite isotérmico quase estático à temperatura $T$, o calor médio mínimo transferido ao ambiente por esse apagamento é

$$\boxed{Q_{\min}=k_BT\ln2}.$$

A $T\approx300\,\mathrm K$, $Q_{\min}\approx2.87\times10^{-21}\,\mathrm J$.

![](assets/information-theory-for-ml/en/module-10/M10_landauer_EN.png)

Landauer vinculou esse limite especificamente à irreversibilidade lógica. Bérut e colegas implementaram uma memória de um bit com uma partícula coloidal e observaram o calor dissipado médio se aproximar do limite de Landauer em protocolos de apagamento lentos.

É fácil aplicar a fórmula longe demais. Não se pode estimar a energia de um token de LLM multiplicando $k_BT\ln2$ pelo número de FLOPs. Antes seria preciso identificar quais estados físicos codificam bits lógicos; onde a informação é apagada irreversivelmente; os custos de memória e comunicação; perdas por vazamento, clock e controle; e a distância até o regime reversível quase estático.

Uma computação logicamente reversível não precisa pagar o custo de Landauer a cada passo lógico. Um sistema físico com velocidade finita ainda paga pelo controle de ruído, sincronização, comunicação e imperfeições dos dispositivos.

É útil manter separadas quatro contas: $K(x)$, comprimento do programa; complexidade computacional, em tempo e memória; limite de Landauer, custo termodinâmico mínimo de um apagamento especificado; e energia do acelerador, propriedade de determinado hardware e carga de trabalho.

## 10.12. O que reter

A teoria da informação algorítmica muda a pergunta inicial. Em vez de “quantos bits esta fonte exige em média?”, pergunta:

> **Qual é a descrição efetiva mais curta deste objeto?**

A quantidade central é a complexidade prefixal de Kolmogorov, $K(x)$: o comprimento do menor programa autodelimitado para $x$.

Uma linha de raciocínio decorre dela:

1. **A maioria das sequências longas é incompressível.** Simplesmente não há programas curtos suficientes para descrever uma fração substancial de todas as sequências.
2. **A complexidade ideal é incomputável.** Compressores reais fornecem limites superiores executáveis e expõem suas próprias famílias de regularidades.
3. **Shannon e Kolmogorov concordam em média.** Para uma fonte computável, a esperança de $K$ corresponde à conta de entropia mais o custo de descrever a fonte.
4. **Probabilidade algorítmica transforma concisão em peso prévio.** Uma mistura universal paga uma vez pela descrição de uma fonte computável e depois compete com ela em perda logarítmica sequencial.
5. **MDL torna a ideia operacional.** Um código “modelo mais dados condicionados ao modelo” compara ajuste, complexidade e velocidade de aprendizagem em bits.
6. **Compressão conjunta induz similaridade.** NCD é útil quando a compressora escolhida consegue revelar estrutura compartilhada.
7. **Um LLM está no mesmo mapa de previsão e compressão, mas não é indução de Solomonoff.** O núcleo exato comum é probabilidade condicional mais codificação de entropia; garantias universais não são transferidas automaticamente.

O hábito de engenharia essencial é:

> **Sempre que um objeto for chamado simples ou complexo, pergunte qual linguagem de descrição, decodificador, precisão, recursos computacionais e custos estão sendo contabilizados.**

## Fontes principais

1. A. N. Kolmogorov, [*Three Approaches to the Quantitative Definition of Information*](https://www.karlin.mff.cuni.cz/~krajicek/kolmogorov65.pdf), 1965.
2. R. J. Solomonoff, [*A Formal Theory of Inductive Inference, Part I*](https://raysolomonoff.com/publications/1964pt1.pdf) e [Parte II](https://raysolomonoff.com/publications/1964pt2.pdf), 1964.
3. M. Li e P. Vitányi, [*An Introduction to Kolmogorov Complexity and Its Applications*](https://link.springer.com/book/10.1007/978-3-030-11298-1), 4ª ed., 2019.
4. J. Rissanen, [*Modeling by Shortest Data Description*](https://research.ibm.com/publications/modeling-by-shortest-data-description), 1978; P. Grünwald, [*The Minimum Description Length Principle*](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/), 2007.
5. E. Voita e I. Titov, [*Information-Theoretic Probing with Minimum Description Length*](https://arxiv.org/abs/2003.12298), 2020.
6. R. Cilibrasi e P. Vitányi, [*Clustering by Compression*](https://arxiv.org/abs/cs/0312044), 2003/2005.
7. M. Hutter, [*Universal Artificial Intelligence: Sequential Decisions Based on Algorithmic Probability*](https://www.hutter1.net/ai/uaibook.htm), 2005.
8. J. Leike e M. Hutter, [*Bad Universal Priors and Notions of Optimality*](https://arxiv.org/abs/1510.04931), 2015; [*On the Computability of AIXI*](https://arxiv.org/abs/1510.05572), 2015/2018.
9. G. Delétang et al., [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668), 2023/2024.
10. S. M. Xie et al., [*An Explanation of In-context Learning as Implicit Bayesian Inference*](https://arxiv.org/abs/2111.02080), 2021/2022.
11. R. Landauer, [*Irreversibility and Heat Generation in the Computing Process*](https://doi.org/10.1147/rd.53.0183), 1961; A. Bérut et al., [*Experimental Verification of Landauer's Principle Linking Information and Thermodynamics*](https://www.nature.com/articles/nature10872), 2012.
