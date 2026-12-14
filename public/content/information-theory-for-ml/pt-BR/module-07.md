# Módulo 7. Canais e capacidade

> **Como ler este módulo.** As seções 7.1–7.7 formam o núcleo clássico: modelo de canal, capacidade, três exemplos básicos e as duas partes do teorema de codificação de canal. Na seção 7.6, vale acompanhar ao menos a contagem central da codificação aleatória, onde fica visível o limiar $R<I(X;Y)$. A aproximação normal no final da seção 7.7 fica para uma segunda leitura. As seções 7.8–7.10 trazem a linguagem de canais de volta ao ML: rótulos ruidosos, ECOC, comunicação aprendida e LLMs.

## 7.1. Comunicação confiável em meio ao ruído

No Módulo 6, tentamos remover tudo o que era previsível de uma mensagem e representá-la da forma mais compacta possível. O novo problema aponta quase na direção oposta: a mensagem precisa atravessar um meio que inverte, apaga ou corrompe símbolos. A redundância, que acabáramos de eliminar, de repente se torna útil.

Imagine um canal binário que inverte cada bit transmitido de forma independente com probabilidade 0,1. Se enviarmos mil bits de informação sem proteção, o receptor verá em média cerca de cem erros. A defesa mais óbvia é repetir cada bit e usar votação majoritária. Ajuda, mas consome taxa rapidamente: a repetição tripla transmite apenas 1/3 de bit de informação por uso do canal e ainda não elimina os erros por completo.

O resultado de Shannon é muito mais forte. Esse canal tem capacidade

$$C=1-h_2(0.1)\approx0.531$$

bit por uso. Para qualquer taxa abaixo de $C$, é possível escolher códigos de blocos cada vez mais longos cuja probabilidade de erro tende a zero. Em primeira ordem assintótica, mil bits de informação exigem pelo menos

$$\frac{1000}{C}\approx1883$$

usos do canal, não três mil. Esse número ainda não promete um bom código curto de comprimento 1883 — comprimentos finitos exigem análise própria. Mas já desfaz a escolha ingênua entre “taxa” e “confiabilidade”.

> **Não é preciso pagar pelo ruído repetindo cada símbolo. Um bom código separa mensagens inteiras no espaço de sequências longas, para que o ruído típico não as confunda.**

Isso separa imediatamente duas operações:

| Operação | O que faz | Critério principal |
|---|---|---|
| **Codificação de fonte** | remove redundância estatística | comprimento médio da descrição |
| **Codificação de canal** | adiciona redundância estruturada | probabilidade de erro para uma dada taxa |

A palavra-chave é **estruturada**. Acrescentar bits aleatórios não ajuda. Os símbolos adicionais precisam manter as palavras-código distinguíveis diante das distorções características do canal.

Esse é o conteúdo do teorema de codificação de canal: um canal dado tem um limiar $C$. Abaixo dele, comunicação confiável é assintoticamente alcançável; acima dele, nenhum código consegue fazer o erro desaparecer. A segunda parte é tão importante quanto a primeira: capacidade não é propriedade de um algoritmo específico de codificação, mas um limite do modelo probabilístico do canal sob as restrições declaradas.

Para ML, isso não é apenas uma analogia decorativa. Erros de anotadores, camadas latentes ruidosas, sinais quantizados, transmissão sem fio de características aprendidas e representações de classes codificadas realmente definem canais quando entrada, saída e lei de transição são especificadas. A linguagem de canais também é útil para LLMs, mas será preciso separar um modelo preciso de uma metáfora.

![](assets/information-theory-for-ml/en/module-07/M7_source_channel_EN.png)

## 7.2. Canal discreto sem memória e código de blocos

Para falar de um limite de confiabilidade, primeiro precisamos definir a tarefa completa. Ela tem três partes: canal, livro de códigos e decodificador.

### Canal discreto sem memória

Um **canal discreto sem memória** (DMC) consiste em um alfabeto finito de entrada $\mathcal X$; um alfabeto finito de saída $\mathcal Y$; e uma lei de transição

$$W(y\mid x)=\Pr(Y=y\mid X=x).$$

Para $n$ usos do canal, a distribuição condicional se fatoriza:

$$W^n(y^n\mid x^n)=\prod_{i=1}^nW(y_i\mid x_i).$$

“Sem memória” descreve o ruído **condicionado à sequência de entrada**. Não exige que os próprios símbolos de entrada sejam independentes. Um código útil costuma ser altamente estruturado entre coordenadas; essa dependência é justamente a fonte de sua proteção.

### Dois canais básicos

Um **canal binário simétrico** (BSC) com probabilidade de inversão $\varepsilon$ tem matriz de transição

$$W_{BSC}=\begin{pmatrix}1-\varepsilon&\varepsilon\\varepsilon&1-\varepsilon\end{pmatrix}.$$

Cada bit transmitido é invertido de forma independente com probabilidade $\varepsilon$. O receptor vê 0 ou 1, mas não sabe onde ocorreu um erro.

Um **canal binário de apagamento** (BEC), com probabilidade de apagamento $\varepsilon$, tem alfabeto de saída $\{0,1,?\}$:

$$W_{BEC}=\begin{pmatrix}1-\varepsilon&0&\varepsilon\\0&1-\varepsilon&\varepsilon\end{pmatrix}.$$

O receptor não sabe o valor do bit apagado, mas sabe em que posição ocorreu o apagamento. Em breve veremos o valor dessa informação lateral.

![](assets/information-theory-for-ml/en/module-07/M7_bsc_bec_EN.png)

### Código de blocos

Suponha que o emissor escolha uma entre $M$ mensagens equiprováveis, $J\sim\operatorname{Unif}\{1,\ldots,M\}$. Um código de comprimento $n$ consiste num codificador $f_n:\{1,\ldots,M\}\to\mathcal X^n$ e num decodificador $g_n:\mathcal Y^n\to\{1,\ldots,M\}$. O codificador envia $X^n=f_n(J)$; o canal produz $Y^n$; e o decodificador retorna $\widehat J=g_n(Y^n)$.

A probabilidade média de erro de bloco é

$$P_e^{(n)}=\Pr(\widehat J\ne J).$$

Às vezes também é preciso controlar a pior mensagem:

$$P_{e,\max}^{(n)}=\max_j\Pr(\widehat J\ne j\mid J=j).$$

O erro máximo é pelo menos tão grande quanto o erro médio e impõe uma exigência mais forte. Para um DMC comum, os dois critérios levam à mesma capacidade; passar ao erro máximo exige uma etapa extra de expurgo que remove as palavras-código piores.

A taxa do código

$$R_n=\frac1n\log_2M$$

é medida em **bits de informação por uso do canal**. Se $M=2^{nR}$, o código distingue $2^{nR}$ mensagens e transmite $nR$ bits de escolha em $n$ usos.

Uma taxa $R$ é alcançável se existe uma sequência de códigos tal que $\liminf_{n\to\infty}R_n\ge R$ e $P_e^{(n)}\to0$. A capacidade é definida operacionalmente como

$$C=\sup\{R:R\text{ é alcançável}\}.$$

Até aqui definimos a quantidade que queremos, mas não como calculá-la. A próxima fórmula conecta essa definição de engenharia à informação mútua do Módulo 5.

Também é essencial lembrar as unidades: bits por uso do canal não são bits por segundo. A vazão física depende ainda de quantos usos independentes, ou efetivamente independentes, do canal estão disponíveis por segundo.

## 7.3. Capacidade de um canal discreto

Para um DMC finito sem restrição adicional de entrada, o teorema de Shannon dá

$$\boxed{C=\max_{P_X}I(X;Y)}.$$

A distribuição de entrada $P_X$ e a lei de transição $W(y\mid x)$ induzem a distribuição conjunta $P_{XY}(x,y)=P_X(x)W(y\mid x)$. Para $P_X$ fixo, a informação mútua pergunta:

> Em média, quanta informação sobre a entrada aleatória permanece numa saída ao usar o canal dessa maneira?

A capacidade faz uma segunda pergunta:

> Qual distribuição de entrada usa melhor o canal?

A distinção passa facilmente despercebida porque ambas as quantidades têm unidades de bits por uso. Mas $I(X;Y)$ é um ponto de operação sob uma escolha de $P_X$, enquanto $C$ é o ótimo entre todos os pontos admissíveis.

O teorema tem duas partes:

- **Alcançabilidade:** para todo $R<C$, existem códigos com $P_e^{(n)}\to0$.
- **Conversa:** se $R>C$, o erro não pode tender a zero. Para um DMC, a conversa forte diz que $P_e^{(n)}\to1$.

A informação mútua ganha assim significado operacional. Não é apenas uma medida de dependência entre $X$ e $Y$: depois de otimizada a entrada, torna-se a maior taxa de comunicação confiável.

### Interpretar a otimização em relação a $P_X$

Suponha que uma matriz de confusão de anotador seja tratada como canal do rótulo limpo $Y$ ao rótulo observado $\widetilde Y$. Num conjunto real, a distribuição de classes é fixa, então $I(Y;\widetilde Y)$ mede a informação preservada naquelas frequências de classe. Já $\max_{P_Y}I(Y;\widetilde Y)$ descreve o melhor uso possível da mesma matriz de transição. Um número diz respeito ao conjunto de dados; o outro, ao canal como objeto matemático.

### Algumas consequências

Para um DMC finito,

$$0\le C\le\min\{\log_2|\mathcal X|,\log_2|\mathcal Y|\}.$$

A capacidade é zero se, e somente se, todas as linhas da matriz de transição são idênticas: $W(\cdot\mid x)=W(\cdot\mid x')$ para todo $x,x'$. Nesse caso, a saída tem a mesma distribuição para cada entrada e não consegue distinguir mensagens.

Se os símbolos de entrada têm custos diferentes, a capacidade passa a ser

$$C(\Gamma)=\max_{P_X:\,\mathbb E[c(X)]\le\Gamma}I(X;Y).$$

Esta linha é especialmente importante para canais contínuos. Sem restrição de potência ou amplitude, seria possível separar os sinais cada vez mais e obter taxas ilimitadas. A restrição de recursos faz parte da definição do problema, não é um detalhe acrescentado depois da fórmula.

## 7.4. BSC, BEC e canal Z

Três canais binários mostram por que “ruído” sozinho não basta. Importa não só quantas vezes os símbolos são danificados, mas também que estrutura do erro o receptor observa.

### Canal binário simétrico

Seja $X\sim\operatorname{Bernoulli}(1/2)$. Num BSC, a saída também é uniforme e a entropia condicional é $h_2(\varepsilon)$. Portanto,

$$I(X;Y)=H(Y)-H(Y\mid X)=1-h_2(\varepsilon).$$

A simetria do canal torna ótima a entrada uniforme:

$$\boxed{C_{BSC}=1-h_2(\varepsilon)}.$$

Para $\varepsilon=0.1$, $C_{BSC}\approx0.5310$ bit por uso.

É suficiente considerar $0\le\varepsilon\le1/2$. Se $\varepsilon>1/2$, o receptor pode inverter toda saída e obter um BSC equivalente com probabilidade de cruzamento $1-\varepsilon$. No extremo $\varepsilon=1$, o canal volta a transmitir um bit sem perda: mapeia deterministicamente 0 em 1 e 1 em 0.

### Canal binário de apagamento

Seja $X\sim\operatorname{Bernoulli}(p)$. Quando o símbolo não é apagado, a entrada é conhecida exatamente; quando é apagado, toda a incerteza original permanece. Portanto,

$$H(X\mid Y)=\varepsilon H(X),\qquad I(X;Y)=(1-\varepsilon)H(X).$$

O máximo é atingido em $p=1/2$:

$$\boxed{C_{BEC}=1-\varepsilon}.$$

Para $\varepsilon=0.1$, temos 0,9 bit por uso — bem mais que o BSC com o mesmo valor numérico. A questão não é que apagamento seja intrinsecamente “mais fraco”. O BEC informa ao decodificador onde ocorreu o dano; no BSC, o decodificador primeiro precisa inferir se houve erro.

### Canal Z assimétrico

Considere agora

$$W=\begin{pmatrix}1&0\\alpha&1-\alpha\end{pmatrix}.$$

O símbolo 0 passa sem erro, enquanto 1 muda para 0 com probabilidade $\alpha$. Se $p=\Pr(X=1)$, então

$$I(p)=h_2((1-\alpha)p)-p\,h_2(\alpha).$$

Para $\alpha=0.25$, o máximo é atingido aproximadamente em $p^*\approx0.4278$, com $C\approx0.5582$ bit por uso. Entrada uniforme dá um pouco menos: $I(1/2)\approx0.5488$.

A diferença numérica é modesta, mas o princípio importa: o símbolo vulnerável deve ser usado com menor frequência. Por isso, a fórmula da capacidade otimiza sobre $P_X$, em vez de supor silenciosamente uma entrada uniforme.

Para uma matriz de canal geral e finita, o ótimo pode ser encontrado pelo algoritmo de Blahut–Arimoto; há uma implementação no exercício computacional.

![](assets/information-theory-for-ml/en/module-07/M7_capacity_curves_EN.png)

## 7.5. Canal gaussiano e restrição de potência

Um alfabeto discreto já limita quantos sinais podem ser distinguidos. Um canal real não tem esse teto embutido, então sua restrição de recursos precisa ser declarada explicitamente.

Considere o canal AWGN em tempo discreto

$$Y=X+Z,\qquad Z\sim\mathcal N(0,N),$$

em que o ruído é independente da entrada e a potência média do sinal satisfaz $\mathbb E[X^2]\le P$. A capacidade por uso de canal real é

$$\boxed{C_{AWGN}=\frac12\log_2\left(1+\frac PN\right)}$$

bit por uso. A entrada ótima é gaussiana, $X\sim\mathcal N(0,P)$.

O mecanismo da fórmula é direto. Como $Y=X+Z$, $I(X;Y)=h(Y)-h(Z)$. A entropia do ruído é fixa. Sob variância $P+N$, a entropia da saída é maximizada por uma gaussiana; uma entrada gaussiana torna a saída gaussiana e atinge o limite.

Para um canal de tempo contínuo com largura de banda $B$ Hz, potência média do sinal $S$ e potência total de ruído $N$ nessa banda, a fórmula de Shannon–Hartley é

$$\boxed{C_{bps}=B\log_2\left(1+\frac SN\right)}$$

bit/s. A primeira fórmula está em bits por uso de canal real; a segunda, em bits por segundo. O logaritmo compartilhado não torna as unidades intercambiáveis.

### O que a curva diz

Se a relação sinal-ruído (SNR) é $\rho=P/N$, então, em baixa SNR ($\rho\ll1$), $C\approx\rho/(2\ln2)$; em alta SNR ($\rho\gg1$), $C\approx\tfrac12\log_2\rho$.

Em baixa SNR, potência adicional aumenta a taxa quase linearmente. Em alta SNR, os ganhos tornam-se logarítmicos. O ganho exato ao dobrar a SNR é

$$C(2\rho)-C(\rho)=\frac12\log_2\frac{1+2\rho}{1+\rho}.$$

Ele fica abaixo de 0,5 bit por uso e só se aproxima de 0,5 em alta SNR. Portanto, “dobrar a potência compra meio bit” é uma boa aproximação em alta SNR, não uma identidade para toda a curva.

A fórmula é um limite para um modelo idealizado. Um sistema real acrescenta desvanecimento, interferência, constelações finitas, restrições de hardware, latência, sobrecarga de protocolo e comprimento de bloco finito. Dizer que se opera “perto do limite de Shannon” fica incompleto sem especificar qual modelo e qual critério de erro definem esse limite.

![](assets/information-theory-for-ml/en/module-07/M7_shannon_hartley_EN.png)

## 7.6. Por que a codificação aleatória alcança $R<I(X;Y)$

Chegamos à parte mais surpreendente do teorema. Para provar que existe um bom código, Shannon não começou com uma construção explícita engenhosa. Sorteou aleatoriamente o livro de códigos inteiro e limitou o erro médio.

Às vezes, um objeto aleatório é mais fácil de analisar que o melhor objeto concreto. Se o erro médio sobre uma família de livros aleatórios tende a zero, pelo menos um livro determinístico tem desempenho tão bom quanto a média.

A contagem inteira pode ser vista numa linha. Um livro de códigos contém cerca de $2^{nR}$ palavras-código. Para uma palavra errada fixa, a chance de parecer plausível junto à saída recebida é da ordem de $2^{-nI(X;Y)}$. O risco total de falso pareamento é, portanto,

$$2^{nR}\cdot2^{-nI(X;Y)}=2^{-n(I(X;Y)-R)}.$$

Se $R<I(X;Y)$, a quantidade de concorrentes cresce mais devagar do que a probabilidade de falso pareamento decai. Esse equilíbrio é o limiar.

Agora apresentamos o argumento com precisão. Fixe uma distribuição de entrada $P_X$ e uma taxa $R<I(X;Y)$. Seja $P_Y$ a distribuição de saída induzida por $P_X$ e pelo canal.

### Etapa 1. Livro de códigos aleatório

Para cada mensagem $j\in\{1,\ldots,M\}$, com $M\approx2^{nR}$, gere independentemente uma palavra-código $X^n(j)\sim P_X^n$.

### Etapa 2. Densidade de informação

Para um par entrada-saída, defina a **densidade de informação**

$$\imath(x;y)=\log_2\frac{W(y\mid x)}{P_Y(y)}.$$

Sua média sob a distribuição conjunta é informação mútua: $\mathbb E_{P_XW}[\imath(X;Y)]=I(X;Y)$. Para um canal sem memória, $\imath(x^n;y^n)=\sum_{i=1}^n\imath(x_i;y_i)$. A lei dos grandes números dá, para o par verdadeiro,

$$\frac1n\imath(X^n(J);Y^n)\xrightarrow{P}I(X;Y).$$

### Etapa 3. Decodificador por limiar

O decodificador procura a única mensagem $j$ tal que

$$\imath(X^n(j);Y^n)\ge n(I(X;Y)-\delta).$$

O erro pode ocorrer por duas causas:

1. o par verdadeiro não alcança o limiar; sua probabilidade tende a zero pela lei dos grandes números;
2. alguma palavra-código errada cruza o limiar.

Para $j'\ne J$, $X^n(j')$ é independente de $Y^n$. Sob o produto $P_X^nP_Y^n$, $\mathbb E[2^{\imath(X^n;Y^n)}]=1$. A desigualdade de Markov dá

$$\Pr[\imath(X^n;Y^n)\ge n(I-\delta)]\le2^{-n(I-\delta)}.$$

Há cerca de $2^{nR}$ palavras erradas, então o limite da união resulta em

$$\Pr(\text{falso pareamento})\le2^{nR}2^{-n(I-\delta)}=2^{-n(I-R-\delta)}.$$

Escolha $\delta>0$ de modo que $R<I(X;Y)-\delta$. Os dois termos de erro então desaparecem. Como isso vale para qualquer $P_X$ fixo, otimizar $P_X$ prova a alcançabilidade de toda taxa abaixo de $C=\max_{P_X}I(X;Y)$.

![](assets/information-theory-for-ml/en/module-07/M7_joint_typical_EN.png)

### O que o argumento demonstrou

Primeiro, prova a existência de um código determinístico: erro médio pequeno no ensemble implica que alguma realização é boa. Mais fortemente, quando o erro médio do ensemble desaparece, a fração de livros com erro substancialmente maior também desaparece, sob um limiar adequado. Livros bons não são agulhas isoladas no ensemble assintótico.

Segundo, explica **por que** aparece a informação mútua: ela controla o expoente com que uma palavra-código não relacionada pode parecer compatível com a saída.

Mas uma prova de existência ainda não é um codec conveniente. Um livro aleatório contém cerca de $2^{nR}$ palavras, é caro para armazenar e exige decodificação por força bruta exponencial. Famílias práticas — códigos LDPC, turbo e polares — fornecem estrutura e decodificadores eficientes. O teorema mostrou primeiro que havia algo a encontrar; a teoria da codificação aprendeu depois a encontrá-lo de forma construtiva.

## 7.7. Conversa e blocos finitos

A alcançabilidade pergunta o que é possível abaixo de $C$. A conversa limita todo código possível: acima de $C$, confiabilidade não pode ser recuperada por codificador ou decodificador mais engenhoso.

### Uma conversa curta pela desigualdade de Fano

Seja $J$ uniforme entre $M$ mensagens, com taxa $R=(1/n)\log_2M$. A desigualdade de Fano dá

$$H(J\mid Y^n)\le1+P_e^{(n)}\log_2M.$$

Além disso,

$$\begin{aligned}\log_2M&=I(J;Y^n)+H(J\mid Y^n)\\&\le I(X^n;Y^n)+1+P_e^{(n)}\log_2M\\&\le nC+1+P_e^{(n)}\log_2M.\end{aligned}$$

A última linha usa a ausência de memória: $I(X^n;Y^n)\le\sum_{i=1}^nI(X_i;Y_i)\le nC$. Portanto,

$$\boxed{P_e^{(n)}\ge1-\frac CR-\frac1{nR}}.$$

Quando $R>C$, o lado direito permanece positivo para $n$ grande, então o erro não tende a zero. Esta é a **conversa fraca**.

Para um DMC, a **conversa forte** vai além: numa taxa fixa $R>C$, $P_e^{(n)}\to1$. Acima da capacidade, o canal não entra apenas num regime “um pouco pior”. Com o aumento do comprimento do bloco, perde quase completamente a capacidade de distinguir mensagens de forma confiável naquela taxa.

### Por que $R<C$ ainda não é uma resposta de engenharia

Capacidade é um resultado assintótico de primeira ordem. Um sistema real especifica a tripla $(n,R,\epsilon)$, onde $n$ é o comprimento do bloco, $R$ a taxa e $\epsilon$ a probabilidade de erro desejada. Num bloco curto, uma taxa abaixo de $C$ ainda pode ter erro alto. Há um problema de engenharia substancial entre “possível assintoticamente” e “funciona num orçamento de latência de 10 ms”.

### Aprofundamento matemático: aproximação normal

Para muitos canais regulares, a taxa máxima em comprimento de bloco $n$ e erro desejado $\epsilon$ é aproximadamente

$$R^*(n,\epsilon)\approx C-\sqrt{\frac Vn}\,Q^{-1}(\epsilon)+O\!\left(\frac{\log n}{n}\right),$$

onde $V$ é a **dispersão do canal** e $Q^{-1}$ é a função inversa da cauda gaussiana.

A capacidade define o centro; $V$ captura flutuações da densidade de informação e, portanto, o custo de um bloco curto. Quanto maior a confiabilidade exigida e menor $n$, mais a taxa operacional precisa recuar em relação a $C$.

![](assets/information-theory-for-ml/en/module-07/M7_finite_blocklength_EN.png)

## 7.8. Rótulos ruidosos como canal

Podemos levar a mesma estrutura de um enlace de comunicação para um conjunto de dados. Seja $Y$ o rótulo limpo e $\widetilde Y$ o rótulo registrado após a ação de um anotador ou de um pipeline automatizado de corrupção. Sob ruído condicionado à classe, a transição é descrita por

$$T_{ij}=\Pr(\widetilde Y=j\mid Y=i).$$

Este é literalmente um canal probabilístico $Y\longrightarrow\widetilde Y$. Se as características $X$ influenciam o rótulo observado apenas por meio do rótulo limpo, então $X\longrightarrow Y\longrightarrow\widetilde Y$ é uma cadeia de Markov, e o processamento de dados fornece

$$I(X;\widetilde Y)\le I(X;Y).$$

Um rótulo ruidoso não pode preservar mais informação sobre a entrada do que um rótulo limpo. A quantidade perdida, porém, depende da matriz de transição completa e da distribuição das classes, não apenas de uma taxa de erro.

### Ruído simétrico em $K$ classes

Suponha que o rótulo continue correto com probabilidade $1-\eta$ e, quando há erro, seja substituído uniformemente por uma das outras $K-1$ classes:

$$\Pr(\widetilde Y=j\mid Y=i)=\begin{cases}1-\eta,&j=i,\\eta/(K-1),&j\ne i.\end{cases}$$

Para $Y$ uniforme, a saída também é uniforme, logo

$$\boxed{I(Y;\widetilde Y)=\log_2K-h_2(\eta)-\eta\log_2(K-1)}.$$

Este canal é fracamente simétrico; portanto, a entrada uniforme atinge a capacidade, dada pela mesma expressão.

Para $K=10$ e $\eta=0.2$, $I(Y;\widetilde Y)\approx1.9660$ bits, dos $\log_2 10\approx3.3219$ bits originais.

O ponto mais interessante não é $\eta=1$, mas $\eta=(K-1)/K$. Nesse ponto, cada linha fica uniforme e toda a informação desaparece. Para $\eta=1$, a acurácia do anotador é zero, mas o rótulo registrado ainda transmite um fato confiável: a classe verdadeira é diferente dele. Assim,

$$I(Y;\widetilde Y)=\log_2\frac{K}{K-1}>0.$$

Para $K=10$, restam cerca de 0,152 bit. É um exemplo claro de por que **acurácia e informação mútua respondem a perguntas diferentes**: um sinal sistematicamente errado ainda pode ser totalmente ou parcialmente invertível.

### Onde a matriz de ruído deixa de bastar

Erros reais de anotação costumam depender do exemplo $X$, do anotador, da ambiguidade e do pipeline de filtragem. Uma única matriz condicional à classe $T$ não representa todos esses mecanismos.

Quando $T$ é conhecida, ela pode ser usada para correção direta ou inversa da perda. Mas inverter uma matriz mal condicionada amplifica ruído estatístico, e uma estimativa $\widehat T$ contribui com seus próprios erros. Perda de informação no canal, identificabilidade da matriz de transição e estabilidade numérica da correção são três problemas separados.

![](assets/information-theory-for-ml/en/module-07/M7_label_noise_EN.png)

## 7.9. Codificação de canal dentro do ML: ECOC e DeepJSCC

Nesta seção, “código” deixou de ser apenas analogia. Nas duas construções, codificador, canal e decodificador fazem parte do próprio algoritmo.

### Códigos de saída com correção de erro

Em **códigos de saída com correção de erro** (ECOC), cada uma das $K$ classes recebe uma palavra-código $c_k\in\{-1,+1\}^m$. Cada coluna da matriz de códigos define uma tarefa binária; o aprendiz treina $m$ classificadores binários. Suas saídas formam uma palavra prevista $\widehat c(x)$, e a predição escolhe a palavra-código de classe mais próxima.

Se a distância de Hamming mínima entre palavras-código é $d_{min}$, um decodificador ideal por palavra mais próxima corrige até

$$\left\lfloor\frac{d_{min}-1}{2}\right\rfloor$$

erros de bit. A geometria é exatamente a da codificação de canal: as bolas de erro em torno de classes diferentes não podem se sobrepor.

Na classificação, porém, o “canal de erro” raramente é um BSC independente. Classificadores binários compartilham dados, seus erros são correlacionados, colunas têm dificuldades distintas e a probabilidade de erro depende de $x$. Um $d_{min}$ grande fornece uma margem geométrica útil, mas não uma garantia estatística completa.

![](assets/information-theory-for-ml/en/module-07/M7_ecoc_EN.png)

### Codificação conjunta de fonte e canal aprendida

Um sistema digital clássico costuma separar três etapas: compressão da fonte; proteção contra erros; e mapeamento dos símbolos codificados num sinal físico.

Na **codificação conjunta de fonte e canal** (JSCC), o mapeamento completo é otimizado ao mesmo tempo para uma medida de distorção e um modelo de canal. Em DeepJSCC, um codificador neural, uma camada de canal diferenciável e um decodificador neural formam

$$x\xrightarrow{f_\theta}z\xrightarrow{W}\widetilde z\xrightarrow{g_\phi}\widehat x.$$

Os parâmetros minimizam perda de reconstrução ou da tarefa. Nos experimentos originais com imagens, DeepJSCC superou as referências escolhidas baseadas em separação em vários regimes de baixa SNR e baixa largura de banda, e sua qualidade se degradou suavemente sob incompatibilidade de SNR, em vez de apresentar um penhasco digital acentuado.

Isso não derruba o teorema de separação fonte-canal. Sob modelos estacionários padrão, blocos assintoticamente longos e critérios compatíveis, a codificação separada pode ser ótima. Se há $\kappa$ usos do canal disponíveis por símbolo da fonte, a condição de distorção é $R(D)<\kappa C$; escrever $R(D)<C$ supõe $\kappa=1$ e unidades compatíveis. DeepJSCC é atraente precisamente quando o problema prático se afasta desse cenário assintótico ideal: blocos curtos, latência limitada, possível incompatibilidade do modelo de canal e qualidade medida por distorção contínua, em vez de recuperação exata de bits.

## 7.10. Um LLM como canal: modelo preciso e limites da analogia

A palavra “canal” também surge naturalmente em torno de modelos de linguagem. A ideia útil não é rejeitar a analogia, mas começar por uma versão matematicamente exata.

### Um canal do prompt à resposta

Fixe os pesos do modelo, as regras de construção de contexto e o algoritmo de geração. Seja $X$ um prompt aleatório e $Y$ a resposta gerada. Então $q_\theta(y\mid x)$ é uma distribuição condicional de saída e, portanto, define um canal estocástico de $X$ para $Y$. Sob uma distribuição fixa de prompts, podemos calcular $I(X;Y)$.

Com decodificação determinística, o canal simplesmente se torna uma função determinística. Com amostragem por temperatura, top-p ou outro procedimento aleatório, essas regras fazem parte da lei de transição.

Para falar em **capacidade**, precisamos acrescentar uma tarefa operacional de codificação. Por exemplo: um emissor escolhe uma mensagem $J$, codifica-a como prompt admissível $x(J)$ de até $L$ tokens, o modelo gera uma resposta e um decodificador tenta recuperar $J$. Só depois de especificar o conjunto de prompts, custo, unidade de uso do canal e critério de erro é que “taxa máxima” se torna uma quantidade precisa.

Esse experimento pode ser definido. Mas mede a capacidade de um protocolo específico de prompt–modelo–resposta, não um número universal associado à arquitetura Transformer fora de uma tarefa.

![](assets/information-theory-for-ml/en/module-07/M7_llm_channel_EN.png)

### Comprimento do contexto como recurso

Uma janela de contexto de $L$ tokens é um recurso real: limita o volume de entrada e o custo computacional. Mas a quantidade de tokens não determina diretamente quantos bits são transmitidos com confiabilidade.

Para transformar o comprimento da janela numa quantidade de canal, seria preciso especificar a distribuição e o conjunto admissível de prompts; custo de tokens ou sequências diferentes; distribuição de transição das respostas; codificador e decodificador de mensagens; critério de erro; e o papel do conhecimento já armazenado nos parâmetros do modelo.

Sem esses elementos, o comprimento do contexto continua sendo o tamanho de um recurso, não uma capacidade de Shannon.

O estudo *Lost in the Middle* mostrou que a qualidade de recuperação pode depender bastante da posição das evidências relevantes: nas tarefas estudadas, os modelos frequentemente usaram o início e o fim de um contexto longo melhor do que o meio. É uma propriedade empírica importante de modelos e protocolos específicos. Não decorre automaticamente da DPI nem de uma “capacidade da janela” abstrata; o mecanismo depende da arquitetura, codificação posicional, treinamento e desenho da tarefa.

RAG altera o protocolo antes de o modelo receber a entrada: um recuperador seleciona um conjunto pequeno de evidências, em vez de inserir um corpus inteiro no prompt. O ganho prático pode ser descrito como economia de orçamento de contexto e menor concorrência de trechos irrelevantes. Não é necessário chamá-lo de aumento automático de capacidade; a afirmação mais precisa já é suficientemente forte.

### O que medem os pesos de atenção

Uma linha de pesos de atenção $\alpha_{i,\cdot}$ soma 1 e, portanto, se parece com uma distribuição de probabilidade. Mas são coeficientes de mistura sobre valores, não uma lei de transição de um token de entrada para uma mensagem de saída. A saída da camada também depende dos vetores de valor, de várias cabeças, do fluxo residual e de não linearidades posteriores.

A entropia $H(\alpha_{i,\cdot})$ tem significado local claro: descreve a concentração do roteamento entre as chaves. Entropia baixa significa que a massa se concentra em poucas posições; entropia alta significa que se distribui mais amplamente. Sozinha, não é quantidade de bits transmitidos, influência causal nem importância de um token para a resposta final.

### Cadeia de pensamento

A cadeia de pensamento (CoT) aumenta a quantidade de tokens gerados, o volume de estado intermediário representado externamente e a computação em tempo de inferência. Isso pode melhorar o desempenho em tarefas difíceis. A metáfora de canal — “o modelo recebe mais usos sequenciais de um meio externo de rascunho” — pode ser uma intuição de pesquisa útil. Ainda não é um teorema de que CoT aumenta a capacidade de Shannon do modelo. O Módulo 13 voltará a esse limite em detalhe.

## 7.11. Formalizando um canal num sistema de ML

A linguagem de canais é mais útil quando nos obriga a especificar o experimento do que quando produz uma metáfora chamativa. Antes de calcular IM ou capacidade, vale preencher uma especificação curta:

| Elemento | Pergunta |
|---|---|
| Entrada | Qual variável aleatória é transmitida? |
| Saída | O que o receptor ou o próximo modelo observa? |
| Lei de transição | Onde entra a aleatoriedade e como se define $W(y\mid x)$? |
| Restrição | O que é limitado: potência, comprimento, tokens, bits ou latência? |
| Código e decodificador | Como as mensagens são mapeadas para entradas e recuperadas? |
| Critério | Erro de bloco, MSE, acurácia top-1 ou utilidade semântica? |
| Regime | $n$ fixo ou assintótica? $P_X$ observado ou maximizado? |

Compare dois cenários:

| Sistema | O que está precisamente definido | Que pergunta se pode fazer |
|---|---|---|
| Rótulos ruidosos | $Y$, $\widetilde Y$ e matriz de transição $T$ | IM real $I(Y;\widetilde Y)$; capacidade da matriz após otimizar frequências de classe |
| LLM com amostragem fixa | prompt $X$, resposta $Y$, lei $q_\theta(y\mid x)$ | $I(X;Y)$ sob uma distribuição de prompts; capacidade somente após especificar tarefa de codificação e custo |

Vale levar duas distinções adiante:

$$\boxed{\text{capacidade}\ne\text{IM numa distribuição de entrada fixa}\ne\text{tamanho do tensor ou da janela}}$$

e
$$\boxed{\text{teorema de canal}\ne\text{resultado empírico}\ne\text{analogia arquitetural}}.$$

Isso não proíbe analogias. É assim que elas se tornam produtivas: primeiro identifique qual parte da construção é um canal genuíno; depois marque claramente onde começa a heurística.

## 7.13. Conclusão

No Módulo 6, um modelo probabilístico se tornou uma conta em bits. No Módulo 7, a informação mútua adquiriu um segundo significado operacional: depois de otimizada a entrada, fornece a taxa limite de comunicação confiável em meio ao ruído.

$$\boxed{C=\max_{P_X}I(X;Y)}.$$

Uma construção completa envolve essa fórmula curta:

- o canal especifica a lei de transição e uma restrição de recursos;
- o livro de códigos mapeia mensagens em sequências longas e bem separadas;
- abaixo de $C$, a codificação aleatória prova que existem códigos com erro tendendo a zero;
- acima de $C$, a conversa proíbe comunicação confiável para todo código;
- para $n$ finito, capacidade não basta: importam erro-alvo e dispersão do canal.

A principal mudança conceitual é que o ruído deixa de ser um defeito local a ser corrigido símbolo por símbolo. O código atua na geometria do bloco inteiro. Usos individuais do canal continuam errando, mas a mensagem completa pode permanecer distinguível de forma confiável.

Para ML, essa ideia tem dois níveis. Em rótulos ruidosos, ECOC e DeepJSCC, o canal faz parte de um modelo ou algoritmo preciso. Em discussões de contexto, atenção e CoT, a linguagem de canais costuma ser uma analogia disciplinada. Nos dois casos, a mesma pergunta ajuda: **conseguimos escrever explicitamente entrada, saída, lei de transição, restrição de recursos e tarefa de decodificação?**

Isso conclui o núcleo clássico de Shannon. Codificação de fontes remove redundância previsível; codificação de canal acrescenta redundância projetada para resistir ao ruído; informação mútua conecta os dois lados a limites exatos.

O Módulo 8 passa da descrição de fontes e canais à pergunta normativa: que distribuição devemos escolher quando só conhecemos restrições? A resposta será o princípio da máxima entropia.

## Fontes primárias e leituras complementares

1. C. E. Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), 1948.
2. T. Cover e J. Thomas, *Elements of Information Theory*, 2.ª ed., 2006, capítulos 7–9.
3. Y. Polyanskiy e Y. Wu, *Information Theory: From Coding to Learning*, 2025, capítulos sobre codificação de canais e blocos finitos.
4. Y. Polyanskiy, H. V. Poor e S. Verdú, [*Channel Coding Rate in the Finite Blocklength Regime*](https://people.lids.mit.edu/yp/homepage/data/finite_block.pdf), 2010.
5. R. Blahut, [*Computation of Channel Capacity and Rate-Distortion Functions*](https://doi.org/10.1109/TIT.1972.1054855), 1972; S. Arimoto, [*An Algorithm for Computing the Capacity of Arbitrary Discrete Memoryless Channels*](https://doi.org/10.1109/TIT.1972.1054753), 1972.
6. G. Patrini et al., [*Making Deep Neural Networks Robust to Label Noise: A Loss Correction Approach*](https://openaccess.thecvf.com/content_cvpr_2017/papers/Patrini_Making_Deep_Neural_CVPR_2017_paper.pdf), 2017.
7. T. Dietterich e G. Bakiri, [*Solving Multiclass Learning Problems via Error-Correcting Output Codes*](https://arxiv.org/abs/cs/9501101), 1995.
8. E. Bourtsoulatze, D. B. Kurka e D. Gündüz, [*Deep Joint Source-Channel Coding for Wireless Image Transmission*](https://arxiv.org/abs/1809.01733), 2019.
9. N. F. Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://aclanthology.org/2024.tacl-1.9/), 2024.
10. S. Jain e B. C. Wallace, [*Attention is not Explanation*](https://arxiv.org/abs/1902.10186), 2019; S. Wiegreffe e Y. Pinter, [*Attention is not not Explanation*](https://arxiv.org/abs/1908.04626), 2019.

