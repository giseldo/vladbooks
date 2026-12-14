# Módulo 6. Codificação de fontes: da entropia a bits reais

> **Como ler este módulo.** O percurso principal abrange as seções 6.1–6.8: de modelos probabilísticos e desigualdade de Kraft à codificação aritmética, AEP, taxa de entropia e métricas de modelos de linguagem. A seção 6.9 aprofunda matematicamente predição sequencial universal. As seções 6.10–6.11 voltam à avaliação de LLMs e a um experimento de compressão reproduzível.

## 6.1. Configuração de engenharia: modelo probabilístico e codificador de entropia

Nos módulos anteriores, $-\log q(x)$ apareceu sobretudo como perda: quanto menor a probabilidade atribuída pelo modelo a uma observação, maior a penalidade. Agora leremos a mesma quantidade como comprimento de descrição.

Suponha que dois modelos avaliem o mesmo fragmento de dados $x$ e retornem as seguintes probabilidades para esse fragmento: $q_A(x)=2^{-1200}$ e $q_B(x)=2^{-1116}$. São probabilidades do fragmento inteiro, não de um único token. Num modelo autorregressivo, cada uma é produto de probabilidades condicionais por token; por isso, probabilidades de sequências longas são naturalmente minúsculas.

Convertendo probabilidades em comprimentos, $-\log_2q_A(x)=1200$ e $-\log_2q_B(x)=1116$. Portanto, a log-verossimilhança negativa do modelo $B$ é 84 bits menor. De forma equivalente, o modelo $B$ atribui ao fragmento um comprimento informacional ideal 84 bits menor. Para produzir um arquivo reversível real ainda é necessário um codificador de entropia; abaixo separaremos sua sobrecarga finita de precisão e protocolo.

O modelo e o codificador têm papéis distintos:

> **Um modelo probabilístico fornece probabilidades para o próximo símbolo. Um codificador de entropia usa essas probabilidades para construir um fluxo reversível de bits.**

Se uma fonte gera $X_{1:n}$ segundo $P$, enquanto um modelo autorregressivo define

$$q_\theta(x_{1:n})=\prod_{t=1}^nq_\theta(x_t\mid x_{<t}),$$

o comprimento informacional ideal de uma sequência específica sob o modelo é

$$\boxed{L_{\mathrm{ideal}}(x_{1:n};q_\theta)=-\log_2q_\theta(x_{1:n})=\sum_{t=1}^n-\log_2q_\theta(x_t\mid x_{<t})}.$$

Esta é a conhecida NLL por token, medida em bits. Se uma biblioteca informa NLL com logaritmos naturais, divida por $\ln2$.

Por exemplo, se o modelo atribui a três observações sucessivas as probabilidades $1/2$, $1/8$ e $1/4$, a conta ideal é $1+3+2=6$ bits. O logaritmo faz o mesmo trabalho que no Módulo 1: transforma o produto de probabilidades condicionais num custo de codificação aditivo.

### Comprimento ideal, fluxo de bits e comprimento total de descrição

Um experimento de compressão tem três comprimentos relevantes:

1. **Comprimento ideal dos dados:** $L_{\mathrm{ideal}}=-\log_2q_\theta(x)$. É o que a NLL em bits mede.
2. **Comprimento do fluxo emitido:** $L_{\mathrm{fluxo}}=L_{\mathrm{ideal}}+L_{\mathrm{sobrecarga\ do\ codificador}}$. Precisão finita de probabilidades, terminação, cabeçalhos e alinhamento aparecem aqui.
3. **Comprimento total de descrição autossuficiente:** $L_{\mathrm{total}}=L(\theta)+L(\text{tokenizador})+L(\text{codificador/protocolo})+L_{\mathrm{fluxo}}+L(\text{metadados})$. Esta é a conta relevante quando o decodificador ainda não possui o modelo e o protocolo.

Uma perda de validação mede o primeiro livro-caixa. Um codificador de faixa prático aproxima o segundo. Um arquivo independente precisa pagar o terceiro.

Outro limite será importante durante todo o módulo. Entropia limita inferiormente um comprimento **esperado** sob uma fonte especificada. Não impede que uma cadeia regular individual seja muito menor que a média. Um milhão de zeros pode custar muito pouco; o teorema afirma que nenhum método sem perdas consegue reduzir sistematicamente o comprimento médio abaixo da entropia da fonte.

## 6.2. Códigos de prefixo e desigualdade de Kraft–McMillan

Comecemos pelo código mais simples: associar uma cadeia binária a cada símbolo de um alfabeto finito $\mathcal X=\{x_1,\ldots,x_m\}$. Um código é **livre de prefixo** se nenhuma palavra-código é o início de outra. Assim, $\{0,10,110,111\}$ é livre de prefixo, mas $\{0,01,11\}$ não é: depois de ler zero, o decodificador não sabe se um símbolo terminou ou se começou a palavra `01`.

A propriedade de prefixo permite decodificação instantânea sem separadores. Essa conveniência tem um limite rígido.

**Teorema de Kraft.** Inteiros positivos $\ell_1,\ldots,\ell_m$ são os comprimentos de algum código binário de prefixo se, e somente se,

$$\boxed{\sum_{i=1}^m2^{-\ell_i}\le1}.$$

![](assets/information-theory-for-ml/en/module-06/M6_kraft_EN.png)

### Por que surge a desigualdade de Kraft

Leia a árvore binária completa como uma única unidade de recurso. Uma palavra-código de comprimento $\ell$ ocupa a fração $2^{-\ell}$ de todas as continuações binárias suficientemente longas. Palavras curtas custam caro: comprimento 1 consome imediatamente metade da árvore; comprimento 2, um quarto; comprimento 3, um oitavo.

Para $\{0,10,110,111\}$, todo o orçamento é usado:

$$\frac12+\frac14+\frac18+\frac18=1.$$

> **Tornar curto o código de um símbolo frequente exige reservar um ramo grande e empurrar outros símbolos para mais fundo na árvore.**

Por isso não é possível ter qualquer coleção arbitrária de palavras curtas. A desigualdade de Kraft não é um detalhe contábil; é a geometria de um recurso escasso.

A recíproca é construtiva: sempre que os comprimentos cabem no orçamento, podemos colocar folhas na árvore sem sobreposição. A mesma desigualdade necessária vale para a classe maior de códigos univocamente decodificáveis, como parte do teorema de Kraft–McMillan. Códigos de prefixo bastam para nós: atingem o mesmo limite de comprimento médio e são mais simples de decodificar.

## 6.3. Teorema de codificação de fontes para um único símbolo

Seja $X\sim P$, com $p_i=P(X=x_i)$, e atribua ao símbolo $x_i$ uma palavra-código de comprimento $\ell_i$. O comprimento esperado é $L=\sum_i p_i\ell_i$. Quão pequeno $L$ pode ser?

### Limite inferior para o comprimento médio

Todo código binário de prefixo satisfaz

$$\boxed{L\ge H_2(P)}.$$

A prova curta pertence ao percurso principal porque revela **exatamente de onde vem a ineficiência da codificação**. Defina

$$Z=\sum_i2^{-\ell_i}\le1,\qquad q_i=\frac{2^{-\ell_i}}Z.$$

Então $Q=(q_i)$ é a distribuição implicitamente definida pelos comprimentos de código, e

$$\begin{aligned}L-H_2(P)&=\sum_ip_i\log_2\frac{p_i}{2^{-\ell_i}}\\&=D_{\mathrm{KL},2}(P\|Q)-\log_2Z\\&\ge0.\end{aligned}$$

Em palavras,

$$\boxed{L-H_2(P)=\underbrace{D_{\mathrm{KL},2}(P\|Q)}_{\text{o código foi ajustado à fonte errada}}+\underbrace{(-\log_2Z)}_{\text{parte da árvore não foi usada}}}.$$

A prova é um livro-caixa da codificação. A lacuna tem duas causas: os comprimentos agem como se a fonte fosse $Q$, e não $P$; e o código pode deixar o orçamento de Kraft parcialmente ocioso.

A igualdade $L=H_2(P)$ exige $Q=P$ e $Z=1$, portanto $p_i=2^{-\ell_i}$. A igualdade exata para um único símbolo só é possível para distribuições **diádicas**, em que cada $-\log_2p_i$ é inteiro.

### Limite superior: código de Shannon

Os comprimentos reais ideais $-\log_2p_i$ usam exatamente o orçamento de Kraft, pois $\sum_ip_i=1$. Mas uma palavra binária não pode ter 2,37 bits. Arredondemos para cima:

$$\ell_i=\left\lceil-\log_2p_i\right\rceil.$$

Então $2^{-\ell_i}\le p_i$, portanto Kraft vale, e $\ell_i<-\log_2p_i+1$. Logo, existe um código de prefixo tal que

$$\boxed{H_2(P)\le L<H_2(P)+1}.$$

O $+1$ não é uma perda fundamental para cada símbolo. É o custo de comprimentos inteiros num código de símbolo único. Na seção 6.5, adiaremos o arredondamento até o fim de um bloco longo e dividiremos a constante entre muitos símbolos.

### Um código construído para o modelo errado

Suponha que os dados venham de $P$, mas os comprimentos sejam construídos a partir de um modelo $Q$:

$$\ell_Q(x)=\left\lceil-\log_2q(x)\right\rceil,$$

com $q(x)>0$ no suporte de $P$. Então $H_2(P,Q)\le L_Q<H_2(P,Q)+1$. Como $H_2(P,Q)=H_2(P)+D_{\mathrm{KL},2}(P\|Q)$, obtemos

$$\boxed{H_2(P)+D_{\mathrm{KL},2}(P\|Q)\le L_Q<H_2(P)+D_{\mathrm{KL},2}(P\|Q)+1}.$$

Isso torna literal o significado operacional da KL:

> **na codificação fracionária ideal, $D_{\mathrm{KL},2}(P\|Q)$ é o número esperado de bits extras pagos por usar o modelo probabilístico errado.**

Um código de prefixo para um único símbolo acrescenta menos de um bit de arredondamento inteiro.

## 6.4. Codificação de Huffman, aritmética e de faixa

Dois algoritmos clássicos resolvem o mesmo problema, mas arredondam em etapas diferentes.

> **Huffman arredonda o comprimento de cada símbolo. A codificação aritmética adia o arredondamento até a mensagem inteira estar pronta.**

### Codificação de Huffman

O algoritmo de Huffman constrói um código binário de prefixo ótimo para uma distribuição finita conhecida:

1. selecione os dois nós menos prováveis;
2. combine-os num nó cuja probabilidade seja a soma das duas;
3. repita até restar uma única raiz.

Para $P=(0.40,0.20,0.15,0.15,0.10)$, um código ótimo tem comprimentos $(1,3,3,3,3)$ e, portanto, $L=2.20$ bits/símbolo, enquanto $H_2(P)\approx2.1464$ bits/símbolo.

![](assets/information-theory-for-ml/en/module-06/M6_huffman_EN.png)

A lacuna é pequena. A granularidade inteira fica bem mais visível numa fonte binária muito enviesada, $P=(0.99,0.01)$. Todo código não vazio de prefixo com um símbolo paga um bit por símbolo, embora $H_2(P)=h_2(0.01)\approx0.0808$. Isso não é falha de Huffman nem violação do teorema de Shannon. Huffman é ótimo em sua classe; a classe de comprimentos inteiros para símbolos isolados simplesmente é grosseira demais.

### Codificação aritmética

A codificação aritmética não dá uma palavra separada a cada símbolo. Representa a sequência inteira por um subintervalo de $[0,1)$.

Sejam $p(A)=0.5$, $p(B)=0.3$ e $p(C)=0.2$; particionemos $[0,1)$ como $A:[0,0.5)$, $B:[0.5,0.8)$ e $C:[0.8,1)$. Para `ACB`, o intervalo evolui assim:

$$[0,1)\to[0,0.5)\to[0.40,0.50)\to[0.45,0.48).$$

Sua largura final é $0.03=p(A)p(C)p(B)=p(ACB)$. O comprimento informacional ideal é $-\log_2 0.03\approx5.06$ bits.

Para terminar o código, porém, precisamos de mais que um ponto dentro de $[0.45,0.48)$. Precisamos de um prefixo binário finito **cujas continuações permaneçam todas dentro do intervalo-alvo**. O número de cinco bits $0.01111_2=15/32=0.46875$ está no intervalo, mas o prefixo `01111` representa todo o intervalo diádico $[15/32,16/32)$, que ultrapassa 0.48.

O intervalo de seis bits $[29/64,30/64)=[0.453125,0.46875)$ cabe por inteiro e corresponde ao prefixo `011101`.

Esse pequeno detalhe importa: a codificação aritmética transmite uma descrição binária finita que mantém o decodificador no intervalo pretendido, não apenas um número real escolhido convenientemente.

Uma construção idealizada padrão pode escolher

$$\ell_{\mathrm{AC}}(x_{1:n})\le\left\lceil-\log_2q(x_{1:n})\right\rceil+1<-\log_2q(x_{1:n})+2.$$

O arredondamento é pago uma vez por mensagem, e não uma vez por símbolo.

### Probabilidades condicionais e modelos autorregressivos

Uma fonte fixa particiona intervalos com a mesma tabela de probabilidades em cada etapa. Um modelo de linguagem altera a tabela após cada token: $q_\theta(x_t\mid x_{<t})$. Depois de $n$ etapas, o intervalo escolhido tem largura

$$\prod_{t=1}^nq_\theta(x_t\mid x_{<t})=q_\theta(x_{1:n}),$$

e comprimento ideal

$$-\log_2q_\theta(x_{1:n})=\sum_{t=1}^n-\log_2q_\theta(x_t\mid x_{<t}).$$

Esse é todo o mecanismo por trás da correspondência entre modelagem de linguagem e compressão: o modelo atualiza probabilidades e o codificador atualiza um intervalo.

Sistemas práticos costumam usar **codificação de faixa** (`range coding`) ou **sistemas de numeração assimétrica** (ANS). A decodificação exata exige que codificador e decodificador reproduzam os mesmos:

- probabilidades quantizadas;
- tokenizador e ordem do vocabulário;
- contexto inicial, convenção de EOS e regras de reinicialização;
- aritmética finita e tratamento de fronteiras.

Assim, o fluxo emitido fica próximo do comprimento NLL, mas não há uma constante universal única para toda implementação. Precisão finita pode acumular pequena redundância; cabeçalhos e metadados também têm seu custo.

## 6.5. Sequências longas: codificação em blocos, AEP e taxa de entropia

Um código para um único símbolo é limitado por comprimentos inteiros. Um bloco longo distribui uma unidade de arredondamento entre muitos símbolos.

### Codificação de blocos sem perdas

Sejam $X_1,\ldots,X_n$ i.i.d. e tratemos o bloco inteiro $X^n$ como um super-símbolo. Então $H(X^n)=nH(X)$. Aplicando ao bloco o teorema para um único símbolo, obtemos um código de prefixo com

$$H(X^n)\le L_n<H(X^n)+1.$$

Dividindo por $n$,

$$\boxed{H(X)\le\frac{L_n}{n}<H(X)+\frac1n}.$$

Este é um código de comprimento variável e sem erros: o bloco é recuperado exatamente, enquanto a taxa esperada se aproxima da entropia.

A expressão “entropia é alcançável” agora tem significado preciso. Não criamos uma palavra de 2,37 bits para um símbolo; codificamos um bloco longo e deixamos que os comprimentos fracionários ideais se façam valer na média.

### AEP e concentração da informação por símbolo

Para uma fonte i.i.d. de alfabeto finito,

$$-\frac1n\log_2p(X^n)=\frac1n\sum_{t=1}^n-\log_2p(X_t)\xrightarrow{\mathrm{q.c.}}H_2(X).$$

Esta é a **propriedade de equipartição assintótica** (AEP, na sigla em inglês). Para uma sequência aleatória longa, o comprimento informacional da própria sequência por símbolo fica quase certamente próximo da entropia.

Defina o conjunto típico

$$A_\varepsilon^{(n)}=\left\{x^n:\left|-\frac1n\log_2p(x^n)-H_2(X)\right|<\varepsilon\right\}.$$

Para $n$ grande, ele tem três propriedades características: sua probabilidade fica arbitrariamente próxima de 1; cada sequência típica tem probabilidade da ordem de $2^{-nH_2(X)}$; e a quantidade de sequências típicas é da ordem de $2^{nH_2(X)}$.

> **Há exponencialmente muitas sequências típicas, cada uma é exponencialmente improvável e, juntas, carregam quase toda a massa de probabilidade.**

Indexar o conjunto típico dá outro resultado de codificação de fontes: um código de taxa fixa um pouco acima de $H(X)$, com probabilidade de erro tendendo a zero. Isso não é a mesma construção sem erros e de comprimento variável acima. Sequências atípicas são declaradas erros ou tratadas por um mecanismo de escape separado.

### Fontes com dependências

Para texto, a quantidade relevante não é a entropia de um token isolado, mas a nova incerteza que resta depois de conhecido o passado. Para uma fonte estacionária, a taxa natural é

$$h=\lim_{n\to\infty}\frac1nH(X_{1:n}),$$

quando o limite existe. Para uma fonte estacionária ergódica de alfabeto finito, o teorema de Shannon–McMillan–Breiman fornece

$$-\frac1n\log_2p(X_{1:n})\xrightarrow{\mathrm{q.c.}}h.$$

É $h$, e não a entropia marginal $H(X_1)$, que governa a compressão assintótica com dependências. A entropia marginal ignora o contexto e paga repetidamente pela mesma estrutura previsível.

## 6.6. Métricas de modelos de linguagem: PPL, BPC e BPB

Perplexidade, bits por caractere e bits por byte são a mesma conta de codificação dividida por unidades diferentes.

Suponha que um tokenizador converta o texto em $m$ tokens $t_{1:m}$. A NLL média por token, em bits, é

$$\widehat L_{token}=-\frac1m\sum_{i=1}^m\log_2q_\theta(t_i\mid t_{<i}).$$

Então $\operatorname{PPL}=2^{\widehat L_{token}}$.

> **Perplexidade é o comprimento médio de código com o logaritmo exponenciado.**

Um modelo que gasta 3 bits por token tem PPL $2^3=8$. No caso especial uniforme, isso se parece com oito continuações equiprováveis. Para uma distribuição geral, é melhor entender a PPL como exponencial do preço logarítmico médio, não como contagem literal de candidatos.

### Normalização por token, caractere e byte

PPL por token depende do que conta como token. Se a mesma mensagem for apenas reagrupada de seis tokens em três pares, os bits totais permanecem, mas o custo médio por nova unidade dobra.

Por exemplo, sejam $L_{total}=12$ bits. Com seis tokens, temos 2 bits/token e $\operatorname{PPL}_{token}=4$. Com três pares de tokens, são 4 bits/par e $\operatorname{PPL}_{par}=16$.

![](assets/information-theory-for-ml/en/module-06/M6_tokenization_EN.png)

Por isso, perplexidades de tokenizadores diferentes normalmente não são diretamente comparáveis. Denominadores comuns incluem

$$\operatorname{BPC}=\frac{-\log_2q_\theta(t_{1:m})}{N_{caracteres}},\qquad\operatorname{BPB}=\frac{-\log_2q_\theta(t_{1:m})}{N_{bytes}}.$$

BPB costuma ser mais fácil de reproduzir, pois bytes exigem apenas um arquivo de entrada fixo. BPC também depende de “caractere” significar byte, ponto de código Unicode ou grafema.

### Comparabilidade de métricas e o papel da tokenização

BPC e BPB não permanecem iguais quando trocamos simultaneamente tokenizador e modelo. Outro tokenizador altera comprimento da sequência, vocabulário, computação e, em geral, a própria distribuição $q_\theta$.

A afirmação mais restrita é exata: se a probabilidade da mesma sequência de bytes já está fixada e apenas reagrupamos seus fatores, os bits totais e BPB não mudam, enquanto PPL por nova unidade muda.

BPC/BPB tornam comparações mais significativas, mas não eliminam a necessidade de um protocolo. Corpus, codificação, normalização Unicode, limites entre documentos, contexto disponível e método de avaliação de sequências longas ainda precisam ser fixados.

## 6.7. Um modelo de linguagem como parte de um compressor

Agora reunimos a construção completa. Codificador e decodificador compartilham parâmetros do modelo; um tokenizador ou outra representação reversível da entrada; o procedimento de cálculo e quantização das probabilidades; um codificador de entropia; e regras de início, término e reinício do contexto.

O codificador observa o próximo símbolo, obtém $q_\theta(\cdot\mid x_{<t})$ e estreita o intervalo. Como reconstruiu o mesmo prefixo, o decodificador calcula a mesma distribuição e determina qual símbolo o fluxo de bits selecionou.

Sob esse protocolo,

$$L_{fluxo}(x_{1:n})\approx-\log_2q_\theta(x_{1:n}),$$

e, calculando a média sobre $P$,

$$\mathbb E_P[-\log_2Q_\theta(X)]=H_2(P)+D_{\mathrm{KL},2}(P\|Q_\theta).$$

Logo, uma log-loss de teste menor na mesma distribuição significa código esperado mais curto para os dados.

Há um detalhe importante de engenharia. Se a tokenização normaliza o texto de modo irreversível, o compressor recupera o texto normalizado, não os bytes originais. Um arquivo realmente sem perdas precisa de uma representação reversível ou deve codificar separadamente a informação descartada no pré-processamento.

### O experimento de Delétang et al.

Em *Language Modeling Is Compression* (ICLR 2024), modelos pré-treinados foram combinados com codificação aritmética e aplicados a fluxos de bytes de texto, imagens e áudio.

Na Tabela 1, cada conjunto de dados tem 1 GB e modelos baseados em Transformer processam blocos independentes de 2048 bytes. O Chinchilla 70B obtém as seguintes **taxas brutas de compressão** — tamanho do código comprimido dividido pelo tamanho original, sem contar os pesos do modelo:

- 8,3% em enwik9;
- 48,0% em recortes em tons de cinza do ImageNet;
- 21,0% em LibriSpeech.

![](assets/information-theory-for-ml/en/module-06/M6_llm_compression_EN.png)

O resultado é de fato impressionante: um modelo pré-treinado principalmente em texto também atribui probabilidades úteis a sequências de bytes não textuais.

O protocolo também delimita precisamente o alcance da afirmação. Ele demonstra estrutura preditiva no nível de bytes em blocos específicos de 2048 bytes. Por si só, não comprova compreensão semântica de imagens ou fala. E a taxa bruta pergunta: “quão curto fica o código dos dados se ambos os lados já possuem o modelo gratuitamente?”

O resumo do artigo apresenta números um pouco melhores — 43,4% e 16,4% — para ImageNet e LibriSpeech. Para evitar misturar protocolos de avaliação, este módulo e o diagrama usam os valores explícitos da Tabela 1, com blocos de 2048 bytes.

## 6.8. Tamanho do modelo, leis de escala e comprimento total de descrição

A perda de validação responde a uma pergunta útil:

> Quantos bits os dados exigem se o modelo já está disponível para os dois lados?

Um arquivo independente faz uma pergunta mais exigente:

> Quem paga pelo próprio modelo?

Uma descrição em duas partes tem comprimento

$$\boxed{L_{duas\ partes}(\theta,x)=L(\theta)+L(x\mid\theta)}.$$

Um modelo maior costuma reduzir o segundo termo e aumentar o primeiro. Para uma quantidade fixa de dados, um tamanho intermediário pode minimizar o total.

![](assets/information-theory-for-ml/en/module-06/M6_scaling_EN.png)

Delétang et al. contabilizam os pesos da rede neural a 2 bytes por parâmetro. Chinchilla 70B custa, assim, cerca de 140 GB antes de codificar qualquer dado. Num corpus enwik9 de 1 GB, o código dos dados tem cerca de 0,083 GB, mas o total em duas partes é aproximadamente $140+0,083$ GB, produzindo a taxa de compressão ajustada da tabela, cerca de 14008,3%.

Isso não torna inúteis os modelos grandes. Se um mesmo modelo compartilhado serve a um fluxo enorme de dados, seu custo pode ser amortizado. Significa, sim, que “é um bom preditor?” e “é um bom arquivo independente para este tamanho de conjunto?” são perguntas diferentes.

### Leis de escala e comprimento de descrição

Quando a entropia cruzada de teste cai com a escala, também cai o comprimento do código dos dados sob um modelo já compartilhado. Esta é uma leitura exata e útil de uma curva de escala.

Uma conclusão mais forte exige pressupostos adicionais. Uma lei de potência suave, por si só, não implica que $D_{\mathrm{KL}}(P\|Q_\theta)\to0$ nem garante que uma assíntota ajustada seja a “entropia verdadeira da linguagem”.

Os motivos são comuns: a família de modelos pode não conter a fonte; a otimização pode não encontrar o melhor modelo da família; uma janela de contexto finita restringe a lei condicional disponível; pré-processamento e tokenização definem outro problema; um corpus de teste não é uma distribuição universal da linguagem; e a curva empírica cobre uma faixa finita de escalas.

A identidade exata continua poderosa: $H(P,Q_\theta)=H(P)+D_{\mathrm{KL}}(P\|Q_\theta)$. Mas identificar uma assíntota empírica com $H(P)$ requer argumento separado de que a lacuna KL desaparece para a fonte e o regime de contexto especificados.

## 6.9. Aprofundamento matemático: codificação universal, log-loss sequencial e ICL

> **Opcional na primeira leitura.** Aqui, a ponte “predição = código” se estende a uma fonte desconhecida, à medida que o preditor se adapta ao longo da sequência.

No instante $t$, um preditor sequencial emite $q_t(x_t\mid x_{<t})$. Sua log-loss acumulada, em bits, é

$$L_n=-\sum_{t=1}^n\log_2q_t(x_t\mid x_{<t}).$$

Ela também é o comprimento ideal de um código sequencial. Predição on-line sob log-loss e compressão sequencial usam o mesmo livro-caixa.

### Mistura finita de modelos

Suponha que tenhamos modelos $P_1,\ldots,P_K$ com pesos a priori $w_j>0$ e $\sum_jw_j=1$. A mistura bayesiana é

$$Q(x_{1:n})=\sum_{j=1}^Kw_jP_j(x_{1:n}).$$

Para todo $j$, $Q(x_{1:n})\ge w_jP_j(x_{1:n})$, então

$$\boxed{-\log_2Q(x_{1:n})\le-\log_2P_j(x_{1:n})+\log_2\frac1{w_j}}.$$

Com priori uniforme, a mistura perde no máximo $\log_2K$ bits **na sequência inteira**, em relação ao melhor modelo da classe finita.

Esta é a ideia limpa por trás da predição universal: a incerteza sobre qual hipótese vencerá é paga por arrependimento finito. A garantia precisa depende da classe. Lempel–Ziv, CTW, misturas bayesianas e outros códigos universais têm pressupostos e taxas de redundância diferentes; não há garantia $O(\log n)$ sem pressupostos para toda fonte.

### Conexão com aprendizado em contexto e seus limites

Um prompt com demonstrações altera as distribuições condicionais subsequentes do modelo sem mudar seus pesos. Operacionalmente, isso se parece com um código sequencial adaptativo: o contexto melhora a predição, e qualquer redução da log-loss encurta o código.

A teoria fornece mecanismos mais específicos sob pressupostos explícitos. Xie et al. derivam inferência bayesiana implícita para uma distribuição de pré-treinamento dada por uma mistura de HMMs. Hahn e Goyal relacionam ICL emergente às propriedades estruturais e composicionais da distribuição de treinamento.

Esses resultados não transformam qualquer LLM num preditor bayesiano universal ótimo para todo prompt. Uma pergunta mensurável é mais modesta:

> Com que rapidez a log-loss sequencial cai quando acrescentamos contexto relevante e em relação a qual classe de comparação medimos o arrependimento?

## 6.10. Qualidade de compressão e capacidades dos modelos

A implicação

$$\text{melhor predição probabilística}\Longrightarrow\text{código de dados sem perdas mais curto}$$

é matemática. Passar daí para “o melhor compressor é mais inteligente” exige uma definição de capacidade e um protocolo de avaliação.

O Prêmio Hutter usa a compressão sem perdas do arquivo fixo enwik9, de 1 GB, como teste de descoberta de estrutura num grande corpus textual. Segundo as regras oficiais, o tamanho pontuado inclui não só os dados comprimidos, mas também o programa que os reconstrói. Portanto, o benchmark se aproxima mais do comprimento total de descrição do que da NLL com modelo gratuito.

Huang et al., em *Compression Represents Intelligence Linearly* (COLM 2024), comparam 31 LLMs-base públicos em 12 benchmarks de conhecimento, programação e raciocínio matemático. No protocolo deles, a pontuação média nos benchmarks se correlaciona com BPC média em corpora externos, com coeficiente de Pearson em torno de $-0.93$.

É um forte sinal empírico: modelar bem dados externos pode ser uma métrica não supervisionada útil de capacidade. Porém, o mesmo artigo mostra que a relação enfraquece quando o corpus de compressão não se alinha ao domínio avaliado. Um estudo posterior de modelos de código (Xuyang et al., 2025) relata uma relação logarítmica, e não universalmente linear, sob seu protocolo.

Uma conclusão defensável é:

> **Eficiência de compressão em dados retidos é uma medida não supervisionada significativa da qualidade de modelagem probabilística e pode servir de proxy para algumas capacidades; o formato dessa relação depende do domínio, do conjunto de modelos e do benchmark, e ela não é uma definição geral de inteligência.**

BPC baixa não certifica, por si só, verdade factual, alinhamento, raciocínio causal, planejamento robusto ou comportamento seguro. Isso não enfraquece a métrica de compressão; identifica a pergunta precisa que ela responde.

## 6.11. Protocolo prático para avaliar um LLM como compressor

Antes de publicar algo como “o modelo alcança 1,1 BPB”, registre o acordo completo entre codificador e decodificador:

1. **Dados de entrada.** Arquivo exato, versão, licença e checksum.
2. **Pré-processamento.** Codificação, normalização Unicode, quebras de linha e regiões removidas.
3. **Unidade.** Bits/token, BPC ou BPB; para BPC, defina “caractere”.
4. **Tokenizador.** Versão, tokens especiais e reversibilidade aos bytes originais.
5. **Limites.** BOS, EOS, comprimento das mensagens e reinicializações de contexto.
6. **Política de contexto.** Blocos independentes, janela deslizante ou fluxo contínuo; cada alvo deve ser contado exatamente uma vez.
7. **Modelo.** Revisão exata, variante-base ou ajustada a instruções, precisão numérica e modo de avaliação.
8. **Probabilidades do codificador.** Como logits viram frequências inteiras e se codificador e decodificador as reproduzem de forma idêntica.
9. **O que foi medido.** Comprimento equivalente à NLL ou fluxo de bits realmente emitido.
10. **Custo do modelo.** Se pesos e tokenizador já são compartilhados ou estão incluídos no arquivo.
11. **Contaminação.** Se o arquivo de avaliação pode ter aparecido no pré-treinamento.
12. **Comparabilidade.** Se todos os métodos receberam o mesmo fluxo de bytes e o mesmo contexto disponível.

A avaliação por janela deslizante de um LM causal tem uma armadilha comum de deslocamento de uma posição. Perdas de bibliotecas normalmente comparam

$$\texttt{logits[:, :-1]}\quad\text{com}\quad\texttt{labels[:, 1:]},$$

então a quantidade de alvos pontuados precisa ser conferida após esse deslocamento. Caso contrário, um token de fronteira pode ser pulado ou contado duas vezes.

Um relatório adequado separa bits equivalentes à NLL; tamanho do fluxo realmente comprimido; sobrecarga de formato e codificador; e custo do modelo, quando incluído.

Assim, “o LLM comprime os dados” torna-se um resultado de engenharia reproduzível, não uma metáfora.

## 6.13. Conclusão

No início do módulo, $-\log q$ era uma perda familiar. Agora tem um significado fisicamente testável: é a conta ideal, em bits, que um modelo probabilístico atribui a uma sequência observada.

A construção central cabe numa linha:

$$\boxed{\text{modelo probabilístico}+\text{codificador de entropia}=\text{compressor sem perdas}}.$$

A desigualdade de Kraft explicou por que palavras-código curtas competem por um orçamento finito. O teorema de Shannon decompôs a redundância em incompatibilidade do modelo e capacidade não usada da árvore. Huffman forneceu o melhor código de prefixo para um símbolo, enquanto a codificação aritmética adiou o arredondamento até o fim da mensagem. A AEP explicou por que sequências longas adquirem comprimento estável por símbolo, e a taxa de entropia estendeu o quadro a fontes dependentes.

Para ML, a consequência principal é especialmente simples:

> **Log-loss menor em dados retidos significa código esperado mais curto — sob a mesma fonte, unidade e protocolo.**

A honestidade de engenharia começa depois dessa igualdade. PPL depende do token; BPC e BPB exigem um protocolo comum de bytes; um fluxo real tem sobrecarga do codificador; um arquivo autossuficiente paga pelo modelo; um compressor forte é um preditor forte, mas isso não lhe dá automaticamente um certificado de inteligência geral.

A teoria não dissolve a bela ligação entre predição e compressão. Ela a fortalece ao identificar a igualdade exata, o custo exato da incompatibilidade e o ponto exato em que o restante do sistema precisa ser acrescentado à conta dos dados.

## Fontes primárias

- C. E. Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948).
- D. A. Huffman, [*A Method for the Construction of Minimum-Redundancy Codes*](https://doi.org/10.1109/JRPROC.1952.273898) (1952).
- T. Cover e J. Thomas, [*Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X), Capítulo 5.
- G. Delétang et al., [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668), ICLR 2024.
- Y. Huang et al., [*Compression Represents Intelligence Linearly*](https://arxiv.org/abs/2404.09937), COLM 2024.
- S. Xuyang, X. Luo et al., [*Is Compression Really Linear with Code Intelligence?*](https://arxiv.org/abs/2505.11441) (2025).
- S. M. Xie et al., [*An Explanation of In-Context Learning as Implicit Bayesian Inference*](https://arxiv.org/abs/2111.02080), ICLR 2022.
- M. Hahn e N. Goyal, [*A Theory of Emergent In-Context Learning as Implicit Structure Induction*](https://arxiv.org/abs/2303.07971) (2023).
- M. Hutter, [*Human Knowledge Compression Contest* — regras oficiais do enwik9](https://prize.hutter1.net/hrules.htm).
