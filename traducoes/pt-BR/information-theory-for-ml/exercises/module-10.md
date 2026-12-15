# Módulo 10 — Exercícios

## Exercício 1. Quantas strings podem ser comprimidas?

Para uma máquina universal prefixada fixa, mostre que entre strings de $n$ bits a fração que satisfaz $K(x)<n-c$ é menor que $2^{-c}$.

1. Quantos programas binários têm comprimento menor que $n-c$?
2. Por que um programa que termina não pode descrever duas strings diferentes?
3. Como o argumento muda para a complexidade simples $C(x)$?

**Solução.** A desigualdade estrita permite no máximo $2^{n-c}-1$ programas com comprimento inteiro abaixo de $n-c$. Cada programa que termina produz uma única saída, então há no máximo esse número de strings descritíveis. Dividindo por $2^n$, a fração é menor que $2^{-c}$. Para programas simples, o conjunto de descrições não precisa ser prefixado; a contagem de palavras de comprimento limitado permanece semelhante, mas não se pode usar diretamente a desigualdade de Kraft nem as propriedades de complexidade prefixada.

## Exercício 2. Gerador curto, compressão prática ruim

Considere $N$ bytes gerados por um PRNG determinístico a partir de uma semente fixa.

1. Dê um limite superior para $K(x)$ usando o programa do gerador, a semente e uma descrição de $N$.
2. Explique por que gzip ainda pode produzir quase $8N$ bits.
3. Por que isso não significa que gzip falhou em seu próprio objetivo?
4. Que informação lateral o decodificador precisa para usar a descrição gerativa curta?

**Solução.** Uma descrição consiste no código do PRNG, na semente e na codificação de $N$, portanto $K(x)\le K(\text{gerador})+K(\text{semente})+K(N)+O(1)$. Gzip procura padrões locais em uma representação específica e não sabe qual PRNG gerou os bytes; uma sequência pseudorrandômica pode não ter redundância acessível ao compressor. O algoritmo não falhou: seu objetivo operacional é comprimir a partir dos dados, sem conhecimento do gerador oculto. Para regenerar a sequência, o decodificador precisa do programa/versão do PRNG, da semente, do comprimento e da convenção de bytes.

## Exercício 3. Entropia e complexidade de Kolmogorov esperada

Seja $P=(1/2,1/4,1/8,1/8)$.

1. Calcule $H_2(P)$.
2. Explique por que $H_2(P)\le\mathbb E_PK(X)$ para complexidade prefixada.
3. Se descrever a distribuição custa $K(P)=40$ bits, que limite superior decorre de $\mathbb EK(X)\le H_2(P)+K(P)+O(1)$?
4. Por que o limite fica mais informativo para um bloco de $n$ observações i.i.d.? Qual custo adicional é preciso para descrever $n$?

**Solução.** $H_2(P)=\frac12(1)+\frac14(2)+\frac18(3)+\frac18(3)=1{,}75$ bits. O código prefixado universal induz comprimentos inteiros que satisfazem Kraft; a desigualdade de fonte dá entropia como limite inferior da extensão média, e a complexidade prefixada não pode em média ficar abaixo dela. O limite superior é $41{,}75+O(1)$ bits. Para $n$ amostras i.i.d., a descrição pode usar um código para a distribuição e codificar a sequência com comprimento esperado próximo a $nH(P)$; também é necessário descrever $n$ (por exemplo, $O(\log n)$ bits) e a precisão/identidade do modelo.

## Exercício 4. Ponto de troca do MDL

Dois modelos têm $L(h_A)=40$ bits, $L(h_B)=220$ bits e comprimentos médios de dados $\ell_A=0{,}76$ bit e $\ell_B=0{,}61$ bit por objeto.

1. Escreva os comprimentos totais para uma base de tamanho $n$.
2. Qual o menor $n$ para o modelo B ser mais curto?
3. Explique como isso ilustra a dependência entre complexidade admissível e volume de dados.
4. O que muda se $L(h)$ depender da precisão dos parâmetros?

**Solução.** $L_A(n)=40+0{,}76n$ e $L_B(n)=220+0{,}61n$. B é mais curto quando $180<0{,}15n$, ou seja, $n>1200$; o menor inteiro é 1201. Mais dados permitem amortizar o custo inicial maior de descrição de B em troca do ganho por objeto. Se a precisão dos parâmetros aumentar, o custo de descrevê-los também aumenta e pode deslocar o ponto de troca.

## Exercício 5. NCD à mão

Um compressor dá $C(x)=1000$, $C(y)=900$ e $C(xy)=1300$ bytes.

1. Calcule $\operatorname{NCD}_C(x,y)$.
2. Como muda se $C(yx)=1260$ e se usa o mínimo para simetrizar?
3. Por que isso não é um NID exato?
4. Cite dois artefatos possíveis em arquivos curtos.

**Solução.** Usando $\operatorname{NCD}=[C(xy)-\min(C(x),C(y))]/\max(C(x),C(y))$, o resultado é $(1300-900)/1000=0{,}40$. Com simetrização pelo mínimo, use $\min(C(xy),C(yx))=1260$, obtendo $0{,}36$. É uma aproximação dependente do compressor finito, não a distância normalizada de informação algorítmica definida por complexidade de Kolmogorov. Cabeçalhos fixos e tamanho de bloco/estado do compressor podem dominar arquivos curtos.

## Exercício 6. Python: compressores, MDL prequential e NCD

Execute `M10_algorithmic_mdl_experiments.py`. O script compara gzip, bz2 e LZMA em objetos regulares e pseudorrandômicos; compara o comprimento prequential de duas representações com acurácia final semelhante; e gera uma matriz NCD para textos relacionados, trechos de código e sequências semelhantes a DNA.

Explique por que PRNG e fluxos SHA comprimem mal apesar de terem descrições gerativas curtas; por que uma representação com menos dimensões irrelevantes obtém código prequential menor; por que a NCD agrupa pares do mesmo domínio, mas seus valores absolutos dependem do bz2; e que verificações são necessárias antes de usá-la como métrica operacional.

**Orientação.** A descrição curta do gerador requer conhecimento lateral indisponível ao compressor genérico. A NCD depende de ordem, cabeçalhos, tamanho do arquivo, pré-processamento e versão do compressor; teste estabilidade, simetria aproximada, sensibilidade a concatenação e correlação com a tarefa antes de operacionalizá-la.

## Bônus. Dominância universal e excesso de log loss

Suponha que a semimedida universal satisfaça $M(x)\ge2^{-K(\mu)-c}\mu(x)$ para todo prefixo finito $x$ de uma fonte computável $\mu$.

1. Mostre que $\log_2\frac{\mu(x)}{M(x)}\le K(\mu)+c$.
2. Decomponha a razão de verossimilhança ao longo do tempo usando a regra da cadeia.
3. Explique por que isso fornece um custo acumulado finito de log loss excedente sem tornar computável o preditor universal.

**Solução.** Divida a desigualdade por $M(x)$ e tome logaritmo de base 2: $\log_2(\mu(x)/M(x))\le K(\mu)+c$. Para uma sequência, a razão fatoriza em razões condicionais por etapa, e o logaritmo vira soma das perdas excedentes sequenciais. A cota total é finita e limitada pelo custo da descrição da fonte; uma garantia matemática de dominância não fornece um algoritmo computável que avalie a semimedida universal.
