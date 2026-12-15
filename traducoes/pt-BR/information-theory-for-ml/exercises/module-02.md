# Módulo 2 — Exercícios

## Teoria

### Exercício 1. Entropia binária

Para

$$h_2(p)=-p\log_2p-(1-p)\log_2(1-p),$$

mostre que:

1. $h_2(p)=h_2(1-p)$ e $h_2(1/2)=1$ bit;
2. para $0<p<1$, $h_2'(p)=\log_2\frac{1-p}{p}$;
3. $h_2$ é estritamente côncava e tem máximo único em $p=1/2$.

**Solução.** Substituir $p$ por $1-p$ apenas troca os termos da definição, provando a simetria. Em $p=1/2$, cada termo vale $1/2$, portanto $h_2(1/2)=1$ bit.

Derivando termo a termo,

$$\frac{d}{dp}[-p\log_2p]=-\log_2p-\frac1{\ln2},\qquad \frac{d}{dp}[-(1-p)\log_2(1-p)]=\log_2(1-p)+\frac1{\ln2}.$$

As constantes se cancelam e obtemos $h_2'(p)=\log_2((1-p)/p)$. A segunda derivada é

$$h_2''(p)=-\frac1{p(1-p)\ln2}<0.$$

Logo, a função é estritamente côncava. Sua única região estacionária satisfaz $h_2'(p)=0$, isto é, $p=1/2$, que é o máximo único. Nas extremidades, usando $0\log 0=0$, temos $h_2(0)=h_2(1)=0$.

### Exercício 2. Dado viciado e código de prefixo exato

Considere

$$p=\left(\frac12,\frac14,\frac18,\frac1{16},\frac1{32},\frac1{32}\right).$$

Calcule $H(X)$ e compare com a entropia de um dado justo de seis faces. É possível construir um código binário de prefixo cuja extensão média seja **exatamente** $H(X)$ bits por lançamento? Se sim, apresente um.

**Solução.** Todas as probabilidades são diádicas: $p_i=2^{-\ell_i}$. Assim, os comprimentos dos códigos podem ser os surprisals $\ell_i=-\log_2p_i$, que valem $1,2,3,4,5,5$.

| Face | $p_i$ | Comprimento $\ell_i$ | Contribuição para $H(X)$ |
|---:|---:|---:|---:|
| 1 | $1/2$ | 1 | $1/2$ |
| 2 | $1/4$ | 2 | $1/2$ |
| 3 | $1/8$ | 3 | $3/8$ |
| 4 | $1/16$ | 4 | $1/4$ |
| 5 | $1/32$ | 5 | $5/32$ |
| 6 | $1/32$ | 5 | $5/32$ |

Portanto, $H(X)=31/16=1{,}9375$ bits. Para um dado justo, $H=\log_2 6\approx2{,}585$ bits. Um código de prefixo exato é `0`, `10`, `110`, `1110`, `11110`, `11111`: nenhum código é prefixo de outro e a extensão média coincide com a entropia.

### Exercício 3. O condicionamento pode aumentar a entropia localmente

Seja $P(X=0)=0{,}1$ e $P(X=1)=0{,}9$. A distribuição condicional de $Y$ é

$$Y\mid X=0\sim\operatorname{Bernoulli}(1/2),\qquad Y\mid X=1=0\quad\text{quase certamente}.$$

1. Calcule $H(Y\mid X=0)$, $H(Y\mid X=1)$ e $H(Y\mid X)$.
2. Encontre a distribuição marginal de $Y$ e $H(Y)$.
3. Verifique $H(Y\mid X)\le H(Y)$ e $H(Y\mid X=0)>H(Y)$.
4. Pela regra da cadeia e o resultado da Seção 2.2, derive $H(X,Y)\le H(X)+H(Y)$ e indique quando há igualdade.

**Solução.** Condicionado a $X=0$, $Y$ é uma Bernoulli justa e sua entropia é 1 bit. Condicionado a $X=1$, $Y$ é determinístico e sua entropia é 0. Assim, $H(Y\mid X)=0{,}1(1)+0{,}9(0)=0{,}1$ bit.

A probabilidade marginal de $Y=1$ é $0{,}1\cdot0{,}5=0{,}05$; logo $Y\sim\operatorname{Bernoulli}(0{,}05)$ e $H(Y)=h_2(0{,}05)\approx0{,}2864$ bit. Portanto $0{,}1\le0{,}2864$, embora $H(Y\mid X=0)=1>0{,}2864$. Não há contradição: a desigualdade compara a média condicional com a entropia marginal, não cada caso condicionado.

Pela regra da cadeia, $H(X,Y)=H(X)+H(Y\mid X)$. Como $H(Y\mid X)\le H(Y)$, segue a subaditividade. A igualdade ocorre quando $X$ e $Y$ são independentes.

## Computacional

### Exercício 4. O que uma estimativa de n-gramas realmente mostra

Use *Alice no País das Maravilhas*, do Project Gutenberg. Converta o texto para um alfabeto de 27 símbolos (`a`–`z` e espaço): transforme em minúsculas, substitua todos os demais caracteres por espaços e reduza sequências de espaços a um só.

Para um contexto $u$ de comprimento $k$ e o símbolo seguinte $a$, sejam $N(u,a)$ as contagens empíricas e $N(u)=\sum_aN(u,a)$. Calcule a estimativa plug-in

$$\widehat h_k^{\text{plug-in}}=-\sum_{u,a}\frac{N(u,a)}{N-k}\log_2\frac{N(u,a)}{N(u)}$$

para $k=0,1,\ldots,9$. Depois, divida o texto cronologicamente: os primeiros 80% para treino e os 20% finais para teste. Ajuste um modelo de n-gramas com suavização add-$\alpha$ no treino (por exemplo, $\alpha=0{,}1$) e meça a entropia cruzada no teste para $k=0,\ldots,7$.

Responda: (1) por que a estimativa plug-in no próprio conjunto se aproxima rapidamente de zero para valores grandes de $k$, sem que isso implique que a taxa de entropia do inglês seja quase zero? (2) por que a entropia cruzada no conjunto de teste primeiro diminui e pode depois aumentar?

**Solução.** A primeira curva é a entropia condicional plug-in calculada na mesma amostra usada para contar frequências. Com contextos longos, muitos aparecem uma única vez; o modelo empírico memoriza o próximo caractere observado e atribui probabilidade 1 a ele. Isso reduz a estimativa no treino, mas não demonstra que textos futuros sejam previsíveis.

Na avaliação fora da amostra, aumentar $k$ inicialmente captura dependências reais (por exemplo, o `u` após `q`). Porém, o número de contextos possíveis cresce como $27^k$. Com dados finitos, muitos contextos ficam raros ou ausentes; a variância da estimativa aumenta e a suavização distribui probabilidade entre símbolos que não correspondem ao contexto. O ganho inicial pode então se inverter: é o compromisso entre viés e variância. O pré-processamento, o arquivo e a divisão cronológica devem ser registrados para permitir reprodução; os últimos decimais variam se a fonte mudar.

### Bônus

Avalie o mesmo trecho com GPT-2 ou outro modelo de linguagem autorregressivo (causal LM), usando uma janela deslizante. Converta o NLL total em bits por token e bits por caractere. Registre o modelo, a versão do texto, o pré-processamento e o comprimento de contexto; confirme quantos tokens-alvo entraram efetivamente na função de perda.

**Orientação.** Acrescente o cálculo ao script do Exercício 4, reaproveitando a string normalizada `text`. Cada token original deve contribuir para a perda exatamente uma vez. Como o modelo causal desloca os rótulos em uma posição, conte os rótulos válidos **após** o deslocamento; não multiplique a perda apenas pelo tamanho da parte não mascarada. Registre também versão exata do modelo, arquivo, normalização e passo da janela. *Alice* pode ter feito parte do corpus de pré-treinamento do GPT-2, portanto o resultado é uma demonstração didática de entropia cruzada, não uma avaliação limpa de generalização nem uma estimativa da “entropia verdadeira” do inglês.
