# Módulo 7 — Exercícios

## Exercício 1. Capacidade do BEC

Seja $X\sim\operatorname{Bernoulli}(p)$ transmitido por um BEC$(\varepsilon)$.

1. Mostre que $H(X\mid Y)=\varepsilon H(X)$.
2. Derive $I(X;Y)=(1-\varepsilon)h_2(p)$.
3. Maximize em relação a $p$ para obter $C=1-\varepsilon$.
4. Explique por que é útil comparar BEC$(\varepsilon)$ e BSC$(\varepsilon)$, embora o mesmo valor numérico de $\varepsilon$ não represente a mesma severidade física do ruído.

**Solução.** Com probabilidade $1-\varepsilon$, o canal revela $X$ e a entropia condicional é zero; com probabilidade $\varepsilon$, ocorre apagamento e resta $H(X)$. A média é $H(X\mid Y)=\varepsilon H(X)$, portanto $I(X;Y)=H(X)-H(X\mid Y)=(1-\varepsilon)h_2(p)$. O máximo de $h_2(p)$ é 1 em $p=1/2$, resultando em $C=1-\varepsilon$. A comparação isola modelos de canal distintos; apagar um símbolo e invertê-lo são eventos diferentes, ainda que tenham o mesmo parâmetro.

## Exercício 2. Canal Z assimétrico

Para $W=\begin{pmatrix}1&0\\\alpha&1-\alpha\end{pmatrix}$ e $p=\Pr(X=1)$: derive $I(p)=h_2((1-\alpha)p)-p h_2(\alpha)$; encontre o ponto estacionário; para $\alpha=0{,}25$, calcule $p^*$ e $C$; compare com entrada uniforme.

**Solução.** A probabilidade de saída 1 é $(1-\alpha)p$ e a entropia condicional da saída é $p h_2(\alpha)$, dando a expressão. Derivando e igualando a zero, $(1-\alpha)\log_2\frac{1-(1-\alpha)p}{(1-\alpha)p}=h_2(\alpha)$. Logo,

$$p^*=\frac{1}{(1-\alpha)(1+2^{h_2(\alpha)/(1-\alpha)})}.$$

Para $\alpha=0{,}25$, $p^*\approx0{,}428$ e $C=h_2(0{,}321)-0{,}428h_2(0{,}25)\approx0{,}558$ bit por uso. A entrada uniforme fornece aproximadamente $0{,}548$ bit por uso e é ligeiramente subótima.

## Exercício 3. Prova direta usando Fano

Um código $(n,M)$ é usado em um DMC de capacidade $C$ e erro médio $P_e^{(n)}$. Use Fano para provar $\log_2M\le nC+1+P_e^{(n)}\log_2M$, derive $P_e^{(n)}\ge1-C/R-1/(nR)$ e explique as provas direta fraca e forte.

**Solução.** Para mensagem uniforme $M$ e estimativa $\hat M$, Fano dá $H(M\mid\hat M)\le1+P_e\log_2M$. Assim, $I(M;\hat M)\ge(1-P_e)\log_2M-1$. Pela capacidade, essa informação não supera $nC$, o que dá a primeira desigualdade. Com $R=(\log_2M)/n$, rearranje para obter a cota de erro. A conversa fraca mostra que a taxa acima de $C$ impede erro tendendo a zero; a forte estabelece que o erro tende a 1 para taxas acima da capacidade sob as condições do teorema.

## Exercício 4. Ruído simétrico nos rótulos

Seja $Y$ uniforme em $K$ classes. O rótulo observado permanece correto com probabilidade $1-\eta$; caso contrário, vira uniformemente uma das outras $K-1$ classes.

1. Derive $I(Y;\widetilde Y)=\log_2K-h_2(\eta)-\eta\log_2(K-1)$.
2. Calcule para $K=10$, $\eta=0{,}2$.
3. Encontre $\eta$ em que o canal tem capacidade zero.
4. Calcule a informação restante em $\eta=1$ e explique por que acurácia zero não implica MI zero.
5. Explique por que ruído de rótulo dependente da instância não cabe em uma única matriz desse tipo.

**Solução.** A saída é uniforme e $H(\widetilde Y)=\log_2K$. A incerteza condicional é $h_2(\eta)+\eta\log_2(K-1)$, o que dá a fórmula. Para $K=10$, $\eta=0{,}2$, a MI é aproximadamente $2{,}536$ bits. A capacidade é zero quando as linhas do canal são iguais, isto é, quando $1-\eta=\eta/(K-1)$, resultando em $\eta=(K-1)/K$. Em $\eta=1$, $I=\log_2(K/(K-1))>0$: saber que a saída difere do alvo ainda exclui uma classe, apesar de nenhuma previsão coincidir. Ruído dependente da instância usa transições distintas conforme os atributos, não uma matriz constante.

## Exercício 5. ECOC

Quatro classes recebem as palavras de código `0000000`, `1111000`, `1100110` e `1010101`.

1. Calcule as distâncias de Hamming aos pares e $d_{min}$.
2. Quantos erros de bit o decodificador de palavra mais próxima garante corrigir?
3. Decodifique `1111010`.
4. Por que a garantia pode ser otimista para classificadores binários reais?

**Solução.** As distâncias entre pares são 4, 4, 4, 4, 4 e 4; portanto $d_{min}=4$ e a garantia é $\lfloor(d_{min}-1)/2\rfloor=1$ erro. `1111010` está a distância 1 de `1111000` e a distância maior das outras palavras, logo decodifica para a classe 2. A garantia pressupõe bits independentes e decisões com modelo de erro limitado; classificadores reais podem cometer erros correlacionados e violar essas hipóteses.

## Exercício 6. Python: Blahut–Arimoto e comprimento de bloco finito

Implemente: (1) Blahut–Arimoto para capacidade e distribuição de entrada ótima em BSC$(0{,}1)$, BEC$(0{,}1)$ e canal Z com $\alpha=0{,}25$; (2) no BSC$(0{,}1)$, gere palavras de código aleatórias **distintas**, decodifique por distância de Hamming mais próxima e compare taxas $R=0{,}25<C$ e $R=0{,}80>C$ para $n\in\{8,12,16,20\}$. Faça média sobre vários livros de código e sorteie desempates uniformemente. Explique por que a simulação em $n$ finito não prova o teorema e por que a decodificação exaustiva não escala.

**Orientação.** Compare simulação e capacidade como evidência empírica; ela cobre apenas os tamanhos, códigos e canal amostrados. A decodificação exaustiva compara cada palavra recebida com todas as $M$ palavras do livro e seu custo cresce com $M$.

## Bônus. Capacidade AWGN

Prove $C=\frac12\log_2(1+P/N)$ para $Y=X+Z$, usando $I(X;Y)=h(Y)-h(Z)$ e o fato de que a gaussiana maximiza a entropia diferencial para variância fixa.

**Solução.** Sob restrição de potência $\operatorname{Var}(X)\le P$, temos $\operatorname{Var}(Y)\le P+N$. A entropia de $Y$ é no máximo $\frac12\log_2(2\pi e(P+N))$, enquanto $h(Z)=\frac12\log_2(2\pi eN)$. A diferença fornece a cota superior $\frac12\log_2(1+P/N)$, atingida por entrada gaussiana de variância $P$.
