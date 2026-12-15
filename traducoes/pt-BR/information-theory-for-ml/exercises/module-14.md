# Módulo 14 — Exercícios

## Exercício 1. O preço da informação lateral

Cada bloco contém $n=8$ símbolos binários. O regime oculto $Z$ é equiprovável, e, condicionado a $Z$, os símbolos são independentes: $P(Y_i=1\mid Z=0)=0{,}05$ e $P(Y_i=1\mid Z=1)=0{,}5$.

1. Encontre $P(Y_i=1)$.
2. Calcule a taxa fatorada $8H(Y_i)$.
3. Calcule a taxa hierárquica $H(Z)+8H(Y_i\mid Z)$.
4. Encontre o valor exato de $H(Y^8)$ enumerando as 256 strings.
5. Explique por que o codificador hierárquico supera o modelo fatorado, mas perde para um codificador conjunto ideal.

**Solução.** A marginal é $0{,}5(0{,}05)+0{,}5(0{,}5)=0{,}275$. A taxa fatorada é $8h_2(0{,}275)$. A taxa hierárquica é $1+4[h_2(0{,}05)+h_2(0{,}5)]$ bits. A entropia conjunta exata pode ser calculada somando $-p(y^8)\log_2p(y^8)$ sobre todas as strings, com $p(y^8)=\frac12(0{,}05)^k(0{,}95)^{8-k}+\frac12(0{,}5)^8$, onde $k$ é o número de uns. Conhecer $Z$ reduz a dependência residual que o modelo fatorado ignora; o código conjunto ideal pode explorar toda a distribuição de mistura e alcançar $H(Y^8)$, que é no máximo a descrição hierárquica considerada.

## Exercício 2. Ruído gaussiano e I–MMSE

Seja $X\sim\mathcal N(0,2)$ e $Y_\gamma=\sqrt\gamma X+N$.

1. Encontre $I(X;Y_\gamma)$.
2. Encontre $\operatorname{mmse}(\gamma)$.
3. Verifique I–MMSE.
4. Para $X_t=0{,}8X+0{,}6\varepsilon$, derive a média posterior e o score.

**Solução.** Para $N\sim\mathcal N(0,1)$ independente, $I=\frac12\log(1+2\gamma)$ nats. A variância posterior é $2/(1+2\gamma)$, que é a MMSE; a derivada de $I$ é $1/(1+2\gamma)=\tfrac12\operatorname{mmse}(\gamma)$. No processo de ruído, $X_t$ é gaussiano com média $0{,}8\mathbb E[X\mid X_t]$? Para a variável latente original $X$ e ruído independente padrão $\varepsilon$, use a fórmula gaussiana de condicionamento: $\mathbb E[X\mid X_t]=\frac{0{,}8\operatorname{Var}(X)}{0{,}8^2\operatorname{Var}(X)+0{,}6^2}X_t=\frac{1{,}6}{1{,}64}X_t$. O score marginal é $-X_t/1{,}64$.

## Exercício 3. Qualidade perceptual com taxa zero

Seja $X\sim\operatorname{Bernoulli}(0{,}1)$ com distorção de Hamming. Compare dois decodificadores de taxa zero: (1) sempre emite $\hat X=0$; (2) amostra independentemente $\hat X\sim\operatorname{Bernoulli}(0{,}1)$. Para cada um, calcule a distorção esperada, a marginal da reconstrução e se vale a percepção perfeita $P_{\hat X}=P_X$. Explique o custo da restrição perceptual.

**Solução.** O decodificador constante tem distorção $0{,}1$ e marginal $\hat X=0$, portanto não satisfaz percepção perfeita. A amostra independente tem marginal correta, mas a distorção é $P(X\ne\hat X)=2(0{,}1)(0{,}9)=0{,}18$. A exigência perceptual aumenta a distorção mínima nesse caso, pois a reconstrução não pode simplesmente escolher o valor mais frequente.

## Exercício 4. O que significa o limite InfoNCE

Para lote $K=1024$, a perda InfoNCE esperada é 2,1 nats. Calcule $\log K-\mathcal L$; explique por que não é a MI exata, por que aumentar $K$ não garante melhor desempenho downstream e por que a fórmula não torna CLIP um método Information Bottleneck estrito.

**Solução.** $\ln(1024)-2{,}1\approx4{,}831$ nats. É um limite inferior do estimador sob as hipóteses da derivação, não a MI exata. Lotes maiores mudam amostragem de negativos e dinâmica de otimização, podendo introduzir falsos negativos ou enfatizar relações irrelevantes. CLIP não otimiza necessariamente um objetivo IB explícito que controle simultaneamente $I(X;T)$ e maximize $I(T;Y)$ sob o modelo formal correspondente.

## Exercício 5. Uma transformação destrói informação do alvo

Represente a imagem como $X=(Y,N)$, onde $Y\in\{0,1\}$ é o rótulo de cor e $N$ é uma forma independente. Uma transformação para escala de cinza elimina $Y$ por completo.

1. Mostre $I(Y;V)=0$.
2. Prove que, para todo codificador $Z=f(V)$, $I(Y;Z)=0$.
3. Explique por que invariância forte demais pode prejudicar transferência para uma tarefa downstream.

**Solução.** Como $V$ já não depende de $Y$, as variáveis são independentes e a MI é zero. Pela cadeia de Markov $Y\to V\to Z$, a DPI dá $I(Y;Z)\le I(Y;V)=0$. Se uma transformação remove um atributo necessário à tarefa futura, nenhuma representação posterior consegue recuperá-lo.

## Exercício 6. A taxa real de um modelo quantizado

Um modelo usa INT4 por grupos de 128 pesos e uma escala de 16 bits por grupo.

1. Calcule os bits efetivos por peso original, ignorando alinhamento.
2. Compare com INT8 denso.
3. Considere 50% de esparsidade não estruturada, armazenando cada peso não nulo em INT8 mais índice de 16 bits. Qual é a taxa por peso original?
4. Por que esparsidade nominal não garante arquivo menor nem menor latência?

**Solução.** A escala acrescenta $16/128=0{,}125$ bit por peso; total de $4{,}125$ bits/peso, contra 8 bits/peso em INT8 denso. Com metade dos pesos não nulos, cada original custa em média $0{,}5(8+16)=12$ bits, antes de metadados, contra 8 bits no denso. Índices podem superar a economia; formatos esparsos e hardware podem ter overhead e acesso irregular, sem aceleração garantida.

## Exercício 7. Python: contabilização de taxa, denoising e quantização

Execute `M14_cv_information_experiments.py`. O script compara taxas fatorada, hierárquica e conjunta ideais em um modelo toy de hipervariável; confere numericamente I–MMSE gaussiana; e constrói uma curva taxa-distorção para quantização simétrica dos pesos em grupos de 128, com recorte p99,9 por grupo e escala FP16 por grupo.

Explique por que o erro quadrático dos pesos no terceiro experimento continua sendo apenas uma aproximação da distorção downstream.

**Resposta.** O MSE nos pesos não mede diretamente os efeitos nas ativações, logits, perda, acurácia ou comportamento em dados fora da amostra. Arquitetura, distribuição de entradas e sensibilidade de cada camada determinam como o erro de quantização se propaga; é preciso avaliar as métricas da tarefa.
