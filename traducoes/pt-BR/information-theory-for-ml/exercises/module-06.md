# Módulo 6 — Exercícios

## Exercício 1. Huffman à mão

Construa um código de Huffman para $P=(0{,}40,0{,}20,0{,}15,0{,}15,0{,}10)$. Calcule $L$, $H_2(P)$ e $L-H_2(P)$. Verifique a desigualdade de Kraft.

**Solução.** Uma construção possível combina sucessivamente $0{,}10+0{,}15=0{,}25$, depois $0{,}15+0{,}20=0{,}35$, em seguida $0{,}25+0{,}35=0{,}60$, e por fim $0{,}40+0{,}60=1$. Um conjunto de comprimentos compatível é $(1,3,3,3,3)$, associado às probabilidades na ordem dada. A extensão média é $L=0{,}4(1)+0{,}6(3)=2{,}2$ bits. A entropia é $H_2(P)=-\sum_i p_i\log_2p_i\approx2{,}1219$ bits; a redundância é cerca de $0{,}0781$ bit. Kraft: $2^{-1}+4\cdot2^{-3}=1$.

## Exercício 2. Quando vale $L=H$?

Prove que um código de prefixo de um único símbolo alcança $L=H_2(P)$ se, e somente se, a distribuição é diádica, $p_i=2^{-k_i}$, com $k_i\in\mathbb N$ e comprimentos que satisfazem a igualdade de Kraft. Construa um exemplo para $P=(1/2,1/4,1/8,1/16,1/32,1/32)$.

**Solução.** Para qualquer código de prefixo com comprimentos inteiros $\ell_i$, a diferença entre extensão média e entropia é a divergência entre $P$ e a distribuição diádica associada, além da folga de Kraft. A igualdade exige que $p_i=2^{-\ell_i}$ para cada símbolo e que a árvore seja completa, isto é, $\sum_i2^{-\ell_i}=1$. Para o exemplo, comprimentos $(1,2,3,4,5,5)$ e palavras `0`, `10`, `110`, `1110`, `11110`, `11111` atendem às condições.

## Exercício 3. Um modelo errado como bits extras

Se os comprimentos forem construídos a partir de $Q$ por $\ell_Q(x)=\lceil-\log_2q(x)\rceil$, mostre que

$$H_2(P)+D_{\mathrm{KL},2}(P\|Q)\le L_Q<H_2(P)+D_{\mathrm{KL},2}(P\|Q)+1.$$

Explique qual parcela decorre da incompatibilidade do modelo e qual decorre do arredondamento para comprimentos inteiros.

**Solução.** Pela definição do teto, $-\log_2q(x)\le\ell_Q(x)<-\log_2q(x)+1$. Tire a esperança em $P$. Como $\mathbb E_P[-\log_2Q(X)]=H_2(P)+D_{\mathrm{KL},2}(P\|Q)$, obtemos a cota. A KL é o custo da incompatibilidade entre o modelo e a fonte; menos de um bit é a folga do arredondamento inteiro por símbolo.

## Exercício 4. Encerrar um código aritmético

Para `ACB` na Seção 6.4: (1) verifique o intervalo final $[0{,}45,0{,}48)$; (2) mostre por que o prefixo de cinco bits `01111` não basta como intervalo diádico; (3) encontre um intervalo de seis bits contido no alvo; (4) compare os 6 bits reais ao comprimento ideal $-\log_2 0{,}03$.

**Solução.** O comprimento ideal é aproximadamente $5{,}0589$ bits. A palavra de cinco bits `01111` representa o intervalo $[15/32,16/32)=[0{,}46875,0{,}5)$, que não está contido em $[0{,}45,0{,}48)$. Com seis bits, `011101` representa $[29/64,30/64)=[0{,}453125,0{,}46875)$, inteiramente contido no intervalo final. Assim, seis bits bastam, cerca de $0{,}9411$ bit acima do ideal.

## Exercício 5. Python: gzip, zstd e NLL de modelo de linguagem

Escolha um arquivo UTF-8 fixo de 10–100 KB. Comprima-o com `gzip` e `zstd`; calcule a NLL de um pequeno modelo autorregressivo, como GPT-2, usando janela deslizante; converta a NLL em bits teóricos e BPB; confirme que cada token original contribui exatamente uma vez; compare o comprimento teórico do modelo com os arquivos compactados, excluindo explicitamente os pesos do modelo. Uma implementação verificada consta nas soluções.

**Orientação.** Registre arquivo, versão do modelo, tokenizador, passo e contexto da janela, além do tratamento do prefixo. A comparação mede códigos e estimativas distintos; os arquivos reais contêm cabeçalhos e metadados e o modelo teórico pressupõe pesos já disponíveis.

## Bônus. Uma mistura Bayesiana como código universal

Para dois modelos Bernoulli com $p_1=0{,}2$, $p_2=0{,}8$ e pesos prévios uniformes, construa a probabilidade da mistura para uma sequência. Verifique numericamente que

$$-\log_2Q(x_{1:n})\le\min_j[-\log_2P_j(x_{1:n})]+1.$$

**Solução.** A mistura é $Q(x_{1:n})=\tfrac12P_1(x_{1:n})+\tfrac12P_2(x_{1:n})$. Para qualquer $j$, $Q(x_{1:n})\ge\tfrac12P_j(x_{1:n})$; tomando $-\log_2$, o custo da mistura é no máximo o custo do melhor dos dois modelos mais $1$ bit, correspondente ao peso prévio $1/2$.
