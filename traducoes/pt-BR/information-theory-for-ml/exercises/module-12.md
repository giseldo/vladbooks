# Módulo 12 — Exercícios

## Exercício 1. Prove PAC-Bayes-kl

Reconstrua a prova da Seção 12.4: (1) comece de $\mathbb E_S e^{n\operatorname{kl}(\widehat L_S(w)\|L(w))}\le2\sqrt n$ para $w$ fixo; (2) integre em relação a $P$ e aplique Markov; (3) use a desigualdade de mudança de medida $\mathbb E_QF\le D_{KL}(Q\|P)+\ln\mathbb E_Pe^F$; (4) aplique convexidade conjunta da KL binária; (5) identifique exatamente onde é necessário que $P$ seja independente de $S$.

**Solução.** Integrando a desigualdade em $w\sim P$ e tomando esperança sobre $S$, a mesma cota de momento exponencial permanece válida. Markov fornece, com probabilidade pelo menos $1-\delta$, um limite superior para $\mathbb E_{w\sim P}e^{n\operatorname{kl}(\widehat L_S(w)\|L(w))}$. A mudança de medida substitui a referência $P$ por qualquer posterior $Q$ e acrescenta $D_{KL}(Q\|P)$. Pela convexidade conjunta da KL binária, a média de perdas se limita pela KL entre riscos médios. A independência de $P$ e $S$ é usada para aplicar a cota uniforme de momento antes de observar a amostra; um prior escolhido em função de $S$ invalida essa etapa sem correção.

## Exercício 2. Erro empírico zero

Suponha $\operatorname{kl}(0\|L(Q))\le c$. Mostre $L(Q)\le1-e^{-c}$; compare com $L(Q)\le\sqrt{c/2}$; avalie ambos para $c=0{,}01$; explique por que a inversão exata importa quando o risco de treino é quase zero.

**Solução.** $\operatorname{kl}(0\|L)=\ln[1/(1-L)]$, logo $L\le1-e^{-c}$. Para $c=0{,}01$, a inversão exata dá aproximadamente $0{,}00995$, enquanto a cota de raiz quadrada dá aproximadamente $0{,}07071$. A aproximação pode ser muito mais frouxa em regimes de erro baixo, quando a forma exata preserva melhor a informação da desigualdade.

## Exercício 3. Posterior gaussiana e norma $L_2$

Para $P=\mathcal N(0,\sigma_P^2I)$ e $Q=\mathcal N(\mu,\sigma_Q^2I)$, derive $D_{KL}(Q\|P)$; isole o termo em $\|\mu\|^2$; explique os termos de variância e por que isso liga a KL à regularização $L_2$, sem equivalência completa com decaimento de peso determinístico comum.

**Solução.** Em dimensão $d$,

$$D_{KL}(Q\|P)=\frac12\left[\frac{\|\mu\|^2}{\sigma_P^2}+d\left(\frac{\sigma_Q^2}{\sigma_P^2}-1+\ln\frac{\sigma_P^2}{\sigma_Q^2}\right)\right].$$

O termo da média é uma penalidade quadrática proporcional a $\|\mu\|^2$. Os demais termos penalizam o desajuste de escala e a entropia do posterior. Decaimento de pesos pode corresponder ao termo quadrático sob certas escolhas gaussianas, mas PAC-Bayes também trata uma distribuição posterior estocástica, sua variância e a perda média sobre pesos amostrados.

## Exercício 4. Seleção adaptativa e informação mútua

Há $M$ hipóteses com risco populacional Bernoulli idêntico $p$. Em uma amostra de tamanho $n$, o algoritmo escolhe a hipótese com menor risco empírico.

1. Por que a esperança do risco empírico vencedor é no máximo $p$? Dê um caso de igualdade e condição suficiente para queda estrita.
2. Se a seleção é determinística, por que $I(W;S)=H(W)\le\ln M$?
3. Para perdas em $[0,1]$, derive $|\mathbb E\operatorname{gen}|\le\sqrt{\ln M/(2n)}$.
4. O que muda com seleção Gibbs temperada?

**Solução.** O mínimo das perdas empíricas é no máximo a perda de qualquer hipótese fixa, cuja esperança é $p$; igualdade ocorre se as hipóteses têm perdas empíricas idênticas, e uma probabilidade positiva de valores distintos permite queda estrita. Como $W$ é função determinística de $S$, $H(W\mid S)=0$ e $I(W;S)=H(W)\le\ln M$. Para perdas em $[0,1]$, a cota informacional é $|\mathbb E\operatorname{gen}|\le\sqrt{I(W;S)/(2n)}$; inserir $I\le\ln M$ resulta na forma pedida. Seleção Gibbs é aleatória; em geral $H(W\mid S)>0$, então $I(W;S)=H(W)-H(W\mid S)$ e a temperatura controla a dependência dos dados.

## Exercício 5. Decomposição exata da KL média

Prove $\mathbb E_SD_{KL}(Q_S\|P)=I(W;S)+D_{KL}(P_W\|P)$. Depois: (1) qual $P$ minimiza o lado esquerdo em média? (2) por que é chamado prior oráculo? (3) com que conhecimento seria admissível no teorema padrão? (4) por que não pode ser estimado da mesma amostra sem correção?

**Solução.** Insira a marginal $P_W$ no logaritmo: $\log[dQ_S/dP]=\log[dQ_S/dP_W]+\log[dP_W/dP]$. A esperança do primeiro termo é MI entre resultado e amostra; a do segundo é a KL da marginal para o prior. O mínimo é atingido por $P=P_W$, mas essa distribuição depende do mecanismo de aprendizagem e da distribuição de amostras, por isso é oráculo. Seria admissível se conhecida independentemente antes de observar a amostra certificada. Estimá-la com a mesma amostra torna o prior dependente dos dados e requer dividir dados ou aplicar uma correção formal.

## Exercício 6. Python: viés de seleção e certificado PAC-Bayes

Execute `M12_generalization_experiments.py`. O script compara a seleção adaptativa entre 32 hipóteses igualmente boas com a cota de MI, acompanha o efeito da temperatura e confere a decomposição exata da KL média. Também compara risco empírico Gibbs, risco de teste diagnóstico e certificado PAC-Bayes-kl para um classificador linear estocástico; encontra a variância posterior que minimiza o certificado e compara inversão exata da KL binária à corolária de raiz quadrada.

Explique por que o risco de teste não faz parte do certificado.

**Resposta.** O certificado é calculado a partir da amostra de treino, do prior independente e da complexidade posterior, com uma garantia probabilística sobre o risco populacional. O risco de teste do script é apenas uma medida diagnóstica obtida em dados finitos; incluí-lo no certificado mudaria o procedimento e as hipóteses da garantia.

## Bônus. Prior válido aprendido em parte dos dados

Divida a amostra em $S_0$ e $S_1$. Construa $P_{S_0}$ a partir de $S_0$, treine $Q_{S_0,S_1}$ e, condicionado em $S_0$, enuncie um limite PAC-Bayes para o subconjunto independente $S_1$. Explique o compromisso entre a qualidade do prior e o tamanho da amostra de certificação.

**Orientação.** Condicionado em $S_0$, o prior fica fixo e independente de $S_1$; aplique o teorema PAC-Bayes a $S_1$. Um $S_0$ maior pode melhorar o prior, mas deixa menos observações independentes para certificar o risco.
