# Módulo 4 — Exercícios

## E1. Invariância a deslocamento comum

Mantenha $q$, $k$ e as frequências fixos. Prove que deslocar ambas as posições por $c$ não altera o produto escalar RoPE.

**Solução.**

$$
(R_{m+c}q)^T(R_{n+c}k)=q^TR_{m+c}^TR_{n+c}k=q^TR_{n-m}k.
$$

Usamos $R_a^T=R_{-a}$ e a lei de grupo $R_aR_b=R_{a+b}$. Assim, $R_{m+c}^TR_{n+c}=R_{-(m+c)}R_{n+c}=R_{n-m}$.

## E2. Cobertura espectral

Para $D=64$, conte os pares que completam ao menos uma volta na posição 4096 para bases 10.000, 150.000 e 500.000.

**Solução.** O par rotativo $i=0,\ldots,D/2-1$ tem frequência $\theta_i=\text{base}^{-2i/D}$. Completa uma volta quando $L\theta_i\ge2\pi$, ou

$$i\le\frac D2\frac{\ln(L/2\pi)}{\ln(\text{base})}.$$

Para $D=64$ e $L=4096$, o lado direito é aproximadamente 22,52, 17,40 e 15,80. Contando índices inteiros desde zero, são **23, 18 e 16 pares**. Isso mede cobertura de fase na janela escolhida, não uma contagem rígida de posições distinguíveis.

## E3. Cenário YaRN

Com base 150.000, fator 32, $D=64$, comprimento de referência 4096, $\beta_{fast}=32$ e $\beta_{slow}=1$, calcule a rampa e os fatores de escala.

**Solução.** Substituir nas fórmulas originais dos limites da rampa gpt-oss resulta em `low≈8.0928` e `high≈17.3980`. Os pares $i=0,\ldots,8$ mantêm as frequências originais (9 pares); $i=9,\ldots,17$ ficam na transição (9); e $i=18,\ldots,31$ são interpolados por completo (14). Com `truncate=True`, os limites armazenados são `8/18`, mantendo a mesma partição inteira.

O fator de atenção é $a=1+0{,}1\ln32=1{,}346574$. Se $q$ e $k$ recebem esse fator, a bilinearidade dá $(aq)^T(ak)=a^2q^Tk$; portanto o fator do score é $a^2=1{,}813260$, não $a$.

## E4. M-RoPE para texto

Mostre que coordenadas $(m,m,m)$ produzem a mesma saída que RoPE 1D padrão.

**Solução.** M-RoPE atribui pares rotativos a eixos como tempo, altura e largura. Um token de texto usa coordenadas $(m,m,m)$; assim, cada par com frequência $\theta_i$ recebe ângulo $m\theta_i$, independentemente do eixo atribuído. Concatenar todos os pares reproduz exatamente RoPE 1D padrão. Há diferença apenas quando um token multimodal tem coordenadas diferentes entre eixos.

## E5. [Projeto]

Escolha um modelo de pesos abertos com configuração publicada. Reconstrua seu espectro de frequências e escreva três listas separadas: o que decorre da configuração, o que decorre do código de implementação e o que exige um relatório técnico.

**Orientação.** O notebook de demonstração do módulo 4 oferece pontos de partida nas seções “Demo 1” e “Demo 2”; não representa uma auditoria completa. Registre a revisão exata da configuração e do código, calcule o espectro com essas fontes e mantenha explícita a distinção entre configuração declarada, comportamento implementado e afirmações que dependem de documentação técnica.
