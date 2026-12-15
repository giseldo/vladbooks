# Módulo 5 — Exercícios

## E1. Aritmética de cache híbrido

Para 36 camadas, $H_q=64$, $H_{kv}=8$, $d_h=64$, BF16 e contexto 131.072, calcule o cache totalmente completo e depois substitua 18 camadas por uma janela de 128. Conte uma sequência e apenas o payload K/V; suponha que os caches locais sejam limitados pela janela.

**Solução.** Cada token retido exige chave e valor em cada camada:

$$2H_{kv}d_h\cdot2\ \text{bytes}=2\cdot8\cdot64\cdot2=2048\ \text{B/token}.$$

O cache completo é $36\cdot131072\cdot2048=9$ GiB. Com 18 camadas completas e 18 camadas locais de janela 128, o total é $18(131072)(2048)+18(128)(2048)=4{,}5$ GiB mais 9 MiB, aproximadamente **4,509 GiB**.

## E2. Softmax online

Processe os logits `[2,1]` e `[3,0.5]` em dois blocos, com valores `[1,2]` e `[3,4]`. Reproduza $\ell_1=1{,}367879$, $n_1=1{,}735759$, fator de reescala $e^{-1}$ e saída 2,502297.

**Solução.** No primeiro bloco, o máximo $m_1=2$:

$$\ell_1=e^{2-2}+e^{1-2}=1+e^{-1}=1{,}367879,$$

$$n_1=1e^0+2e^{-1}=1{,}735759.$$

No segundo bloco, $m_2=3$, então $\ell_2=1+e^{-2{,}5}=1{,}082085$ e $n_2=3+4e^{-2{,}5}=3{,}328340$. Reescale os acumuladores anteriores por $e^{m_1-m_2}=e^{-1}$ e some o novo bloco. O resultado é $(e^{-1}n_1+n_2)/(e^{-1}\ell_1+\ell_2)=2{,}502297$.

## E3. Sink aprendido

Prove a equivalência a uma coluna extra de score constante $s$ e valor zero. Explique por que uma chave fixa comum não cria o mesmo score constante para todas as consultas.

**Solução.** Acrescente o logit $s$ aos scores comuns $z_i=q^Tk_i/\sqrt{d_h}$ e associe-o ao valor $v_s=0$. A saída é

$$O=\frac{e^s0+\sum_i e^{z_i}v_i}{e^s+\sum_i e^{z_i}}=\frac{\sum_i e^{z_i}v_i}{e^s+\sum_i e^{z_i}}.$$

Uma chave fixa $k_s$ produz score $q^Tk_s/\sqrt{d_h}$, dependente de $q$; não é constante para consultas arbitrárias.

## E4. Agrupamento GQA

Com $H_q=8$ e $H_{kv}=2$, mostre que repetição consecutiva corresponde à fórmula agrupada, enquanto repetir o array inteiro muda a atribuição das cabeças.

**Solução.** O tamanho do grupo é $g=H_q/H_{kv}=4$, então a cabeça de consulta $h$ usa a cabeça KV $\lfloor h/4\rfloor$: cabeças 0–3 usam KV0 e 4–7 usam KV1. Para cabeças KV `[10,20]`, a expansão correta é `repeat_interleave(4): [10,10,10,10,20,20,20,20]`; repetir o array inteiro em quatro vezes intercala atribuições incorretas.

## E5. [Projeto]

Em uma GPU, compare atenção PyTorch ingênua com o backend SDPA/Flash disponível para $N=1K,2K,4K,8K$. Registre tempo, memória de pico e erro em relação a uma referência float64.

**Orientação.** As demonstrações do notebook de projeto do módulo 5 dão exemplos iniciais, não substituem a comparação completa. Use entradas, máscaras e precisão iguais, aqueça os kernels, sincronize CUDA em torno da medição e informe se projeções, máscaras e alocação do cache estão incluídas.

## E6. Máscara depois de um prefixo

Para consulta na posição 5 e chaves 0–5, escreva as máscaras completa e de janela $W=3$. Compare com `tril(ones(1, 6))`.

**Solução.** A causalidade usa posições absolutas: uma chave é visível quando $k\le5$. A linha da máscara completa é `[1,1,1,1,1,1]`. Com janela 3, também se exige $5-3+1\le k$, mantendo as chaves 3, 4 e 5: `[0,0,0,1,1,1]`. `tril(ones(1,6))` usa índices locais e não representa por si só as posições absolutas após um prefixo em cache.

## E7. Absorção de MLA

Use $A\in\mathbb R^{6\times4}$, $B\in\mathbb R^{5\times4}$, sete latentes de dimensão 4 e três consultas de dimensão 6. Compare scores e saídas antes e depois de mover as projeções; depois acrescente o ramo posicional. Explique por que absorver a rotação na consulta depende da posição da chave.

**Solução.** Empilhe as consultas nas linhas de $Q\in\mathbb R^{3\times6}$ e latentes nas linhas de $C\in\mathbb R^{7\times4}$. O caminho direto forma $K=CA^T$ (7×6) e $V=CB^T$ (7×5); os scores de conteúdo são $QK^T=QAC^T$. O caminho reorganizado calcula $QA$ (3×4) e então scores 3×7. Com os mesmos scores posicionais, escala, máscara e softmax, os pesos $P$ (3×7) coincidem. Para os valores, $PV=P(CB^T)=(PC)B^T$: mistura-se primeiro o latente de dimensão 4 e depois se expande para dimensão 5. Com projeção de saída $O$, também se pode pré-calcular $B^TO$.

Rotacionar chaves reconstruídas altera a consulta efetiva para $A^TR_{n-m}^Tq$, que depende da posição $n$ da chave; não é possível calculá-la uma vez e reutilizá-la para todas as chaves. Um ramo posicional separado evita essa dependência específica. O notebook confere scores, valores e projeção de saída com tolerância $10^{-12}$ e inclui um contraexemplo que muda a posição da chave.
