# Módulo 10 — Exercícios

## E1. A escada do cache KV

Derive a fórmula de bytes KV por token para atenção comum e recupere os valores para equivalente MHA de 70B, GQA Llama-3.3-70B, GQA Llama-3-8B e MLA DeepSeek-V3. Para GQA de 70B, calcule o payload do cache em 8K, 32K, 128K e 1M tokens e encontre quando se iguala aos 140 GB de pesos BF16.

**Solução.** Para atenção comum, $b_{KV}=2LH_{kv}d_hb$. Substituir as configurações dá **2.560, 320 e 128 KiB/token**. O cálculo MLA separado armazena coordenadas latentes e relacionadas a RoPE e resulta em **68,625 KiB/token**. Para GQA 70B, $b_{KV}=327.680$ bytes: o payload é 2,5 GiB em 8.192 tokens; 10 GiB em 32.768; 40 GiB em 131.072; e 305,176 GiB = 327,68 GB em um milhão. O cruzamento com 140 GB de pesos ocorre em

$$\frac{140\cdot10^9}{327.680}\approx\mathbf{427.246}\ \text{tokens}.$$

## E2. Roofline de decodificação com tráfego KV

Para um modelo BF16 de 8B, $W=16$ GB, $b_{KV}=128$ KiB/token, largura de banda de memória 3,35 TB/s e pico de 990 TFLOP/s, calcule os tetos de largura de banda com lote 1, a intensidade aritmética em 128K, os pontos de equilíbrio por lote e a penalidade de KV para lote 32 e contexto 8K.

**Solução.** O teto agregado é

$$Q(B,N)=\frac{B\,BW}{W+BNb_{KV}}.$$

Para lote 1, $Q(0)=209{,}375$, $Q(8K)=196{,}208$, $Q(128K)=100{,}965$ e $Q(1M)=\mathbf{22{,}778}$ tokens/s. Em 128K, a intensidade é 0,4822 FLOP/B para projeções, ou **2,55334 FLOP/B** incluindo QK/AV; o ridge é $990/3{,}35=295{,}52$ FLOP/B, portanto o ponto fica **115,74×** abaixo do ridge. Os pontos de equilíbrio são 14,90, 3,73 e 0,93 para 8K, 32K e 128K. Com $B=32$, 8K, o teto é 2.128,7 tokens/s, contra 6.700 tokens/s no ideal sem KV, redução de **3,15×**.

## E3. Reuso de prefixo e interferência entre fases

No cenário do notebook, compare prefill completo com cache hit que deixa um sufixo de 512 tokens; combine os limites inferiores de prefill e decodificação e mostre o efeito do particionamento em blocos.

**Solução.** As projeções custam 132,396 ms para o prompt completo e 8,275 ms para o sufixo, razão 16×. Incluindo atenção causal, são **150,168 ms** e **10,427 ms**, razão **14,402×**. A ilustração de escalonamento soma apenas os limites selecionados: $4{,}776+132{,}396=137{,}172$ ms contra $4{,}776+8{,}275=13{,}051$ ms. Isso não é previsão medida de ITL; blocos posteriores também atendem históricos mais longos.

Para um cálculo separado de custo de entrada, suponha gravação de prefixo a 1,25, leitura a 0,1 e sufixos sem cache. Uma solicitação aquecida custa $7680\cdot0{,}1+512=1280$ tokens equivalentes de preço-base, redução de 6,4×. Dez solicitações com uma gravação custam $7680(1{,}25+9\cdot0{,}1)+10\cdot512=21632$, contra 81920 sem cache: redução de **3,787×**. Saídas, expiração e gravações adicionais ficam fora da conta.

## E4. [Projeto]

Comece pela Demo 1 em CPU. Compare reserva de 4096 slots com páginas de 16 tokens em 500 comprimentos. Depois simule cinco solicitações para cada um de 100 usuários, com dez templates compartilhados no workload. Informe a fração de solicitações com hit e a fração de entrada reutilizada para escopos de cache compartilhado e por usuário. Varie a distribuição de comprimentos ou quantidade de templates e explique o efeito. Um experimento opcional de engine deve fixar chegadas, aquecimento, limites de compartilhamento e SLOs. Comparar prefill/decode compartilhado e desagregado exige dispositivos adequados e contabilização separada de transferência KV.

**Orientação.** A demonstração é um scaffold reprodutível em pequena escala, não uma medição de produção. Declare política de compartilhamento, distribuição de chegadas e o que conta como hit.

## E5. [Projeto]

Use a Demo 2 para comparar saídas de atenção antes e depois de quantização de ensino em 8 e 3 bits. Depois desloque a consulta para uma posição antes pouco importante. Teste ambas as políticas de retenção com orçamentos de 25%, 10% e 5%, declarando como arredonda a quantidade de tokens. Explique por que atenção passada não garante que uma resposta futura sobreviva.

Como extensão opcional, com um modelo adequado, acrescente um subconjunto pequeno e fixo do LongBench ou um experimento needle-in-a-haystack: insira um fato em um texto longo e peça sua recuperação. O segundo mede a recuperação daquele fato, não qualidade de contexto longo em geral. Registre texto, tokenizador, comprimento, profundidade de inserção, semente e regra de pontuação. “128K” é um comprimento escolhido, não uma versão universal de benchmark. Comparações reais KIVI/TurboQuant exigem implementações próprias e medições de memória e throughput; o quantizador didático não implementa esses métodos.
