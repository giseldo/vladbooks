# Módulo 11 — Exercícios

## Exercício 1. Balanço exato de massa

Para $p=(0{,}40,0{,}30,0{,}15,0{,}10,0{,}05)$ e $q=(0{,}25,0{,}35,0{,}20,0{,}10,0{,}10)$, calcule $\alpha$, a distribuição residual e a distribuição final emitida.

**Solução.** A massa aceita é a sobreposição

$$\min(p,q)=(0{,}25,0{,}30,0{,}15,0{,}10,0{,}05),\qquad\alpha=0{,}85.$$

A massa-alvo ausente é $(p-q)_+=(0{,}15,0,0,0,0)$. Dividi-la pela probabilidade de rejeição $1-\alpha=0{,}15$ dá $r=(1,0,0,0,0)$. A distribuição emitida é

$$\min(p,q)+(1-\alpha)r=(0{,}40,0{,}30,0{,}15,0{,}10,0{,}05)=p.$$

Normalizar esse residual — em vez de simplesmente amostrar de novo de $p$ — corrige a distribuição após a rejeição.

## Exercício 2. Varredura do comprimento de proposta

Use $S=E/(1+\gamma c)$ com $\alpha=0{,}8$, $c=0{,}1$ e $\gamma\le9$. Depois avalie o ponto ilustrativo $\gamma=1$, $\alpha=0{,}875$, $c=0{,}05$.

**Solução.** O comprimento esperado emitido, contando propostas aceitas e um token de correção ou bônus, é

$$E_\gamma=1+\alpha+\cdots+\alpha^\gamma=\frac{1-\alpha^{\gamma+1}}{1-\alpha}.$$

Para $\alpha=0{,}8$, os valores de $S$ para $\gamma=1,\ldots,9$ são 1,6364; 2,0333; 2,2708; 2,4011; 2,4595; **2,4696**; 2,4477; 2,4050; e 2,3490. O pico ocorre em $\gamma=6$, com $E=3{,}951424$: depois disso, o ganho de aceitação deixa de compensar o trabalho extra do modelo draft. Para o ponto MTP, $E=1+0{,}875=1{,}875$ e o denominador é 1,05, portanto $S=1{,}78571$. São resultados do modelo de custo dado, não medições universais de runtime.

## Exercício 3. Escada de payload

Reproduza os payloads BF16, FP8, semelhantes a NVFP4 e MXFP4 e W4 ideal para pesos 8B a 3,35 TB/s. Aplique $S=2{,}83790769$ ao BF16 e $S=1{,}78571$ à linha de 4,5 GB.

**Solução.** Oito bilhões de pesos ocupam 16 GB em BF16, 8 GB em FP8, 4,5 GB no cenário semelhante a NVFP4 com overhead, 4,25 GB na linha semelhante a MXFP4 e 4 GB com packing ideal de 4 bits. Para $Q=3{,}35\cdot10^{12}/W$:

| Formato | Payload, GB | $Q$, tokens/s |
|---|---:|---:|
| BF16 | 16,00 | 209,38 |
| FP8 | 8,00 | 418,75 |
| NVFP4 semelhante | 4,50 | 744,44 |
| MXFP4 semelhante | 4,25 | 788,24 |
| W4 ideal | 4,00 | 837,50 |

Os fatores dão $209{,}375\cdot2{,}83790769\approx594{,}19$ tokens/s e $\frac{3{,}35\cdot10^{12}}{4{,}5\cdot10^9}\cdot(1{,}875/1{,}05)\approx1329{,}37$ tokens/s. Isso combina um teto de streaming de pesos com um cenário de custo relativo fixo; kernels reais, tráfego KV e aceitação podem impedir ganhos multiplicativos.

## Exercício 4. [Projeto]

Comece pela Demo 1 em CPU: probabilidades do próximo token dependem do token anterior e um lote armazenado contém todas as distribuições-alvo para um ciclo. Compare a lei conjunta empírica dos dois primeiros tokens com o valor exato e varie tabela draft e comprimento da proposta. Informe chamadas ao modelo-alvo e tokens emitidos por chamada, incluindo amostragem comum como referência. Explique por que a contagem de chamadas não é tempo decorrido. Com um modelo local adequado, meça opcionalmente ITL, goodput e comprimento aceito em três níveis de concorrência.

**Orientação.** A demonstração do notebook do módulo 11, seção “Demo 1”, é o experimento inicial, não uma medição completa. Chamadas ignoram custo de draft, paralelismo, latência de rede e escalonamento; para runtime, fixe hardware, concorrência e carga.

## Exercício 5. [Projeto]

Na Demo 2, compare INT4 simétrico com uma grade semelhante a E2M1 em uma matriz de pesos. Informe MSE dos pesos, erro relativo da saída da camada e armazenamento ideal de códigos mais escalas. Mantenha os pesos fixos e altere a atividade de um canal de entrada. Por que o MSE dos pesos permanece, enquanto o erro da saída muda? Como extensão, compare dois checkpoints de baixa precisão numa tarefa fixa e retida, com caminho de execução comum, medindo qualidade, memória e throughput.

**Resposta.** O MSE dos pesos depende apenas dos pesos e do quantizador, que foram mantidos fixos. O erro da saída também depende das ativações: mudar a atividade de um canal altera quanto seus erros de peso contribuem para o produto da camada. A demonstração do projeto usa entradas pequenas e é apenas um ponto inicial.
