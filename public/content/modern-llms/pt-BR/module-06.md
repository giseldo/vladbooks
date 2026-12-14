# Módulo 6. Normalização, ativações e anatomia de um bloco Transformer

*Modern LLMs · Aula do Módulo 6*

O Módulo 5 examinou como a atenção reúne informações entre posições e quanto esse trabalho custa. Porém, o vetor retornado pela atenção não é todo o novo estado do bloco. Ele se torna uma atualização em uma soma residual, após a qual outro ramo transforma as características atualizadas. Compreender o bloco significa acompanhar essas passagens, não apenas reconhecer as operações isoladamente.

Agora acompanharemos toda a construção: o estado transportado entre camadas, as entradas normalizadas usadas por seus ramos e a rede com gating que transforma cada posição. O conhecido diagrama do Módulo 3 ganhará um significado mais preciso. Ao final, também poderemos contabilizar seus parâmetros, das dimensões de cada matriz ao modelo completo.

**Antes de começar.** Você precisa conhecer projeções e conexões residuais do M3 e cabeças de atenção e GQA do M5. As equações usam vetores-coluna; o NumPy armazena tokens como linhas, portanto as matrizes de projeção multiplicam à direita.

**Caminhos de leitura**

- **Primeira leitura:** seção 1 → seções 4–10, pulando implementações expansíveis → seção 15 → seção 20. Verifique sua compreensão com os [testes do módulo](/courses/modern-llms/module-06/tests/) e os [exercícios 1–3](/courses/modern-llms/module-06/exercises/). Perguntas e exercícios sobre mHC dependem da seção 12 e pertencem a uma leitura posterior. Acompanhe as dimensões da seção 10 até o total do modelo. Esse caminho prepara para o M7.
- **Segunda leitura:** pontes B07/B08 nas seções 5/9, código na seção 13 e [notebook do módulo](/courses/modern-llms/module-06/notebooks/). Teste eixos de redução, entradas próximas de zero, baixa precisão e gradientes; resolva os [exercícios 1–3 e 6–7](/courses/modern-llms/module-06/exercises/).
- **Consulta:** as seções 2–3 apresentam história e conexões clássicas; as seções 11–12 introduzem alternativas elemento a elemento e múltiplos fluxos; as seções 16–17 ajudam a inspecionar arquiteturas reais. Os projetos 4–5 ampliam os experimentos.

## 1. As três tarefas ao redor da atenção

Em cada posição de token, o bloco recebe um estado $h\in\mathbb R^d$. A largura $d$ do modelo é o número de características desse estado. Um **fluxo residual** o transporta por camadas sucessivas. Cada conexão residual soma uma atualização aprendida de mesmas dimensões: $h+F(h)$.

A atenção lê entre posições. A **rede de propagação direta (FFN)** transforma cada posição separadamente, compartilhando seus pesos entre tokens. O processamento separado não torna sua entrada independente de contexto: a atenção já contribuiu com informações de outras posições acessíveis. A normalização controla a escala em que essas operações leem ou escrevem características. O token permanece na mesma posição, enquanto os números que representam seu conteúdo e contexto mudam.

Cada camada acrescenta novos vetores ao estado. Além das informações que esses vetores carregam, precisamos acompanhar a faixa numérica apresentada à operação seguinte. Medimos a escala usando a raiz da média dos quadrados:

$$
\operatorname{RMS}(h)=\sqrt{\frac1d\sum_{i=1}^d h_i^2}.
$$

O vetor $(1,-1)$ tem média zero, mas RMS igual a um. A elevação ao quadrado impede que sinais opostos escondam o tamanho das coordenadas.

Três perguntas orientam o módulo: que transformação uma normalização realiza, onde ela fica em relação à soma residual e quanto custa uma FFN com gating? Um exemplo de quatro coordenadas, uma pilha linear de 36 etapas e a contabilidade de parâmetros do Llama-3.1-8B tornarão as respostas concretas.

## 2. Como o bloco evoluiu

Esta seção histórica é opcional em uma primeira leitura. As equações dos projetos nomeados aparecem nas seções 5–12.

A LayerNorm (2016) normalizava as características de um exemplo sem coletar estatísticas do lote. O Transformer original a colocou depois da soma residual: **Post-LN**. Movê-la para a entrada da subcamada produz **Pre-LN**. Xiong et al. relacionaram o comportamento inicial dos gradientes resultante ao aquecimento da taxa de aprendizado no contexto estudado. Seus resultados não proíbem toda execução de treinamento Post-LN sem aquecimento. [Artigo](https://arxiv.org/abs/2002.04745).

A RMSNorm (2019) removeu a subtração da média. Seus autores relataram qualidade comparável e reduções de tempo de execução de 7–64% nos sistemas testados. Essa faixa não é uma estimativa para um decodificador atual: a economia depende da carga de trabalho e da implementação. [RMSNorm](https://arxiv.org/abs/1910.07467).

Variantes de GLU introduziram duas projeções de FFN cujas saídas se multiplicam. DeepNorm alterou o escalonamento residual e a inicialização para redes profundas. Peri-LN coloca normalizações dos dois lados de uma subcamada; OLMo2 normaliza sua saída antes da soma. DyT e DyISRU investigam alternativas elemento a elemento à normalização de características, enquanto mHC muda as conexões entre fluxos residuais. Essas escolhas afetam partes diferentes do grafo e podem coexistir.

## 3. Três analogias clássicas úteis

A LayerNorm se assemelha à padronização por exemplo, mas não é branqueamento: ela não estima uma matriz de covariância completa nem gira a base das características. A RMSNorm mantém apenas o controle de escala. A analogia com pré-condicionamento é, portanto, local e prática: normalizadores mantêm mais previsível a faixa numérica vista por matrizes posteriores.

Atualizações residuais se assemelham a passos de Euler:

$$
h_{l+1}=h_l+F_l(h_l).
$$

Essa perspectiva é útil para perguntar qual é o tamanho de uma atualização e como erros se acumulam com a profundidade. Não é um modelo exato de tempo contínuo porque as funções mudam de camada para camada e o tamanho do passo não precisa ser pequeno.

FFNs com gating ilustram uma terceira ideia: interação multiplicativa. Duas projeções aprendidas separadamente são multiplicadas elemento a elemento, de modo que a entrada controla tanto o que é representado quanto a intensidade com que passa. Sem uma não linearidade, o produto de duas projeções lineares seria quadrático na entrada. Um gate SiLU torna isso uma interação não linear dependente da entrada; seu custo inclui uma terceira projeção. Isso explica o mecanismo sem supor uma vantagem universal em qualquer largura ou orçamento de parâmetros.

## 4. Um bloco faz duas atualizações residuais sucessivas

Em uma soma residual, dois vetores se encontram: o estado de entrada e a atualização calculada por um ramo. Um normalizador pode atuar em vários pontos desses caminhos, portanto ajuda começar com uma organização específica. Em **Pre-LN**, a atenção lê uma versão normalizada do estado, enquanto o estado original segue pelo caminho direto até a soma. A FFN então lê o estado **após** a atualização da atenção:

$$
\tilde h_l=h_l+\operatorname{Attn}(N_{l,1}(h_l)),
$$
$$
h_{l+1}=\tilde h_l+\operatorname{FFN}(N_{l,2}(\tilde h_l)).
$$

Aqui, $l$ identifica a camada, e $N_{l,1},N_{l,2}$ são seus dois normalizadores. Leia a primeira linha como dois caminhos pelo cálculo. O caminho direto transporta o estado inalterado até a soma. O outro o normaliza e permite que a atenção calcule uma atualização. Portanto, Pre-LN não substitui o fluxo residual por um fluxo normalizado; normaliza o que o ramo lê.

A segunda linha repete essa organização após a primeira soma. Atenção e FFN são ramos sequenciais, não duas funções independentes do $h_l$ original. A FFN pode usar informações que a atenção acabou de trazer ao estado. Sua representação intermediária pode ser mais larga, mas sua atualização final precisa retornar à largura residual para que a soma esteja definida.

![VIZ m6/01 — a atenção atualiza o estado primeiro; a FFN lê o estado atualizado.](assets/modern-llms/en/module-06/m6_01_block_bus.svg)
*A atenção atualiza o estado primeiro; a FFN lê o estado atualizado.*

Os mesmos caminhos importam quando diferenciamos o bloco. Uma pequena mudança na entrada chega diretamente à saída pela soma e também muda a atualização calculada pelo ramo. Ambos os efeitos precisam ser incluídos. A conexão residual não elimina a dependência do ramo em relação à entrada.

Para uma função de valores vetoriais, a **jacobiana** reúne todas as derivadas parciais: sua entrada $J_{ij}$ informa como a coordenada $i$ da saída muda quando a coordenada $j$ da entrada muda. Com $h,F(h)\in\mathbb R^d$, ela é uma matriz $d\times d$. Diferenciar um passo residual $h^+=h+F(h)$ fornece $J=I+J_F(h)$, em que $I$ é a matriz identidade e $J_F$ é a jacobiana do ramo. Esse caminho direto é útil, mas a soma não precisa ser bem condicionada. Tomar $F(h)=-h$ fornece $J=0$. Tampouco um desvio direto torna descartável um ramo treinado. Removê-lo muda uma função aprendida e exige uma verificação de qualidade.

## 5. O que LayerNorm e RMSNorm calculam

Deixe o grafo residual de lado por um momento e inspecione o próprio normalizador. Ele calcula uma estatística a partir das coordenadas do vetor que recebe. Essa estatística pertence à entrada atual: outro token recebe um denominador calculado novamente.

Para um vetor de token $x\in\mathbb R^d$, defina sua média e variância das características:

$$
\mu=\frac1d\sum_i x_i,\qquad \sigma^2=\frac1d\sum_i(x_i-\mu)^2.
$$

Calcular uma estatística a partir de várias coordenadas é uma **redução**. O divisor é $d$, não a correção $d-1$ da variância amostral. As duas normalizações são:

$$
\operatorname{LN}(x)_i=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i,
$$
$$
\operatorname{RMSNorm}(x)_i=\gamma_i\frac{x_i}{\sqrt{d^{-1}\sum_jx_j^2+\epsilon}}.
$$

Os vetores aprendidos $\gamma,\beta$ reescalam e deslocam características; $\epsilon>0$ mantém o denominador afastado de zero. Nossa definição de RMSNorm tem uma escala e nenhum viés. Ambas as reduções operam sobre as características de um token, não entre tokens ou ao longo do lote.

Há duas fontes distintas de variação aqui. As estatísticas são calculadas a partir de cada vetor de entrada, enquanto os coeficientes aprendidos são parâmetros do modelo compartilhados entre tokens em uma passagem direta. Aprender uma escala após a normalização não desfaz a operação. Isso permite que o modelo escolha como usar características após seu reescalonamento dependente da entrada.

Para $x=(2,-1,3,0)$, $\gamma=1$, $\beta=0$ e $\epsilon=10^{-6}$, temos $\mu=1$, $\sigma^2=2.5$ e $\operatorname{RMS}(x)=\sqrt{3.5}$. As saídas são aproximadamente:

$$
\operatorname{LN}(x)=(0.632,-1.265,1.265,-0.632),
$$
$$
\operatorname{RMSNorm}(x)=(1.069,-0.535,1.604,0).
$$

Antes de sua escala aprendida, a RMSNorm preserva sinais e razões entre coordenadas, mas não impõe média zero. Um vetor constante não nulo distingue as normalizações: a LayerNorm centralizada retorna zero antes de sua etapa afim, enquanto a RMSNorm não.

O exemplo de quatro coordenadas torna visíveis a centralização e o reescalonamento. Outra parte da fórmula pode passar despercebida em magnitudes comuns de entrada: a pequena adição ao denominador. Perto de zero, ela deixa de ser uma pequena correção e se torna uma influência importante na transformação.

### Épsilon importa perto de zero

Antes da multiplicação por $\gamma$, o ganho de normalização é no máximo $1/\sqrt\epsilon$. Para RMS de entrada $10^{-3}$, ele é 707,1 com $\epsilon=10^{-6}$ e 301,5 com $10^{-5}$. Isso limita o multiplicador, não todas as coordenadas de saída aprendidas.

A invariância exata a escalonamento positivo exige $\epsilon=0$ e um vetor não nulo. Com épsilon positivo fixo:

$$
\frac{cx}{\sqrt{c^2\operatorname{RMS}(x)^2+\epsilon}}
=\frac{x}{\sqrt{\operatorname{RMS}(x)^2+\epsilon/c^2}},\qquad c>0.
$$

A invariância aproximada exige tanto $\operatorname{mean}(x^2)\gg\epsilon$ quanto $c^2\operatorname{mean}(x^2)\gg\epsilon$. Um $c$ positivo muito pequeno pode violar a segunda condição mesmo quando a entrada original é grande. O notebook inclui um contraexemplo próximo de zero.

A elevação ao quadrado em FP16 pode sofrer overflow ou underflow **antes** da redução. Promover apenas a média não recupera informações perdidas; promova a entrada antes de elevá-la ao quadrado. Nossa ponte trabalha em pelo menos FP32 e preserva entradas FP64. Uma implementação de modelo pode escolher outro contrato: gpt-oss usa FP32 explicitamente.

**Segunda leitura: RMSNorm de NumPy a PyTorch, incluindo gradientes**

### NumPy → PyTorch · B07 — RMSNorm: redução, tipo numérico e autograd

Compare entradas de ponto flutuante finitas `[..., D]`, `D>0`, e um peso opcional `[D]`, com `eps>0` finito. Comparações com a API usam tipo de ponto flutuante e dispositivo comuns para entrada e peso. Quadrados, sua soma e a saída precisam caber no formato de trabalho; ser apenas finito em FP64 não garante isso. O NumPy expõe a redução, enquanto o PyTorch acrescenta autograd.


```python
import numpy as np
import torch
import torch.nn.functional as F
```

#### 1. Implementação explícita em NumPy

```python
def numpy_rms_norm(x: np.ndarray, weight: np.ndarray | None = None, *, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim == 0 or x.shape[-1] == 0 or not np.isfinite(x).all() or not np.isfinite(eps) or eps <= 0:
        raise ValueError("x must be finite and eps positive")
    work = x.astype(np.float64, copy=False)
    y = work / np.sqrt(np.mean(work * work, axis=-1, keepdims=True) + eps)
    if weight is not None:
        w = np.asarray(weight, dtype=np.float64)
        if w.shape != (x.shape[-1],) or not np.isfinite(w).all():
            raise ValueError("weight must be finite with shape [D]")
        y = y * w
    return y.astype(x.dtype, copy=False) if np.issubdtype(x.dtype, np.floating) else y
```

A referência NumPy expõe a média dos quadrados na última dimensão, $\epsilon$, a raiz quadrada recíproca e a escala aprendida por coordenada.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_rms_norm_explicit(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    if not x.is_floating_point() or x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError("x must be floating with a nonempty last axis")
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    work = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    rms_inv = torch.rsqrt(work.square().mean(dim=-1, keepdim=True) + eps)
    y = work * rms_inv
    if weight is not None:
        if weight.shape != (x.shape[-1],):
            raise ValueError("weight must have shape [D]")
        y = y * weight.to(work.dtype)
    return y.to(x.dtype)
```

O caminho explícito amplia FP16/BF16 para FP32 **antes de elevar ao quadrado** e restaura o tipo da entrada após o ganho. FP64 permanece FP64 para verificações de derivadas.

#### 3. API otimizada ou de biblioteca do PyTorch

```python
def torch_rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None, *, eps: float = 1e-6) -> torch.Tensor:
    return F.rms_norm(x, [x.shape[-1]], weight=weight, eps=eps)
```

`F.rms_norm` transfere a redução para um operador de biblioteca que pode usar uma implementação otimizada.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Redução | `np.mean(..., axis=-1)` | `mean(dim=-1)` |
| Raiz recíproca | `1 / np.sqrt` | `torch.rsqrt` |
| Peso | array `[D]` por broadcasting | parâmetro aprendido `[D]` |
| Acumulação | referência float64 | caminho explícito: pelo menos FP32; verificar API separadamente |
| Gradiente | nenhum | verificado com `gradcheck` |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(7)
x_np = rng.standard_normal((3, 5)); w_np = rng.standard_normal(5)
np_out = numpy_rms_norm(x_np, w_np, eps=1e-6)
x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
w = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
explicit = torch_rms_norm_explicit(x, w, eps=1e-6)
api = torch_rms_norm(x, w, eps=1e-6)
np.testing.assert_allclose(np_out, explicit.detach().numpy(), rtol=1e-10, atol=1e-10)
torch.testing.assert_close(api, explicit, rtol=1e-10, atol=1e-10)
assert torch.autograd.gradcheck(lambda a, b: torch_rms_norm_explicit(a, b, eps=1e-6), (x, w))
for a, b in zip(torch.autograd.grad(explicit.square().sum(), (x, w)),
                torch.autograd.grad(api.square().sum(), (x, w))):
    torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)
for dtype in (torch.float16, torch.bfloat16):
    large = torch.full((2, 8), 1000.0, dtype=dtype)
    torch.testing.assert_close(torch_rms_norm_explicit(large), torch.ones_like(large))
print("B07 explicit NumPy / PyTorch / F.rms_norm: PASS")
```

Arquivo executável completo: `m06_block_bridges.py`

## 6. A posição da normalização muda o grafo de cálculo

Saber o que um normalizador calcula é apenas metade da descrição de um bloco. Também precisamos identificar o vetor sobre o qual ele atua. Normalizar a entrada de um ramo, uma atualização concluída e uma soma residual produz cálculos diferentes, mesmo quando a fórmula de normalização é idêntica. As organizações a seguir separam essas escolhas.

Seja $F$ uma subcamada de atenção ou FFN e $N$ um normalizador.

| Posição | Passo residual | O que é normalizado? |
|---|---|---|
| Post-LN | $h^+=N(h+F(h))$ | O estado atualizado |
| Pre-LN | $h^+=h+F(N(h))$ | A entrada do ramo |
| Peri-LN | $h^+=h+N_{out}(F(N_{in}(h)))$ | Ambas as extremidades do ramo |
| Estilo OLMo2 | $h^+=h+N_{out}(F(h))$ | Apenas a saída do ramo |

![VIZ m6/02 — localize cada normalização em relação a F e à soma residual.](assets/modern-llms/en/module-06/m6_02_norm_placements.svg)
*Localize cada normalização em relação a F e à soma residual.*

Em Post-LN, o estado e a atualização são somados primeiro; a normalização atua então sobre toda a soma. Sua jacobiana é $J_N(I+J_F)$, portanto uma mudança que chega por qualquer um dos caminhos passa pelo normalizador antes de alcançar a próxima camada.

Pre-LN, por sua vez, prepara a entrada do ramo e deixa o caminho direto fora da normalização. A magnitude da nova soma residual não é fixada por essa normalização de entrada. Aplicar a regra da cadeia fornece $J_{F\circ N}(h)=J_F(N(h))J_N(h)$. A jacobiana completa é, portanto, $I+J_F(N(h))J_N(h)$: o termo de identidade direta permanece fora do produto. Essas fórmulas identificam caminhos diferentes de gradiente; nenhuma garante boa otimização para toda inicialização e todo otimizador.

Peri-LN mantém intacto o caminho residual direto enquanto normaliza ambas as extremidades do ramo. A normalização de entrada prepara o que a subcamada lê; a de saída controla a contribuição somada, embora escalas de saída aprendidas possam mudar seu tamanho. O estado acumulado continua sendo um termo separado na soma. O artigo relata experimentos de até 3,2 bilhões de parâmetros. OLMo2 não tem a normalização de entrada pareada, portanto sua organização apenas na saída não deve ser chamada de Peri-LN. [Peri-LN](https://arxiv.org/abs/2502.02732); [código OLMo2](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/olmo2/modeling_olmo2.py).

### Um experimento controlado de escala na passagem direta

Podemos isolar o efeito do posicionamento sem treinar um modelo de linguagem. Mantenha apenas um mapeamento linear dentro do ramo e observe a magnitude do estado ao longo da profundidade. Reutilizar a entrada e as matrizes de pesos entre as organizações torna a comparação uma comparação de caminhos computacionais, não de diferentes amostras aleatórias.

Usando a semente 5, amostre independentemente as 256 coordenadas de $h_0$ de uma distribuição normal padrão e gere 36 matrizes independentes $W_l$ com entradas de $\mathcal N(0,1/256)$. Reutilize a mesma entrada e as mesmas matrizes em três recorrências:

$$
\begin{aligned}
\text{none: }&h_{l+1}=h_l+W_lh_l,\\
\text{pre: }&h_{l+1}=h_l+W_lU(h_l),\\
\text{post: }&h_{l+1}=U(h_l+W_lh_l).
\end{aligned}
$$

Aqui, $U(x)=x/\max(\operatorname{RMS}(x),10^{-12})$. Ela não tem escala aprendida e usa um piso no denominador, em vez de épsilon aditivo. Na etapa 36, a RMS é aproximadamente **412.442**, **6,423** e **1**, respectivamente.

![VIZ m6/03 — uma entrada e uma pilha de pesos isolam o posicionamento; o eixo vertical é logarítmico.](assets/modern-llms/en/module-06/m6_03_depth_variance.png)
*Uma entrada e uma pilha de pesos isolam o posicionamento; o eixo vertical é logarítmico.*

Interprete as curvas por meio de suas recorrências. Sem normalização, um estado maior é fornecido diretamente ao próximo ramo linear e sua saída é somada novamente. Na organização pré, o ramo recebe uma entrada normalizada, mas o estado residual continua acumulando atualizações. Sua RMS, portanto, não precisa permanecer igual a um. A organização pós normaliza toda a soma após cada etapa, produzindo RMS unitária por construção.

A curva plana não é evidência de que uma organização venceu uma comparação de treinamento. Esse experimento mede a escala da passagem direta em um sistema residual com ramos lineares: não há perda, atualização de aprendizado, ativação não linear no ramo nem ganho de normalização aprendido. Manter fixa a magnitude do estado e tornar um modelo fácil de treinar são perguntas diferentes. O notebook também compara Pre-LN e Peri-LN em uma pilha congelada de atenção–FFN.

## 7. Normalização Q/K: verifique a equação e o eixo

Até agora, a normalização atuou sobre o estado do token ou sobre a atualização de uma subcamada. Consultas e chaves ficam mais para dentro do cálculo de atenção. Elas são produzidas por projeções aprendidas, que podem mudar os comprimentos dos vetores mesmo quando sua entrada é normalizada. Controlar o estado apresentado à atenção não fixa, por si só, a escala das pontuações que a atenção calculará.

Uma pontuação de atenção é $s_{ij}=q_i^\top k_j/\sqrt{d_h}$, com largura de cabeça $d_h$. Escalonar ambos os vetores por $c$ escalona a pontuação por $c^2$ e pode concentrar a softmax em pouquíssimas chaves.

A **QKNorm** original usa vetores normalizados por L2 e uma escala aprendida $\tau$:

$$
s_{ij}=\tau\left(\frac{q_i}{\|q_i\|_2}\right)^\top
\left(\frac{k_j}{\|k_j\|_2}\right).
$$

A escala substitui o fator usual $1/\sqrt{d_h}$. Implementações práticas protegem um comprimento zero com um estabilizador. Os autores relataram um ganho médio de 0,928 BLEU em cinco pares de tradução com poucos recursos sob seu protocolo. BLEU é uma métrica de tradução baseada em sobreposição com traduções de referência; esse ganho relatado diz respeito àquela configuração de avaliação. [QKNorm](https://arxiv.org/abs/2010.04245).

O rótulo “normalização Q/K” não basta para determinar a escala resultante das pontuações. A RMSNorm por cabeça é diferente da normalização L2: ignorando épsilon e escalas aprendidas, seus vetores têm comprimento $\sqrt{d_h}$. Ela define a média dos quadrados de suas coordenadas como um, em vez de definir o comprimento do vetor como um. Com o denominador usual da atenção, a pontuação se torna $\sqrt{d_h}\cos\theta_{ij}$, em vez de um produto escalar de vetores unitários. Mesmo com as mesmas direções, as diferenças de pontuação passadas à softmax podem, portanto, ter magnitude diferente.

O eixo também importa. Qwen3 normaliza dentro de cada cabeça. OLMo2 normaliza toda a projeção Q e, separadamente, toda a projeção K, antes de dividir as cabeças. Alterar uma cabeça pode, portanto, mudar os denominadores das outras no OLMo2. O notebook demonstra isso com duas cabeças de largura dois. [Qwen3](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/qwen3/modeling_qwen3.py); [OLMo2](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/olmo2/modeling_olmo2.py).

Esse acoplamento vem do denominador compartilhado, não da atenção trocando informações. Uma normalização por cabeça usa apenas as coordenadas dessa cabeça. Uma normalização sobre toda a projeção permite que outras cabeças influenciem sua escala. O eixo de redução é, consequentemente, parte da definição da operação, não uma escolha incidental de organização.

O **soft-capping** de logits, por sua vez, transforma pontuações calculadas como $s\mapsto c\tanh(s/c)$ para $c>0$. Ele limita as pontuações sem normalizar Q ou K. O recorte de gradientes pertence à otimização e não substitui nenhuma dessas operações da passagem direta.

## 8. Por que um gate acrescenta uma matriz

Voltemos ao bloco residual após a atenção. As informações do contexto acessível já entraram no estado em cada posição. A próxima tarefa é transformar essas características sem realizar outra troca entre tokens. Uma FFN convencional faz isso ampliando o vetor, aplicando uma não linearidade e projetando de volta para a largura residual:

$$
\operatorname{FFN}(x)=W_2\phi(W_1x),\qquad
W_1\in\mathbb R^{d_{ff}\times d},\quad W_2\in\mathbb R^{d\times d_{ff}}.
$$

A largura intermediária é $d_{ff}$; os vieses são omitidos aqui. Remover a não linearidade reduziria as duas matrizes a um único mapeamento linear. Não linearidades comuns são:

$$
\operatorname{ReLU}(z)=\max(0,z),\quad
\operatorname{GELU}(z)=z\Phi(z),\quad
\operatorname{SiLU}(z)=z\sigma(z),
$$

em que $\Phi$ é a função de distribuição acumulada da normal padrão e $\sigma(z)=1/(1+e^{-z})$. GELU e SiLU suprimem entradas negativas suavemente em vez de zerar toda a semirreta negativa.

A aproximação $z\sigma(1.702z)$ tem erro absoluto máximo de **0,020335** em relação à GELU exata em 4.001 pontos igualmente espaçados em $[-6,6]$. Essa é uma aproximação medida em uma grade especificada, não uma igualdade de funções.

![VIZ m6/04 — eixos compartilhados comparam ativações; um painel separado mostra o erro de aproximação da GELU.](assets/modern-llms/en/module-06/m6_04_activations.png)
*Eixos compartilhados comparam ativações; um painel separado mostra o erro de aproximação da GELU.*

Escolher uma não linearidade escalar é diferente de escolher a estrutura da subcamada. A FFN convencional aplica uma função de ativação fixa a cada característica intermediária. Uma FFN com gating acrescenta outra projeção aprendida para calcular multiplicadores dependentes da entrada para essas características. Assim, tanto as características quanto seus multiplicadores são recalculados a partir do estado atual.

Uma FFN com gating aprende duas projeções, $g=W_gx$ e $u=W_ux$, e depois multiplica suas saídas transformadas coordenada por coordenada. A SwiGLU é:

$$
\operatorname{SwiGLU}(x)=W_d\bigl(\operatorname{SiLU}(W_gx)\odot W_ux\bigr).
$$

Aqui, $\odot$ significa multiplicação elemento a elemento. Um ramo fornece características; o outro muda sua contribuição para essa entrada específica. Embora o gate dependa da entrada, $\operatorname{SiLU}(g)$ não é uma probabilidade nem um valor restrito a $[0,1]$. Somente após a interação dos dois ramos a terceira matriz $W_d$ combina seu produto e restaura a largura $d$ para a soma residual. ReGLU e GEGLU usam gates ReLU e GELU, respectivamente; Shazeer comparou essas variantes sob orçamentos equivalentes. [GLU Variants](https://arxiv.org/abs/2002.05202).

## 9. Contabilizar a SwiGLU e interpretar suas variantes

O ramo adicional tem um custo concreto em parâmetros. Duas matrizes de FFN sem viés custam $2dd_{ff}$ parâmetros; a SwiGLU custa $3dd_{ff}$. Manter a mesma largura intermediária aumentaria, portanto, o orçamento de matrizes. Uma comparação com orçamento equivalente ajusta essa largura em vez de tratar a nova projeção como gratuita. Igualar o custo de uma FFN convencional de largura $4d$ fornece:

$$
3dd_{ff}=2d(4d)\quad\Rightarrow\quad d_{ff}=\frac83d.
$$

Modelos reais podem escolher outra largura ou arredondá-la por razões de implementação. $8d/3$ é uma equivalência de orçamento, não parte da definição de SwiGLU.

![VIZ m6/05 — a projeção do gate passa pela SiLU, multiplica o ramo de expansão e alimenta a projeção de redução.](assets/modern-llms/en/module-06/m6_05_swiglu_gate.svg)
*A projeção do gate passa pela SiLU, multiplica o ramo de expansão e alimenta a projeção de redução.*

Isso define a construção geral SwiGLU, mas não especifica todos os detalhes de um checkpoint específico. Implementações podem mudar o coeficiente da sigmoide, limitar a faixa de um ramo ou introduzir um deslocamento. Agora passamos do mecanismo geral a uma dessas receitas, não a um requisito adicional para toda SwiGLU. A referência do gpt-oss usa uma variante específica:

$$
\bar g=\min(g,7),\qquad\bar u=\operatorname{clip}(u,-7,7),
$$
$$
a=\bar g\,\sigma(1.702\bar g)\odot(\bar u+1).
$$

Apenas a extremidade superior do gate é limitada; o ramo de expansão é limitado nos dois extremos. Isso define a ativação do checkpoint. Sua motivação de treinamento não pode ser estabelecida apenas pelo corpo de uma função. [Implementação fixada](https://github.com/openai/gpt-oss/blob/7b583341fe16729127f6d5b94a7b09ccae97e1a1/gpt_oss/torch/model.py).

No modelo, os ramos de gate e de expansão vêm de projeções diferentes e não precisam coincidir. Para facilitar o gráfico da função de duas entradas, considere o corte diagnóstico $g=u=z$. O produto antes da projeção de redução é:

| $z$ | $a$ |
|---:|---:|
| -9 | 0,000012019 |
| -2 | 0,064341377 |
| 0 | 0 |
| 2 | 5,806975869 |
| 7 | 55,999625026 |
| 9 | 55,999625026 |

![VIZ m6/06 — nesse corte o fator do gate satura perto de 7; o produto completo se aproxima de 56.](assets/modern-llms/en/module-06/m6_06_clamp_curve.png)
*Nesse corte o fator do gate satura perto de 7; o produto completo se aproxima de 56.*

Uma curva apenas do fator do gate não consegue reproduzir a tabela do produto. Em $z=-9$, um pequeno fator negativo do gate multiplica $-6$, produzindo um pequeno produto positivo. Em 7 e 9, as duas entradas limitadas coincidem exatamente.

**Segunda leitura: código de ativação estável e verificações de gradiente**

### NumPy → PyTorch · B08 — SwiGLU e uma variante limitada

Ambas as implementações mantêm explícitos os ramos de gate e de expansão. `alpha`, limitação opcional e o deslocamento do ramo de expansão são parâmetros visíveis.


```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_swiglu(
    gate: np.ndarray,
    up: np.ndarray,
    *,
    alpha: float = 1.0,
    gate_limit: float | None = None,
    up_limit: float | None = None,
    shift_up: float = 0.0,
) -> np.ndarray:
    gate, up = np.asarray(gate), np.asarray(up)
    if gate.shape != up.shape or not np.isfinite(gate).all() or not np.isfinite(up).all():
        raise ValueError("gate and up must be finite arrays of the same shape")
    if not np.isfinite(alpha) or not np.isfinite(shift_up):
        raise ValueError("alpha and shift_up must be finite")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (gate_limit, up_limit)):
        raise ValueError("limits must be finite and positive")
    g = gate.astype(np.float64, copy=False)
    u = up.astype(np.float64, copy=False)
    if gate_limit is not None:
        g = np.minimum(g, gate_limit)
    if up_limit is not None:
        u = np.clip(u, -up_limit, up_limit)
    sigmoid = np.exp(-np.logaddexp(0.0, -alpha * g))
    y = g * sigmoid * (u + shift_up)
    dtype = np.result_type(gate.dtype, up.dtype)
    return y.astype(dtype, copy=False) if np.issubdtype(dtype, np.floating) else y
```

Ambos os ramos permanecem visíveis: o gate passa por uma não linearidade semelhante à SiLU e multiplica o ramo de expansão. `alpha`, os limites e o deslocamento são parâmetros explícitos.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    alpha: float = 1.0,
    gate_limit: float | None = None,
    up_limit: float | None = None,
    shift_up: float = 0.0,
) -> torch.Tensor:
    if gate.shape != up.shape:
        raise ValueError("gate and up must have the same shape")
    if gate.dtype != up.dtype or not gate.is_floating_point() or gate.device != up.device:
        raise ValueError("gate and up must share a floating dtype and device")
    if not np.isfinite(alpha) or not np.isfinite(shift_up):
        raise ValueError("alpha and shift_up must be finite")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in (gate_limit, up_limit)):
        raise ValueError("limits must be finite and positive")
    dtype = torch.float32 if gate.dtype in (torch.float16, torch.bfloat16) else gate.dtype
    g, u = gate.to(dtype), up.to(dtype)
    if gate_limit is not None:
        g = g.clamp(max=gate_limit)
    if up_limit is not None:
        u = u.clamp(min=-up_limit, max=up_limit)
    return (g * torch.sigmoid(alpha * g) * (u + shift_up)).to(gate.dtype)
```

O NumPy usa `logaddexp` para uma sigmoide estável; o PyTorch usa `torch.sigmoid`, mantém autograd e amplia intermediários de meia precisão. A limitação não tem derivada comum em seus pontos de inflexão, portanto as verificações por diferenças finitas usam pontos dos dois lados.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Não linearidade | sigmoide explícita | `torch.sigmoid` |
| Limite do gate | `np.minimum` | `Tensor.clamp(max=...)` |
| Limite da expansão | `np.clip` | `Tensor.clamp(min=..., max=...)` |
| SwiGLU padrão | sem limites, `shift_up=0` | mesmo contrato |
| Gradientes | nenhum | autograd; pontos de inflexão testados separadamente |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(8)
g_np = rng.uniform(-4, 4, (3, 5)); u_np = rng.uniform(-4, 4, (3, 5))
kwargs = dict(alpha=1.702, gate_limit=7.0, up_limit=7.0, shift_up=1.0)
np_out = numpy_swiglu(g_np, u_np, **kwargs)
g = torch.tensor(g_np, dtype=torch.float64, requires_grad=True); u = torch.tensor(u_np, dtype=torch.float64, requires_grad=True)
t_out = torch_swiglu(g, u, **kwargs)
np.testing.assert_allclose(np_out, t_out.detach().numpy(), rtol=1e-10, atol=1e-10)
assert torch.autograd.gradcheck(lambda a, b: torch_swiglu(a, b, **kwargs), (g, u))
extreme = np.array([-1000., -9., 0., 9., 1000.])
with np.errstate(over='raise', invalid='raise'):
    stable = numpy_swiglu(extreme, np.ones_like(extreme), **kwargs)
np.testing.assert_allclose(stable, torch_swiglu(torch.tensor(extreme), torch.ones(5, dtype=torch.float64), **kwargs))
outside = torch.tensor([-9., 9.], dtype=torch.float64, requires_grad=True)
assert torch.autograd.gradcheck(lambda a: torch_swiglu(a, a, **kwargs), (outside,))
print("B08 forward + gradient: PASS")
```

Arquivo executável completo: `m06_block_bridges.py`

## 10. Das dimensões dos tensores a 8.030.261.248 parâmetros

Considere $V=128256$, $d=4096$, 32 camadas, $d_{ff}=14336$, 32 cabeças de consulta, 8 cabeças KV e dimensão de cabeça 128. O modelo não tem vieses e usa embeddings separados de entrada e saída.

Q e O têm, cada uma, $dH_qd_h$ entradas; K e V têm, cada uma, $dH_{kv}d_h$. Em geral:

$$
P_{attn}=2dH_qd_h+2dH_{kv}d_h.
$$

O relatório do Llama 3 lista as dimensões principais e arredonda o vocabulário para 128K. O valor exato $V=128256$ acima faz parte do nosso contrato fixo de contagem. [Relatório, Tabela 3](https://arxiv.org/html/2407.21783v3).

Com essa geometria, as matrizes de atenção custam:

$$
P_{attn}=2.5d^2=41{,}943{,}040.
$$

As matrizes SwiGLU custam:

$$
P_{ffn}=3d\,d_{ff}=176{,}160{,}768.
$$

Duas escalas RMSNorm acrescentam $2d=8192$. Portanto:

$$
P_{matrix}=13d^2=218{,}103{,}808,
$$

mas o bloco completo é:

$$
P_{block}=13d^2+2d=218{,}112{,}000.
$$

Com duas tabelas de embeddings e uma normalização final:

$$
2Vd+32P_{block}+d=8{,}030{,}261{,}248.
$$

![VIZ m6/07 — contabilidade exata de parâmetros](assets/modern-llms/en/module-06/m6_07_param_budget.svg)
*A estimativa matricial $13d^2$ e o bloco exato $13d^2+2d$ são mostrados separadamente.*

A FFN representa cerca de 80,8% do bloco completo. O termo final $d$ é a última escala RMSNorm. Vetores pequenos de normalização ainda pertencem a uma contagem exata de parâmetros.

Ativações, máscaras, caches e buffers rotativos não são parâmetros aprendidos nessa contabilidade. Compartilhar os pesos de entrada e saída substituiria $2Vd$ por $Vd$. O notebook verifica a fórmula contra os arrays reais de um pequeno bloco. O validador do repositório também soma a geometria 8B como tensores meta do PyTorch sem alocar seus pesos.

## 11. Alternativas elemento a elemento: DyT e DyISRU

O bloco principal já foi montado e contabilizado. No caminho de consulta, podemos revisitar uma escolha que até agora permaneceu fixa: calcular uma estatística compartilhada entre as características de um vetor. Em vez de mover uma normalização para outro ponto do grafo, poderíamos substituir essa redução por uma função que atua independentemente sobre cada coordenada? A **Dynamic Tanh (DyT)** calcula:

$$
\operatorname{DyT}(x)=\gamma\odot\tanh(\alpha x)+\beta,
$$

com um escalar aprendido $\alpha$ e vetores de características $\gamma,\beta$. Ela não tem denominador compartilhado: a saída de uma coordenada é independente das coordenadas vizinhas. O artigo relata resultados competitivos em várias configurações de visão e linguagem. [DyT](https://arxiv.org/abs/2503.10622).

Para a construção por trás da **DyISRU**, deixe de lado épsilon e parâmetros afins e escreva a normalização RMS como:

$$
\frac{\sqrt d\,x_i}{\sqrt{\sum_{j\ne i}x_j^2+x_i^2}}.
$$

Substitua a soma sobre as outras coordenadas por um parâmetro positivo aprendido $b$ e absorva $\sqrt d$ na escala:

$$
\operatorname{DyISRU}(x)=\gamma\odot\frac{x}{\sqrt{b+x^2}}+\beta,\qquad b>0.
$$

Essa é a construção desacoplada do artigo, não uma igualdade com RMSNorm vetorial para entradas arbitrárias. Uma maneira de aprender um $b$ positivo é otimizar um escalar irrestrito $r$ e definir $b=\operatorname{softplus}(r)=\log(1+e^r)$. Essa função é positiva para todo $r$ real finito em aritmética exata. O notebook usa uma implementação estável de biblioteca e acrescenta um pequeno piso para precisão finita. [Análise de DyISRU, versão 4](https://arxiv.org/html/2503.21708v4).

A construção acima explica como a nova função é obtida. Comparar sua forma com DyT é uma tarefa separada. Uma referência comum útil é seu comportamento perto de zero: igualar uma inclinação local permite comparar o que as funções fazem longe desse ponto sem afirmar que sejam idênticas.

Com ganho unitário e viés zero, as inclinações em zero são $\alpha$ para DyT e $1/\sqrt b$ para DyISRU. Escolher $\alpha=0.5$ e $b=4$ iguala essas inclinações. Isso não transfere um coeficiente ajustado de uma função para outra.

![VIZ m6/08 — inclinações iguais comparam formas; o ajuste escalar separado tem seu próprio objetivo.](assets/modern-llms/en/module-06/m6_08_dyt_family.png)
*Inclinações iguais comparam formas; o ajuste escalar separado tem seu próprio objetivo.*

A comparação anterior igualou inclinações locais. O experimento seguinte do curso, em vez disso, ajusta uma função a um alvo sobre uma amostra; ele tem seu próprio objetivo e não reutiliza o coeficiente da comparação de inclinações. Separadamente, amostre 200.000 valores normais padrão com semente 5 e ajuste $\tanh(\alpha x)$ a $x/\operatorname{RMS}(x)$. A grade tem 171 coeficientes de 0,3 a 2,0; o ganho permanece um e o viés zero. Seu melhor ponto é $\alpha\approx1.43$, com MSE **0,161704**. Essa é uma aproximação didática, não uma constante relatada no artigo nem um resultado de Transformer treinado.

Um estudo posterior de modelos de 1B por 1.000 etapas encontrou uma forte interação adversa entre Dynamic Erf e Muon; DyT não apresentou a mesma penalidade. Esse experimento limitado motiva verificar otimizador e ativação em conjunto, em vez de estabelecer uma classificação universal. [Estudo](https://arxiv.org/abs/2604.01563).

## 12. Vários fluxos residuais: o que mHC restringe

As alternativas anteriores mudaram uma transformação dentro do ramo, mantendo o grafo residual. Podemos fazer outra pergunta: cada token precisa ter apenas um fluxo de estado entre subcamadas? Múltiplos fluxos mudam o que é conectado ao redor de um ramo, em vez de fornecer mais uma fórmula para normalizar sua entrada.

Hyper-Connections transportam $n$ fluxos. Coloque seus estados nas linhas de $X\in\mathbb R^{n\times d}$; uma matriz residual $A\in\mathbb R^{n\times n}$ os mistura como $AX$. Mapeamentos separados combinam fluxos antes de uma subcamada e distribuem sua saída depois.

Manifold-Constrained Hyper-Connections (**mHC**) restringem a matriz residual a ser **duplamente estocástica**:

$$
A_{ij}\ge0,\qquad\sum_jA_{ij}=1,\qquad\sum_iA_{ij}=1.
$$

Esse conjunto é o politopo de Birkhoff. As condições de linha e coluna fazem trabalhos diferentes. Entradas não negativas e somas de linha unitárias fazem de cada linha de saída uma combinação convexa das linhas de entrada. Somas de coluna unitárias também preservam a soma de cada característica e, portanto, sua média entre fluxos durante essa etapa de mistura. Nenhuma das afirmações ainda descreve a camada completa com sua atualização calculada pelo ramo.

Para uma matriz exata fixa, cada característica permanece entre os menores e maiores valores dos fluxos de entrada. Isso não preserva cada fluxo:

$$
A=\begin{pmatrix}0.75&0.25\\0.25&0.75\end{pmatrix},\quad
X=\begin{pmatrix}2\\6\end{pmatrix},\quad AX=\begin{pmatrix}3\\5\end{pmatrix}.
$$

Iterações de Sinkhorn alternam normalização de linhas e colunas de uma matriz positiva. Seu limite é duplamente estocástico sob condições adequadas; um resultado finito é aproximado. O artigo usa 20 iterações. Nosso exercício em domínio logarítmico compara 1, 20 e 100 e mede **ambos** os resíduos das somas. Ele ilustra mistura restrita, não uma camada mHC completa. [mHC](https://arxiv.org/html/2512.24880v2).

A restrição se aplica às conexões, não a uma variedade de baixa dimensão dos estados ocultos. Se $A$ depende de $X$, a derivada completa inclui a derivada de $A(X)$; um limite para matriz fixa, por si só, não limita essa jacobiana. Os mapeamentos de mistura anteriores e posteriores têm suas próprias parametrizações e não são todos duplamente estocásticos.

DeepSeek-V4 é um exemplo público de modelo. Peri-LN controla contribuições dos ramos em um grafo residual comum; mHC muda como vários fluxos se conectam ao redor do ramo. [Cartão do modelo](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash).

## 13. Uma pequena implementação para inspecionar

Após esses ramos de pesquisa, volte ao bloco comum de fluxo único. A listagem combina as operações de normalização e FFN já estudadas em duas atualizações residuais sucessivas. Ela não tenta implementar DyT ou mHC.

Em uma segunda leitura, acompanhe uma matriz de entrada `x[T, d]` por essa listagem. As matrizes de gate e de expansão têm dimensões `[d, d_ff]`, e a matriz de redução tem dimensões `[d_ff, d]`. Como os tokens são armazenados como linhas, esses arrays são transpostas das matrizes de vetores-coluna da seção 9.

A RMSNorm promove valores de baixa precisão antes de elevá-los ao quadrado, e a sigmoide é avaliada de forma estável. As duas funções FFN diferem apenas na ativação entre as projeções: SwiGLU comum ou a variante limitada do gpt-oss. `PreNormStep` recebe uma função de atenção que deve retornar as dimensões da entrada; o notebook fornece a implementação GQA completa.

**Segunda leitura: RMSNorm, duas FFNs e atualizações residuais sequenciais**

API oficial: [PyTorch `rms_norm`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.rms_norm.html).


```python
import math
import numpy as np

def _floating_array(x: np.ndarray) -> np.ndarray:
    """Validate and return a floating NumPy array without changing its shape."""

    array = np.asarray(x)
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError("normalization expects a floating-point array")
    if array.ndim == 0 or array.shape[-1] == 0:
        raise ValueError("the normalized last axis must be non-empty")
    if not np.isfinite(array).all():
        raise ValueError("inputs must be finite")
    return array

def _statistics_dtype(dtype: np.dtype) -> np.dtype:
    """Use at least float32 for reductions while preserving float64 inputs."""

    return np.dtype(np.float32) if np.dtype(dtype).itemsize < 4 else np.dtype(dtype)

def rms_norm(
    x: np.ndarray,
    gamma: np.ndarray | float = 1.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """RMS-normalize `[..., d_model]` over the last axis and preserve dtype."""

    if eps <= 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and positive")
    array = _floating_array(x)
    work_dtype = _statistics_dtype(array.dtype)
    work = array.astype(work_dtype, copy=False)
    mean_square = np.mean(work * work, axis=-1, keepdims=True)
    result = work / np.sqrt(mean_square + eps)
    if np.shape(gamma) not in ((), (array.shape[-1],)) or not np.isfinite(gamma).all():
        raise ValueError("gamma must be a finite scalar or [D] vector")
    result = result * np.asarray(gamma, dtype=work_dtype)
    return result.astype(array.dtype, copy=False)

def stable_sigmoid(x: np.ndarray | float) -> np.ndarray:
    """Compute sigmoid without `exp` overflow on large negative inputs."""

    z = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -z))

def silu(x: np.ndarray | float) -> np.ndarray:
    """Return SiLU/Swish: x * sigmoid(x)."""

    z = np.asarray(x, dtype=np.float64)
    return z * stable_sigmoid(z)

def gpt_oss_swiglu(
    gate: np.ndarray | float,
    up: np.ndarray | float,
    *,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> np.ndarray:
    """Apply the public gpt-oss gate clamp, up clamp, and `(up + 1)` shift."""

    if limit <= 0 or not math.isfinite(limit):
        raise ValueError("limit must be finite and positive")
    if not math.isfinite(alpha):
        raise ValueError("alpha must be finite")
    g = np.minimum(np.asarray(gate, dtype=np.float64), limit)
    u = np.clip(np.asarray(up, dtype=np.float64), -limit, limit)
    return g * stable_sigmoid(alpha * g) * (u + 1.0)

def swiglu_mlp(x, w_gate, w_up, w_down):
    """Row-vector SwiGLU: two projections, product, then output projection."""
    return (silu(x @ w_gate) * (x @ w_up)) @ w_down

def swiglu_oss_mlp(x, w_gate, w_up, w_down, alpha=1.702, limit=7.0):
    """Apply the gpt-oss activation before the down projection."""
    return gpt_oss_swiglu(x @ w_gate, x @ w_up, alpha=alpha, limit=limit) @ w_down

class PreNormStep:
    """Inspect two sequential residual updates; attention accepts a mask."""
    def __init__(self, norm1, norm2, attention, ffn):
        self.norm1, self.norm2 = norm1, norm2
        self.attention, self.ffn = attention, ffn

    def __call__(self, x, mask):
        h = x + self.attention(self.norm1(x), mask)
        return h + self.ffn(self.norm2(h))
```

`PreNormStep` aceita a atenção como uma função com máscara explícita. O notebook fornece GQA e testa causalidade. Esse pequeno bloco isola a mecânica da normalização e da FFN; codificação posicional e cache KV estão fora do experimento.

## 15. Ler o gpt-oss pelo código em vez de supor um campo de configuração

A referência fixada torna visíveis três escolhas de projeto.

Primeiro, a RMSNorm converte entradas para FP32 antes de elevá-las ao quadrado, usa $\epsilon=10^{-5}$ e retorna o tipo original. Segundo, `swiglu` implementa o coeficiente 1,702, limites assimétricos para gate/expansão e o deslocamento de valor $+1$. Terceiro, tanto a atenção quanto a MLP usam atualizações residuais Pre-LN.

A configuração do modelo expõe tamanhos, especialistas, top-k e o limite de corte. Esse esquema original não tem campo `hidden_act`; um esquema de biblioteca convertido pode ter. A função executada continua sendo o contrato da ativação.

```json
{
  "hidden_size": 2880,
  "intermediate_size": 2880,
  "num_experts": 128,
  "experts_per_token": 4,
  "swiglu_limit": 7.0
}
```

![VIZ m6/09 — perfil do bloco gpt-oss](assets/modern-llms/en/module-06/m6_09_config_block.svg)
*Campos de configuração de um lado, comportamento definido pelo código do outro.*

A largura intermediária descreve um especialista. A contabilidade de parâmetros totais e ativos, portanto, depende do roteamento e pertence ao Módulo 7.

A projeção agrupada de especialistas é intercalada: `x[..., ::2]` fornece o gate e `x[..., 1::2]` fornece os valores de expansão. Dividir em metades contíguas preserva as dimensões, mas muda a função. O validador do repositório compara nossa RMSNorm e ativação agrupada com essas duas funções na [fonte fixada](https://github.com/openai/gpt-oss/blob/7b583341fe16729127f6d5b94a7b09ccae97e1a1/gpt_oss/torch/model.py).

O manifesto de fontes registra revisões e hashes; o M6 armazena a configuração original. Dimensões e operações devem ser lidas em conjunto.

## 16. Tabela de referência de blocos em 10 de outubro de 2026

Este é um guia para ler implementações abertas, não um catálogo exaustivo de modelos. Ramos de especialistas são FFNs separadas selecionadas para um token; o M7 explica o mecanismo de roteamento. Um nome de família nunca substitui as opções do checkpoint. A revisão inspecionada e os hashes estão no manifesto de fontes.

| Família | Normalização do bloco | FFN | Tratamento de Q/K ou das pontuações |
|---|---|---|---|
| Llama 3.x | RMSNorm Pre-LN | SwiGLU | Sem normalização Q/K separada no código inspecionado |
| Llama 4 | RMSNorm Pre-LN | Ramos densos/de especialistas com gating | L2 em Q/K nas camadas RoPE quando `use_qk_norm` está ativado |
| Gemma 2 | RMSNorm nas entradas e saídas das subcamadas | GELU-tanh com gating | Soft-cap configurado para logits de atenção |
| Gemma 3 | RMSNorm nas entradas e saídas das subcamadas | GELU-tanh com gating | RMSNorm Q/K por cabeça; soft-cap conforme a configuração |
| Gemma 4 texto | RMSNorm de entrada/saída mais normalizações em ramos opcionais | Ramos densos/de especialistas com gating | Normalizações Q/K por cabeça nos caminhos de projeção correspondentes |
| OLMo2 | RMSNorm após a subcamada e antes da soma | MLP com gate SiLU | RMSNorm em toda a projeção Q/K antes de dividir as cabeças |
| gpt-oss | RMSNorm Pre-LN | SwiGLU limitada com $(u+1)$ | Sinks aprendidos; sem normalização Q/K na referência |
| DeepSeek-V4 | Normalizações de subcamada e mistura residual mHC | FFN de especialistas limitada | Depende do caminho de atenção |
| Qwen3 | RMSNorm Pre-LN | MLP com gate SiLU | RMSNorm dentro de cada cabeça Q/K |

Inspecione posicionamento, eixo de redução, função da FFN e opções em vigência, nessa ordem. Depois verifique dimensões e compartilhamento de parâmetros. Detalhes arquiteturais não publicados de um modelo fechado devem permanecer não especificados.

## 17. Aplicar o método a blocos de visão

Um Transformer de visão também tem normalizações, atenção, uma MLP e somas residuais. Sua contabilidade decorre das dimensões das matrizes, da largura intermediária e da política de vieses. Um codificador pode usar uma máscara não causal, portanto a máscara do decodificador de linguagem não deve ser copiada automaticamente.

A QKNorm foi introduzida para tradução com poucos recursos em 2020. Mais tarde, o ViT-22B usou normalização Q/K em grande escala para visão. Essas são aplicações relacionadas, não evidência de uma fórmula universal. [QKNorm](https://arxiv.org/abs/2010.04245); [ViT-22B](https://arxiv.org/abs/2302.05442).

Configurações multimodais frequentemente separam torres de texto e visão. Leia cada uma independentemente: ativações, épsilon, larguras e posicionamento podem diferir mesmo dentro de um único checkpoint.

## 20. Uma ordem prática para ler um bloco desconhecido

![VIZ m6/10 — acompanhe o grafo residual, localize as normalizações, inspecione a FFN e conte os parâmetros.](assets/modern-llms/en/module-06/m6_10_cheatsheet.svg)
*Acompanhe o grafo residual, localize as normalizações, inspecione a FFN e conte os parâmetros.*

Comece pelas somas residuais: identifique os tensores e verifique suas dimensões. Localize cada normalização e registre seu eixo, parâmetros afins e tipo numérico de trabalho. Acompanhe ambos os ramos do gate por seu produto até a projeção de saída. Por fim, some as entradas de cada tensor aprendido distinto.

Essas etapas explicam por onde a informação flui, como sua escala muda, qual transformação é aprendida e quantos parâmetros ela custa. Para a geometria Llama-3.1-8B, cada bloco tem $13d^2$ entradas de matriz e outros $2d$ em normalizações. O M7 amplia essa contabilidade para especialistas roteados.

Em uma leitura de referência, acrescente duas distinções. DyT/DyISRU substituem uma estatística compartilhada de características por funções elemento a elemento. mHC muda as conexões entre vários fluxos residuais. Avalie suas afirmações e seus experimentos nesses respectivos níveis.

## 21. Fontes primárias

- Ba, Kiros, Hinton, [Layer Normalization](https://arxiv.org/abs/1607.06450)
- Zhang e Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- Wang et al., [DeepNet](https://arxiv.org/abs/2203.00555)
- Kim et al., [Peri-LN](https://arxiv.org/abs/2502.02732)
- Henry et al., [Query-Key Normalization](https://arxiv.org/abs/2010.04245)
- Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Zhu et al., [Transformers without Normalization](https://arxiv.org/abs/2503.10622)
- Stollenwerk, [Layer Normalization and Dynamic Activation Functions](https://arxiv.org/abs/2503.21708)
- Xie et al., [Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)
- [Implementação de referência OpenAI gpt-oss](https://github.com/openai/gpt-oss/blob/7b583341fe16729127f6d5b94a7b09ccae97e1a1/gpt_oss/torch/model.py)
- Documentação Hugging Face para [OLMo2](https://huggingface.co/docs/transformers/model_doc/olmo2), [Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4), [Gemma 2](https://huggingface.co/docs/transformers/model_doc/gemma2), [Gemma 3](https://huggingface.co/docs/transformers/model_doc/gemma3), [Qwen3](https://huggingface.co/docs/transformers/model_doc/qwen3) e [DeepSeek-V4](https://huggingface.co/docs/transformers/model_doc/deepseek_v4)
- Implementações oficiais Transformers para [OLMo2](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/olmo2/modeling_olmo2.py), [Llama 4](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/llama4/modeling_llama4.py), [Gemma 3](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/gemma3/modeling_gemma3.py) e [Qwen3](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/qwen3/modeling_qwen3.py)

**Próximo:** o Módulo 7 transforma o pequeno especialista do gpt-oss em um cálculo completo de mistura de especialistas: parâmetros totais versus ativos, roteamento e balanceamento de carga.

---

*Fontes verificadas em 10 de outubro de 2026. Os exemplos numéricos usam os dados fixos do módulo; os resultados empíricos mantêm as condições de suas fontes.*
