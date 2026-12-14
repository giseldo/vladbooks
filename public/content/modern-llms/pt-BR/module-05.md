# Módulo 5. Mecanismos modernos de atenção

*Modern LLMs · Aula do Módulo 5*

O Módulo 3 acompanhou o cálculo que transforma vetores de tokens em representações contextuais. O Módulo 4 explicou como posição e distância entram nesse cálculo. Agora sabemos o que a atenção faz. A próxima pergunta é o que acontece quando ela precisa realizar esse trabalho sobre uma sequência muito maior: **como a atenção pode usar um contexto longo dentro de um orçamento limitado de memória e computação?**

Há três pontos de intervenção. Podemos mudar o que é mantido dos tokens anteriores, mudar como os dados mantidos são processados ou permitir que cada consulta use apenas algumas das posições disponíveis. Essas escolhas organizam o capítulo. Para cada método, perguntaremos o que fica menor, o que é calculado de maneira diferente e se o próprio resultado da atenção deve permanecer igual.

**Pré-requisitos.** Multiplicação de matrizes, softmax e cabeças de atenção do M3; embeddings posicionais rotativos (RoPE) do M4 para a discussão de MLA. A terminologia de memória de GPU é apresentada aqui.

**Caminhos de leitura**

- **Primeira leitura:** seções 1–2 → seção 4 até o painel de implementação → seções 5–11 → seções 15–16 e 19. Na seção 7, estabeleça o que é armazenado em cache antes de acompanhar a álgebra. Use os [testes do módulo](/courses/modern-llms/module-05/tests/) e os [exercícios 1–4](/courses/modern-llms/module-05/exercises/) existentes para verificar se consegue explicar qual recurso cada método altera.
- **Leitura de implementação:** retorne aos painéis expansíveis B04/B05 nas seções 4/6, às seções 12 e 14 e ao [notebook do módulo](/courses/modern-llms/module-05/notebooks/). Compare execução direta e em fluxo e reproduza erros de máscara e ordem das cabeças. Os exercícios 6–7 conectam esses experimentos às derivações.
- **Consulta:** a seção 3 apresenta conexões estatísticas; as seções 5, 9, 11 e 15 ajudam a ler arquiteturas desconhecidas. O exercício 5 é um projeto opcional de GPU. As fontes e a transição para o M6 encerram o módulo.

## 1. O que cresce com o contexto?

Suponha que um modelo tenha processado um prompt e esteja gerando seu próximo token. Uma **consulta** $q$ é comparada com as **chaves** $k_j$ das posições visíveis; os pesos resultantes misturam seus **valores** $v_j$. Uma cabeça de atenção realiza essa operação em seu próprio espaço de características. Escreva $H_q$ para o número de cabeças de consulta e $H_{kv}$ para o número de cabeças K/V. Várias cabeças de consulta podem compartilhar um conjunto de chaves e valores.

Observe onde pausamos o modelo. O prompt já foi processado, mas a continuação ainda está sendo construída. A próxima etapa pode reutilizar características do prefixo anterior em vez de calculá-las todas novamente. A reutilização economiza trabalho, mas exige que essas características permaneçam na memória. Começamos contabilizando esse estado persistente.

K/V calculados anteriormente podem ser mantidos em um **cache KV**. Para uma sequência, $L$ camadas idênticas e largura igual de chave/valor $d_h$, um token mantido custa:

$$
b_{KV}=2LH_{kv}d_hb,
$$

em que $b$ é o número de bytes por elemento; o fator 2 conta chaves e valores. Com $L=36$, $H_{kv}=8$, $d_h=64$ e BF16 ($b=2$), isso equivale a 73.728 bytes, ou **72 KiB por token**. Se todas as camadas mantiverem as 131.072 posições, a carga útil de K/V será de **9 GiB**. Aqui, $1\text{ KiB}=2^{10}$ bytes e $1\text{ GiB}=2^{30}$ bytes. Janelas e camadas heterogêneas exigem a soma camada por camada da seção 5.

Esse número descreve dados mantidos para etapas posteriores de geração. O cálculo também cria arrays temporários: eles podem ser descartados após uma etapa, mas ainda ocupam espaço e precisam circular pela hierarquia de memória. Estado persistente e espaço temporário de trabalho são custos diferentes, portanto reduzir um não necessariamente reduz o outro.

Um segundo custo aparece durante o **prefill**, o processamento da sequência de entrada. Uma implementação simples materializa uma matriz de pontuações $N\times N$ por cabeça. Com $N=8192$, uma matriz FP32 ocupa $8192^2\cdot4=256$ MiB. Esse array temporário tem uma finalidade diferente do cache que permanece nas etapas seguintes. Durante o **decode** de um único token, a nova consulta geralmente é comparada com $N$ chaves mantidas: sua linha de pontuações tem $N$ entradas, não $N^2$.

MQA, GQA e MLA mudam a representação mantida. FlashAttention reduz a movimentação de dados intermediários. Janelas e padrões esparsos reduzem as interações selecionadas. Essas abordagens podem ser combinadas, portanto o nome de um método, por si só, não determina o uso de recursos.

![VIZ m5/01 — três direções no projeto de atenção](assets/modern-llms/en/module-05/m5_01_attention_timeline.svg)
*Compressão de estado, organização da execução e seleção de posições resolvem partes diferentes do problema.*

## 2. Três direções no projeto de atenção

Comece pelo armazenamento. A atenção comum com múltiplas cabeças dá a cada cabeça de consulta suas próprias chaves e valores. Poderíamos manter várias consultas diferentes e guardar menos conjuntos de características para elas lerem? MQA e GQA exploram diferentes graus desse compartilhamento.

A **atenção com múltiplas cabeças (MHA)** dá a cada cabeça de consulta suas próprias projeções K/V. Com o número de cabeças de consulta fixo, esse é o maior dos três arranjos de cache a seguir.

A **atenção com múltiplas consultas (MQA)** compartilha um único conjunto K/V entre todas as cabeças de consulta. Com as demais dimensões fixas, reduz o tamanho do cache por um fator $H_q$ em relação à MHA, embora o compartilhamento agressivo possa reduzir a qualidade.

A **atenção com consultas agrupadas (GQA)** divide as cabeças de consulta em grupos, cada um com seu próprio conjunto K/V. O tamanho do grupo $g=H_q/H_{kv}$ deve ser inteiro. $H_{kv}=H_q$ recupera a MHA; $H_{kv}=1$ recupera a MQA. Os autores de GQA obtiveram qualidade próxima à da MHA e velocidade comparável à da MQA em seus experimentos de treinamento adicional, que continuaram o treinamento de modelos existentes. Isso é evidência para o protocolo deles, não uma garantia para qualquer $g$. [GQA](https://arxiv.org/abs/2305.13245).

A **atenção latente com múltiplas cabeças (MLA)** armazena em cache uma representação intermediária compacta, o estado latente conjunto KV, junto com um pequeno componente posicional (seção 7). O DeepSeek-V2 relatou redução de 93,3% no cache KV em relação ao DeepSeek 67B e vazão máxima de geração até 5,76 vezes maior em sua comparação de sistemas. Essa linha de base difere do nosso exemplo aritmético na seção 5. [DeepSeek-V2](https://arxiv.org/abs/2405.04434).

A segunda direção muda a execução. **FlashAttention** processa pequenos blocos de arrays, ou **tiles**, na memória rápida do acelerador. **HBM (High Bandwidth Memory)** é a memória principal da GPU; **SRAM (Static Random-Access Memory)** é um armazenamento menor e rápido no chip. A execução em blocos atualiza a softmax incrementalmente em vez de gravar toda a matriz de probabilidades na HBM, preservando a operação matemática de atenção. [FlashAttention](https://arxiv.org/abs/2205.14135).

A terceira direção muda as interações disponíveis. Janelas deslizantes mantêm posições próximas. O StreamingLLM também mantém alguns tokens reais iniciais; a seção 10 explica seu papel. MoBA, NSA e DSA usam o conteúdo de consultas/chaves para selecionar blocos ou tokens (seção 11). A seleção pode reduzir o cálculo principal de atenção sem tornar descartável toda entrada de cache não selecionada: uma consulta posterior pode precisar dela.

Essas não são gerações sucessivas de uma única técnica. Representação do cache, ordem de execução e conectividade são escolhas de projeto separadas, e um único modelo pode combiná-las. Manter essa distinção em vista ajudará a identificar exatamente o que cada seção posterior muda.

## 3. Conexões clássicas: suavização, distribuições e estado

Esta seção pode ser lida depois. Ela conecta a atenção a ideias matemáticas conhecidas sem introduzir pré-requisitos para a seção 4.

### Suavização por kernel

O estimador de Nadaraya–Watson calcula a média de valores usando uma função de similaridade $\kappa$:

$$
\hat f(q)=\frac{\sum_i\kappa(q,k_i)v_i}{\sum_i\kappa(q,k_i)}.
$$

Para chaves visíveis na atenção softmax, use $\kappa(q,k_i)=\exp(q^\top k_i/\sqrt{d_h})$. O índice $i$ percorre as chaves, com os valores correspondentes $v_i$. A analogia é útil, mas Q/K/V são aprendidos conjuntamente e camadas posteriores transformam a mistura resultante. Aqui, um *kernel* é uma função de similaridade; um kernel de GPU na seção 8 é código executável.

### A distribuição de Gibbs

Com pontuações sem escala $s_i=q^\top k_i$ e temperatura $T>0$:

$$
p_i=\frac{e^{s_i/T}}{\sum_j e^{s_j/T}}
$$

tem a forma de Gibbs. A convenção de energia $e^{-E_i/T}$ fornece $E_i=-s_i$. Escolher $T=\sqrt{d_h}$ recupera a escala da SDPA, motivada pelo cálculo de variância na seção 4. Se as pontuações já foram divididas por $\sqrt{d_h}$, aplicar esse fator novamente muda a função.

### Estado para continuar o cálculo

Com pesos e regras posicionais fixos, o cache KV mantém características passadas necessárias para a próxima etapa de atenção. MHA armazena K/V por cabeça, GQA os compartilha dentro de grupos e MLA mantém um estado latente compartilhado mais o estado posicional. Mecanismos recorrentes e de espaço de estados podem, em vez disso, usar um estado de tamanho fixo (Módulo 8). A decodificação completa também precisa do token atual, das posições e das regras de geração.

## 4. SDPA, máscaras e a escala da raiz quadrada

Antes de mudar o armazenamento ou a execução, retome a operação do Módulo 3. Lá, a equação explicou como uma consulta adquire uma mistura de valores. Aqui, ela também nos diz quais dados precisam estar disponíveis em uma etapa específica. Com um prefixo em cache, pode haver pouquíssimas consultas, mas muitas chaves; o conhecido diagrama quadrado é apenas um caso.

A **SDPA — atenção por produto escalar escalonado** — é:

$$
\operatorname{Attn}(Q,K,V)
=
\operatorname{softmax}\!\left(
\frac{QK^\top}{\sqrt{d_h}}+M
\right)V.
$$

Aqui, $Q\in\mathbb R^{T_q\times d_h}$, $K\in\mathbb R^{T_k\times d_h}$ e $V\in\mathbb R^{T_k\times d_v}$. Uma máscara aditiva $M$ usa zero para uma conexão permitida e $-\infty$ para uma proibida.

A softmax normaliza cada linha de consulta ao longo das chaves. A causalidade compara **posições dos tokens**, $p_k\le p_q$; apenas origens alinhadas de Q/K reduzem isso a $j\le i$. Uma janela de $W$ posições, incluindo a atual, exige $0\le p_q-p_k<W$.

Uma posição no texto não é necessariamente um número de linha no array atual. Elas frequentemente coincidem quando uma sequência inteira é processada de uma vez. Durante a decodificação, porém, a nova consulta pode ocupar a linha zero de um pequeno array enquanto pertence ao fim de um prefixo longo. A máscara deve seguir a posição do token, não a organização incidental do array.

Uma consulta na posição 5 pode ver as chaves 0–5. Mas `tril(ones(1, 6))` mantém apenas a chave 0: o número da linha foi confundido com a posição do token. Após um prefixo de comprimento $P$, a linha de consulta $i$ tem posição $P+i$. A SDPA do PyTorch usa uma máscara causal alinhada ao canto superior esquerdo para entradas retangulares com `is_causal=True`; aqui passamos uma máscara explícita sensível à posição e `is_causal=False`. As máscaras booleanas da SDPA usam `True = permitido`, ao contrário de `MultiheadAttention.key_padding_mask`. Defina `dropout_p=0.0` ao testar sem descarte aleatório de pesos. [Contrato do PyTorch](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

![VIZ m5/07 — chaves visíveis para cada consulta](assets/modern-llms/en/module-05/m5_07_masks.png)
*As linhas são consultas; as colunas são chaves. Tokens reais iniciais acrescentam posições visíveis. O sink aprendido na seção 10 não é uma posição de token.*

O fator $1/\sqrt{d_h}$ vem de um cálculo de variância. Sob a hipótese idealizada de que os componentes de consulta e chave são independentes, têm média zero e variância unitária:

$$
\operatorname{Var}(q^\top k)=d_h.
$$

Sem escalonamento, a magnitude típica dos logits cresce como $\sqrt{d_h}$ e a softmax fica cada vez mais saturada. As hipóteses não são uma descrição permanente das representações treinadas; explicam por que a parametrização original parte de uma escala de logits independente da dimensão.

Uma linha inteiramente mascarada não tem distribuição de probabilidade. Implementações estáveis de softmax geralmente subtraem o máximo da linha; para uma entrada inteiramente composta de $-\infty$, isso já cria $-\infty-(-\infty)$ e pode propagar NaNs. Uma API precisa escolher uma política: rejeitar a máscara, retornar uma saída zero definida para linhas de preenchimento conhecidas ou fornecer uma pontuação extra finita com valor zero (o sink aprendido na seção 10). O notebook testa explicitamente os três casos.

**Leitura de implementação: NumPy → PyTorch → API**

### NumPy → PyTorch · B04 — SDPA linha por linha

Suponha Q/K/V de ponto flutuante, finitos, validados, com eixos não vazios e dimensões compatíveis `[..., T_q, D]`, `[..., T_k, D]` e `[..., T_k, D_v]`. Os eixos iniciais podem representar lotes e cabeças. Comparações com a API usam tipo e dispositivo compartilhados, com uma máscara booleana nesse dispositivo compatível por broadcasting com as pontuações. Este exemplo mínimo retorna deliberadamente zero para uma linha vazia; a seção 12 fornece a escolha separada `error`/`zero`. O NumPy expõe pontuações, mascaramento, softmax e a redução com V antes de a API PyTorch delegar a execução.


```python
import math
import numpy as np
import torch
import torch.nn.functional as F
```

#### 1. Implementação explícita em NumPy

```python
def numpy_sdpa_explicit(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
) -> np.ndarray:
    output_dtype = np.result_type(q.dtype, k.dtype, v.dtype)
    if output_dtype.kind not in "fc":
        output_dtype = np.dtype(np.float64)
    work_dtype = np.result_type(output_dtype, np.float32)
    q, k, v = (x.astype(work_dtype, copy=False) for x in (q, k, v))
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale

    if allowed_mask is None:
        row_has_key = np.ones_like(scores[..., :1], dtype=bool)
    else:
        mask = np.broadcast_to(np.asarray(allowed_mask, dtype=bool), scores.shape)
        row_has_key = mask.any(axis=-1, keepdims=True)
        scores = np.where(mask, scores, -np.inf)

    safe_scores = np.where(row_has_key, scores, 0.0)
    shifted = safe_scores - safe_scores.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    weights = exp / exp.sum(axis=-1, keepdims=True)
    weights = np.where(row_has_key, weights, 0.0)
    return np.matmul(weights, v).astype(output_dtype, copy=False)
```

Cada etapa é visível no NumPy: $QK^\top$, a escala $1/\sqrt{d_h}$, o broadcasting da máscara, a softmax sobre chaves e a redução com $V$. `row_has_key` define a política para linha totalmente mascarada: saída zero.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_sdpa_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    output_dtype = q.dtype
    work_dtype = torch.float32 if q.dtype in (torch.float16, torch.bfloat16) else q.dtype
    q, k, v = (x.to(work_dtype) for x in (q, k, v))
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = q @ k.transpose(-2, -1) * scale

    if allowed_mask is None:
        row_has_key = torch.ones_like(scores[..., :1], dtype=torch.bool)
    else:
        mask = torch.broadcast_to(allowed_mask.to(torch.bool), scores.shape)
        row_has_key = mask.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~mask, -torch.inf)

    safe_scores = torch.where(row_has_key, scores, torch.zeros_like(scores))
    weights = torch.softmax(safe_scores, dim=-1)
    weights = torch.where(row_has_key, weights, torch.zeros_like(weights))
    return (weights @ v).to(output_dtype)
```

`Tensor.transpose`, `dim=-1` e `masked_fill` expressam a mesma cadeia com suporte a autograd. Entradas FP16/BF16 são ampliadas para FP32 antes dos produtos escalares, e a saída retorna ao tipo de Q. Todos os tensores permanecem no dispositivo compartilhado.

#### 3. API otimizada ou de biblioteca do PyTorch

```python
def torch_sdpa_optimized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=allowed_mask,
        dropout_p=dropout_p,
    )
```

A API de uma linha entrega o mesmo operador ao despachante do PyTorch, que pode selecionar um backend matemático, eficiente em memória, FlashAttention ou outro disponível.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Transposta de K | `np.swapaxes` | `Tensor.transpose` |
| Eixo da softmax | `axis=-1` | `dim=-1` |
| Máscara booleana | implementada explicitamente | API usa `True` para conexões permitidas |
| Linha vazia | política do curso: saída zero | comportamento da API protegido por testes de regressão |
| Dropout | nenhum | avaliação deve passar `dropout_p=0.0` |
| Backend | sequência de operações NumPy | kernel imediato ou fundido |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(4)
q_np = rng.standard_normal((1, 2, 4, 8))
k_np = rng.standard_normal((1, 2, 4, 8))
v_np = rng.standard_normal((1, 2, 4, 6))
mask_np = np.tril(np.ones((4, 4), dtype=bool))

np_out = numpy_sdpa_explicit(q_np, k_np, v_np, allowed_mask=mask_np)
q = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
k = torch.tensor(k_np, dtype=torch.float64, requires_grad=True)
v = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)
mask = torch.tensor(mask_np)
explicit_out = torch_sdpa_explicit(q, k, v, allowed_mask=mask)
api_out = torch_sdpa_optimized(q, k, v, allowed_mask=mask, dropout_p=0.0)

torch.testing.assert_close(explicit_out, torch.from_numpy(np_out), rtol=1e-10, atol=1e-10)
torch.testing.assert_close(api_out, explicit_out, rtol=1e-10, atol=1e-10)

mask_np[0] = False
np_empty = numpy_sdpa_explicit(q_np, k_np, v_np, allowed_mask=mask_np)
t_empty = torch_sdpa_explicit(q, k, v, allowed_mask=torch.tensor(mask_np))
api_empty = torch_sdpa_optimized(q, k, v, allowed_mask=torch.tensor(mask_np), dropout_p=0.0)
np.testing.assert_array_equal(np_empty[..., 0, :], 0.0)
torch.testing.assert_close(t_empty[..., 0, :], torch.zeros_like(t_empty[..., 0, :]))
torch.testing.assert_close(api_empty, t_empty, rtol=1e-10, atol=1e-10)

grads_explicit = torch.autograd.grad(explicit_out.square().sum(), (q, k, v), retain_graph=True)
grads_api = torch.autograd.grad(api_out.square().sum(), (q, k, v), retain_graph=True)
for ge, ga in zip(grads_explicit, grads_api):
    torch.testing.assert_close(ge, ga, rtol=1e-9, atol=1e-10)
explicit_out.sum().backward()
assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in (q, k, v))
print("B04 explicit NumPy / explicit PyTorch / optimized API: PASS")
```

Arquivo executável completo: `m05_attention_bridges.py`

Contrato oficial: [PyTorch `scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention).

## 5. Cálculo de armazenamento: arranjos de cabeças e um modelo híbrido

Primeiro, isole o efeito de compartilhar K/V. Mantenha a profundidade e a dimensão das cabeças fixas em 36 e 64, respectivamente, e mantenha a mesma quantidade de posições no mesmo formato numérico. Varie apenas a quantidade de cabeças KV. Isso produz uma comparação controlada de armazenamento, não uma classificação de modelos sem relação entre si:

| Arranjo | $H_{kv}$ | Tamanho do grupo $g$ | Cache bf16 por token, com todas as camadas completas |
|---|---:|---:|---:|
| MHA | 64 | 1 | 576 KiB |
| GQA | 8 | 8 | 72 KiB |
| MQA | 1 | 64 | 9 KiB |

Para 131.072 tokens, esses valores se tornam 72 GiB, 9 GiB e 1,125 GiB. A primeira e a terceira linhas são versões hipotéticas da mesma profundidade e tamanho de cabeça; não são afirmações sobre checkpoints gpt-oss lançados.

A próxima comparação muda outra grandeza. Mantenha a representação GQA, mas deixe de tratar todas as camadas como globais. Camadas locais podem manter menos posições, portanto a economia agora vem do comprimento da sequência armazenada, e não do número de cabeças KV.

Retome agora a organização real das camadas do gpt-oss. Cada camada GQA precisa de $2\cdot8\cdot64\cdot2=2048$ bytes por posição mantida. Se o ambiente de execução limitar cada cache local a 128 posições, 18 camadas completas custarão $18\cdot131072\cdot2048=4.5$ GiB e 18 camadas locais custarão $18\cdot128\cdot2048=4.5$ MiB. O total é **4,50439453125 GiB**. Uma máscara de janela, por si só, não prova que entradas antigas sejam liberadas.

Para K/V comuns, $B$ sequências de mesmo comprimento e camadas heterogêneas, use:

$$
M_{KV}=B\sum_{\ell=1}^L n_\ell H_{kv,\ell}(d_{k,\ell}+d_{v,\ell})b_\ell.
$$

Aqui, $n_\ell=N$ para uma camada completa e $n_\ell=\min(N,W_\ell)$ para um cache local limitado. Some sobre as sequências quando seus comprimentos diferirem. Essa é a carga útil dos arrays: exclui alinhamento, paginação, replicação e metadados de quantização. A MLA armazena outro objeto e precisa de fórmula própria.

Para MLA, precisamos mudar o objeto contabilizado. Substituir uma quantidade menor de cabeças KV na fórmula anterior não basta: o cache contém uma representação intermediária compartilhada, e não chaves e valores expandidos por cabeça. A seção 7 explica como ela é usada. Por enquanto, considere uma geometria didática separada semelhante à do DeepSeek: 61 camadas mantêm um estado latente de 512 dimensões e um componente RoPE desacoplado de 64 dimensões:

$$
b_{\text{MLA}}=(512+64)\cdot61\cdot2=68.625\ \text{KiB/token}.
$$

Uma linha de base MHA padrão selecionada, com 128 cabeças de largura 128, exige:

$$
b_{\text{MHA}}=2\cdot61\cdot128\cdot128\cdot2
=3.8125\ \text{MiB/token}.
$$

A razão bruta de armazenamento é de 56,8889 vezes. Esse número não deve ser confundido com a redução de 93,3% no cache em nível de sistema relatada pelo artigo do DeepSeek-V2 em comparação com o DeepSeek 67B; as linhas de base são diferentes.

![VIZ m5/02 — espaço ocupado pelos caches](assets/modern-llms/en/module-05/m5_02_kv_per_token.png)
*Memória KV em 131.072 posições: MHA/GQA/MQA com todas as camadas completas, o arranjo gpt-oss com caches locais limitados por janela e uma geometria MLA separada.*

## 6. GQA é uma propriedade de agrupamento, não uma garantia de qualidade

Compartilhar chaves e valores não obriga as cabeças de consulta a produzir a mesma saída. Cada cabeça ainda tem sua própria consulta. Ela compara essa consulta com as chaves compartilhadas, obtém seus próprios pesos de atenção e forma sua própria mistura dos valores compartilhados. A economia está no lado das características que precisam ser mantidas e lidas; as consultas não precisam concordar sobre o que importa.

Seja $g=H_q/H_{kv}$ um tamanho inteiro de grupo. A cabeça de consulta $h$, contada a partir de zero, usa a cabeça KV $j(h)=\lfloor h/g\rfloor$, portanto:

$$
O_h=\operatorname{softmax}\left(Q_hK_{j(h)}^\top/\sqrt{d_h}+M\right)V_{j(h)}.
$$

Para $H_q=64$ e $H_{kv}=8$, uma cabeça KV atende, portanto, oito cabeças de consulta consecutivas. Uma implementação pode explicitar isso reorganizando Q como:

```text
[tokens, H_kv, H_q/H_kv, head_dim]
```

enquanto K e V têm dimensões:

```text
[tokens, H_kv, head_dim].
```

Ao usar uma implementação MHA de referência, cada cabeça KV deve ser repetida consecutivamente dentro de seu grupo:

```text
kv0, kv0, ..., kv0, kv1, kv1, ..., kv1.
```

Repetir o bloco KV completo produz, em vez disso, um tensor de dimensões corretas com a atribuição errada de cabeças. Esse é um erro silencioso clássico e é coberto por um teste negativo do notebook.

Os tensores repetidos são uma construção de referência, não a fonte da economia de memória. Eles explicitam a atribuição das cabeças para que o operador MHA conhecido possa verificá-la. Uma implementação eficiente pode usar diretamente K/V compartilhados em vez de materializar todas essas cópias.

Funcionalmente, a GQA correta equivale à MHA com cabeças K/V repetidas. Kernels fundidos diferentes ainda podem divergir por arredondamento de ponto flutuante, portanto igualdade bit a bit não é uma promessa portátil.

O compromisso arquitetural é simples. Menos cabeças KV reduzem o cache e a largura de banda de memória. Mais cabeças KV fornecem mais subespaços distintos de chave/valor. A GQA oferece escolhas discretas entre esses extremos; não transforma tamanho de grupo oito em um teorema.

**Leitura de implementação: NumPy → PyTorch → API**

### NumPy → PyTorch · B05 — GQA: repetição de K/V e `enable_gqa`

Este bloco fixa quatro eixos: Q `[B,H_q,T_q,D]`, K `[B,H_kv,T_k,D]` e V `[B,H_kv,T_k,D_v]`. As cabeças ocupam o eixo 1, e `H_q` é divisível por `H_kv` positivo. As hipóteses de valores finitos, tipo/dispositivo compartilhados e máscara booleana do B04 continuam válidas. O NumPy repete explicitamente as cabeças K/V; backends PyTorch compatíveis expressam o agrupamento com `enable_gqa=True`. A organização achatada `[T,H*D]` da seção 12 é uma interface separada: reorganize e transponha antes de usar essas funções.


```python
import numpy as np
import torch
import torch.nn.functional as F
```

#### 1. Implementação explícita em NumPy

```python
def numpy_gqa_explicit(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    allowed_mask: np.ndarray | None = None,
) -> np.ndarray:
    if q.shape[1] % k.shape[1]:
        raise ValueError("Hq must be divisible by Hkv")
    group = q.shape[1] // k.shape[1]
    k_repeated = np.repeat(k, group, axis=1)
    v_repeated = np.repeat(v, group, axis=1)
    return numpy_sdpa_explicit(q, k_repeated, v_repeated, allowed_mask=allowed_mask)
```

A GQA não muda a equação de atenção. O NumPy repete explicitamente cada cabeça K/V `g = H_q/H_{kv}` vezes e depois reutiliza a referência SDPA.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_gqa_explicit(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if q.shape[1] % k.shape[1]:
        raise ValueError("Hq must be divisible by Hkv")
    group = q.shape[1] // k.shape[1]
    k_repeated = k.repeat_interleave(group, dim=1)
    v_repeated = v.repeat_interleave(group, dim=1)
    return torch_sdpa_explicit(q, k_repeated, v_repeated, allowed_mask=allowed_mask)
```

O caminho explícito em PyTorch usa `repeat_interleave`. É uma referência útil para dimensões e ordem das cabeças, mas materializa tensores K/V repetidos.

#### 3. API otimizada ou de biblioteca do PyTorch

```python
def torch_gqa_optimized(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    allowed_mask: torch.Tensor | None = None,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    if q.shape[1] % k.shape[1]:
        raise ValueError("Hq must be divisible by Hkv")
    return F.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=allowed_mask,
        dropout_p=dropout_p,
        enable_gqa=True,
    )
```

`enable_gqa=True` expressa o agrupamento sem repetição explícita no código de quem usa a API; disponibilidade e eficiência dependem do backend.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Requisito | `Hq % Hkv == 0` | o mesmo |
| K/V | `np.repeat(..., axis=1)` | `repeat_interleave(..., dim=1)` |
| Memória de referência | arrays repetidos materializados | tensores repetidos materializados |
| Caminho otimizado | nenhum | `enable_gqa=True` |
| Teste | coincide com MHA após repetição | caminho explícito ↔ API |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(5)
q_np = rng.standard_normal((1, 4, 3, 8))
k_np = rng.standard_normal((1, 2, 3, 8))
v_np = rng.standard_normal((1, 2, 3, 7))
np_out = numpy_gqa_explicit(q_np, k_np, v_np)
q, k, v = (torch.tensor(a, dtype=torch.float64, requires_grad=True) for a in (q_np, k_np, v_np))
explicit = torch_gqa_explicit(q, k, v)
api = torch_gqa_optimized(q, k, v, dropout_p=0.0)
torch.testing.assert_close(explicit, torch.from_numpy(np_out), rtol=1e-10, atol=1e-10)
torch.testing.assert_close(api, explicit, rtol=1e-10, atol=1e-10)
for ge, ga in zip(torch.autograd.grad(explicit.square().sum(), (q,k,v)),
                  torch.autograd.grad(api.square().sum(), (q,k,v))):
    torch.testing.assert_close(ge, ga, rtol=1e-9, atol=1e-10)
print("B05 explicit repetition / enable_gqa: PASS")
```

Arquivo executável completo: `m05_attention_bridges.py`

Contrato oficial: [PyTorch SDPA GQA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention).

## 7. MLA: armazenar um estado latente compartilhado e mover as projeções

MQA e GQA reduziram a quantidade de conjuntos de chave/valor. A MLA dá outro passo: evita armazenar os K/V expandidos desde o início. A princípio, isso parece transferir um custo da memória para a computação. Se cada nova consulta precisasse expandir novamente todas as chaves e valores em cache, o estado compacto seria pouco mais que um formato de armazenamento. A ideia importante é realizar as operações necessárias sem reconstruir o cache completo.

A **atenção latente com múltiplas cabeças (MLA)** mantém um vetor compacto $c_t=W^{DKV}h_t$ compartilhado entre cabeças, junto com um pequeno componente posicional. Aqui, um **estado latente** é uma representação intermediária a partir da qual mapeamentos lineares produzem características de chave e valor. Deixe o componente posicional de lado por um momento e considere o cálculo de conteúdo para uma cabeça. Ela tem duas tarefas: comparar uma consulta com as chaves e depois combinar os valores usando os pesos resultantes.

Para uma cabeça, escreva $k_t=A c_t$ e $v_t=B c_t$, com $c_t\in\mathbb R^{d_c}$, $A\in\mathbb R^{d_k\times d_c}$ e $B\in\mathbb R^{d_v\times d_c}$. Então:

$$
q^\top k_t=q^\top A c_t=(A^\top q)^\top c_t.
$$

Leia os dois lados como planos de execução diferentes. O lado esquerdo expande uma chave antes de calcular seu produto escalar com a consulta. Mover $A$ para o lado da consulta produz, em vez disso, uma consulta transformada que pode ser comparada com cada estado latente em cache. Em vez de expandir cada chave armazenada, transformamos a consulta atual uma vez por cabeça e reutilizamos esse resultado entre posições. Os produtos escalares permanecem inalterados.

Os valores oferecem uma oportunidade relacionada. A saída precisa de sua soma ponderada, não de cada valor expandido isoladamente. Como a expansão é linear, podemos combinar primeiro as representações compactas e expandir apenas o agregado resultante. Quando os pesos de atenção $p_t$ estiverem disponíveis:

$$
\sum_t p_t v_t=B\left(\sum_t p_t c_t\right).
$$

A projeção agora atua sobre um vetor acumulado, em vez de sobre cada valor armazenado antes da agregação. Ambas as reorganizações se aplicam a chaves e valores já definidos pelo estado latente compartilhado. Elas não afirmam que qualquer cache MHA arbitrário possa ser substituído sem perda por um vetor menor: a construção fatorada faz parte da arquitetura MLA.

Se uma projeção de saída $W^O$ vier em seguida, o produto $W^OB$ pode ser combinado antecipadamente. Para múltiplas cabeças, aplique o argumento a $A_h$, $B_h$ e ao bloco correspondente da projeção de saída de cada cabeça. Essa **absorção de matrizes** muda a representação armazenada e as dimensões do cálculo; as projeções restantes ainda têm custo.

**Onde entra a posição?** O passo útil acima foi calcular uma consulta transformada e reutilizá-la para todas as chaves. Retome o RoPE do Módulo 4 e pergunte se esse passo ainda funciona. Uma rotação é linear em uma posição fixa, mas seu ângulo muda com a posição. Girar chaves reconstruídas fornece, portanto, para a posição de consulta $m$ e a posição de chave $n$:

$$
(R_mq)^\top R_n A c_n=q^\top R_{n-m}A c_n.
$$

A consulta efetiva $A^\top R_{n-m}^\top q$ agora depende de $n$. Ela não pode ser calculada uma vez e reutilizada para todas as chaves como antes. Comparar $RA$ com $AR$ também seria, em geral, mal definido: $A$ é retangular.

O DeepSeek-V2 separa as duas tarefas. O ramo de conteúdo mantém a estrutura linear que permite a absorção; um pequeno ramo RoPE separado fornece a posição. Os dois termos são somados para formar o logit. As projeções de conteúdo ainda podem ser absorvidas, enquanto a chave posicional é armazenada junto com o estado latente. O notebook verifica ambos os termos de pontuação e a saída projetada. Essa é uma equivalência algébrica; a qualidade do modelo exige avaliação empírica separada. [DeepSeek-V2, seção 2.1](https://arxiv.org/html/2405.04434v5).

![VIZ m5/04 — cálculo no espaço latente](assets/modern-llms/en/module-05/m5_04_mla_latent.svg)
*A expansão da chave é movida para o lado da consulta; a expansão do valor é movida para depois da agregação. O ramo posicional permanece separado.*

## 8. FlashAttention: atenção densa sem o objeto quadrático na HBM

Agora mudamos a execução, não a representação do cache. Suponha que Q, K e V já sejam conhecidos e queiramos que toda interação permitida contribua. Podemos produzir o mesmo resultado sem manter toda a grande tabela de pontuações intermediárias? O FlashAttention aborda essa pergunta.

Para as estimativas de complexidade aqui, considere larguras iguais de chave e valor $d=d_h=d_v$. Escreva $P$ para a matriz de probabilidades de atenção.

Uma implementação que materializa os dados frequentemente grava a matriz de pontuações, lê-a para a softmax, grava as probabilidades e as lê novamente para o produto com valores. A aritmética não é o único custo; o caminho pela memória é caro.

Processar chaves em pequenos blocos parece simples até chegarmos à softmax. Seu denominador cobre todas as chaves disponíveis, portanto o peso de uma chave depende de pontuações fora de seu bloco. Normalizar cada bloco independentemente e somar as saídas calcularia outra função. Em vez disso, precisamos levar um cálculo global ainda inacabado de um bloco ao seguinte.

O FlashAttention divide Q, K e V em blocos que cabem na **SRAM — Static Random-Access Memory** — localizada no chip. Cada linha de consulta carrega três grandezas da softmax on-line entre blocos de chaves:

- o máximo acumulado $m$;
- o normalizador acumulado $\ell$;
- o numerador de valores, ou acumulador de saída, $n$.

O normalizador registra a soma dos pesos exponenciais não normalizados acumulados até então, enquanto o numerador registra os vetores de valor combinados com esses mesmos pesos. O máximo mantém as exponenciais em uma escala numericamente adequada. Juntas, essas grandezas resumem a parte da linha já processada sem exigir que mantenhamos cada peso individual de atenção.

Quando um bloco posterior aumenta o máximo, o estado anterior é multiplicado por $e^{m_{old}-m_{new}}$. A saída final é $n/\ell$.

Ambas as somas acumuladas precisam ser reescalonadas juntas. As exponenciais anteriores foram expressas em relação ao máximo antigo; o novo bloco pode exigir uma referência maior. Aplicar a mesma correção ao numerador e ao denominador mantém sua razão inalterada, mas coloca as contribuições antigas e novas em uma escala comum. Podemos então acrescentar o novo bloco sem revisitar chaves anteriores apenas para mudar essa referência.

Para uma consulta, sejam $x_j$ as pontuações das chaves permitidas no novo bloco e $v_j$ seus valores. Atualize o estado acumulado da seguinte maneira:

$$
m'=\max(m,\max_j x_j),\quad \alpha=e^{m-m'},\quad \widetilde p_j=e^{x_j-m'},
$$
$$
\ell'=\alpha\ell+\sum_j\widetilde p_j,\qquad n'=\alpha n+\sum_j\widetilde p_jv_j,\qquad O=n'/\ell'.
$$

Inicialize $m=-\infty$, $\ell=0$, $n=0$. Defina $\alpha=0$ para o primeiro bloco não vazio e pule blocos inteiramente mascarados. Se todos os blocos estiverem vazios, aplique a política explícita da seção 4. Isso evita $-\infty-(-\infty)$. Os [exercícios](/courses/modern-llms/module-05/exercises/) existentes e o [notebook do módulo](/courses/modern-llms/module-05/notebooks/) percorrem atualizações numéricas.

Uma afirmação de memória linear precisa incluir **todos** os arrays: construir antecipadamente uma máscara densa $N\times N$ mantém uma alocação quadrática. Nosso código em fluxo pode gerar uma máscara causal para cada bloco. Ele é uma referência transparente em CPU, não uma implementação de alto desempenho de FlashAttention.

![VIZ m5/05 — softmax on-line](assets/modern-llms/en/module-05/m5_05_online_softmax.svg)
*Uma linha de softmax on-line transporta seu máximo, soma de normalização e acumulador de valores entre blocos.*

É importante declarar a complexidade com precisão.

| Propriedade | Atenção densa com materialização | FlashAttention |
|---|---|---|
| Aritmética densa entre pares | $O(N^2d)$ | $O(N^2d)$ |
| Objeto completo $N\times N$ na HBM | sim | não |
| Memória adicional armazenada | quadrática | linear no comprimento da sequência |
| Tráfego de HBM | alto | substancialmente reduzido; depende da geometria de SRAM/blocos |

A análise de entrada/saída é parametrizada pela capacidade $M$ da memória rápida; não é uma redução universal para tráfego $O(Nd)$. O FlashAttention é chamado de exato porque calcula todas as interações densas em vez de selecionar um subconjunto. A ordem de ponto flutuante e aproximações do kernel ainda podem causar pequenas diferenças numéricas em relação a uma referência ingênua.

O algoritmo explica de onde vem a economia; não fornece um fator de aceleração independente do hardware. A vazão medida também depende do kernel, do dispositivo, da carga de trabalho e da linha de base. Os números a seguir descrevem um estudo de implementação específico, não uma consequência apenas da identidade da softmax on-line.

O FlashAttention-4 relata até 1.613 TFLOP/s em BF16 na B200, aproximadamente 71% do pico, com aceleração de até 1,3 vez sobre cuDNN 9.13 e 2,7 vezes sobre Triton nas configurações dos autores. [Artigo primário](https://arxiv.org/abs/2603.05451).

![VIZ m5/06 — entrada/saída em blocos](assets/modern-llms/en/module-05/m5_06_tiling_memory.svg)
*A divisão em blocos remove o intermediário quadrático na HBM, não a aritmética quadrática da atenção densa.*

## 9. Atenção em janelas e organização das camadas

O FlashAttention manteve as interações permitidas e mudou sua execução. Agora consideramos reduzir as próprias interações. A regra mais simples ignora o conteúdo da consulta e usa a distância: mantém uma parte recente do prefixo.

Uma camada de janela deslizante permite que cada consulta veja apenas as $W$ chaves mais recentes. Seu cache de decode pode parar de crescer após $W$ posições se o armazenamento antigo for descartado ou reutilizado. Uma pilha de camadas locais pode propagar informações além de uma janela; o alcance discutido abaixo é um limite de dependência. Ele não garante que um fato sobreviva a muitas transformações nem equivale a uma conexão global direta.

Pilhas de decodificador puramente com janelas existem. O Mistral-7B-v0.1 com janela de 4096 é um exemplo documentado. Modelos híbridos acrescentam camadas globais para encurtar caminhos de longo alcance.

| Família de modelos | Organização publicada |
|---|---|
| Mistral-7B-v0.1 | atenção em janela deslizante por todo o decodificador |
| gpt-oss-120b | 18 camadas com janela 128 e 18 completas, alternadas |
| Gemma 2 | camadas de janela 4096 e de atenção completa intercaladas em proporção 1:1 dentro de um contexto de 8192 tokens |
| Gemma 4 | atenção local/global híbrida; camada final global |

É por isso que uma estimativa de cache deve considerar as camadas. Um campo global `sliding_window` ou um único comprimento de contexto não revela quantas camadas mantêm quais posições.

![VIZ m5/03 — organizações híbridas](assets/modern-llms/en/module-05/m5_03_layer_alternation.svg)
*Camadas locais e globais criam caminhos de dependência diferentes e leis diferentes de crescimento do cache.*

A janela inclui a posição atual. Com $L$ camadas locais consecutivas, janela igual $W$ e sem dilatação, a dependência mais distante está $L(W-1)$ posições atrás. Um armazenamento de cache limitado também exige descarte ou reutilização; uma máscara, por si só, não limita a alocação. Verifique a versão do checkpoint: versões posteriores do Mistral não precisam compartilhar a política de janela da v0.1.

## 10. “Attention sink” refere-se a dois objetos diferentes

Uma janela móvel levanta outra pergunta: todas as posições antigas são igualmente descartáveis? Uma posição pode importar para a normalização da atenção mesmo quando carrega pouca informação do que se busca no momento. O termo *attention sink* surge aqui, mas nomeia duas construções diferentes que devem ser mantidas separadas.

O StreamingLLM observou que modelos treinados frequentemente colocam grande massa de atenção em tokens reais iniciais, mesmo quando esses tokens não são semanticamente importantes. Descartar seu estado K/V de uma janela móvel pode desestabilizar o modelo. Manter alguns tokens iniciais junto com a janela recente restaura o comportamento. Essa é uma propriedade empírica de mapas de atenção existentes. [StreamingLLM](https://arxiv.org/abs/2309.17453).

O gpt-oss implementa um mecanismo diferente. Cada cabeça de consulta possui um escalar aprendido $s_h$. O escalar é acrescentado como uma coluna extra de pontuação antes da softmax. Após a normalização, essa coluna é removida antes da multiplicação por V, portanto recebe massa de probabilidade, mas não contribui com um vetor de valor.

A softmax ainda produz uma distribuição cuja soma é um sobre a linha expandida, incluindo a posição extra. Porém, apenas os valores dos tokens reais contribuem para a saída. A distribuição normalizada completa e os coeficientes usados para misturar esses valores reais deixam, portanto, de ser o mesmo conjunto: parte da massa pertence à posição com valor zero.

Para 128 pontuações de tokens todas iguais a zero:

$$
p_{sink}=\frac{e^{s_h}}{128+e^{s_h}}.
$$

Com $s_h=0,2,5$, o sink recebe aproximadamente 0,78%, 5,46% e 53,69% da massa.

Uma pontuação constante aprendida não equivale a uma chave fixa comum. Uma chave produziria $q^\top k_{sink}$ e variaria com a consulta. A abstração exata é uma posição extra de pontuação com valor zero. Ela só poderia ser representada por atenção de produto escalar estendendo o espaço com uma coordenada constante ou adicionando suporte no kernel.

![VIZ m5/08 — dois sinks](assets/modern-llms/en/module-05/m5_08_sinks.svg)
*O StreamingLLM preserva entradas K/V reais iniciais; o gpt-oss acrescenta uma posição de pontuação aprendida sem contribuição de valor.*

Uma verificação útil: deslocar apenas os logits dos tokens enquanto o sink permanece fixo muda a saída. A invariância da softmax a deslocamentos exige deslocar todos os logits, inclusive o sink.

## 11. Atenção esparsa: selecionar um subconjunto de posições

Uma janela é barata de especificar, mas a informação relevante não precisa estar próxima. Uma camada global restaura o acesso a todo o prefixo ao custo de todas as suas interações. Uma terceira opção é identificar um pequeno conjunto de candidatas a baixo custo e reservar o cálculo principal de atenção para esse conjunto.

Uma janela seleciona chaves pela distância. A **seleção baseada em conteúdo** estima relevância a partir das características de consulta e chave. Dado um conjunto selecionado $I(q)$, a operação principal de atenção é:

$$
O(q)=\operatorname{softmax}\left(qK_{I(q)}^\top/\sqrt{d_h}\right)V_{I(q)}.
$$

Essa é atenção exata sobre o subconjunto selecionado, mas geralmente difere da atenção sobre todas as posições visíveis. Um seletor mais barato pode deixar passar informações necessárias à operação principal.

Ao contrário do FlashAttention, essa abordagem faz mais que organizar o mesmo trabalho de outra forma: algumas interações nunca são avaliadas. Implementar corretamente a atenção sobre o conjunto escolhido é apenas parte do requisito. O procedimento de seleção também precisa manter as informações necessárias à tarefa. Os métodos a seguir diferem principalmente na maneira como constroem esse conjunto.

| Mecanismo | Unidade de seleção | Regra e condições |
|---|---|---|
| Máscara esparsa fixa | blocos ou posições | Padrão predeterminado; a qualidade depende do modelo e da tarefa |
| MoBA — Mixture of Block Attention | blocos K/V | Produto escalar da consulta com a chave média do bloco, seguido da seleção dos blocos mais bem pontuados |
| NSA — Native Sparse Attention | resumos comprimidos, blocos selecionados, janela local | Ramos treinados conjuntamente e projetados para execução em hardware |
| DSA — DeepSeek Sparse Attention | tokens | Um indexador leve treinado seguido de *top-k*: manter as $k$ posições de maior pontuação |

**MoBA não acrescenta parâmetros separados de roteador treinável.** Sua pontuação de bloco usa representações Q/K existentes, cujas projeções aprendem com o modelo. O bloco atual é sempre incluído com uma máscara causal; blocos futuros são excluídos. O gating sem parâmetros não garante que substituir a atenção em um checkpoint arbitrário preserve a qualidade: o artigo estuda treinamento e organizações híbridas. [MoBA, seção 2.2](https://arxiv.org/html/2502.13189v1).

A **NSA** combina compressão, seleção de blocos e uma janela local. O ramo comprimido fornece uma visão geral, os blocos selecionados fornecem detalhes e a janela cobre o contexto próximo. Os ramos aprendem juntos; os ganhos relatados pertencem aos modelos e kernels dos autores. [NSA](https://arxiv.org/abs/2502.11089).

A **DSA** estreou no DeepSeek-V3.2-Exp em 29 de setembro de 2025 e continuou no DeepSeek-V3.2. O indexador é um mecanismo menor de pontuação de relevância que propõe posições para a atenção principal, mais cara. Seu cálculo, memória e treinamento também devem ser contabilizados. Um indexador que percorre todas as chaves ainda pode realizar trabalho quadrático no prefill, mesmo quando cada comparação é barata. [Relatório técnico V3.2](https://arxiv.org/abs/2512.02556).

A seleção também tem custo próprio. A atenção principal pode ler uma lista curta, mas o indexador pode ter precisado percorrer todo o prefixo para produzi-la. A economia vem do equilíbrio entre duas etapas: pontuação barata de candidatas e processamento mais caro das posições selecionadas.

Para uma consulta, $N$ chaves, largura $d$ da comparação principal e largura $r$ do indexador, uma contagem simples de produtos escalares em duas etapas é $Nr+kd$. Em relação a $Nd$, isso é $r/d+k/N$, **não apenas $k/N$**. Ainda exclui projeções do indexador, seleção top-k, softmax, agregação de valores e movimentação de dados. A demonstração do projeto separa cobertura da lista curta, recuperação final e erro da saída de atenção.

Em 10 de outubro de 2026, essa direção também inclui comprimir várias posições em uma entrada de cache. O DeepSeek-V4 combina **Compressed Sparse Attention (CSA)** e **Heavily Compressed Attention (HCA)**. O relatório do DeepSeek-V4.1-Flash acrescenta CSA2, reutilização de KV entre camadas e armazenamento em cache FP4. Essas técnicas combinam armazenamento, seleção e posicionamento na memória de novas maneiras; nossas contagens de bytes da MLA não se transferem para elas. Uma afirmação de execução subquadrática precisa cobrir todo o fluxo. [Cartão do modelo V4 para desenvolvedores](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash), [relatório V4.1-Flash](https://arxiv.org/abs/2609.19969).

## 12. Uma referência transparente em NumPy

A referência usa uma máscara aditiva: 0 permite um par e `-inf` o proíbe. Ela explicita as dimensões e o comportamento de linhas vazias em pequenas entradas. O [notebook do módulo](/courses/modern-llms/module-05/notebooks/) existente acrescenta execução em fluxo e experimentos de MLA.

**Abra a implementação de SDPA e GQA**


```python
import math
from typing import Literal
import numpy as np

EmptyRowPolicy = Literal["error", "zero"]

def make_mask(n: int, window: int | None = None, n_sink: int = 0) -> np.ndarray:
    """Return an additive causal mask of shape [n, n].

    Allowed entries are 0 and forbidden entries are -inf. `window` keeps only the
    latest `window` causal keys; `n_sink` preserves initial real positions as StreamingLLM-style anchors.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise ValueError("n must be positive")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
        raise ValueError("window must be positive")
    if isinstance(n_sink, bool) or not isinstance(n_sink, int) or not 0 <= n_sink <= n:
        raise ValueError("n_sink must satisfy 0 <= n_sink <= n")
    if n_sink and window is None:
        raise ValueError("n_sink is meaningful only together with a finite window")

    query_pos = np.arange(n)[:, None]
    key_pos = np.arange(n)[None, :]
    allowed = key_pos <= query_pos
    if window is not None:
        allowed &= (query_pos - key_pos) < window
        allowed |= (key_pos < n_sink) & (key_pos <= query_pos)
    return np.where(allowed, 0.0, -np.inf)

def sdpa(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    sink: float | np.ndarray | None = None,
    empty_row: EmptyRowPolicy = "error",
    return_weights: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Compute transparent scaled dot-product attention.

    Shapes:
        Q [..., T_q, d_k], K [..., T_k, d_k], V [..., T_k, d_v].
        `mask` must broadcast to [..., T_q, T_k]. A finite entry is an additive
        bias; -inf forbids the key. A per-head sink should be reshaped so it
        broadcasts to [..., T_q, 1].

    `empty_row="error"` rejects a row with no key and no sink. `"zero"` returns
    zero weights/output for that row, which is useful for explicit padding rows.
    """
    if empty_row not in {"error", "zero"}:
        raise ValueError("empty_row must be 'error' or 'zero'")

    Q, K, V = (np.asarray(x) for x in (Q, K, V))
    if min(Q.ndim, K.ndim, V.ndim) < 2 or any(0 in x.shape for x in (Q, K, V)):
        raise ValueError("Q, K, and V must each have at least two dimensions")
    if Q.shape[-1] != K.shape[-1]:
        raise ValueError("Q and K must have the same d_k")
    if K.shape[-2] != V.shape[-2]:
        raise ValueError("K and V must have the same T_k")
    try:
        np.broadcast_shapes(Q.shape[:-2], K.shape[:-2], V.shape[:-2])
    except ValueError as exc:
        raise ValueError("Q/K/V batch dimensions are not broadcast-compatible") from exc
    if not all(np.isfinite(x).all() for x in (Q, K, V)):
        raise ValueError("Q, K, and V must contain only finite values")

    # Keep float32/float64 inputs in their precision; integer examples become float64.
    dtype = np.result_type(Q.dtype, K.dtype, V.dtype, np.float32)
    Q, K, V = (x.astype(dtype, copy=False) for x in (Q, K, V))
    d_k = Q.shape[-1]
    scale = np.asarray(1.0 / math.sqrt(d_k), dtype=dtype)
    with np.errstate(over="ignore", invalid="ignore"):
        scores = (Q @ np.swapaxes(K, -1, -2)) * scale
    if not np.isfinite(scores).all():
        raise FloatingPointError("Q @ K.T overflowed; rescale the inputs")

    if mask is not None:
        mask = np.asarray(mask, dtype=dtype)
        if np.isnan(mask).any() or np.isposinf(mask).any():
            raise ValueError("mask may contain finite biases and -inf, but not NaN/+inf")
        try:
            mask = np.broadcast_to(mask, scores.shape)
        except ValueError as exc:
            raise ValueError(f"mask shape {mask.shape} does not broadcast to {scores.shape}") from exc
        finite_bias = np.isfinite(mask)
        with np.errstate(over="ignore", invalid="ignore"):
            scores = scores + mask
        if np.any(finite_bias & ~np.isfinite(scores)):
            raise FloatingPointError(
                "adding the finite mask bias overflowed; reduce the bias magnitude"
            )

    has_token = np.isfinite(scores).any(axis=-1, keepdims=True)
    token_max = np.max(scores, axis=-1, keepdims=True)

    sink_logits = None
    if sink is not None:
        sink_logits = np.asarray(sink, dtype=dtype)
        if not np.isfinite(sink_logits).all():
            raise ValueError("sink logits must be finite")
        try:
            sink_logits = np.broadcast_to(sink_logits, token_max.shape)
        except ValueError as exc:
            raise ValueError(
                f"sink shape {sink_logits.shape} does not broadcast to {token_max.shape}"
            ) from exc
        row_max = np.maximum(token_max, sink_logits)
    else:
        if empty_row == "error" and not has_token.all():
            bad = np.argwhere(~has_token.squeeze(-1))
            raise ValueError('Attention contains fully masked rows' + f": {bad[:8].tolist()}")
        # A zero-policy row gets a harmless max of 0; all its exponentials stay 0.
        row_max = np.where(has_token, token_max, np.zeros_like(token_max))

    token_exp = np.where(
        np.isfinite(scores), np.exp(scores - row_max), np.zeros_like(scores)
    )
    denominator = token_exp.sum(axis=-1, keepdims=True)
    if sink_logits is not None:
        denominator += np.exp(sink_logits - row_max)

    weights = np.divide(
        token_exp,
        denominator,
        out=np.zeros_like(token_exp),
        where=denominator > 0,
    )
    output = weights @ V
    return (output, weights) if return_weights else output

def gqa(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    n_heads: int,
    n_kv_heads: int,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Educational grouped-query attention for 2D projected sequences.

    Q [T, H*d_k], K [T, H_kv*d_k], V [T, H_kv*d_v].
    The output has shape [T, H*d_v].
    """
    Q, K, V = (np.asarray(x) for x in (Q, K, V))
    if any(x.ndim != 2 or 0 in x.shape for x in (Q, K, V)):
        raise ValueError("GQA expects 2D projected sequences")
    if not (Q.shape[0] == K.shape[0] == V.shape[0]):
        raise ValueError("Q, K, and V must have the same sequence length")
    if any(isinstance(h, bool) or not isinstance(h, int) or h <= 0 for h in (n_heads, n_kv_heads)) or n_heads % n_kv_heads:
        raise ValueError("n_heads must be a positive multiple of n_kv_heads")
    if Q.shape[1] % n_heads:
        raise ValueError("Q width must be divisible by n_heads")
    if K.shape[1] % n_kv_heads or V.shape[1] % n_kv_heads:
        raise ValueError("K/V widths must be divisible by n_kv_heads")

    T = Q.shape[0]
    d_k = Q.shape[1] // n_heads
    if K.shape[1] // n_kv_heads != d_k:
        raise ValueError("Q and K head dimensions must match")
    d_v = V.shape[1] // n_kv_heads

    q = Q.reshape(T, n_heads, d_k).transpose(1, 0, 2)
    k = K.reshape(T, n_kv_heads, d_k).transpose(1, 0, 2)
    v = V.reshape(T, n_kv_heads, d_v).transpose(1, 0, 2)
    group_size = n_heads // n_kv_heads
    # repeat preserves groups [kv0, kv0, ..., kv1, kv1, ...].
    k = np.repeat(k, group_size, axis=0)
    v = np.repeat(v, group_size, axis=0)
    z = sdpa(q, k, v, mask)
    return z.transpose(1, 0, 2).reshape(T, n_heads * d_v)
```

`n_sink` em `make_mask` mantém posições reais iniciais. `sink` em `sdpa` acrescenta um logit com valor zero. Os testes os tratam separadamente.

## 14. Leitura da configuração e do código do gpt-oss

Use um exemplo externo reproduzível: a configuração **gpt-oss-120b** na revisão `b5c939de…` e o código de referência `openai/gpt-oss` em `7b583341…`. As notas de dados fornecem revisões completas e hashes SHA-256. O M5 mantém sua própria cópia da configuração, portanto edições em módulos vizinhos não podem alterar o experimento.

**Agrupamento de cabeças.** Consultas têm dimensões `[tokens, H_kv, H_q/H_kv, head_dim]`; chaves e valores têm dimensões `[tokens, H_kv, head_dim]`. Aqui, 64 cabeças de consulta compartilham oito conjuntos K/V, com oito consultas por grupo.

**Máscaras de camada.** `AttentionBlock` dá aos índices pares, a partir de zero, uma janela de 128. Índices ímpares usam atenção causal completa: 18 camadas locais e 18 completas no modelo de 36 camadas.

**Sink aprendido.** Cada cabeça de consulta tem um escalar em `sinks`. A função `sdpa` o acrescenta às pontuações, normaliza toda a linha e remove a última coluna antes de multiplicar por V. Isso implementa a seção 10. O RoPE atua sobre Q/K antes da comparação.

**O que esse código estabelece.** A função de referência em PyTorch materializa uma matriz de pontuações completa e não implementa um cache KV móvel limitado. A máscara informa quais chaves uma camada precisa; o sistema de atendimento deve descartar ou reutilizar o armazenamento antigo. Assim, **4,504 GiB é um cálculo de carga útil K/V que pressupõe armazenamento local limitado por janela**, não o pico de alocação medido dessa função. O notebook verifica a configuração e a aritmética; um validador separado compara a fórmula de sink/GQA com a função original fixada.

![VIZ m5/09 — da configuração à contabilização do cache](assets/modern-llms/en/module-05/m5_09_config_attention.svg)
*A configuração fornece dimensões, o código fornece agrupamento e máscaras, e a política de armazenamento determina a alocação efetiva.*

## 15. O panorama em 10 de outubro de 2026

Esta tabela é um mapa de mecanismos. Os exemplos identificam uma versão ou indicam variações dentro de uma família. Compartilhar um nome de atenção não implica o mesmo uso de memória ou a mesma velocidade.

| Exemplo | Representação mantida | Posições visíveis e condições |
|---|---|---|
| Llama 3.x | GQA | Atenção causal completa; o número de cabeças varia com o tamanho do modelo |
| Mistral-7B-v0.1 | GQA | Janela 4096 em toda a pilha; específica dessa versão |
| gpt-oss-120b | GQA, oito cabeças KV | Alternância de janela 128 e atenção completa; sink aprendido |
| Gemma 2 / Gemma 4 | Dimensões dependentes da variante | Camadas locais e globais; Gemma 4 termina com uma camada global |
| DeepSeek-V2/V3 | MLA | Estado latente compartilhado e componente posicional separado |
| DeepSeek-V3.2 | MLA mais indexador DSA | Atenção principal sobre tokens selecionados; inclua os custos do indexador |
| DeepSeek-V4 / V4.1-Flash | Entradas comprimidas; V4.1 também reutiliza KV entre camadas | Combinação de compressão, seleção e mecanismos locais; calcule o armazenamento do formato específico |
| FlashAttention-4 | Não define a representação KV de um modelo | Estratégia de execução; suporte a máscara e precisão depende do kernel |

Essas linhas se baseiam em configurações e relatórios públicos: [Llama 3](https://arxiv.org/abs/2407.21783), [Mistral v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1/blob/main/config.json), [Gemma 2](https://arxiv.org/abs/2408.00118), [Gemma 4](https://ai.google.dev/gemma/docs/core/model_card_4). Para gpt-oss, veja a seção 14; para MLA, DSA, V4 e FlashAttention, veja as seções 7–11.

Ao ler uma nova arquitetura, registre **o que é armazenado, quantas posições cada camada precisa, como as posições são selecionadas e como o cálculo é executado**. Acrescente formatos numéricos, tamanho do lote de sequências e localização do cache. O comprimento do contexto passa então a fazer parte de uma estimativa de recursos verificável.

## 16. Atenção multimodal: onde as informações da imagem são armazenadas

Com **fusão antecipada** (*early fusion*), representações visuais entram na sequência do decodificador de linguagem. Essas posições herdam o mecanismo de atenção e o formato KV do decodificador.

Considere um decodificador hipotético com atenção completa em todas as camadas e carga útil K/V de 72 KiB por posição. Para uma sequência, 4.096 posições visuais adicionais exigem:

$$
4096\cdot72\text{ KiB}=288\text{ MiB}.
$$

Isso conta apenas os K/V adicionais, excluindo pesos, ativações do codificador de visão e arrays temporários. Camadas com janelas exigem uma contagem separada das posições visuais ainda mantidas em cada janela.

Com **atenção cruzada**, um codificador de visão produz uma sequência separada de características à qual as consultas de linguagem prestam atenção. O codificador não precisa ser executado novamente em cada camada de linguagem. Entretanto, camadas diferentes de atenção cruzada podem projetar e armazenar em cache seus próprios K/V visuais, portanto esses custos devem ser contabilizados separadamente.

A conexão entre modalidades determina tanto as dimensões das projeções quanto onde o estado é armazenado. O Módulo 16 desenvolve essas arquiteturas em mais detalhes.

## 19. Principais conclusões

![VIZ m5/10 — atenção em uma página](assets/modern-llms/en/module-05/m5_10_cheatsheet.svg)
*Quatro eixos independentes formam um perfil de atenção: geometria do cache, organização das camadas, seleção de posições e kernel de execução.*

- **O cálculo do cache é específico de cada camada.** $2LH_{kv}d_hb$ conta bytes por posição mantida em camadas idênticas; some camadas heterogêneas usando seus comprimentos mantidos.
- **MQA e GQA reduzem cabeças KV.** Uma razão de agrupamento comum não é um ótimo universal de qualidade.
- **MLA muda o objeto armazenado em cache.** Uma razão bruta de elementos e a redução de cache de ponta a ponta de um artigo são comparações diferentes.
- **FlashAttention não lineariza a atenção densa.** Ele elimina o intermediário quadrático na HBM e reduz entrada/saída.
- **Camadas em janela permitem estado local limitado se o armazenamento for reutilizado ou descartado.** A profundidade cria possíveis caminhos longos, não recuperação global garantida.
- **Attention sink tem dois significados.** Sinks de tokens reais iniciais e posições de pontuação aprendidas devem ser distinguidos.
- **A atenção esparsa seleciona posições.** Custo da seleção, requisitos de treinamento e estado das evidências importam tanto quanto a complexidade assintótica.
- **O comprimento do contexto não é um perfil completo de atenção.** Estado, conectividade, tipo numérico, carga de trabalho e implementação determinam o custo.

**Próximo: M6.** A atenção mistura informações entre posições. A seguir examinaremos como normalização, não linearidades e conexões residuais controlam sua escala e transformação dentro de um bloco.

[Módulo 6 — Normalização, ativações e anatomia do bloco](/courses/modern-llms/module-06/).

## 20. Fontes primárias

- Vaswani et al., *Attention Is All You Need* — [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Shazeer, MQA — [arXiv:1911.02150](https://arxiv.org/abs/1911.02150)
- Ainslie et al., GQA — [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- DeepSeek-V2 / MLA — [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
- FlashAttention — [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)
- FlashAttention-4 — [arXiv:2603.05451](https://arxiv.org/abs/2603.05451)
- Mistral 7B — [arXiv:2310.06825](https://arxiv.org/abs/2310.06825)
- StreamingLLM — [arXiv:2309.17453](https://arxiv.org/abs/2309.17453)
- MoBA — [arXiv:2502.13189](https://arxiv.org/abs/2502.13189)
- NSA — [arXiv:2502.11089](https://arxiv.org/abs/2502.11089)
- DSA / DeepSeek-V3.2-Exp — [lançamento oficial](https://api-docs.deepseek.com/news/news250929)
- DeepSeek-V3.2 — [relatório técnico](https://arxiv.org/abs/2512.02556)
- DeepSeek-V4 — [cartão do modelo](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
- DeepSeek-V4.1-Flash — [relatório técnico](https://arxiv.org/abs/2609.19969)
- gpt-oss — [repositório oficial](https://github.com/openai/gpt-oss)

**Outras conexões com o curso.** Paginação KV, descarregamento e separação de prefill/decode são desenvolvidos no Módulo 10. O posicionamento da atenção multimodal é desenvolvido no Módulo 16.

---

*Panorama verificado em 10 de outubro de 2026. Os números de memória são cálculos reproduzíveis para as organizações declaradas; os números externos de desempenho mantêm o hardware e o protocolo de seus autores.*
