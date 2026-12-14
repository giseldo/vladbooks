# Módulo 7. Mistura de especialistas

*Curso “Modern LLMs” · Aula do Módulo 7 · edição 2026.10.25*

> **Sobre este módulo.** No M6, a rede de propagação direta respondia pela maior parte dos parâmetros em nosso exemplo de bloco Transformer. Uma **mistura de especialistas (MoE)** substitui essa rede única por um conjunto de FFNs separadas, chamadas especialistas. Cada token usa apenas algumas delas, permitindo que a capacidade armazenada cresça sem avaliar todo o conjunto para cada token.
>
> Uma pequena rede aprendida, o **roteador**, decide quais especialistas usar. Acompanharemos suas pontuações pela seleção e pela saída ponderada e depois perguntaremos como manter a carga equilibrada. Contagens explícitas para gpt-oss e DeepSeek-V3 conectam o mecanismo ao armazenamento de parâmetros e à comunicação. Projetos de roteamento mais elaborados se apoiam nessa base no caminho de consulta.
>
> **Pré-requisitos.** Os Módulos 1, 5 e 6 fornecem a base útil: parâmetros totais versus ativos, geometria de atenção e custo em parâmetros de uma rede de propagação direta SwiGLU. Toda a notação necessária aos cálculos é apresentada novamente aqui.

**Caminhos de leitura.** Para compreender o mecanismo, leia a seção 1, depois as seções 4–10 pulando os detalhes de implementação B09/B10, e termine com a seção 19, exceto o ponto sobre LatentMoE. Use as [perguntas Q1–Q5 e Q7](/courses/modern-llms/module-07/tests/) e depois os [exercícios E1 e E3–E4](/courses/modern-llms/module-07/exercises/). Q6 e E5 vêm após a seção 11; E2 e E6 ampliam os caminhos de consulta e projeto. Acompanhe um token e observe seleção, pesos da mistura e custo do sistema.

Para a leitura de implementação, retome as seções 6–7, percorra as seções 12 e 14 e use o [notebook do módulo](/courses/modern-llms/module-07/notebooks/). Use as seções 2–3, 11 e 15–16 como referência para história, roteadores alternativos e contratos específicos de modelos. A atenção do M5 e os blocos de propagação direta do M6 são a base necessária.

---

## 1. O compromisso: capacidade sem ativar todo o conjunto

Uma rede de propagação direta densa aplica todas as suas matrizes a cada token. Se aumentamos essa rede, a capacidade armazenada e a aritmética por token crescem juntas. A MoE muda a unidade de execução condicional. Uma camada armazena $E$ especialistas completos de propagação direta. Um pequeno roteador atribui pontuações a eles usando o vetor oculto do token e depois seleciona as $k$ maiores pontuações: **roteamento top-k**. A entrada dessa decisão é a representação vetorial, não o ID do vocabulário.

Isso cria duas grandezas relacionadas, mas não intercambiáveis:

- **parâmetros totais** descrevem todo o conjunto que o sistema de atendimento precisa disponibilizar;
- **parâmetros ativos** descrevem os parâmetros contabilizados segundo uma convenção declarada por token.

Essas são contagens de pesos, não medidas diretas de conhecimento ou latência. Uma convenção de contagem ativa deve dizer como trata atenção, camadas compartilhadas e a camada de saída. Mesmo uma contagem completa dos pesos participantes não descreve movimentação de dados, tamanhos de lote por especialista ou utilização do hardware. A qualidade também depende do treinamento. A distinção entre total e ativo é, portanto, um ponto de partida útil: separa o que o sistema armazena do que um token usa, sem fingir que qualquer um dos números resolve todas as outras perguntas.

A variedade já é ampla entre modelos abertos documentados. O gpt-oss-120b publica 117B de parâmetros totais e 5,1B ativos com 128 especialistas e roteamento top-4. O DeepSeek-V3 relata 671B/37B. O Kimi K3 chega a 2,8T/104B enquanto seleciona 16 de 896 especialistas roteados. Esses números de destaque vêm de arquiteturas diferentes e, às vezes, de regras de contagem diferentes. Uma comparação responsável pergunta, portanto, o que é comum, o que é roteado e quais matrizes de vocabulário ou módulos auxiliares estão incluídos.

O compromisso computacional também cria uma conta de sistemas. O conjunto de especialistas precisa ser armazenado em algum lugar, decisões de roteamento precisam se tornar lotes eficientes e dispositivos precisam trocar representações de tokens. Em grande escala distribuída, arquitetura e ambiente de execução devem ser projetados juntos. Nossa tarefa aqui é compreender sua interação e calcular os custos associados; implementar um ambiente distribuído está fora do curso.

## 2. De especialistas locais a modelos esparsos com trilhões de parâmetros

![VIZ m7/01 — a história da mistura de especialistas](assets/modern-llms/en/module-07/m7_01_moe_timeline.svg)
*A evolução de MoE como uma sequência de gargalos: gating aprendido, top-k esparso, paralelismo de especialistas e capacidade, especialistas granulares/compartilhados, balanceamento sem perda auxiliar e representações latentes roteadas.*

O ancestral estatístico é a mistura adaptativa de especialistas locais introduzida por Jacobs e Jordan. Uma rede de gating atribuía exemplos a preditores locais, permitindo que se especializassem. A MoE moderna mantém essa divisão de trabalho, mas muda tanto a escala quanto a forma computacional.

Shazeer et al. levaram especialistas com gating esparso a redes neurais muito grandes em 2017. O roteamento top-k tornou enorme a quantidade de parâmetros sem avaliar cada especialista, mas também tornou visível o colapso de especialistas: um especialista ligeiramente favorecido recebe mais dados, melhora mais rápido e atrai ainda mais tokens.

GShard e Switch Transformer transformaram especialistas esparsos em um componente distribuído do Transformer. Paralelismo de especialistas, fatores de capacidade, tráfego todos-para-todos e descarte de tokens se tornaram questões centrais. Switch simplificou o roteamento para top-1; ST-MoE introduziu a perda z do roteador como um de seus mecanismos de estabilização.

Mixtral tornou a MoE top-2 amplamente inspecionável em um modelo aberto. DeepSeekMoE propôs então segmentação mais fina de especialistas e especialistas compartilhados sempre ativos. DeepSeek-V3 combinou um grande conjunto granular com pontuações sigmoides, pré-seleção de grupos e vieses de balanceamento atualizados fora do objetivo do modelo de linguagem.

Pesquisas até 11 de outubro de 2026 seguem várias direções diferentes. LatentMoE comprime a representação roteada e a largura dos especialistas. ReMoE e métodos diferenciáveis posteriores modificam o próprio top-k. Propostas sem roteamento removem um roteador central separado. A ideia duradoura é computação condicional de especialistas; os contratos exatos de roteamento e execução continuam sendo escolhas de projeto em aberto.

## 3. Três ideias antigas escondidas na MoE moderna

### Um modelo de mistura

A forma conhecida é:

$$
y(x)=\sum_{i=1}^{E}g_i(x)f_i(x).
$$

A MoE esparsa torna a maioria dos $g_i(x)$ exatamente zero por meio da seleção top-k. Os especialistas são grandes FFNs densas, portanto o trabalho selecionado ainda se adapta bem a hardware de multiplicação matricial.

### Computação condicional

MoE é execução condicional estruturada. Ela difere da esparsidade arbitrária de pesos porque as unidades ativas são grandes blocos. Um especialista escolhido pode ser avaliado por GEMM densa; o desafio é reunir tokens suficientes para cada especialista tornar essa GEMM eficiente.

### Um despachante distribuído

O roteador também é um escalonador. Se um especialista recebe o dobro da carga de seus pares, a etapa pode ser limitada pelo dispositivo que o hospeda. Portanto, um bom modelo de probabilidades não basta: capacidade, posicionamento, rede e comportamento das filas também importam.

Essas perspectivas explicam por que o módulo precisa tanto de equações quanto de aritmética de sistemas. A fórmula da mistura explica a saída; a computação condicional explica parâmetros totais versus ativos; a perspectiva de despachante explica balanceamento de carga e paralelismo de especialistas.

## 4. Um contrato tipado para roteamento e contagem de parâmetros

Comece pelo cálculo que as variantes têm em comum. No M6, uma FFN lia o estado de um token e retornava uma atualização para a soma residual. Um ramo MoE primeiro escolhe quais FFNs executar. Cada especialista escolhido lê o mesmo estado de entrada, transforma-o independentemente e retorna um vetor. Suas saídas ponderadas formam uma atualização; não são uma cadeia em que um especialista alimenta o seguinte.

Duas decisões estão envolvidas: **quais especialistas são executados** e **quanto suas saídas contribuem**. Tornaremos a distinção concreta com pontuações sigmoides e um viés de seleção, o projeto retomado nos exemplos do DeepSeek. Essa é uma regra de roteamento, não a definição de toda camada MoE.

Primeiro, separe dois tipos de especialista. Um **especialista roteado** é executado apenas quando selecionado; um **especialista compartilhado** é executado para cada token. Seja o vetor do token $x\in\mathbb{R}^h$. O vetor $w_i$ do roteador produz um logit $z_i=w_i^\top x$. Aplicar a sigmoide $\sigma(z)=1/(1+e^{-z})$ fornece uma pontuação independente:

$$
s_i=\sigma(w_i^\top x).
$$

Essas pontuações são calculadas independentemente. Ainda não distribuímos uma quantidade unitária de massa de probabilidade pelo conjunto. A pontuação fornece grandezas para comparar; a seleção e a ponderação da saída ainda precisam ser especificadas.

Um controlador de balanceamento pode acrescentar um **viés de seleção** $b_i$ por especialista. Isso é separado de um viés dentro da projeção linear. O conjunto de índices selecionados é:

$$
\mathcal T(x)=\operatorname{TopK}(s_i+b_i,k).
$$

Após o top-k, sabemos quais especialistas serão executados, mas ainda não quanto cada resultado entrará na saída. O viés de seleção ajudou a determinar o pertencimento ao conjunto. Ele não precisa também amplificar a contribuição do especialista selecionado. Nesse projeto, os pesos da mistura são normalizados a partir das pontuações originais, e não dos valores de seleção com viés:

$$
g_i=\rho\,\frac{s_i}{\sum_{j\in\mathcal T(x)}s_j},
\qquad i\in\mathcal T(x).
$$

A escala $\rho>0$ é uma configuração da arquitetura: os gates selecionados somam $\rho$. Com $S$ especialistas compartilhados, o ramo de especialistas retorna:

$$
\operatorname{MoE}(x)
=
\sum_{i\in\mathcal T(x)}g_i\operatorname{FFN}_i(x)
+
\sum_{j=1}^{S}\operatorname{FFN}^{\text{shared}}_j(x).
$$

Ambas as somas retornam vetores de largura $h$, prontos para serem somados ao fluxo residual como no M6. Um gate controla uma contribuição à saída; ele não precisa ser uma probabilidade calibrada de especialização. Esse exemplo sigmoide é diferente da softmax sobre logits selecionados usada pelo gpt-oss na seção 14.

Do lado de fora do ramo, sua tarefa continua conhecida: ler o estado atual e produzir uma atualização da largura correta. Por dentro, um conjunto de transformações candidatas e uma escolha dependente da entrada substituíram a FFN única. Manter essas duas perspectivas separadas facilita comparar roteadores sem perder de vista o bloco ao redor.

![VIZ m7/02 — anatomia de uma camada MoE](assets/modern-llms/en/module-07/m7_02_moe_block.svg)
*Estado residual, roteador, especialistas roteados top-k, especialistas compartilhados sempre ativos e a distinção entre o conjunto armazenado e o caminho ativo de um token.*

Agora separe o cálculo de uma saída do inventário de pesos. O token usa seus especialistas escolhidos e as partes comuns do modelo; o sistema também precisa armazenar especialistas que esse token não seleciona. Podemos contabilizar ambas as grandezas começando por um especialista e declarando quantas cópias são armazenadas e usadas.

Um especialista SwiGLU com largura oculta $h$ e largura intermediária de especialista $i_{\text{exp}}$ contém:

$$
3h\,i_{\text{exp}}
$$

parâmetros de matriz. Se as três projeções tiverem vieses, a contagem completa será:

$$
3h\,i_{\text{exp}}+2i_{\text{exp}}+h.
$$

Nenhuma fórmula única de total/ativo cobre todos os modelos. Uma contagem real precisa declarar:

- quantas camadas são densas e quantas são MoE;
- a quantidade e a largura dos especialistas roteados e compartilhados;
- se os embeddings compartilham pesos;
- quais projeções têm vieses;
- se há MTP ou módulos auxiliares;
- quais matrizes completas de vocabulário entram na convenção ativa;
- a arquitetura de atenção e quaisquer parâmetros extras de normalização.

Por isso, o código numérico usa um `MoEModelSpec` tipado. Ele torna as hipóteses dados explícitos em vez de escondê-las na álgebra. Nos exemplos de gpt-oss, os parâmetros ativos incluem uma projeção completa de vocabulário — a camada de saída —, mas não contabilizam uma consulta indexada ao embedding de entrada como se cada linha tivesse sido multiplicada.

## 5. Reconstrução dos dois modelos gpt-oss a partir de código aberto

A implementação aberta expõe detalhes que um resumo curto de configuração não mostra: vieses de QKV e saída, viés do roteador, vieses dos especialistas, sinks de atenção aprendidos, embeddings sem compartilhamento e matrizes de especialistas agrupadas.

Geometria compartilhada pelos dois modelos:

- vocabulário de 201.088;
- largura oculta e largura intermediária de especialista de 2.880;
- 64 cabeças de consulta, 8 cabeças KV, largura de cabeça 64;
- duas matrizes de vocabulário;
- projeções de atenção, roteador e especialistas com viés.

### gpt-oss-120b

Com 36 camadas, 128 especialistas e roteamento top-4, a reconstrução completa é:

| Componente | Parâmetros |
|---|---:|
| duas matrizes de vocabulário | 1.158.266.880 |
| atenção, incluindo vieses | 955.802.880 |
| todos os pesos e vieses dos especialistas | 114.701.598.720 |
| roteadores | 13.275.648 |
| escalas de normalização | 210.240 |
| sinks aprendidos | 2.304 |
| **Total** | **116.829.156.672** |

Segundo a convenção ativa declarada:

$$
P_{\text{active}}=5,132,849,472,
$$

e:

$$
P_{\text{total}}/P_{\text{active}}=22.761.
$$

Os valores publicados de 117B/5,1B são números arredondados adequados para destaque. O número do curso é uma contagem reproduzível com sua convenção associada.

### gpt-oss-20b

Para 24 camadas, 32 especialistas e o mesmo top-4:

$$
P_{\text{total}}=20,914,757,184,
$$

$$
P_{\text{active}}=3,608,307,264,
$$

$$
P_{\text{total}}/P_{\text{active}}=5.796.
$$

O top-4 seleciona uma fração muito maior de um conjunto de 32 especialistas do que de um conjunto de 128. Os dois modelos têm, portanto, fatores de esparsidade diferentes apesar de compartilharem o mesmo $k$.

![VIZ m7/03 — parâmetros totais e ativos](assets/modern-llms/en/module-07/m7_03_total_active.png)
*Contagens totais e ativas dos dois modelos gpt-oss e da reconstrução do DeepSeek-V3 pelo curso. Um gráfico logarítmico não apaga diferenças de convenção de contagem.*

A estimativa aproximada $2P_{\text{active}}$ cobre parte da aritmética das multiplicações matriciais de pesos. Ela não transforma a razão de 22,76 em um multiplicador de latência: posicionamento dos pesos, formação de lotes por especialista, atenção e comunicação continuam importando.

## 6. Um percurso numérico pelo roteador

A contabilidade do gpt-oss mostrou quantos pesos são armazenados e atribuídos a um token. Para examinar uma decisão de roteamento, volte à regra sigmoide da seção 4. O percurso a seguir ilustra essa regra, não a softmax sobre logits selecionados usada pelo gpt-oss; examinaremos esta última na seção 14.

Considere um token com logits do roteador:

```text
[1.2, -0.3, 2.1, 0.4, 1.7, -1.0, 0.9, 2.5]
```

As pontuações sigmoides são:

```text
[0.7685, 0.4256, 0.8909, 0.5987,
 0.8455, 0.2689, 0.7109, 0.9241].
```

O top-4 seleciona os especialistas:

```text
[7, 2, 4, 0]
```

com gates normalizados:

```text
[0.2695, 0.2598, 0.2466, 0.2241].
```

Agora atribua ao especialista 3 um viés de seleção de $+0.35$. O conjunto selecionado muda para:

```text
[3, 7, 2, 4].
```

O gate do especialista 3 ainda se baseia em sua pontuação original 0,5987, não em 0,9487. Os gates se tornam:

```text
[0.1837, 0.2835, 0.2733, 0.2594].
```

![VIZ m7/04 — percurso do roteador](assets/modern-llms/en/module-07/m7_04_router_trace.svg)
*Pontuações originais, pontuações de seleção com viés, especialistas selecionados e gates. O viés de balanceamento muda o pertencimento ao conjunto sem entrar nos pesos da mistura dos especialistas.*

O especialista favorecido entrou no conjunto sem receber automaticamente o maior gate. Mudar o conjunto também muda o denominador da normalização, portanto os outros especialistas selecionados recebem novos pesos. Separar seleção de ponderação significa que o viés não é somado diretamente às pontuações da mistura; isso não torna a saída final independente do viés.

Um conjunto maior introduz outra restrição. Podemos querer limitar não apenas o número de especialistas, mas também o número de destinos que recebem o token. Selecionar grupos antes de selecionar especialistas individuais fornece esse controle adicional.

O DeepSeek-V3 acrescenta uma etapa de grupos. Seus 256 especialistas roteados são divididos em oito grupos; um token primeiro mantém quatro grupos e depois escolhe oito especialistas entre eles. Com o viés de balanceamento ativado, a pontuação do grupo é construída a partir das duas pontuações ajustadas mais fortes de cada grupo. Os gates são então formados a partir das pontuações originais e multiplicados pelo fator de escala de roteamento do modelo.

Essa separação é amplamente útil: um sistema pode ter uma grandeza para *quem é elegível* e outra para *quanto a saída selecionada contribui*.

Agora podemos calcular a saída. Como o roteador aprende se sua decisão foi útil? Pertencimento ao conjunto e ponderação levam novamente a respostas diferentes. Índices top-k são discretos: uma pequena mudança de pontuação geralmente mantém o conjunto selecionado, até que uma fronteira seja cruzada e um especialista substitua outro. A diferenciação comum não passa por esses índices uma instrução suave sobre qual alternativa deveria ter sido escolhida.

Enquanto o conjunto permanece fixo, pesos selecionados da mistura podem transportar gradientes. Mudar um gate altera o vetor de saída e, por meio das camadas posteriores, a perda do modelo de linguagem. Isso dá ao roteador um caminho de aprendizado dentro da seleção atual. Com top-1 renormalizado, porém, o único gate é identicamente um. Seu valor deixa de depender da pontuação selecionada, portanto esse caminho não consegue treinar o roteador. A normalização dos gates e outros sinais de aprendizado devem, assim, ser inspecionados em conjunto; nem toda arquitetura top-1 renormaliza seu gate selecionado para um.

Vieses de seleção oferecem outra maneira de influenciar o roteamento. Eles podem mudar o pertencimento ao conjunto sem serem somados diretamente às pontuações da mistura. Essa distinção permitirá controlar a carga de trabalho a partir das contagens de atribuição na próxima seção.

**Implementação e verificações: B09**

### NumPy → PyTorch · B09 — MoE top-k: seleção de especialistas e pesos da mistura

Um viés de seleção pode mudar a escolha de especialistas enquanto os pesos da mistura ainda vêm das pontuações originais. O NumPy torna essa fronteira explícita; o PyTorch usa `topk` e `gather`.


```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_topk_router_explicit(
    logits: np.ndarray,
    top_k: int,
    *,
    selection_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not logits.size or not np.isfinite(logits).all():
        raise ValueError("expected non-empty finite logits[T,E]")
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or not 1 <= top_k <= logits.shape[1]:
        raise ValueError("top_k must be an integer in [1,E]")
    log_scores = -np.logaddexp(0.0, -logits)
    clean = np.exp(log_scores)
    # Without bias, monotonic sigmoid permits ranking logits before saturation.
    selection = logits if selection_bias is None else clean + selection_bias
    if selection.shape != logits.shape or not np.isfinite(selection).all():
        raise ValueError("selection_bias must broadcast to [T,E] and be finite")
    indices = np.argsort(-selection, axis=-1, kind="stable")[:, :top_k]
    selected_log = np.take_along_axis(log_scores, indices, axis=-1)
    weights = np.exp(selected_log - selected_log.max(axis=-1, keepdims=True))
    weights = weights / weights.sum(axis=-1, keepdims=True)
    return indices, weights
```

Pontuações originais, prioridades de seleção e gates permanecem separados. A normalização em espaço logarítmico evita 0/0 em logits muito negativos. Sem viés, ordenar logits evita empates artificiais causados pela saturação da sigmoide.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_topk_router_explicit(
    logits: torch.Tensor,
    top_k: int,
    *,
    selection_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim != 2 or not logits.numel() or not logits.is_floating_point() or not torch.isfinite(logits).all():
        raise ValueError("expected non-empty finite floating logits[T,E]")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= logits.shape[1]:
        raise ValueError("top_k must be an integer in [1,E]")
    z = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    log_scores = -torch.logaddexp(torch.zeros_like(z), -z)
    selection = z if selection_bias is None else log_scores.exp() + selection_bias
    if selection.shape != logits.shape or not torch.isfinite(selection).all():
        raise ValueError("selection_bias must broadcast to [T,E] and be finite")
    _, indices = torch.topk(selection, top_k, dim=-1)
    selected_log = log_scores.gather(-1, indices)
    weights = selected_log.softmax(dim=-1)
    return indices, weights
```

O PyTorch usa log-sigmoide, topk e gather, promovendo FP16/BF16 para FP32. Gradientes passam pelos gates selecionados, não pelos índices discretos; a ordem de empates de topk não é especificada. Um gate top-1 renormalizado é identicamente um e não fornece gradiente ao roteador por esse caminho.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Pontuações originais | log-sigmoide → exp | log-sigmoide → exp |
| Seleção | `argsort` estável | `torch.topk` |
| Peso selecionado | `take_along_axis` | `gather` |
| Viés | apenas seleção | mesmo contrato |
| Empates | ordenação estável de referência | ordem não garantida |

**Verificação executável de equivalência e casos-limite**

```python
logits_np = np.array([[2.1, -0.4, 0.8, 1.3], [0.2, 1.9, -1.1, 0.7]])
bias_np = np.array([0.0, 0.08, -0.03, 0.02])
i_np, w_np = numpy_topk_router_explicit(logits_np, 2, selection_bias=bias_np)
i_t, w_t = torch_topk_router_explicit(torch.tensor(logits_np), 2, selection_bias=torch.tensor(bias_np))
np.testing.assert_array_equal(i_np, i_t.numpy())
np.testing.assert_allclose(w_np, w_t.numpy())
extreme = np.array([[-1002., -1000., -1001., -1003.]])
with np.errstate(over="raise", invalid="raise", divide="raise"):
    ei, ew = numpy_topk_router_explicit(extreme, 2)
ti, tw = torch_topk_router_explicit(torch.tensor(extreme), 2)
np.testing.assert_array_equal(ei, [[1, 2]])
np.testing.assert_array_equal(ei, ti.numpy())
np.testing.assert_allclose(ew, tw.numpy(), rtol=1e-12, atol=1e-12)
z = torch.tensor(logits_np, requires_grad=True)
assert torch.autograd.gradcheck(lambda x: torch_topk_router_explicit(x, 2)[1], (z,))
one = torch_topk_router_explicit(z, 1)[1]
np.testing.assert_allclose(torch.autograd.grad(one.sum(), z)[0].numpy(), 0., atol=1e-12)
print("B09 routing, extreme logits, and selected-gate gradients: PASS")
```

Arquivo executável completo: `m07_moe_bridges.py`

Contrato de desempate: [PyTorch `topk`](https://docs.pytorch.org/docs/stable/generated/torch.topk.html).

## 7. Balanceamento de carga sem confundir três mecanismos

Um roteador pode entrar em colapso por retroalimentação positiva. Um favorito inicial recebe mais exemplos, aprende mais rápido e se torna ainda mais favorecido. Mecanismos diferentes tratam partes diferentes desse ciclo.

Um roteamento desigual pode deixar parte do conjunto pouco treinada e fazer um dispositivo muito carregado atrasar os demais. Mas a carga de trabalho não é a única preocupação. Os cálculos do roteador também precisam de uma escala numérica administrável, e um buffer finito precisa de uma política para atribuições que não consegue aceitar. Esses problemas estão relacionados, mas suas soluções atuam sobre objetos diferentes.

### Perda auxiliar de balanceamento de carga

Neste exemplo, passe para o roteador softmax top-1 usado na perda Switch. Não estamos estendendo mecanicamente o percurso sigmoide; estamos examinando outra forma de tratar o mesmo problema de carga. A distinção útil é entre a frequência com que um especialista foi realmente selecionado e a probabilidade que o roteador lhe atribuiu antes da seleção.

Considere um lote de $T$ tokens e $E$ especialistas. O roteador atribui uma probabilidade softmax $p_{t,i}$ ao especialista $i$ para o token $t$. Para roteamento top-1, seja $f_i$ a fração de tokens realmente enviados a esse especialista e $P_i=T^{-1}\sum_t p_{t,i}$ sua probabilidade média antes da seleção. Elas medem objetos diferentes: atribuições discretas e pontuações contínuas do roteador.

O termo auxiliar Switch, antes de seu coeficiente externo, é:

$$
L_{\text{aux}}=E\sum_i f_iP_i.
$$

Se ambas as distribuições forem uniformes, cada produto será $1/E^2$; somar $E$ termos e multiplicar por $E$ fornece 1. Durante a diferenciação, as atribuições discretas em $f_i$ são tratadas como fixas. Os gradientes passam por $P_i$, fornecendo um sinal de aprendizado que reflete a carga observada.

Um especialista com alta fração observada de atribuições, portanto, torna mais custoso para esse termo aumentar sua probabilidade média no roteador. As pontuações contínuas recebem feedback dependente da carga, embora as próprias contagens discretas de atribuições não sejam diferenciadas.

O treinamento acrescenta $\lambda L_{\text{aux}}$ ao objetivo do modelo de linguagem. O coeficiente $\lambda$ define a força dessa preferência concorrente. Na generalização top-k do notebook, um especialista recebe $c_i$ atribuições de um total de $Tk$, portanto definimos $f_i=c_i/(Tk)$. As frações de atribuição continuam somando um; essa normalização deve ser declarada ao comparar implementações.

### Perda z do roteador

Mesmo atribuições equilibradas podem coexistir com uma escala inconveniente dos logits. Mudamos agora o que está sendo controlado: não o número de tokens que chegam a um especialista, mas uma grandeza numérica associada ao normalizador da softmax.

ST-MoE usa:

$$
L_z=\frac1T\sum_{t=1}^{T}\left(\log\sum_{i=1}^{E}e^{z_{t,i}}\right)^2
$$

em que $z_{t,i}$ é o logit do roteador para o token $t$ e o especialista $i$. A elevação ao quadrado ocorre antes da média sobre tokens. Isso penaliza o valor de log-partição de cada token, em vez de limitar cada logit individualmente. Um coeficiente separado define seu peso na perda de treinamento; controlar a escala numérica não equilibra, por si só, as atribuições de especialistas.

### Balanceamento sem perda auxiliar

Volte à carga de trabalho e à distinção entre seleção e ponderação. Um controlador não precisa expressar toda preferência como um objetivo diferenciável adicional. Ele pode observar atribuições e ajustar as grandezas que determinam quem entra no conjunto selecionado.

Um viés por especialista é acrescentado antes do top-k e atualizado a partir das cargas recentes fora da retropropagação. A regra principal do artigo é:

$$
b_i\leftarrow b_i+u\,\operatorname{sign}(\bar c-c_i).
$$

Aqui, $c_i$ conta atribuições, $\bar c$ é a média entre especialistas e $u>0$ é o tamanho do passo. Um especialista sobrecarregado perde prioridade; um subutilizado a ganha. Esse controlador não contribui com um gradiente auxiliar próprio, embora mudar as atribuições altere quais especialistas aprendem com cada token.

O DeepSeek-V3 combina esse controlador em nível de lote com uma pequena **perda auxiliar por sequência** para evitar desequilíbrio extremo dentro de uma sequência individual. Balanceamento sem perda auxiliar é o nome de um mecanismo, não uma afirmação de que o modelo inteiro não tenha perdas auxiliares ([relatório, seção 2.1.2](https://arxiv.org/html/2412.19437v2#S2.SS1.SSS2)).

![VIZ m7/05 — percursos de balanceamento de carga](assets/modern-llms/en/module-07/m7_05_balance.png)
*A atualização por sinal no estilo do artigo e um controlador didático proporcional aplicados à mesma população determinística de pontuações.*

Medimos o desequilíbrio pelo coeficiente de variação, $\mathrm{CV}=\mathrm{std}(c_i)/\mathrm{mean}(c_i)$; cargas iguais fornecem zero. Esse experimento congela as pontuações do roteador e atualiza apenas os vieses, sem treinar especialistas. Ele começa em CV 0,6506. Após 400 atualizações:

- a regra de sinal com passo 0,001 chega a 0,0393;
- o controlador didático proporcional com taxa 0,15 chega a 0,0193.

A curva mais suave não é apresentada como o algoritmo exato do DeepSeek. É um experimento interpretável de lei de controle; o artigo também analisa uma variante proporcional em um cenário separado.

Aqui, o controlador redistribui atribuições enquanto as preferências subjacentes permanecem fixas. Em um treinamento, tanto essas preferências quanto os especialistas mudariam. Um desequilíbrio residual menor nesse experimento explica o comportamento do controlador; não identifica, por si só, a melhor maneira de treinar o modelo.

Ainda há uma decisão que não pode esperar por um balanceamento melhor: o que deve acontecer com o lote atual? Suas atribuições não precisam coincidir exatamente com a média. A capacidade do buffer fornece espaço para essas flutuações, enquanto uma política de transbordamento especifica o que fazer quando esse espaço se esgota. Nenhuma das duas é, por si só, outro objetivo de treinamento do roteador.

Para $T$ tokens, $k$ atribuições por token e $E$ especialistas, a média é $Tk/E$. Um fator de capacidade $c>0$ aloca:

$$
C_e=\left\lceil c\frac{Tk}{E}\right\rceil
$$

posições por especialista. O notebook aceita atribuições em ordem de token (FIFO), portanto tokens anteriores podem receber tratamento preferencial. Os gates sobreviventes são renormalizados por convenção do curso. Implementações de produção podem redirecionar, alocar buffers maiores, descartar sem renormalização ou usar GEMM agrupada sem descarte.

Um token que perde todas as atribuições roteadas não desaparece. Seu ramo roteado é zero naquela camada; quaisquer especialistas compartilhados e o caminho residual continuam.

## 8. Especialistas granulares e capacidade compartilhada sempre ativa

Suponha que uma arquitetura substitua poucos especialistas largos por um número maior de especialistas mais estreitos, aumentando $k$ proporcionalmente. A aritmética ativa dos especialistas pode permanecer de ordem semelhante, enquanto o roteador ganha mais maneiras de combinar sub-blocos.

Compare duas maneiras de alocar o mesmo orçamento de matrizes de especialistas. Uma tem 8 especialistas de largura $i$ e roteamento top-2; a outra tem 32 de largura $i/4$ e top-8. O armazenamento das matrizes dos especialistas e a aritmética ativa das matrizes permanecem constantes porque $8i=32(i/4)$ e $2i=8(i/4)$. O número de subconjuntos possíveis aumenta de 28 para $\binom{32}{8}=10,518,300$, enquanto os custos de roteamento e comunicação podem aumentar.

Essa é uma comparação de arquiteturas, não uma promessa de que dividir uma FFN treinada preserve sua função. O conjunto mais granular dá ao roteador mais liberdade para combinar transformações estreitas, em vez de selecionar apenas os grupos largos originais. Igualar o orçamento torna visível essa mudança de flexibilidade; não estabelece saídas iguais ou qualidade igual.

Outro par ilustrativo de tamanhos de conjunto é:

$$
\binom{8}{2}=28,
\qquad
\binom{128}{4}=10,668,000.
$$

Essa comparação entre 8/top-2 e 128/top-4 não afirma equivalência de orçamento. Esses números contam subconjuntos não ordenados, não habilidades aprendidas. Pesos contínuos de gates, roteamento correlacionado e restrições de grupo importam. Para o DeepSeek-V3, $\binom{256}{8}$ é apenas um limite superior sem restrições, porque a pré-seleção de grupos exclui muitos subconjuntos.

A segmentação granular muda o tamanho das peças disponíveis para seleção. Uma decisão de projeto separada pergunta se todo o trabalho dos especialistas precisa ser selecionado. Parte da capacidade pode permanecer comum a todos os tokens, junto ao ramo roteado.

Um especialista compartilhado segue outro caminho: é executado para cada token. O DeepSeekMoE apresenta a capacidade compartilhada como um lugar para informações comuns e uma forma de reduzir redundância entre especialistas roteados. Essa motivação não identifica o conteúdo de um especialista compartilhado treinado. Afirmações como “este especialista armazena gramática” precisam de evidência de intervenção, não apenas de diagramas de arquitetura.

![VIZ m7/06 — especialistas granulares e compartilhados](assets/modern-llms/en/module-07/m7_06_fine_grained.svg)
*Conjuntos de especialistas amplos e granulares. Mais padrões possíveis de roteamento aumentam a flexibilidade, mas a contagem combinatória não é um inventário semântico.*

### Reconstrução do DeepSeek-V3

Segundo a convenção explícita do curso:

$$
P_{\text{total}}=671,026,419,200,
$$

$$
P_{\text{active}}=36,625,618,432.
$$

Esses valores são compatíveis com os números publicados de 671B/37B. O pacote Hugging Face tem cerca de 685B quando o módulo MTP de 14B é incluído. Um perfil do modelo deve manter separados o modelo principal, os módulos auxiliares e a convenção ativa.

![VIZ m7/07 — orçamento do DeepSeek-V3](assets/modern-llms/en/module-07/m7_07_v3_budget.svg)
*DeepSeek-V3: três camadas densas, 58 camadas MoE, 256 especialistas roteados mais um compartilhado, top-8, MLA e um módulo MTP relatado separadamente.*

## 9. O que as evidências de especialização dos especialistas realmente sustentam

Estatísticas de roteamento são fáceis de coletar; conclusões semânticas são mais difíceis.

Observáveis confiáveis incluem:

- frequências dos especialistas por camada, língua ou domínio;
- matrizes de coativação;
- mudanças após remover ou substituir um especialista;
- sensibilidade do roteador a características sintáticas e semânticas;
- estabilidade de um padrão de roteamento entre corpus diferentes.

Uma sequência útil de interpretação é:

1. **preferência de roteamento:** quais entradas selecionam um especialista com mais frequência;
2. **efeito funcional:** o que muda sob intervenção;
3. **rótulo semântico:** um resumo humano que pode ser incompleto.

Especialistas frequentemente se alinham a operações ou padrões linguísticos mais estreitos, em vez de temas nítidos como “matemática” ou “chinês”. Vários especialistas podem ser parcialmente substituíveis. O papel de um especialista compartilhado pode mudar ao longo da profundidade.

O ajuste fino supervisionado (SFT) atualiza pesos do modelo usando exemplos de treinamento; o M13 desenvolve esse processo. Para estudar seu efeito nos especialistas, compare preferências de roteamento e resultados de intervenções antes e depois da atualização. Avalie a qualidade linguística em dados reservados como uma medição separada: uma mudança apenas na frequência de especialistas não determina se uma língua melhorou ou piorou.

Sistemas de atendimento se preocupam com outro padrão: especialistas muito requisitados sob a carga real do produto. O equilíbrio durante o treinamento não garante tráfego equilibrado após a implantação. Portanto, a utilização por especialista pertence à telemetria de produção.

## 10. Inferência: o conjunto de especialistas, all-to-all e união do lote

Até agora, acompanhamos principalmente um token pela seleção, avaliação dos especialistas e mistura das saídas. Um ambiente de execução se beneficia de inverter essa perspectiva: quais tokens precisam das mesmas matrizes de especialistas e podem ser processados juntos? As atribuições não mudam, mas organizá-las por especialista altera os tamanhos das operações matriciais e das transferências entre dispositivos.

O conjunto completo precisa estar disponível ao sistema, mas não precisa residir em uma única GPU nem ser replicado em todas. As opções incluem paralelismo de especialistas, camadas de CPU ou NVMe, transmissão de pesos, replicação de especialistas muito requisitados e caches fragmentados.

### Paralelismo de especialistas

O **paralelismo de especialistas (EP)** atribui especialistas a dispositivos. O **despacho** empacota e envia seus vetores de tokens; a **combinação** devolve e soma suas saídas. Uma troca **all-to-all** permite que cada dispositivo envie a todos os outros, enquanto a GEMM agrupada executa várias multiplicações matriciais de especialistas em conjunto.

O despacho agrupa representações pela transformação de que precisam. A combinação deve então restaurar sua relação com os tokens originais e acumular as saídas corretamente ponderadas. Como um token pode ter várias atribuições, esse caminho de retorno é mais que uma permutação inversa: várias contribuições podem pertencer à mesma linha de saída. A ponte B10 apresentará as duas ordens de percurso para o mesmo cálculo.

Suponha que cada atribuição mova um vetor completo de largura $h$ e devolva outro do mesmo tamanho, com $b$ bytes por coordenada. Para uma camada e todo o lote de $T$ tokens, a carga útil lógica de ida e volta é:

$$
M_{\text{comm}}=2Thkb
$$

bytes. Com $T=2048$, $h=7168$, $k=8$ e bf16 ($b=2$), isso equivale a 448 MiB em todo o lote, não por dispositivo. O tráfego real de rede pode ser menor devido a rotas locais ou agregação por destino, ou maior devido a preenchimento e custos de protocolo. Essa é a carga útil das atribuições, não um limite inferior universal de rede.

### Quantos especialistas um lote utiliza?

A esparsidade por token não nos diz de quantas matrizes distintas de especialistas um lote precisará. Cada token seleciona um pequeno conjunto, mas esses conjuntos não precisam coincidir. O objeto a contar agora é sua união. Para uma linha de base simples, pergunte se um especialista específico escapa à seleção de todos os tokens e depois subtraia essa probabilidade de um.

Sob roteamento uniforme independente, a fração esperada de especialistas utilizados por $N$ tokens é:

$$
f_{\text{touched}}
=1-\left(1-\frac{k}{E}\right)^N.
$$

O complemento contabiliza especialistas necessários ao menos uma vez. Essa é a pergunta enfrentada pelo sistema ao preparar pesos para um lote, em vez de atribuir pesos a um token. Portanto, um lote que utiliza grande parte do conjunto é compatível com cada token individual usando apenas um pequeno subconjunto roteado.

Para 128/top-4 e 256/top-8, $k/E$ é igual, portanto a curva teórica é a mesma: com 64 tokens, a fração esperada utilizada é de cerca de 86,9%.

Para o conjunto roteado de 896/top-16 do Kimi K3:

- 16 tokens utilizam cerca de 25,0% em expectativa;
- 64 tokens utilizam cerca de 68,4%.

![VIZ m7/08 — o lado de sistemas da MoE](assets/modern-llms/en/module-07/m7_08_expert_parallel.svg)
*Despacho, all-to-all, cálculo agrupado de especialistas e retorno. A fórmula de união do lote é apresentada com suas hipóteses de independência e uniformidade.*

Rotas reais podem ser correlacionadas e assimétricas, e especialistas compartilhados estão sempre ativos. Restrições de grupo, por si só, não invalidam a lei se cada especialista ainda tiver probabilidade marginal de seleção $k/E$ e as escolhas dos tokens permanecerem independentes. A fórmula é uma linha de base com a qual a telemetria pode ser comparada.

Para avaliar o descarregamento de especialistas, meça a concentração de popularidade, a reutilização temporal, a pré-busca e a latência de transporte para a carga de trabalho. Um lote pode precisar de muito mais que os $k$ especialistas selecionados por um token isolado; uma pré-busca útil deve entregar seus pesos antes que o cálculo correspondente precise deles.

## 11. LatentMoE e alternativas ao top-k discreto fixo

O cálculo de comunicação sugere outro lugar para economizar trabalho. Consideramos quantas atribuições fazer e para onde enviá-las. Cada atribuição precisa carregar a representação de largura completa? Podemos manter a seleção discreta de especialistas enquanto movemos o ramo roteado para um espaço mais estreito.

LatentMoE mantém um conjunto discreto de especialistas, mas reduz a largura do caminho roteado. Um estado oculto de largura $d$ é projetado em um vetor latente de largura $\ell$:

$$
z=P_{\text{down}}x,
\qquad \ell<d.
$$

Despacho, FFNs dos especialistas e combinação operam nesse espaço latente. O resultado é projetado de volta:

$$
y=P_{\text{up}}\operatorname{MoE}_{\ell}(z).
$$

O fluxo residual ao redor mantém sua largura; compressão e expansão ocorrem dentro do caminho de atualização dos especialistas. Isso não é a MLA do M5 com outro nome. A MLA mudou a representação de chave/valor mantida dentro da atenção. LatentMoE muda a largura das ativações roteadas e o espaço em que as FFNs selecionadas operam. Ambas usam uma representação intermediária, mas comprimem objetos diferentes para cálculos diferentes.

O roteador ainda pode consumir a representação oculta original e escolher especialistas top-k. As duas projeções compartilhadas acrescentam $2d\ell$ parâmetros de matriz. Os especialistas compartilhados da NVIDIA, quando presentes, permanecem na largura oculta original; a equação descreve apenas o ramo roteado. Reduzir pela metade a largura roteada, portanto, não reduz pela metade o modelo inteiro.

Kimi K3 usa largura oculta 7168 e largura latente de especialistas 3584, produzindo uma redução idealizada de duas vezes na largura das ativações roteadas. Ele mantém 896 especialistas roteados, top-16 e dois especialistas compartilhados. A NVIDIA usa LatentMoE em Nemotron 3 Super e Ultra.

LatentMoE mantém a seleção discreta e muda sobre o que o caminho selecionado calcula. Outras propostas revisitam a própria seleção ou a maneira como os gradientes a alcançam. Vários ramos mudam o roteamento mais diretamente:

| Método | Mecanismo de roteamento | Quantidade ativa adaptativa | Domínio original de avaliação |
|---|---|---|---|
| Soft MoE (2023) | misturas suaves de token para posição e de posição para token | organização fixa de posições | Transformers de visão |
| ReMoE | roteamento ReLU diferenciável | esparsidade dinâmica efetiva | modelos de linguagem |
| SoftMoE (2026) | top-k suave truncado e diferenciável | sim, sob orçamento global | LLMs |
| Routing-Free MoE | remove um roteador central separado | depende do método | modelos de pesquisa |

Esses métodos não formam uma sucessão simples. Eles equilibram diferenciabilidade, dimensões previsíveis dos kernels, balanceamento de carga e computação adaptativa.

## 12. Código de primeiro nível: as políticas devem ser visíveis

Voltemos das alternativas arquiteturais a um cálculo pequeno o bastante para inspecionar. B09 produziu atribuições e pesos da mistura. A próxima função isola a ordem das operações na perda z, e B10 avalia atribuições dadas e combina suas saídas. Essas são partes complementares da construção, não definições concorrentes de uma camada MoE.

A implementação didática é intencionalmente pequena o bastante para inspecionar. Ela explicita quatro escolhas:

- pontuações de seleção e pontuações originais dos gates são separadas;
- a referência de roteamento NumPy resolve empates pelo menor índice; o top-k do PyTorch tem o comportamento de ordenação de empates separado declarado em B09;
- o transbordamento de capacidade não é silencioso;
- a contagem de parâmetros é orientada por uma especificação tipada da arquitetura.

Esse trecho de código expõe a ordem das operações na perda z. B09 já fornece o roteador; o notebook acrescenta capacidade, especialistas SwiGLU e o ramo compartilhado.


```python
from typing import Any
import numpy as np

def _finite_array(name: str, value: Any, *, ndim: int | None = None) -> np.ndarray:
    """Return ``value`` as a finite float64 array with an optional rank contract."""

    array = np.asarray(value, dtype=np.float64)
    if ndim is not None and array.ndim != ndim:
        raise ValueError(f"{name} must have rank {ndim}; got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array

def router_z_loss(logits: Any) -> float:
    """Compute the ST-MoE router z-loss ``mean(logsumexp(logits)^2)``."""

    raw = _finite_array("logits", logits)
    if raw.ndim != 2:
        raise ValueError("logits must have shape [T,E]")
    maximum = np.max(raw, axis=1, keepdims=True)
    log_partition = maximum[:, 0] + np.log(np.exp(raw - maximum).sum(axis=1))
    return float(np.mean(log_partition**2))
```

**Implementação e verificações: B10**

### NumPy → PyTorch · B10 — despacho e combinação em MoE

Use estados ocultos `[T,D]`, índices e gates `[T,K]` e pesos de especialistas `[E,D,F]` e `[E,F,D]`. Os índices são inteiros de 0 a E−1; atribuições repetidas são permitidas e suas contribuições são somadas. Arrays de ponto flutuante são finitos e têm tipos compatíveis; tensores PyTorch compartilham um dispositivo. A ponte mínima valida os índices antes de expor despacho e combinação, sem limite de capacidade.

```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_expert_dispatch_explicit(
    hidden: np.ndarray,
    expert_indices: np.ndarray,
    gates: np.ndarray,
    w_in: np.ndarray,
    w_out: np.ndarray,
) -> np.ndarray:
    if expert_indices.ndim != 2 or expert_indices.shape != gates.shape or expert_indices.shape[0] != hidden.shape[0]:
        raise ValueError("indices and gates must have matching shape [T,K]")
    if not np.issubdtype(expert_indices.dtype, np.integer):
        raise ValueError("expert indices must be integers")
    if np.any(expert_indices < 0) or np.any(expert_indices >= w_in.shape[0]):
        raise ValueError("expert index out of range")
    output = np.zeros_like(hidden)
    for token in range(hidden.shape[0]):
        for slot in range(expert_indices.shape[1]):
            expert = int(expert_indices[token, slot])
            mid = np.tanh(hidden[token] @ w_in[expert])
            output[token] += gates[token, slot] * (mid @ w_out[expert])
    return output
```

Especialistas tanh de duas matrizes mantêm o foco desta ponte em despacho e combinação. O laço de token/posição soma cada saída ponderada de especialista. A camada principal do notebook implementa SwiGLU separadamente.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_expert_dispatch_explicit(
    hidden: torch.Tensor,
    expert_indices: torch.Tensor,
    gates: torch.Tensor,
    w_in: torch.Tensor,
    w_out: torch.Tensor,
) -> torch.Tensor:
    if expert_indices.ndim != 2 or expert_indices.shape != gates.shape or expert_indices.shape[0] != hidden.shape[0]:
        raise ValueError("indices and gates must have matching shape [T,K]")
    if expert_indices.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        raise ValueError("expert indices must be integers")
    if torch.any(expert_indices < 0) or torch.any(expert_indices >= w_in.shape[0]):
        raise ValueError("expert index out of range")
    output = torch.zeros_like(hidden)
    for expert in range(w_in.shape[0]):
        token_ids, slots = torch.where(expert_indices == expert)
        if token_ids.numel() == 0:
            continue
        mid = torch.tanh(hidden[token_ids] @ w_in[expert])
        expert_out = (mid @ w_out[expert]) * gates[token_ids, slots, None]
        output.index_add_(0, token_ids, expert_out)
    return output
```

O PyTorch muda a ordem de execução: as atribuições são agrupadas por especialista e depois os resultados são devolvidos aos tokens com `index_add_`.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Ordem | token → posição | especialista → tokens atribuídos |
| Lote do especialista | nenhum | `hidden[token_ids]` indexado |
| Combinação | `output[token] += ...` | `output.index_add_` |
| Autograd | nenhum | pela multiplicação matricial do especialista e combinação |
| Determinismo CUDA | referência em CPU | `index_add_` pode depender da ordem das somas atômicas |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(10)
x_np = rng.standard_normal((6, 4))
idx_np = np.array([[0,1],[1,2],[2,0],[0,2],[1,0],[2,1]])
gates_np = np.full((6,2), 0.5)
w1_np = rng.standard_normal((3,4,5)); w2_np = rng.standard_normal((3,5,4))
np_out = numpy_expert_dispatch_explicit(x_np, idx_np, gates_np, w1_np, w2_np)
t_out = torch_expert_dispatch_explicit(torch.tensor(x_np), torch.tensor(idx_np), torch.tensor(gates_np), torch.tensor(w1_np), torch.tensor(w2_np))
np.testing.assert_allclose(np_out, t_out.numpy(), rtol=1e-10, atol=1e-10)
args = [torch.tensor(x_np, requires_grad=True), torch.tensor(idx_np),
        torch.tensor(gates_np, requires_grad=True), torch.tensor(w1_np, requires_grad=True),
        torch.tensor(w2_np, requires_grad=True)]
assert torch.autograd.gradcheck(
    lambda x, g, a, b: torch_expert_dispatch_explicit(x, args[1], g, a, b),
    (args[0], args[2], args[3], args[4]))
for invalid in (-1, w1_np.shape[0], .5, np.nan, True):
    bad = np.full(idx_np.shape, invalid)
    for dispatch, values in (
        (numpy_expert_dispatch_explicit, (x_np,bad,gates_np,w1_np,w2_np)),
        (torch_expert_dispatch_explicit, tuple(torch.tensor(a) for a in (x_np,bad,gates_np,w1_np,w2_np))),
    ):
        try: dispatch(*values)
        except ValueError: pass
        else: raise AssertionError("invalid expert index accepted")
duplicate = np.zeros_like(idx_np)
expected = idx_np.shape[1] * (np.tanh(x_np @ w1_np[0]) @ w2_np[0])
actual = numpy_expert_dispatch_explicit(x_np,duplicate,np.ones_like(gates_np),w1_np,w2_np)
np.testing.assert_allclose(actual,expected)
actual_t = torch_expert_dispatch_explicit(torch.tensor(x_np),torch.tensor(duplicate),
    torch.ones_like(torch.tensor(gates_np)),torch.tensor(w1_np),torch.tensor(w2_np))
np.testing.assert_allclose(actual_t.numpy(),expected)
print("B10 values, gradients, repeated assignments, and invalid indices: PASS")
```

Arquivo executável completo: `m07_moe_bridges.py`

Contrato de acumulação: [PyTorch `index_add_`](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html).

## 14. Leitura da implementação do gpt-oss

O código de referência aberto torna seu contrato de roteamento incomumente claro.

`MLPBlock.gate` tem uma matriz de pesos e um viés, seleciona logits do roteador com top-k e aplica softmax sobre os logits selecionados. Esse não é o contrato de sigmoide mais viés de seleção usado pelo DeepSeek-V3.

A implementação dos especialistas armazena pesos agrupados de gate/expansão, vieses correspondentes, pesos de redução e vieses de redução. Os vieses das camadas lineares contribuem com 40.105.728 parâmetros para o modelo 120b. Na implementação original, as colunas agrupadas de gate e expansão se alternam; uma divisão em duas metades contíguas mudaria a ativação.

O caminho de referência original reúne os tensores dos especialistas selecionados e usa `einsum` tanto para as projeções dos especialistas quanto para a soma ponderada. A ponte B10 usa outra ordem de execução, deliberadamente transparente: um laço sobre especialistas e soma indexada. Implementações de atendimento podem, em vez disso, usar despacho fundido e multiplicações matriciais agrupadas entre dispositivos; a matemática do roteamento ainda precisa coincidir.

![VIZ m7/09 — gpt-oss a partir do código-fonte](assets/modern-llms/en/module-07/m7_09_config_moe.svg)
*O contrato do gpt-oss-120b recuperado do código: roteador com viés, 128 especialistas roteados, top-4, tensores agrupados de especialistas e uma convenção explícita de contagem ativa.*

A lição geral de leitura é transferível: inspecione a função de pontuação, o viés de seleção, a normalização dos gates, a capacidade compartilhada, as dimensões dos tensores de especialistas, a política de transbordamento e o caminho de execução distribuída. “MoE”, por si só, não especifica nenhum desses elementos.

## 15. Um retrato das arquiteturas MoE com atenção às fontes

A tabela é datada de 11 de outubro de 2026 e registra evidências em vez de classificar modelos.

| Modelo | Total / ativo | Contrato de especialistas | Roteamento ou projeto relacionado | Evidência |
|---|---:|---|---|---|
| gpt-oss-120b | 117B / 5,1B | 128 roteados, top-4, sem especialista compartilhado | softmax sobre logits selecionados | anúncio oficial, configuração e código |
| DeepSeek-V3 | 671B / 37B | 256 roteados + 1 compartilhado, top-8 | sigmoide, pré-seleção de grupos, viés sem perda auxiliar | relatório técnico e código de inferência |
| Qwen3.5-35B-A3B | 35B / 3B | 256 roteados + 1 compartilhado, top-8 | híbrido DeltaNet/atenção, MTP | cartão oficial do modelo e configuração |
| Kimi K3 | 2,8T / 104B | 896 roteados + 2 compartilhados, top-16 | Stable LatentMoE, largura latente 3584 | relatório oficial e pesos |
| Nemotron 3 Ultra | 550B / 55B | LatentMoE | híbrido Mamba–atenção, MTP, NVFP4 | material técnico oficial |
| GLM-5 | 744B / 40B | 256 roteados + 1 compartilhado, top-8 | roteamento sigmoide/sem auxiliar; DSA na atenção | cartão oficial do modelo e configuração |
| DeepSeek-V4 Pro / Flash | 1,6T / 49B; 284B / 13B | MoE específica do relatório | atenção híbrida e MoE | relatório técnico |

As razões de parâmetros ativos não são previsores de desempenho diretamente comparáveis. Os modelos diferem em prefixos densos, atenção, MTP, torres de modalidade, camadas de saída e convenções de contagem.

O Qwen3.5-35B-A3B é um exemplo útil de leitura de configuração. Seu modelo de linguagem tem largura oculta 2048, 40 camadas, 256 especialistas roteados, top-8 mais um especialista compartilhado, largura intermediária de especialista 512 e uma camada MTP. Seu padrão de blocos intercala Gated DeltaNet e atenção completa. Um gate sigmoide separado escalona a saída do especialista compartilhado. A presença de MTP na configuração não significa que a decodificação autorregressiva comum o execute em cada etapa: a contagem ativa deve especificar o caminho de execução.

## 16. MoE multimodal não é uma única arquitetura

A multimodalidade pode encontrar especialistas esparsos de várias maneiras.

Um fluxo residual unificado pode enviar tokens textuais e visuais por um único conjunto roteado. Isso permite especialização funcional mista, mas pode ampliar a união de especialistas utilizados por um lote. Kimi K3 é um exemplo documentado de sistema MoE multimodal nativo.

Outra arquitetura pode reservar especialistas específicos por modalidade, trocando especialização mais simples por balanceamento e posicionamento mais complexos. Uma terceira pode manter um codificador de visão separado e rotear apenas os tokens visuais projetados pelo modelo de linguagem principal.

Se cada token ainda escolhe $k$ especialistas, a computação de especialistas por token não aumenta apenas porque o token é visual. O que pode aumentar é a quantidade de especialistas distintos utilizados em todo o lote misto e, portanto, a diversidade da comunicação. Uma MoE multimodal deve ser avaliada com telemetria de roteamento e all-to-all, não apenas por números de total/ativo.

## 19. Principais conclusões

![VIZ m7/10 — resumo da mistura de especialistas](assets/modern-llms/en/module-07/m7_10_cheatsheet.svg)
*Mapa em uma página: contagem declarada total/ativa, roteador e viés de seleção, controle de carga, especialistas compartilhados/granulares, paralelismo de especialistas, união do lote e LatentMoE.*

- MoE aumenta a capacidade armazenada mais rapidamente que a computação de especialistas por token, mas armazenamento e comunicação permanecem.
- Contagens totais e ativas só têm significado com uma convenção declarada.
- Um viés de seleção pode alterar o top-k sem se tornar um peso da mistura dos especialistas.
- O balanceamento sem perda auxiliar remove um gradiente auxiliar direto, não o efeito do roteamento sobre o treinamento.
- Conjuntos granulares criam mais flexibilidade de roteamento; subconjuntos combinatórios não são habilidades semânticas.
- Especialistas compartilhados reduzem a pressão para duplicar computação comum, mas seu conteúdo precisa ser medido.
- A união de um lote pode utilizar grande parte do conjunto; a fórmula uniforme é uma linha de base.
- LatentMoE mantém top-k discreto enquanto comprime o caminho roteado.
- Tabelas de modelos atuais devem citar configurações, relatórios ou código em vez de herdar propriedades entre famílias.

## 20. Fontes primárias

- Jacobs et al., *Adaptive Mixtures of Local Experts* — [artigo](https://www.cs.toronto.edu/~hinton/absps/jjnh91.pdf)
- Shazeer et al., *Outrageously Large Neural Networks* — [arXiv:1701.06538](https://arxiv.org/abs/1701.06538)
- GShard — [arXiv:2006.16668](https://arxiv.org/abs/2006.16668)
- Switch Transformer — [arXiv:2101.03961](https://arxiv.org/abs/2101.03961)
- ST-MoE — [arXiv:2202.08906](https://arxiv.org/abs/2202.08906)
- DeepSeekMoE — [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
- Auxiliary-Loss-Free Load Balancing — [arXiv:2408.15664](https://arxiv.org/abs/2408.15664)
- DeepSeek-V3 — [relatório técnico](https://arxiv.org/abs/2412.19437) e [repositório oficial](https://github.com/deepseek-ai/DeepSeek-V3)
- gpt-oss — [anúncio oficial](https://openai.com/index/introducing-gpt-oss/) e [implementação aberta](https://github.com/openai/gpt-oss)
- LatentMoE — [NVIDIA Research](https://research.nvidia.com/labs/nemotron/LatentMoE/)
- Nemotron 3 Ultra — [página oficial](https://research.nvidia.com/labs/nemotron/Nemotron-3-Ultra/)
- Kimi K3 — [repositório e relatório oficiais](https://github.com/MoonshotAI/Kimi-K3)
- Qwen3.5-35B-A3B — [cartão oficial do modelo](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base)
- GLM-5 — [cartão oficial do modelo e configuração](https://huggingface.co/zai-org/GLM-5)
- Soft MoE — [arXiv:2308.00951](https://arxiv.org/abs/2308.00951)
- ReMoE — [arXiv:2412.14711](https://arxiv.org/abs/2412.14711)
- SoftMoE 2026 — [arXiv:2606.17952](https://arxiv.org/abs/2606.17952)
- Routing-Free MoE — [arXiv:2604.00801](https://arxiv.org/abs/2604.00801)
- DeepSeek-V4 — [cartão do modelo](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)

**Próximo:** o Módulo 8 muda o outro grande componente do bloco. Em vez de rotear entre especialistas de propagação direta, ele pergunta se as informações da sequência precisam sempre passar pela atenção ou se estados recorrentes e modelos de espaço de estados podem transportar parte da carga.

---

*Panorama verificado em 11 de outubro de 2026. As reconstruções do curso são separadas dos números arredondados divulgados pelos desenvolvedores, e os resultados de pesquisa relatados mantêm seu escopo experimental original.*
