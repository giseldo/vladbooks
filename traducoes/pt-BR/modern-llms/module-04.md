# Módulo 4. Representações posicionais: de senoides a múltiplos eixos

*Modern LLMs · Aula do Módulo 4*

O Módulo 3 acompanhou uma consulta enquanto ela se comparava com chaves e reunia uma mistura ponderada de valores. Agora isolamos mais uma parte desse cálculo. Mantenha fixos os conteúdos da consulta e da chave, mas mova suas posições. O que deve acontecer se os dois tokens se moverem juntos? O que muda se a distância entre eles aumentar? Manter o conteúdo constante nos permite ver exatamente o que o mecanismo posicional acrescenta.

Primeiro responderemos a essas perguntas usando coordenadas senoidais e rotações RoPE. Depois perguntaremos por que conseguir calcular uma rotação em um índice posicional grande não é o mesmo que saber usar um contexto longo. Essa distinção leva ao escalonamento de frequências e, por fim, às coordenadas espaciais e temporais de imagens, vídeo e áudio.

Você precisa conhecer produtos escalares e o mecanismo de atenção do M3. Apresentaremos a rotação usando um par de coordenadas; números complexos fornecem uma notação abreviada opcional para a mesma operação.

**Caminhos de leitura**

**Na primeira leitura**, siga as seções 1 a 10 em ordem. Use a seção 2 como mapa; os detalhes históricos e a implementação na seção 4 podem ser abertos depois. O argumento principal passa pela geometria da rotação, pelo exemplo numérico da seção 5 e pelas mudanças de frequência das seções 6 e 7. Para YaRN, acompanhe primeiro quais partes do espectro são preservadas e quais são desaceleradas; depois examine os limites de transição. Termine com coordenadas multimodais na seção 13 e as conclusões na seção 17.

**Para reproduzir o cálculo**, retorne ao exemplo da seção 5, à rampa da seção 7 e ao código das seções 4 e 11. Os [notebooks](/courses/modern-llms/module-04/notebooks/) existentes do módulo incluem verificações de cache e precisão posicional. Os [exercícios](/courses/modern-llms/module-04/exercises/) e [testes](/courses/modern-llms/module-04/tests/) separados oferecem prática e revisão independentes.

**Para consulta posterior**, use a seção 4 para dimensões e organização de coordenadas, a seção 6 para o espectro, a seção 7 para escalonamento, a seção 10 para campos de configuração e a seção 13 para múltiplos eixos. O mapa de implementação permanece na seção 14. O Módulo 5 passa então à arquitetura e à execução da atenção.

## 1. Motivação: atenção ao conteúdo não é um mecanismo de ordenação

Considere a autoatenção bidirecional aplicada a uma matriz de sequência $X$, sem informação posicional nem máscara restritiva e com o dropout desativado. Se as linhas forem permutadas por uma matriz de permutação $P$, o resultado obedece a:

$$
\operatorname{Attn}(PX)=P\operatorname{Attn}(X).
$$

Isso é **equivariância por permutação**. A saída não é invariante — as linhas se movem —, mas o cálculo não tem uma forma independente de decidir que uma organização representa “o gato perseguiu o cachorro” e outra representa “o cachorro perseguiu o gato”. Ele apenas acompanha as linhas que recebe.

Uma máscara causal muda a situação, porque o token $i$ só pode atender a um prefixo permitido. Essa assimetria já carrega alguma informação de ordem. Ainda assim, ela não fornece um sistema rico de coordenadas para distância. Um decodificador pode saber que uma chave está no passado sem ter uma representação estável de se ela está a um, cem ou cem mil tokens de distância.

Um mecanismo posicional útil, portanto, precisa atender a várias funções distintas:

- distinguir a ordem;
- expor distância ou direção relativa;
- permanecer utilizável quando o comprimento da sequência muda;
- estender-se a mais de um eixo quando a entrada é uma imagem, vídeo ou fluxo sincronizado.

A história da codificação posicional é, em grande parte, a história de decidir onde essa informação deve entrar no modelo: somada aos embeddings, inserida como viés ou incorporada à geometria do produto consulta–chave.

![VIZ m4/01 — da simetria por permutação à estrutura posicional](assets/modern-llms/en/module-04/m4_01_permutation.svg)
*A autoatenção bidirecional é equivariante por permutação sem um sinal posicional. Uma máscara causal rompe a simetria completa, mas não fornece sozinha uma geometria rica de distâncias.*

## 2. Um mapa de onde a posição entra

A **codificação posicional (PE)** introduz coordenadas dos tokens no cálculo. O **RoPE (Rotary Position Embedding)** faz isso girando pares de coordenadas.

Relembre o cálculo do M3. Um token começa com um vetor de entrada; estados ocultos são projetados em consultas e chaves; sua comparação produz um logit antes da softmax. A posição pode entrar em qualquer um desses pontos. Pode ser somada à entrada, usada para transformar os vetores projetados ou introduzida como um viés separado na pontuação. A tabela distingue esses pontos de entrada. É um mapa de escolhas de projeto, não uma classificação de gerações sucessivas.

| Ponto de entrada | Operação | Exemplo e seção |
|---|---|---|
| Representação de entrada | somar um vetor indexado pela posição | PE senoidal, seções 3–4 |
| Consulta e chave projetadas | girar pares de coordenadas por ângulos dependentes da posição | RoPE, seções 4–7 |
| Logit de atenção | somar um viés dependente da distância | ALiBi, seção 8 |
| Sem termo posicional separado | aprender comportamento sensível à ordem a partir da máscara causal e das camadas | NoPE, seção 9 |

Começaremos por um caminho nesse mapa: como coordenadas senoidais levam à rotação de consultas e chaves no RoPE. Depois que a rotação estiver clara, escolher suas frequências será a próxima pergunta. PI, escalonamento sensível a NTK e YaRN tratam dessa questão na seção 7. M-RoPE retorna à mesma operação com vários eixos de coordenadas na seção 13. Por enquanto, os nomes indicam perguntas a que chegaremos, não fórmulas para aprender antecipadamente.

![VIZ m4/02 — ramos da representação posicional](assets/modern-llms/en/module-04/m4_02_pe_timeline.svg)
*Os ramos diferem em onde e como introduzem a posição. Um método posterior não substitui necessariamente todos os anteriores.*

**Conexões históricas — leitura opcional**

O Transformer original usava codificação posicional senoidal determinística. Cada posição era mapeada para uma progressão geométrica de frequências de seno e cosseno. A representação não continha parâmetros posicionais aprendidos e podia ser avaliada além da tabela de treinamento.

Embeddings absolutos aprendidos ofereciam uma interface ainda mais simples: a posição $m$ selecionava a linha $m$ de uma matriz de parâmetros. Eles funcionam bem dentro do intervalo treinado, mas vinculam a arquitetura a uma tabela finita, a menos que um procedimento explícito de extensão seja introduzido.

Métodos relativos aproximaram o sinal posicional da atenção. Shaw et al. acrescentaram representações relativas aprendidas. Transformer-XL projetou uma formulação relativa compatível com memória recorrente de segmentos. Mais tarde, ALiBi mostrou que uma penalidade linear de distância específica por cabeça poderia fornecer um viés de extrapolação surpreendentemente forte sem girar nem adicionar embeddings.

O RoPE — Rotary Position Embedding — tornou-se um projeto de decodificador particularmente influente. Ele representa a posição absoluta como uma rotação, mas faz o produto escalar consulta–chave depender da fase relativa. A operação não muda nem a largura do tensor nem a organização do cache KV.

O trabalho com contextos longos criou outro ramo. A interpolação de posições comprime novas posições para dentro do intervalo de fases antigo. Métodos sensíveis a NTK desenvolvidos pela comunidade alteram a progressão de frequências de modo não uniforme. YaRN combina frequências originais e interpoladas por meio de uma rampa. LongRoPE busca fatores de extensão específicos por dimensão. Escalonamento no estilo Llama3, RoPE parcial, híbridos RoPE/NoPE, atenção local e ajuste da temperatura de atenção resolvem problemas relacionados com hipóteses diferentes.

Modelos multimodais mudaram então a própria pergunta. Uma imagem precisa de altura e largura. O vídeo acrescenta tempo. Um modelo de áudio e vídeo em fluxo precisa de IDs temporais que tenham o mesmo significado entre modalidades. M-RoPE e TMRoPE transformam um índice unidimensional de token em um pequeno sistema de coordenadas.

## 3. Intuição de Fourier, rotações complexas e o que é exato

Seja $m$ uma posição inteira contada a partir de zero. O par $i$ tem frequência angular $\theta_i$, medida em radianos por passo posicional. Sua **fase** é o ângulo $m\theta_i$. A frequência indica quanto esse ângulo muda quando avançamos uma posição.

Uma codificação senoidal mapeia uma posição $m$ para coordenadas periódicas como:

$$
(\sin m\theta_i,\cos m\theta_i).
$$

Para os vetores puramente posicionais, o produto escalar de um par seno–cosseno é exatamente relativo:

$$
\sin(m\theta)\sin(n\theta)+
\cos(m\theta)\cos(n\theta)
=
\cos((m-n)\theta).
$$

A identidade mostra que coordenadas senoidais absolutas podem ser comparadas de maneira dependente do deslocamento relativo. Até agora, porém, comparamos apenas vetores posicionais. A codificação posicional aditiva os mistura com embeddings de conteúdo antes das projeções aprendidas. O produto escalar resultante contém termos cruzados entre conteúdo e posição, portanto a pontuação final de atenção não precisa ser uma função pura de $m-n$. Escolher senos e cossenos é apenas parte do projeto; onde eles entram no cálculo importa tanto quanto isso.

O RoPE muda esse ponto de entrada. Primeiro projeta os estados ocultos em consultas e chaves, depois gira seus pares de coordenadas. Imagine cada par como uma seta em um plano. Girar ambas as setas pelo mesmo ângulo preserva seus comprimentos e o ângulo entre elas e, portanto, seu produto escalar. O que importa para a comparação é a diferença entre as rotações aplicadas, não a orientação de cada seta em relação a um eixo externo fixo. Essa observação geométrica é a base da notação a seguir.

**Notação complexa opcional.** Escreva o par como $z=x_1+ix_2$, com $i$ agora representando a unidade imaginária. A rotação é a multiplicação por:

$$
e^{im\theta}.
$$

A fase comum se cancela no produto interno, restando uma rotação pelo deslocamento relativo. Essa é uma propriedade algébrica direta da geometria consulta–chave.

A analogia com características de Fourier continua valiosa, mas não deve ser interpretada de forma literal demais. Random Fourier Features amostram frequências para aproximar um kernel escolhido. As frequências senoidais e rotativas do Transformer são determinísticas e espaçadas geometricamente; são uma base arquitetural, não um estimador aleatório de kernel.

## 4. Formalismo: a progressão de frequências e a identidade rotativa

A geometria agora está clara para um par de coordenadas. Uma consulta ou chave contém muitas coordenadas, porém, e precisamos de uma rotação para cada par. O RoPE não gira todas na mesma velocidade: alguns ângulos mudam rapidamente com a posição, outros lentamente. Agora especificaremos esse conjunto de frequências e o conectaremos à codificação senoidal já apresentada.

Aqui, $D$ é um número par de coordenadas rotacionadas, não a largura residual $d_{model}$. O RoPE de cabeça inteira tem $D=d_k$; a PE aditiva usa a mesma construção de frequências na largura do vetor de entrada. O código frequentemente chama esses valores de `inv_freq`, pois são os inversos dos denominadores da fase. Uma base maior que um controla a rapidez com que a frequência diminui entre pares.

Para uma largura rotacionada par $D$, definimos $D/2$ frequências inversas:

$$
\theta_i=\mathrm{base}^{-2i/D},
\qquad i=0,\ldots,D/2-1.
$$

Seus comprimentos de onda em posições de tokens são:

$$
\lambda_i=\frac{2\pi}{\theta_i}.
$$

A codificação senoidal clássica usa:

$$
PE(m,2i)=\sin(m\theta_i),
\qquad
PE(m,2i+1)=\cos(m\theta_i).
$$

![VIZ m4/03 — PE senoidal](assets/modern-llms/en/module-04/m4_03_sinusoidal_heatmap.png)
*As linhas são coordenadas posicionais. Linhas adjacentes formam pares seno–cosseno; pares de índice mais alto variam mais lentamente.*

O RoPE transforma a mesma fase em uma matriz de rotação:

$$
R_{m,i}=
\begin{pmatrix}
\cos(m\theta_i)&-\sin(m\theta_i)\\
\sin(m\theta_i)&\cos(m\theta_i)
\end{pmatrix}.
$$

Para uma consulta na posição $m$ e uma chave na posição $n$:

$$
q'_m=R_mq_m,
\qquad
k'_n=R_nk_n,
$$

e:

$$
(q'_m)^Tk'_n
=q_m^TR_{n-m}k_n.
$$

O RoPE usa, portanto, IDs de posição absoluta para construir rotações, enquanto a contribuição posicional para a pontuação bilinear entra pelo deslocamento relativo $n-m$. A pontuação completa ainda depende do conteúdo carregado por $q_m$ e $k_n$.

Há duas organizações comuns de coordenadas. Derivações didáticas frequentemente giram pares adjacentes $(x_0,x_1)$, $(x_2,x_3)$ e assim por diante. O `rotate_half` no estilo Llama combina a primeira metade do vetor com a segunda. Elas são equivalentes sob uma permutação fixa, mas não intercambiáveis sobre os mesmos pesos treinados.

A rotação preserva as normas dos pares e mantém as dimensões do tensor. Ela não comuta com uma matriz aprendida arbitrária. A ordem real do modelo é simples: projetar o fluxo residual em $Q$ e $K$ e depois girar esses vetores projetados.

![VIZ m4/04 — RoPE dentro da atenção](assets/modern-llms/en/module-04/m4_04_rope_mechanics.svg)
*Projete para Q/K/V, gire Q e K, forme pontuações escalonadas e depois misture V. A versão mostrada deixa V sem rotação.*

**RoPE parcial.** Alguns modelos giram apenas D coordenadas de uma cabeça mais larga, deixando os canais restantes inalterados. As frequências usam a largura rotacionada D; a normalização da atenção usa a largura completa da chave $d_k$. Escalonar apenas os canais rotativos não multiplica todo o produto escalar por um único fator comum.

**Implementação em NumPy e PyTorch — segunda leitura**

### NumPy → PyTorch · B02 — RoPE: rotação de pares de coordenadas

Roteiro de implementação. Suponha um tensor de ponto flutuante `x[..., T, D]` validado e não vazio, D par, IDs inteiros não negativos `[T]` e uma base finita maior que um. Coordenadas adjacentes formam pares. O [notebook do módulo](/courses/modern-llms/module-04/notebooks/) existente acrescenta validação de entrada.


```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_rope_explicit(
    x: np.ndarray,
    position_ids: np.ndarray,
    *,
    base: float = 10_000.0,
) -> np.ndarray:
    dim = x.shape[-1]
    inv_freq = base ** (-np.arange(0, dim, 2) / dim)
    angles = position_ids[:, None] * inv_freq[None, :]
    shape = (1,) * (x.ndim - 2) + angles.shape
    cos, sin = np.cos(angles).reshape(shape), np.sin(angles).reshape(shape)
    even, odd = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x, dtype=np.result_type(x.dtype, np.float64))
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out
```

O NumPy expõe as frequências inversas, os ângulos de posição absoluta e as duas coordenadas de cada rotação 2D, tornando visível a contribuição posicional.

#### 2. A mesma matemática como operações explícitas em PyTorch

```python
def torch_rope_explicit(
    x: torch.Tensor,
    position_ids: torch.Tensor,
    *,
    base: float = 10_000.0,
) -> torch.Tensor:
    dim = x.shape[-1]
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    inv_freq = base ** (-torch.arange(0, dim, 2, device=x.device, dtype=work_dtype) / dim)
    angles = position_ids.to(device=x.device, dtype=work_dtype)[:, None] * inv_freq[None, :]
    shape = (1,) * (x.ndim - 2) + tuple(angles.shape)
    cos, sin = angles.cos().reshape(shape), angles.sin().reshape(shape)
    even, odd = x[..., 0::2].to(work_dtype), x[..., 1::2].to(work_dtype)
    out = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)
    return out.to(x.dtype)
```

A construção da fase e a rotação usam pelo menos float32 antes da conversão de volta ao tipo da entrada. Isso evita o arredondamento antecipado de posições em FP16/BF16. Float64 continua sendo a referência para índices grandes: manter IDs como inteiros não elimina o erro após a conversão para um tipo flutuante de trabalho. Os gradientes fluem pelos vetores de entrada.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Frequências | `np.arange` em um array de CPU | `torch.arange(..., device=x.device)` |
| Trigonometria | `np.cos`, `np.sin` | `Tensor.cos`, `Tensor.sin` |
| Dispositivo | CPU | CPU/CUDA/MPS |
| Gradientes | nenhum | autograd pela entrada |
| Precisão | cálculo e saída em float64 | fases em float32/64; saída mantém o tipo da entrada |
| Posição absoluta | `position_ids` explícitos | deve corresponder às posições das chaves em cache |

**Verificação executável de equivalência e casos-limite**

```python
rng = np.random.default_rng(2)
x_np = rng.standard_normal((2, 5, 8))
pos_np = np.arange(5, dtype=np.int64) + 11
np_out = numpy_rope_explicit(x_np, pos_np)
x = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
t_out = torch_rope_explicit(x, torch.tensor(pos_np))
np.testing.assert_allclose(np_out, t_out.detach().numpy(), rtol=1e-12, atol=1e-12)
t_out.square().sum().backward()
# A rotation is orthogonal: d ||R x||^2 / dx = 2 x.
torch.testing.assert_close(x.grad, 2 * x.detach(), rtol=1e-12, atol=1e-12)
# Half-precision IDs would merge 2048 and 2049 before the rotation.
long_ids = torch.tensor([2048, 2049], dtype=torch.int64)
half_x = torch.ones((2, 8), dtype=torch.float16)
half_out = torch_rope_explicit(half_x, long_ids)
expected = numpy_rope_explicit(half_x.numpy(), long_ids.numpy())
np.testing.assert_allclose(half_out.numpy(), expected, rtol=1e-3, atol=1e-3)
assert not torch.equal(half_out[0], half_out[1])
assert long_ids.to(torch.float16)[0] == long_ids.to(torch.float16)[1]
print("B02 outputs, analytic gradient, and float16 positions: PASS")
```

Arquivo executável completo: `m04_rope_bridges.py`

## 5. Exemplo resolvido: três posicionamentos, um deslocamento relativo

Sejam:

$$
q=(1,0,0.5,0.5),
\qquad
k=(0,1,1,-0.5),
$$

com dimensão de cabeça quatro e base 10.000. As frequências inversas são:

$$
\theta_0=1,
\qquad
\theta_1=0.01.
$$

Coloque a consulta na posição 3 e a chave na posição 1. Usando **pares adjacentes de coordenadas**, seu produto escalar rotacionado antes do escalonamento da atenção é:

$$
\langle R_3q,R_1k\rangle\approx1.144248.
$$

Agora desloque ambos os tokens em quatro posições. O par $(7,5)$ tem o mesmo deslocamento que $(3,1)$, portanto o resultado permanece inalterado. O par $(2,0)$ também fornece o mesmo valor.

| Posição da consulta | Posição da chave | $m-n$ | Produto escalar sem escala |
|---:|---:|---:|---:|
| 3 | 1 | 2 | 1,144248 |
| 7 | 5 | 2 | 1,144248 |
| 2 | 0 | 2 | 1,144248 |

![VIZ m4/05 — acompanhamento de RoPE em quatro dimensões](assets/modern-llms/en/module-04/m4_05_worked_example.svg)
*Os ângulos absolutos mudam entre posicionamentos, mas um deslocamento relativo compartilhado preserva o mesmo produto escalar sem escala.*

Para obter o logit de atenção padrão do M3, divida por $\sqrt{d_k}=\sqrt4=2$, obtendo aproximadamente **0,572124**. Em seguida vêm o mascaramento e a softmax. Esse escalonamento constante preserva a identidade sob deslocamento comum.

A identidade é exata para $q$ e $k$ fixos. Em uma rede, esses vetores ainda dependem do conteúdo e do estado da camada, portanto a atenção não se reduz a um kernel dependente apenas da distância.

## 6. Como ler o espectro de frequências do RoPE

O exemplo resolvido mostrou que um deslocamento comum preserva o produto escalar. Agora examinamos outra propriedade: a rapidez com que o ângulo de cada par muda à medida que a distância aumenta. Esse conjunto de taxas é o espectro de frequências. Pares rápidos variam perceptivelmente em distâncias curtas; pares lentos mudam em escalas maiores. O parâmetro de base define uma progressão geométrica de frequências. O par mais rápido é sempre:

$$
\theta_0=1,
\qquad
\lambda_0=2\pi,
$$

independentemente da base. Portanto, aumentar `rope_theta` não desacelera todos os pares igualmente. O par mais rápido permanece fixo, enquanto os pares de índice mais alto desaceleram mais e adquirem comprimentos de onda maiores. O número de pares não muda: redistribuímos as escalas representadas pelas coordenadas existentes em vez de introduzir novas.

Para relacionar esse espectro ao comprimento do contexto, pergunte quantas voltas cada par completa no intervalo de interesse. O diagnóstico é $L\theta_i/(2\pi)$: voltas ao longo de um **intervalo de L passos posicionais**, seguindo a convenção YaRN. Uma sequência indexada de 0 a L−1 tem separação entre extremos de L−1. Essas grandezas devem ser mantidas distintas. Os comprimentos de onda abaixo são medidos em passos posicionais.

Para $D=64$:

| Base | Comprimento de onda mínimo | Comprimento de onda máximo | Pares com ≥1 volta até 4096 |
|---:|---:|---:|---:|
| 10.000 | 6,28 | 47.117 | 23 de 32 |
| 150.000 | 6,28 | 649.409 | 18 de 32 |
| 500.000 | 6,28 | 2.084.765 | 16 de 32 |

![VIZ m4/06 — o espectro de comprimentos de onda](assets/modern-llms/en/module-04/m4_06_wavelength_spectrum.png)
*Os comprimentos de onda mostram como uma base redistribui as fases. As linhas-guia de comprimento de contexto são diagnósticos, não um período global para o vetor posicional completo.*

A tabela mostra como uma configuração muda toda uma coleção de escalas. Cada grandeza, ainda assim, responde a uma pergunta limitada. Um par individual de coordenadas é periódico, mas a representação RoPE completa combina muitos períodos diferentes. Um par voltar a um ângulo semelhante não faz todo o código posicional se repetir. O maior comprimento de onda, portanto, não é um limite rígido de contexto, e uma contagem de voltas não garante que determinadas posições serão distinguíveis para o modelo.

O quadro ainda é útil para compreender o treinamento. Dentro do intervalo de treinamento, pares rápidos podem percorrer muitas voltas enquanto pares lentos cobrem apenas um pequeno arco. Em distâncias maiores, esses componentes lentos atingem ângulos ausentes daquele intervalo. A fórmula continua calculável, mas o modelo encontra combinações diferentes de características posicionais. Se essas combinações serão úteis depende do espectro como um todo, do treinamento, do padrão de atenção e da tarefa. É aqui que a extensão de contexto se torna um problema de modelagem, não apenas uma avaliação de seno e cosseno.

## 7. A extensão de contexto altera um espectro, não apenas um número

Calcular uma rotação em um índice grande é simples. Preservar uma relação útil entre conteúdo e distância é mais difícil. Podemos manter as frequências e ultrapassar os intervalos de fase familiares. Ou podemos desacelerar as rotações para que um intervalo maior caiba no intervalo antigo, ao custo de alterar também a geometria de curtas distâncias. Os métodos a seguir fazem escolhas diferentes dentro desse compromisso.

Seja $L_0$ o comprimento de referência usado para definir as frequências e $s\ge1$ um fator de extensão. Queremos processar $sL_0$ tokens. Em um experimento de pesquisa, $L_0$ costuma ser o comprimento de treinamento; um campo de configuração, por si só, não estabelece todo o histórico de treinamento (seção 10).

### Interpolação de posições

A escolha mais direta é comprimir toda a escala de posições. A interpolação de posições mapeia $m$ para $m/s$. O token mantém seu lugar na sequência, mas recebe um ângulo de rotação menor. De forma equivalente:

$$
\theta'_i=\frac{\theta_i}{s}.
$$

O intervalo maior agora cabe dentro do intervalo angular anterior. Nenhum token foi removido e a sequência não ficou mais curta; apenas a escala usada para construir as rotações mudou. Posições vizinhas ficam mais próximas em fase em cada par rotativo. Ganhamos alcance alterando também a geometria local. O método original usa ajuste fino para ajudar o modelo a se adaptar a essa mudança.

### Escalonamento estático sensível a NTK

A compressão uniforme levanta uma pergunta natural: pares rápidos precisam ser alterados tanto quanto os lentos? A seção 6 mostrou que aumentar a base os afeta de maneira diferente. Uma heurística estática sensível a NTK amplamente usada explora essa propriedade mudando a base para:

$$
\mathrm{base}'
=
\mathrm{base}\,s^{D/(D-2)}.
$$

Em vez de um fator de redução para todas as frequências, obtemos uma mudança não uniforme: componentes rápidos são menos afetados e componentes lentos, mais. Isso preserva mais da geometria local original que a interpolação uniforme de posições. O nome “sensível a NTK” descreve a motivação, não um teorema que garanta extensão segura sem treinamento adicional. O resultado ainda depende do modelo e do comprimento escolhido e precisa ser avaliado.

Suponha $s\ge1$ e $D>2$. Substituir a nova base fornece $\theta_i^\prime/\theta_i=s^{-2i/(D-2)}$: o par zero permanece inalterado, enquanto o último par desacelera exatamente por um fator s. A expressão é indefinida em D=2. NTK significa *Neural Tangent Kernel*, uma descrição teórica de redes largas; este cálculo usa apenas a regra declarada de alteração da base.

### YaRN

O YaRN explicita a distinção entre faixas de frequência. Alguns pares devem manter sua frequência original, outros devem usar interpolação completa e os pares intermediários devem mudar gradualmente. O método constrói, portanto, tanto o espectro original quanto o totalmente interpolado e depois os combina de acordo com a frequência. O número de rotações no intervalo de referência determina onde a transição começa e termina.

Para decidir a qual faixa cada par pertence, voltamos à contagem de voltas da seção 6. Defina $r_i=L_0\theta_i/(2\pi)$, o número de voltas ao longo do intervalo de referência. Dois limiares, $\beta_{fast}>\beta_{slow}>0$, selecionam a transição: pares rápidos mantêm suas frequências originais, enquanto pares lentos usam interpolação. Para aplicar essa regra a um vetor de frequências, precisamos de limites em índices de pares, não em voltas. Resolver $r_i=\beta$ fornece um índice fracionário:

$$
b(\beta)=\frac{D\ln[L_0/(2\pi\beta)]}{2\ln(\mathrm{base})},\qquad
\mathrm{low}=b(\beta_{fast}),\quad \mathrm{high}=b(\beta_{slow}).
$$

Agora podemos atribuir a cada índice de par um grau de deslocamento de sua frequência original em direção à interpolada. Uma **rampa** torna essa transição linear entre os limites e a restringe ao intervalo [0,1]:

$$
w_i=\operatorname{clip}\!\left(\frac{i-\mathrm{low}}{\mathrm{high}-\mathrm{low}},0,1\right),\qquad
\theta_i^\prime=(1-w_i)\theta_i+w_i\frac{\theta_i}{s}.
$$

Zero seleciona a frequência original; um seleciona interpolação completa. Pesos intermediários combinam os dois valores. Os próprios pares de coordenadas permanecem inalterados — o que muda é a taxa de rotação atribuída a cada um. Nosso exemplo tem limites distintos dentro do espectro; a implementação didática rejeita um intervalo degenerado.

Para o cenário do módulo:

```text
head_dim = 64
base = 150000
reference length = 4096
factor = 32
beta_fast = 32
beta_slow = 1
```

a implementação original do gpt-oss usa os limites contínuos:

$$
\mathrm{low}\approx8.0928,
\qquad
\mathrm{high}\approx17.3980.
$$

Esses valores ainda dividem os pares de índices inteiros em três grupos:

- 9 pares permanecem em suas frequências originais;
- 9 pares ocupam a rampa de transição;
- 14 pares são totalmente interpolados.

Depois de compreender a rampa, sua convenção de implementação pode ser considerada separadamente. Os limites podem ser fracionários mesmo que os índices dos pares sejam inteiros: a fórmula simplesmente avalia um peso de transição em cada índice inteiro. A ferramenta genérica YaRN do Hugging Face também oferece `truncate=True`, que arredonda os limites para `low=8`, `high=18`. `GptOssConfig` define `truncate=False`, portanto os valores contínuos são o padrão fiel para esse modelo. Ambas as convenções expressam a mesma ideia de transição, mas seus pesos intermediários diferem.

Nessa configuração específica, o conjunto totalmente interpolado coincide com os pares que completam menos de uma volta no contexto de referência. Essa é uma propriedade da fórmula de limites e dos hiperparâmetros escolhidos, não uma regra universal de que uma volta completa torna a extrapolação “segura”.

![VIZ m4/07 — zonas diagnósticas do YaRN](assets/modern-llms/en/module-04/m4_07_rotations_zones.png)
*As contagens de voltas ajudam a definir a rampa YaRN didática. As zonas significam original, transição e interpolada — não matematicamente permitida e proibida.*

Até agora mudamos ângulos: quanto cada par de coordenadas gira. O YaRN também tem um ajuste separado para a escala das pontuações que entram na softmax. Relembre a **temperatura** do M3: ela divide os logits, e uma temperatura menor faz um conjunto fixo de pontuações produzir uma distribuição mais concentrada. Um `attention_factor` pode implementar essa mudança escalonando os vetores rotacionados. A implementação original do gpt-oss e sua adaptação no Hugging Face seguem essa abordagem. Para $s>1$, ambos os caminhos verificados usam:

$$
a=1+0.1\ln s.
$$

Para $s=32$, $a=1.346574$. Para entender o que esse número faz, acompanhe-o pelo cálculo. Ambas as implementações verificadas multiplicam os cossenos e senos rotativos por ele. A operação agora é uma rotação com escala adicional, não apenas uma rotação pura. Se consultas e chaves receberem esse fator, ele entrará duas vezes em seu produto escalar, produzindo o multiplicador de pontuação:

$$
a^2=1.813260.
$$

O fator aplicado à pontuação inteira pressupõe que **toda** coordenada de consulta e chave receba a. Com RoPE parcial, apenas a contribuição rotativa é escalonada, a menos que os canais restantes sejam ajustados separadamente. A regra ajustada para a é empírica, não uma consequência da álgebra de rotação.

Outro ambiente de execução pode mover o escalonamento equivalente para consultas, chaves ou a pontuação de atenção. Um campo de configuração só se torna inequívoco quando lido junto com a implementação que o utiliza.

### Além de uma receita de escalonamento

PI, a regra estática sensível a NTK e YaRN ilustram três maneiras de remodelar um mesmo espectro inicial. Elas não esgotam as opções. Fatores de escala podem ser selecionados com mais flexibilidade, e ajustes posicionais podem ser combinados com padrões diferentes de atenção. Os métodos abaixo continuam essa exploração de compromissos, em vez de formar uma única escada de atualizações obrigatórias.

LongRoPE busca fatores por dimensão e pode usar regimes diferentes para comprimentos diferentes. LongRoPE2 incorpora critérios sensíveis ao treinamento. O escalonamento no estilo Llama3 divide o espectro em faixas de comprimento de onda. Outros modelos usam RoPE parcial, RoPE/NoPE intercalado, atenção local ou temperatura de atenção dependente do comprimento.

![VIZ m4/08 — três transformações do espectro](assets/modern-llms/en/module-04/m4_08_scaling_methods.png)
*PI, escalonamento estático sensível a NTK e YaRN remodelam o mesmo espectro inicial de maneiras diferentes. A figura compara geometria, não qualidade garantida nas tarefas posteriores.*

## 8. ALiBi: um viés prévio de distância nos logits

Até agora, a posição entrou na comparação por meio da rotação de vetores. Volte ao mapa da seção 2: a distância também pode entrar depois, após a comparação de conteúdo, como uma alteração direta no logit. Esse caminho não precisa de um espectro de frequências. É uma resposta alternativa à pergunta posicional original, não outra receita de escalonamento de RoPE.

O ALiBi — *Attention with Linear Biases* — deixa consultas e chaves intactas. A cabeça $h$ recebe uma inclinação $m_h$, e a atenção causal usa:

$$
S_{ij}^{(h)}=\frac{q_i^Tk_j}{\sqrt{d_k}}-m_h(i-j),
\qquad j\le i.
$$

A inclinação $m_h>0$ é fixa por cabeça e medida em unidades de logit por passo posicional. Uma máscara causal separada exclui chaves futuras; uma penalidade ALiBi finita não pode substituí-la.

Cabeças com inclinações maiores favorecem mais fortemente o contexto próximo. Se a pontuação de conteúdo fosse fixa, a softmax transformaria a penalidade linear em um viés prévio exponencial de distância:

$$
\exp[-m_h(i-j)].
$$

O padrão completo de atenção não é, por si só, um kernel estacionário; ele ainda depende do conteúdo e da normalização entre as chaves disponíveis.

A força do ALiBi é sua simplicidade estrutural e um viés que se estende a qualquer distância. Sua limitação é igualmente clara: a forma do viés prévio de distância é fixada antecipadamente.

Uma medida comum de previsão do próximo token é a **perplexidade**, $\mathrm{PPL}=\exp(\overline{\mathrm{NLL}})$, usando a log-verossimilhança negativa média do M3 em nats por token avaliado. Nos mesmos dados, com o mesmo tokenizador e a mesma máscara de avaliação, uma perplexidade menor significa que o modelo atribui, em média, maior probabilidade às continuações observadas. Manter essa pontuação em comprimentos maiores não estabelece recuperação confiável do meio de um documento nem raciocínio sobre evidências distantes. Isso exige avaliações separadas.

## 9. NoPE e mecanismos posicionais híbridos

Podemos levar a pergunta um passo adiante. Que informação de ordem permanece se não forem fornecidas rotações nem vieses posicionais? A resposta depende da própria estrutura de atenção. No início do capítulo, distinguimos a atenção bidirecional sem máscara de um modelo causal cujo acesso ao futuro é restrito. Essa distinção agora se torna central.

NoPE — *No Positional Encoding* — remove um termo posicional explícito. Um modelo causal não fica privado de toda informação de ordem: a máscara, a profundidade e os estados ocultos construídos recursivamente expõem assimetrias ligadas ao comprimento do prefixo.

Pesquisas mostram que um comportamento posicional substancial pode emergir nessas condições. Isso não torna a posição explícita universalmente desnecessária. Significa que o modelo pode inferir parte da estrutura a partir de outros componentes do cálculo.

Dois casos devem ser separados:

- **NoPE puro**, em que nenhuma camada recebe uma codificação posicional explícita;
- **projetos híbridos**, em que algumas camadas usam RoPE e outras NoPE, ou mecanismos posicionais são combinados com padrões diferentes de atenção.

Llama 4 é um híbrido concreto. Sua configuração aberta oferece suporte a uma camada NoPE em intervalo regular, atenção em blocos e ajuste de temperatura dependente do comprimento. Na [implementação do Llama 4](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py), ativar `attn_temperature_tuning` escalona as consultas nas camadas NoPE. Isso é separado da rampa de frequências YaRN.

## 10. Leitura da configuração posicional do gpt-oss

Este exemplo usa a [configuração original do gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/original/config.json) na revisão `b5c939de…`. O módulo inclui seus bytes e checksum, para que edições posteriores em `main` não alterem o exercício. Ela foi conferida com a revisão OpenAI `7b583341…` e a revisão Transformers `536ecc007…` em 10 de outubro de 2026.

Os campos relevantes são:

```json
{
  "head_dim": 64,
  "initial_context_length": 4096,
  "rope_theta": 150000,
  "rope_scaling_factor": 32.0,
  "rope_ntk_alpha": 1,
  "rope_ntk_beta": 32
}
```

Isso basta para reconstruir uma geometria posicional:

- 32 pares rotativos por cabeça;
- base 150.000;
- comprimento de referência de 4.096;
- fator de extensão de 32 vezes;
- parâmetros de limite de correção correspondentes a 1 e 32 rotações.

A reconstrução transparente do módulo fornece, portanto, os limites contínuos `low≈8.0928`, `high≈17.3980`, junto com o fator de atenção padrão 1,346574. O par inteiro `8/18` pertence ao modo opcional `truncate=True`, não ao caminho original do gpt-oss.

O que o arquivo não fornece é uma cronologia completa do treinamento. `initial_context_length` informa o comprimento de referência usado pelo contrato de escalonamento. Ele não prova, por si só, que todo o pré-treinamento ocorreu em 4K e que uma fase específica de extensão veio depois. Essas afirmações exigem um relatório técnico ou uma receita de treinamento.

Configurações convertidas do Hugging Face podem expressar a mesma informação por meio de um dicionário mais geral de parâmetros RoPE. Nomes de campos e posicionamento do escalonamento podem mudar entre representações, portanto a configuração deve ser lida junto com o código do modelo e a revisão da biblioteca.

![VIZ m4/09 — interpretação de uma configuração RoPE](assets/modern-llms/en/module-04/m4_09_config_rope.svg)
*Os campos do gpt-oss permitem reconstruir o espectro posicional. Eles não constituem um cronograma completo de treinamento.*

## 11. Código de primeiro nível: dimensões e posicionamento do escalonamento explícitos

Agora podemos reunir frequências, posições e rotações em um único cálculo. O código NumPy a seguir foi projetado para inspeção, não para execução fundida. Ele valida a largura da cabeça, as posições, a dimensão das frequências e a rampa YaRN.

Observe a convenção de organização das coordenadas antes de ler o código. A seção 4 e o exemplo resolvido da seção 5 usaram pares adjacentes. Aqui usamos a outra organização já discutida: `rotate_half` com metades separadas, encontrada em implementações semelhantes às do Llama. A primeira metade do vetor é emparelhada com a segunda. A matemática da rotação não muda, mas comparar as duas organizações exige a permutação correspondente das coordenadas.

A função compacta `apply_rope` abaixo exige dimensões Q/K iguais e um vetor de posições compartilhado. Ela representa um bloco de sequência completo; o notebook gira consultas e chaves em cache separadamente quando seus comprimentos diferem. Esse núcleo calcula em float64 e retorna a amplitude YaRN para que o chamador a aplique. Ele cobre o cenário declarado, não todas as variantes de bibliotecas.


```python
import math
import numpy as np

def rope_inv_freq(head_dim: int, base: float = 150_000.0) -> np.ndarray:
    """Return theta_i = base**(-2i/D) for D/2 rotary pairs."""
    if isinstance(head_dim, bool) or not isinstance(head_dim, int):
        raise TypeError("head_dim must be an integer")
    if head_dim < 2 or head_dim % 2:
        raise ValueError("head_dim must be positive and even")
    if not math.isfinite(base) or base <= 1.0:
        raise ValueError("base must be finite and greater than 1")
    i = np.arange(head_dim // 2, dtype=np.float64)
    return base ** (-2.0 * i / head_dim)

def rotate_half(x: np.ndarray) -> np.ndarray:
    """Quarter-turn the split-half coordinate pairs."""
    if x.ndim < 2 or x.size == 0 or x.shape[-1] % 2:
        raise ValueError("x must have shape [..., T, D] with even D")
    half = x.shape[-1] // 2
    return np.concatenate((-x[..., half:], x[..., :half]), axis=-1)

def apply_rope(q, k, positions, inv_freq):
    """Apply split-half RoPE to q/k of shape [..., T, D]."""
    if any(np.iscomplexobj(x) for x in (q, k, inv_freq)):
        raise TypeError("q, k and inv_freq must be real")
    q = np.asarray(q, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    positions = np.asarray(positions)
    inv = np.asarray(inv_freq, dtype=np.float64)
    if q.shape != k.shape or q.ndim < 2 or q.size == 0 or q.shape[-1] % 2:
        raise ValueError("q and k must share shape [..., T, D], with even D")
    if not np.isfinite(q).all() or not np.isfinite(k).all():
        raise ValueError("q and k must be finite")
    if positions.ndim != 1 or positions.dtype.kind not in "iu":
        raise ValueError("positions must be an integer vector [T]")
    if positions.size != q.shape[-2] or np.any(positions < 0):
        raise ValueError("positions do not match the sequence axis")
    if inv.shape != (q.shape[-1] // 2,) or not np.isfinite(inv).all() or np.any(inv <= 0):
        raise ValueError("inv_freq must be positive and have shape [D/2]")

    angles = positions.astype(np.float64)[:, None] * inv[None, :]
    angles = angles.reshape((1,) * (q.ndim - 2) + angles.shape)
    if not np.isfinite(angles).all():
        raise FloatingPointError("phase overflow")
    full = np.concatenate((angles, angles), axis=-1)
    cos, sin = np.cos(full), np.sin(full)
    qr, kr = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
    if not np.isfinite(qr).all() or not np.isfinite(kr).all():
        raise FloatingPointError("rotation overflow")
    return qr, kr

def yarn_inv_freq(head_dim, base, factor, original_context,
                  beta_fast=32.0, beta_slow=1.0, *, truncate=False):
    """Blend original and interpolated frequencies with a YaRN-style ramp."""
    inv = rope_inv_freq(head_dim, base)
    if not math.isfinite(factor) or factor < 1.0:
        raise ValueError("factor must be at least 1")
    if isinstance(original_context, bool) or not isinstance(original_context, int):
        raise TypeError("original_context must be an integer")
    if not math.isfinite(beta_fast) or not math.isfinite(beta_slow):
        raise ValueError("beta parameters must be finite")
    if original_context <= 0 or beta_fast <= beta_slow or beta_slow <= 0:
        raise ValueError("invalid context or beta parameters")
    if not isinstance(truncate, bool):
        raise TypeError("truncate must be bool")

    def correction_dim(turns: float) -> float:
        return head_dim * math.log(
            original_context / (turns * 2 * math.pi)
        ) / (2 * math.log(base))

    pair_count = head_dim // 2
    low_raw = correction_dim(beta_fast)
    high_raw = correction_dim(beta_slow)
    low = math.floor(low_raw) if truncate else low_raw
    high = math.ceil(high_raw) if truncate else high_raw
    low = min(max(float(low), 0.0), float(pair_count - 1))
    high = min(max(float(high), 0.0), float(pair_count - 1))
    if high <= low:
        raise ValueError("the YaRN ramp collapsed")

    ramp = np.clip(
        (np.arange(pair_count, dtype=np.float64) - low) / (high - low),
        0.0,
        1.0,
    )
    scaled = inv * (1.0 - ramp) + (inv / factor) * ramp
    attention_factor = 1.0 if factor <= 1 else 1.0 + 0.1 * math.log(factor)
    return scaled, attention_factor, attention_factor**2, low, high
```

A última função retorna tanto o fator rotativo quanto o fator de pontuação implícito quando o mesmo escalonamento entra nas consultas e nas chaves. Mantê-los separados evita uma ambiguidade comum em discussões sobre configuração.

## 13. M-RoPE e posição multimodal alinhada no tempo

Até agora, uma posição era um número: o lugar do token em uma sequência de texto. Uma imagem precisa de mais. Seus elementos podem ser processados em uma ordem unidimensional, mas suas localizações espaciais têm linha e coluna. O vídeo acrescenta tempo. Precisamos preservar essas relações sem confundir o lugar de um elemento no fluxo de processamento com suas coordenadas nos dados originais.

A rotação familiar pode acomodar essa distinção. Em vez de dar a cada par de coordenadas o mesmo índice textual, podemos atribuir grupos diferentes de pares a eixos diferentes. Um ângulo ainda vem de uma posição e de uma frequência; o que muda é qual posição cada grupo usa.

O M-RoPE — *Multimodal Rotary Position Embedding* — atribui seções diferentes de canais rotativos às coordenadas de tempo, altura e largura. Assim, uma única operação de atenção pode representar texto e geometria visual sem mudar para um mecanismo posicional separado.

O texto usa o mesmo ID nos três eixos:

$$
(m,m,m).
$$

Cada par de frequências recebe, portanto, a posição unidimensional comum $m$, independentemente da seção à qual pertence. O caminho textual é equivalente ao RoPE 1D padrão.

Uma imagem estática mantém a posição temporal constante e varia suas duas coordenadas espaciais:

$$
(t_0,h,w).
$$

Uma grade $2\times2$ pode ser representada como:

$$
(0,0,0),
(0,0,1),
(0,1,0),
(0,1,1).
$$

A pequena grade mostra por que coordenadas separadas são úteis: mover-se ao longo de uma linha e mover-se ao longo de uma coluna alteram eixos espaciais diferentes. O vídeo acrescenta mudança ao longo de um terceiro eixo, o tempo. O Qwen2.5-VL pode espaçar IDs temporais de acordo com o tempo real entre elementos da grade, em vez de tratar o número do quadro como único relógio. Quando o áudio acompanha o vídeo, a coordenada temporal também precisa ter significado consistente entre os dois fluxos.

O TMRoPE — *Time-aligned Multimodal Rotary Position Embedding* — foi documentado no relatório técnico do Qwen2.5-Omni em março de 2025. Ele alinha marcas de tempo de áudio e vídeo. Nesse modelo, um ID temporal corresponde a 40 ms. Essa é uma grade temporal específica do modelo, não uma definição universal de TMRoPE.

![VIZ m4/10 — M-RoPE e TMRoPE](assets/modern-llms/en/module-04/m4_10_mrope.svg)
*O texto repete um ID posicional em todos os eixos; imagens variam altura e largura em tempo fixo; vídeo e áudio sincronizado usam uma coordenada temporal.*

### Eixos intercalados no Qwen3-VL

O M-RoPE dividido em seções dá a tempo, altura e largura grupos de frequência separados. O [Qwen3-VL, seção 2.1](https://arxiv.org/html/2511.21631v1#S2.SS1), em vez disso, intercala atribuições de eixos entre pares de frequência, dando a cada eixo acesso a faixas mais rápidas e mais lentas. Isso é o **Interleaved-MRoPE**. A alocação de eixos é separada da organização adjacente ou em metades das duas coordenadas dentro de cada par.

O relatório também descreve marcas de tempo textuais explícitas para vídeo (seção 2.3). A grade de 40 ms do Qwen2.5-Omni, portanto, não é uma regra para toda a família. Nosso exemplo 2×2 implementa M-RoPE dividido em seções, não um sistema posicional completo do Qwen3-VL. Sequências mistas de texto e elementos visuais também precisam de uma convenção para deslocamentos de coordenadas e para o texto subsequente; a grade de exemplo começa em zero por clareza.

## 14. O panorama de 2026 é um mapa de arquiteturas ramificadas

Este mapa seletivo de implementações foi verificado em 10 de outubro de 2026. Use-o como referência depois de aprender os mecanismos: cada linha aponta para evidências de um projeto posicional específico, não para uma classificação ou catálogo exaustivo.

| Família ou método | Mecanismo posicional | Finalidade ou contexto | Evidência |
|---|---|---|---|
| Transformer | PE senoidal determinística | arquitetura original de sequências | artigo |
| RoFormer / RoPE | rotação em $Q/K$ | fase relativa na atenção | artigo |
| ALiBi | viés linear no logit | extrapolação de comprimento sem tabela de posições | artigo |
| Interpolação de posições | compressão uniforme de posições mais ajuste | extensão de contexto RoPE | artigo |
| YaRN | rampa espectral original/interpolada mais escalonamento | extensão de contexto longo | artigo e implementações de execução |
| LongRoPE / LongRoPE2 | fatores por dimensão e dependentes do comprimento | contexto muito longo | artigos |
| gpt-oss | base 150K, referência 4096, fator 32, parâmetros de correção | configuração posicional de até 128K | configuração oficial; ela não é um cronograma de treinamento |
| Llama 4 | RoPE/NoPE intercalado, atenção em blocos, ajuste de temperatura | pilha híbrida de contexto longo | configuração e implementação abertas |
| Qwen2-VL / Qwen2.5-VL | M-RoPE | coordenadas de texto, imagem e vídeo | artigo e código |
| Qwen2.5-Omni | TMRoPE | tempo alinhado de áudio e vídeo | relatório técnico |
| Qwen3-VL | Interleaved-MRoPE e marcas de tempo textuais | alocação de frequências entre eixos e tempo de eventos de vídeo | [relatório, seção 2](https://arxiv.org/html/2511.21631v1#S2) e implementação aberta |
| Inkling | embeddings posicionais relativos com camadas deslizantes/globais | contexto de 1M | anúncio oficial da arquitetura |
| Modelos de API fechada | pode não ser divulgado | a janela anunciada não revela a fórmula | documentação do provedor, quando disponível |

Um número de janela de contexto não identifica o mecanismo posicional nem estabelece o uso confiável de todas as posições dentro da janela. A qualidade operacional do contexto é um problema de avaliação, abordado posteriormente no Módulo 19.

## 17. Principais conclusões

![VIZ m4/11 — mecanismos posicionais em uma página](assets/modern-llms/en/module-04/m4_11_cheatsheet.svg)
*Simetria por permutação, relatividade rotativa, diagnósticos espectrais, famílias de escalonamento de contexto, ALiBi/NoPE e eixos multimodais em uma página.*

- A autoatenção bidirecional sem posição é equivariante por permutação. Uma máscara causal fornece ordem de acesso, não uma geometria completa de distâncias.
- Pares senoidais puros já têm um produto escalar relativo exato. O RoPE insere a fase relativa diretamente na pontuação consulta–chave projetada.
- `rope_theta` redistribui uma progressão de frequências. Uma base maior desacelera alguns componentes existentes enquanto preserva o par mais rápido e o número de coordenadas.
- Um único comprimento de onda ou uma contagem de voltas não é um limite rígido de contexto.
- PI comprime todas as frequências; o escalonamento estático sensível a NTK é uma heurística; YaRN combina espectros originais e interpolados; outras famílias de contexto longo fazem compromissos diferentes.
- `attention_factor` deve ser interpretado no ponto em que o ambiente de execução o aplica.
- ALiBi é um viés posicional linear. NoPE pode ser puro ou parte de uma pilha híbrida.
- M-RoPE repete IDs para texto e usa múltiplos eixos para tokens visuais. TMRoPE alinha o tempo multimodal.
- Uma configuração descreve geometria arquitetural; não substitui um relatório de treinamento.

**Próximo:** [Módulo 5, mecanismos de atenção](module-05.md). Com a posição considerada, podemos examinar como as cabeças são organizadas e como a atenção é calculada sem uso desnecessário de memória.

## 18. Fontes primárias

- Vaswani et al., *Attention Is All You Need* — [arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
- Shaw et al., *Self-Attention with Relative Position Representations* — [arxiv.org/abs/1803.02155](https://arxiv.org/abs/1803.02155)
- Dai et al., *Transformer-XL* — [arxiv.org/abs/1901.02860](https://arxiv.org/abs/1901.02860)
- Su et al., *RoFormer / RoPE* — [arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864)
- Press et al., *ALiBi* — [arxiv.org/abs/2108.12409](https://arxiv.org/abs/2108.12409)
- Haviv et al., comportamento posicional sem PE explícita — [arxiv.org/abs/2203.16634](https://arxiv.org/abs/2203.16634)
- Chen et al., *Position Interpolation* — [arxiv.org/abs/2306.15595](https://arxiv.org/abs/2306.15595)
- Peng et al., *YaRN* — [arxiv.org/abs/2309.00071](https://arxiv.org/abs/2309.00071)
- Ding et al., *LongRoPE* — [arxiv.org/abs/2402.13753](https://arxiv.org/abs/2402.13753)
- Shang et al., *LongRoPE2* — [arxiv.org/abs/2502.20082](https://arxiv.org/abs/2502.20082)
- Bai et al., *Qwen2-VL* — [arxiv.org/abs/2409.12191](https://arxiv.org/abs/2409.12191)
- Xu et al., *Qwen2.5-Omni* — [arxiv.org/abs/2503.20215](https://arxiv.org/abs/2503.20215)
- [Utilitários RoPE do Hugging Face](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/modeling_rope_utils.py)
- [Configuração original do gpt-oss](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/original/config.json)
- [Implementação RoPE de referência do gpt-oss](https://github.com/openai/gpt-oss/blob/7b583341fe16729127f6d5b94a7b09ccae97e1a1/gpt_oss/torch/model.py)
- [GptOssConfig do Hugging Face](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/gpt_oss/configuration_gpt_oss.py)
- [Documentação do modelo Llama 4](https://huggingface.co/docs/transformers/model_doc/llama4)
- Qwen3-VL — [relatório, seção 2](https://arxiv.org/html/2511.21631v1#S2); [implementação](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py)
- [Anúncio da arquitetura Inkling](https://thinkingmachines.ai/news/introducing-inkling/)

**Para aprofundar.** Características de Fourier, kernels e geometria da informação são desenvolvidos em *Information Theory for ML*. Alternativas recorrentes e de espaço de estados à codificação posicional explícita aparecem em módulos posteriores de *Modern LLMs*.

---

*Implementações selecionadas verificadas em 10 de outubro de 2026. Os números do espectro e do YaRN pertencem a um cenário didático explicitamente declarado. Para modelos fechados, um mecanismo posicional não divulgado não é inferido a partir da janela de contexto anunciada.*
