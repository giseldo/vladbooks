# Módulo 13. Ajuste fino supervisionado e trabalho com dados

*LLMs modernos · Aula do módulo 13 · revisão de 11 de outubro de 2026*

> **Sobre este módulo.** O pré-treinamento dá ao modelo um preditor de próximo token notavelmente abrangente. Por si só, porém, não especifica como um sistema conversacional deve representar papéis, obedecer a uma instrução de sistema, encerrar um turno, emitir uma chamada de ferramenta ou expor diferentes partes de uma resposta estruturada. O **ajuste fino supervisionado (SFT)** fornece demonstrações do comportamento desejado.
>
> **Percurso.** Acompanharemos a cadeia que vai de uma demonstração ao comportamento que ela ensina. Relacionaremos serialização, construção de rótulos, empacotamento de sequências, curadoria de dados, geração sintética, demonstrações de raciocínio, rastros de uso de ferramentas, destilação e LoRA. Quatro cenários reproduzíveis ancoram a discussão: 21 posições supervisionadas em uma conversa de 56 tokens; 24 exemplos empacotados em cinco contêineres de 2.048 tokens; uma estimativa explícita de computação para SFT; e 13,63 milhões de parâmetros LoRA no lugar da atualização de todo um modelo de 8,03B.
>
> **Pré-requisitos.** A discussão sobre tokenizador e tokens especiais do módulo 2, a contabilidade de dados e computação do módulo 9 e os conceitos de quantização do módulo 11 são conhecimentos úteis. Todas as definições necessárias aos cálculos são reapresentadas aqui.

---

## 1. Por que prever o próximo token ainda não basta para criar um assistente

**Percursos de leitura.** Na primeira leitura, acompanhe as §§1–6, leia a interpretação do cálculo de custo na §7 e continue pelas §§8–12 e pelas explicações sobre destilação e LoRA nas §§15–16. As verificações NumPy → PyTorch podem ficar para depois; o texto ao redor apresenta os conceitos. Na segunda leitura, reproduza os cenários numéricos, trabalhe o código da §13 e complete o [notebook (§14)](/courses/modern-llms/module-13/notebooks/). O [questionário](/courses/modern-llms/module-13/tests/) e os [exercícios resolvidos](/courses/modern-llms/module-13/exercises/) têm páginas próprias. As seções 2, 8, 16.1 e 17 também formam um percurso de consulta a artigos e arquivos de checkpoints.

Voltamos a um Transformer autorregressivo depois dos modelos de difusão do módulo 12. SFT designa uma etapa de treinamento baseada em demonstrações, não uma arquitetura. Um modelo de difusão pode aprender com demonstrações por meio de desruído condicional, mas o deslocamento de rótulos para o próximo token desenvolvido abaixo é específico do caminho autorregressivo.

Um modelo de linguagem pré-treinado passou seu orçamento de treinamento minimizando um objetivo aparentemente simples:

$$
-\log P_\theta(x_t\mid x_{<t}).
$$

Esse objetivo recompensa continuações plausíveis. Não contém um termo separado para respeitar a fronteira entre um turno do usuário e um turno do assistente. Não especifica que um objeto JSON precisa corresponder ao esquema de uma ferramenta, que uma recusa deve ser concisa ou que o modelo deve parar depois de responder.

Essa distinção importa porque uma continuação pode ser estatisticamente razoável e operacionalmente incorreta. Depois de uma linha como `Quanto é 2+2?`, uma página da web pode continuar com outro exercício em vez da resposta. Um modelo-base que faz o mesmo está se comportando de maneira coerente com o pré-treinamento, embora descumpra o contrato do produto.

SFT altera o comportamento condicional por meio do treinamento com demonstrações construídas deliberadamente. A regra de aprendizado continua sendo a previsão do próximo token, mas agora a sequência codifica papéis, limites de mensagens e um exemplo da resposta desejada. Na maioria das receitas de assistentes, a perda se concentra nas posições geradas pelo assistente; assim, o modelo é otimizado para produzir a resposta dado o prompt, em vez de reconstruir todos os tokens do prompt.

SFT é melhor entendido como adaptação comportamental. Pode introduzir fatos específicos ou padrões de um domínio, mas não é o mecanismo mais confiável para carregar uma grande quantidade de conhecimento. O treinamento continuado modifica parâmetros; recuperação de informação e ferramentas disponibilizam informações no contexto da resposta. Ler um documento externo não armazena, por si só, seus fatos nos pesos. A escolha depende da frequência de atualização, da rastreabilidade da fonte e da capacidade ensinada; essas abordagens podem ser combinadas com SFT.

O trabalho prático se distribui em quatro camadas:

- **representação:** converter uma conversa para a gramática exata de tokens esperada pelo checkpoint;
- **objetivo:** decidir quais posições devem contribuir para a perda;
- **sistemas:** minimizar preenchimento e desperdício de memória sem permitir que exemplos vazem uns nos outros;
- **dados:** selecionar demonstrações cujo comportamento valha a pena imitar.

A última camada costuma dominar a qualidade final, mas as três primeiras determinam se os dados significam aquilo que pensamos.

## 2. Do ajuste por instruções ao pós-treinamento estruturado

![VIZ m13/01 — a evolução do SFT](assets/modern-llms/en/module-13/m13_01_timeline.svg)
*A trajetória vai do ajuste multitarefa por instruções a receitas abertas de alinhamento, dados sintéticos, transferência de raciocínio e formatos estruturados de resposta com ferramentas.*

O SFT moderno surgiu de vários programas de pesquisa, não de uma única receita canônica.

**FLAN** e **T0** demonstraram o valor de expressar muitas tarefas supervisionadas por meio de instruções em linguagem natural. Mostraram que modelos ajustados por instruções podiam generalizar para formulações de tarefas que não haviam visto literalmente durante o treinamento. **InstructGPT** colocou então o SFT no início de uma infraestrutura de alinhamento mais ampla: demonstrações criavam uma política inicial útil antes da modelagem de recompensas e do aprendizado por reforço.

Receitas abertas avançaram em 2023. **Self-Instruct** usou um modelo de linguagem para ampliar um conjunto-semente de instruções. **LIMA** seguiu outro caminho: apenas 1.000 exemplos cuidadosamente selecionados foram usados para ajustar um modelo LLaMA de 65B, produzindo um comportamento de seguimento de instruções surpreendentemente forte. Esse resultado tornou a seleção de dados uma questão de pesquisa central.

A onda seguinte se concentrou na síntese. **Magpie** observou que um modelo alinhado consegue gerar uma solicitação de usuário quando recebe apenas o lado esquerdo do próprio modelo de chat como prompt. Os autores geraram quatro milhões de instruções e selecionaram 300.000 instâncias de alta qualidade. **Tülu 3** forneceu uma infraestrutura aberta de pós-treinamento particularmente transparente, na qual uma mistura de SFT alimenta etapas posteriores de aprendizado de preferências e aprendizado por reforço com recompensas verificáveis (RLVR). Uma recompensa verificável pode vir de testes executáveis; o módulo 14 explica como ela orienta o aprendizado.

A destilação de raciocínio ganhou destaque em 2025. A DeepSeek ajustou vários modelos abertos menores com cerca de 800.000 amostras selecionadas produzidas pela infraestrutura DeepSeek-R1. O projeto **s1** explorou a outra ponta da escala de dados, usando apenas 1.000 exemplos de raciocínio selecionados para um modelo de 32B.

Os formatos de resposta também se tornaram mais explícitos. Chamadas de ferramentas, canais ocultos ou internos, texto final visível ao usuário e hierarquia de papéis já não podem ser tratados como convenções informais de pontuação. O formato **Harmony** da OpenAI para gpt-oss é um exemplo: representa `analysis`, `commentary` e `final` como canais distintos na resposta serializada.

![VIZ m13/02 — o pipeline de SFT](assets/modern-llms/en/module-13/m13_02_pipeline.svg)
*Um percurso completo de SFT: checkpoint-base, contrato do tokenizador, demonstrações selecionadas, empacotamento e isolamento, rótulos supervisionados, estratégia de atualização dos parâmetros e avaliação comportamental.*

## 3. Três ideias antigas escondidas no SFT

O vocabulário atual fica mais fácil de navegar quando o relacionamos a conceitos consolidados de aprendizado de máquina.

### Aprendizado por transferência

SFT segue o padrão conhecido de pré-treinamento amplo seguido por adaptação específica. A etapa cara constrói representações reutilizáveis; a etapa mais barata especializa o modelo para uma distribuição de tarefas e um protocolo de interação.

É tentador dizer que SFT altera apenas uma “camada de comportamento” superficial. A metáfora é útil, mas não literal. No ajuste fino completo, gradientes podem atualizar parâmetros em toda a rede. O foco comportamental da mudança decorre do conjunto de dados pequeno, da taxa de aprendizado modesta, da quantidade limitada de épocas e da distribuição estreita de exemplos supervisionados.

### Clonagem de comportamento

Uma **política** $\pi_\theta(a\mid s)$ atribui probabilidades a ações $a$ dado um estado $s$. Um conjunto de demonstrações $\mathcal D_{\text{expert}}$ fornece pares estado–ação, e a clonagem de comportamento maximiza a probabilidade dessas ações demonstradas:

$$
\min_\theta
\mathbb E_{(s,a)\sim\mathcal D_{\text{expert}}}
[-\log\pi_\theta(a\mid s)].
$$

Para um modelo autorregressivo, o estado é o prefixo atual do diálogo e a ação é o próximo token do assistente. Essa analogia revela uma limitação importante: os estados de treinamento vêm de demonstrações de especialistas, enquanto os estados de implantação são gerados em parte pelo próprio modelo. Quando o modelo erra, os prefixos seguintes podem se afastar da distribuição das demonstrações.

Otimização por preferências e RL podem treinar com respostas geradas pelo modelo e, assim, abordar parte dessa incompatibilidade. Não eliminam automaticamente alucinações ou erros acumulados; a política, os dados, a recompensa e o ambiente de avaliação continuam determinando o resultado.

> **Para aprofundar.** A relação entre SFT, clonagem de comportamento, dados on-policy e distribuições de rollouts é desenvolvida no curso *RL para LLMs*.

### Projeto do conjunto de dados

SFT herda todas as lições clássicas sobre rótulos: cobertura, divergências, duplicatas, vazamento e desequilíbrio de classes. O objeto rotulado, porém, é mais rico. Uma resposta tem conteúdo factual, formato, estilo, extensão, comportamento de recusa, decisões sobre ferramentas e premissas implícitas. O modelo aprende tudo isso de uma só vez.

Por isso, a curadoria não é uma etapa preliminar de limpeza. Ela faz parte da especificação do modelo.

## 4. Templates de chat são contratos executáveis

Os dados de treinamento costumam ser armazenados como uma lista de mensagens, mas o Transformer recebe uma única sequência de tokens. Um **template de chat** mapeia papéis e conteúdo das mensagens para essa sequência.

No ecossistema Hugging Face, o template costuma ficar em `tokenizer_config.json` e ser renderizado por `tokenizer.apply_chat_template`. Ele determina mais que a formatação visual. Especifica marcadores de papel, limites entre turnos, tokens de início e fim, posicionamento de instruções de sistema ou desenvolvedor, sintaxe de chamadas e resultados de ferramentas, tokens de parada e canais opcionais de resposta.

Templates da família Llama usam cabeçalhos de papel e um token de fim de turno como `<|eot_id|>`. Templates semelhantes a ChatML usam marcadores como `<|im_start|>` e `<|im_end|>`, mas as implementações divergem entre famílias de modelos. Um modelo descrito como “compatível com ChatML” ainda pode ter tokens de ferramentas, condições de parada ou marcação de raciocínio diferentes.

Harmony torna explícita a estrutura de canais. Uma mensagem tem um papel e conteúdo, enquanto a resposta pode ser emitida pelos canais `analysis`, `commentary` ou `final`. Namespaces de ferramentas e restrições estruturadas são representados pelo formato, em vez de reconstruídos por análise improvisada do texto.

![VIZ m13/03 — formatos de conversa](assets/modern-llms/en/module-13/m13_03_templates.svg)
*Várias maneiras de serializar a mesma interação: cabeçalhos de papel do Llama, delimitadores no estilo ChatML, canais Harmony e tokens de raciocínio ou ferramenta específicos do modelo. O contrato do tokenizador é a fonte da verdade.*

Um template incorreto pode produzir uma execução de treinamento aparentemente saudável. A perda diminui porque o modelo aprende a distribuição de sequências fornecida, mas a implantação usa uma distribuição diferente. O fluxo seguro é simples: renderizar exemplos com o tokenizador oficial, inspecionar os IDs dos tokens em cada limite e compará-los com o cartão do modelo e a configuração de geração.

A serialização informa quais tokens entram na rede. Ainda não decide quais previsões serão avaliadas: a mesma sequência armazenada pode sustentar objetivos diferentes. Vamos separar o contexto disponibilizado ao modelo da continuação que queremos que ele aprenda.

## 5. Mascaramento de rótulos: um exemplo com 56 tokens

Acompanhe uma demonstração antes de construir os arrays. Seu prompt e sua resposta completa já são conhecidos. Isso nos permite treinar em muitas posições de resposta numa única passagem direta, mas não permite que uma previsão veja seu próprio alvo. O primeiro token da resposta é previsto a partir do prompt e do cabeçalho do assistente; o seguinte é previsto a partir desse contexto mais o primeiro token demonstrado da resposta. Cada alvo posterior recebe um prefixo demonstrado mais longo. Na implantação, o próprio modelo precisa fornecer esses tokens anteriores. Durante o SFT, o exemplo os fornece — distinção por trás da mudança de distribuição discutida na seção 3.

Nosso `labels[t]` armazena um alvo em sua própria posição, enquanto `logits[t-1]` o prevê. O estado oculto anterior não viu esse alvo, então a tarefa continua sendo previsão, não cópia. O modelo ou quem o chama realiza esse alinhamento causal, exatamente uma vez. Manter os rótulos junto aos tokens de origem é uma convenção de armazenamento; o deslocamento estabelece os pares previsão–alvo.

Duas máscaras cumprem propósitos diferentes. Uma máscara de atenção controla qual contexto uma posição pode usar; uma máscara de perda escolhe quais previsões são avaliadas. Remover tokens do prompt da perda não remove suas representações da computação. Gradientes da resposta ainda podem fluir pelo processamento desses tokens do prompt. Deixamos de pedir ao modelo que reproduza o prompt, não de pedir que o utilize.

A modelagem causal de linguagem normalmente prevê o próximo token em cada posição. SFT muitas vezes altera os rótulos para que apenas tokens gerados pelo assistente contribuam diretamente para a perda de entropia cruzada. PyTorch usa `-100` como `ignore_index` convencional. Um token de sistema ou de usuário continua na entrada e afeta o estado oculto, mas seu rótulo é ignorado. Isso produz uma **perda apenas do assistente**. Nas posições supervisionadas, o rótulo permanece sendo o ID real do token, não uma flag binária indicando que a posição deve ser treinada.

Mascaramento apenas do assistente é comum, mas não obrigatório. A perda na sequência inteira pode ser apropriada em pré-treinamento continuado ou numa receita de ajuste por instruções deliberadamente escolhida. A máscara deve expressar o objetivo, não imitar o padrão de um framework.

Sejam $x_0,\ldots,x_{T-1}$ os tokens armazenados e $m_t$ indique se $x_t$ é um alvo supervisionado. O treinamento com média por token minimiza

$$
L=-\frac{\sum_{t=1}^{T-1}m_t\log p_\theta(x_t\mid x_{<t})}{\sum_{t=1}^{T-1}m_t}.
$$

O numerador soma os erros que escolhemos supervisionar; o denominador conta esses mesmos alvos após o alinhamento. Um lote sem alvos deslocados ativos não tem perda média definida e exige uma regra explícita de filtragem ou salto. O exemplo abaixo tem 21 tokens supervisionados entre 56 tokens armazenados. Há 55 pares de previsão do próximo token depois de excluir o BOS não previsto, dos quais 21 são avaliados.

Depois de entender um diálogo, podemos perguntar como combinar vários. Agregar as perdas por token dá mais influência a respostas longas. Calcular a média de cada exemplo dá peso igual a cada exemplo. Uma resposta com uma perda igual a 2 e outra com três perdas iguais a 1 produzem média agregada de 1,25, mas média por exemplo de 1,5. Ambos os objetivos são possíveis; a acumulação de gradientes entre microlotes precisa preservar aquele que foi escolhido. Reorganizar os dados para execução não deve alterar silenciosamente seu peso no objetivo.

Considere o cenário contábil fixo usado ao longo deste módulo:

- um token BOS;
- três mensagens: sistema, usuário e assistente;
- cinco tokens estruturais por mensagem;
- 12, 8 e 20 tokens de conteúdo, respectivamente.

O comprimento total da sequência é

$$
1+3\cdot5+(12+8+20)=56.
$$

Se a região supervisionada contiver 20 tokens de conteúdo do assistente mais o token de fim de turno do assistente, então

$$
21/56=37.5\\%.
$$

![VIZ m13/04 — rótulos e empacotamento](assets/modern-llms/en/module-13/m13_04_mask_pack.png)
*O painel esquerdo decompõe o diálogo de 56 tokens e suas 21 posições supervisionadas. O painel direito mostra o cenário de empacotamento da seção seguinte.*

O token de fim de turno não é decorativo. Ele ensina ao modelo onde termina a resposta demonstrada. O token exato depende do modelo; portanto, `<|eot_id|>` deve ser entendido como parte deste cenário, não como constante universal.

Canais de raciocínio exigem uma decisão de política. Se um traço de raciocínio for uma saída-alvo, seus tokens podem ser supervisionados. Se um sistema tiver um canal privado, o pipeline de treinamento pode incluí-lo, excluí-lo ou atribuir-lhe peso separado. Essa escolha determina tanto o comportamento quanto o que é divulgado; não há uma regra única de mascaramento para todos os modelos de raciocínio.

### NumPy → PyTorch · B20 — Rótulos apenas do assistente

Um rótulo contém o ID real do token ou `-100`; a máscara booleana apenas seleciona posições que contribuem para a perda.

```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_assistant_labels(input_ids: np.ndarray, assistant_mask: np.ndarray, *, ignore_index: int = -100) -> np.ndarray:
    ids, mask = np.asarray(input_ids), np.asarray(assistant_mask)
    if ids.dtype != np.int64 or mask.dtype != np.bool_:
        raise TypeError("use int64 token IDs and a boolean assistant mask")
    if np.any(ids < 0):
        raise ValueError("input token IDs must be nonnegative")
    if ids.shape != mask.shape:
        raise ValueError("input_ids and assistant_mask must have identical shapes")
    return np.where(mask, ids, ignore_index).astype(np.int64)
```

A máscara booleana não é o próprio rótulo. NumPy mantém o ID real do token nas posições do assistente e grava `ignore_index` em todas as outras.

#### 2. A mesma matemática com operações explícitas do PyTorch

```python
def torch_assistant_labels(input_ids: torch.Tensor, assistant_mask: torch.Tensor, *, ignore_index: int = -100) -> torch.Tensor:
    if input_ids.dtype != torch.long or assistant_mask.dtype != torch.bool:
        raise TypeError("use torch.long token IDs and a boolean assistant mask")
    if input_ids.device != assistant_mask.device:
        raise ValueError("input IDs and mask must share a device")
    if torch.any(input_ids < 0):
        raise ValueError("input token IDs must be nonnegative")
    if input_ids.shape != assistant_mask.shape:
        raise ValueError("input_ids and assistant_mask must have identical shapes")
    labels = input_ids.clone()
    return labels.masked_fill(~assistant_mask.to(torch.bool), ignore_index)
```

Use IDs `np.int64` / `torch.long` não negativos e uma máscara booleana da mesma forma; entradas Torch compartilham um dispositivo. O resultado armazena rótulos em suas próprias posições. Alinhe `logits[..., :-1, :]` com `labels[..., 1:]` exatamente uma vez antes da entropia cruzada. Um modelo que faça o deslocamento internamente precisa receber arrays sem deslocamento. A função de perda verifica se há alvos ativos e se pertencem ao vocabulário.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Valor do rótulo | ID real do token | mesmo ID |
| Ignorar | `np.where` | `masked_fill` |
| Forma | deve coincidir com a máscara | validada antes da operação |
| Autograd | não se aplica a rótulos inteiros | a perda deriva os logits, não os rótulos |

**Verificação executável de equivalência e casos extremos**

```python
ids_np = np.array([10,11,12,13,14,15]); mask_np = np.array([0,0,0,1,1,1], dtype=bool)
np_labels = numpy_assistant_labels(ids_np, mask_np); t_labels = torch_assistant_labels(torch.tensor(ids_np), torch.tensor(mask_np))
np.testing.assert_array_equal(np_labels, t_labels.numpy()); assert np_labels.tolist() == [-100,-100,-100,13,14,15]
# Labels are stored at their own positions. Shift them once for explicit CE.
scores = torch.zeros((len(ids_np), 20), dtype=torch.float64, requires_grad=True)
loss = torch.nn.functional.cross_entropy(scores[:-1], t_labels[1:], ignore_index=-100)
torch.testing.assert_close(loss, torch.log(torch.tensor(20.,dtype=torch.float64)))
loss.backward()
assert torch.count_nonzero(scores.grad[-1]) == 0
assert torch.count_nonzero(scores.grad[:2]) == 0
for ids_bad, mask_bad in [(ids_np.astype(float),mask_np),
                           (ids_np,mask_np.astype(int)),
                           (np.array([-1,1]),np.array([False,True]))]:
    for run in (lambda: numpy_assistant_labels(ids_bad,mask_bad),
                lambda: torch_assistant_labels(torch.tensor(ids_bad),torch.tensor(mask_bad))):
        try:
            run()
        except (TypeError,ValueError):
            pass
        else:
            raise AssertionError("invalid label input was accepted")
print("B20 assistant labels: PASS")
```

Arquivo executável completo: `m13_sft_bridges.py`

## 6. Empacotamento seguro de exemplos de comprimento variável

O preenchimento costuma ser a primeira grande perda de eficiência no SFT. Quando um exemplo de 300 tokens é preenchido até 2.048 tokens, a maioria das posições não carrega nenhum sinal de aprendizado. O **empacotamento de sequências** combina vários exemplos em um recipiente de comprimento fixo.

A lista determinística de comprimentos do módulo contém 24 exemplos, totalizando 8.692 tokens. Preencher cada exemplo separadamente até 2.048 tokens resulta em

$$
\frac{8692}{24\cdot2048}=17.684\%
$$

de posições úteis.

O algoritmo First-Fit Decreasing ordena os exemplos por comprimento e coloca cada um no primeiro recipiente com capacidade restante suficiente. Para esta lista, as cargas dos cinco recipientes resultantes são 2.045, 2.017, 2.044, 2.047 e 539. A utilização passa a ser

$$
\frac{8692}{5\cdot2048}=84.883\%.
$$

O número de linhas de comprimento fixo cai de 24 para cinco, um fator de 4,8. Esse fator não garante aumento de vazão. A velocidade real depende do suporte dos kernels, da forma do lote, da implementação de atenção, da ocupação do dispositivo e da distribuição dos comprimentos das sequências. O cálculo quantifica o preenchimento removido.

A próxima pergunta é se a mudança no arranjo alterou a tarefa. Um diálogo empacotado deve ter o mesmo contexto disponível e os mesmos alvos que teria se fosse executado separadamente. Queremos remover posições vazias, não a independência entre demonstrações.

A correção é a parte mais difícil. Se dois exemplos forem apenas concatenados sob uma máscara causal comum, os exemplos posteriores poderão prestar atenção aos anteriores. Um separador EOS marca semanticamente o limite, mas não remove essas conexões de atenção.

Uma implementação correta do empacotamento usa uma destas opções:

- uma máscara de atenção causal em blocos diagonais; ou
- um kernel de atenção de comprimento variável que receba os limites das sequências, como `cu_seq_lens`.

Redefinir `position_ids` pode ser útil, mas, por si só, não isola as sequências. O notebook inclui um teste negativo explícito para vazamento entre exemplos, porque inspecionar visualmente o buffer de tokens não basta.

O isolamento da atenção é apenas metade do contrato dos limites. Um deslocamento global dos rótulos associa o logit final do exemplo A ao primeiro token do exemplo B. Bloquear a atenção não corrige esse par de alvo. Portanto, o primeiro rótulo de cada segmento independente deve ser ignorado. Na nossa estrutura de ensino, o BOS já atende a essa regra; o empacotador também a impõe quando recebe um exemplo de origem diferente.

Um teste de regressão útil compara a execução separada e a empacotada com o dropout desativado: os mesmos tokens e posições locais devem produzir logits, perda somada e gradientes correspondentes. O laboratório de treinamento executa esse teste. O preenchimento precisa de tratamento próprio: o softmax ingênuo sobre uma linha totalmente proibida é indefinido, então a implementação deve omitir essas consultas ou depender de um kernel cujo comportamento para elas tenha sido verificado.

### NumPy → PyTorch · B21 — Isolamento de diálogos empacotados

`segment_ids` identifica diálogos independentes, `position_ids` reinicia em cada segmento, e a máscara booleana permite atenção causal apenas dentro do mesmo segmento.

```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_segment_position_ids(segment_ids: np.ndarray, *, padding_id: int = -1) -> np.ndarray:
    segments = np.asarray(segment_ids)
    if segments.ndim not in (1, 2):
        raise ValueError("segment_ids must be [T] or [B,T]")
    batch = segments[None, :] if segments.ndim == 1 else segments
    positions = np.zeros_like(batch, dtype=np.int64)
    for row in range(batch.shape[0]):
        for col in range(1, batch.shape[1]):
            current, previous = batch[row, col], batch[row, col - 1]
            if current != padding_id and current == previous:
                positions[row, col] = positions[row, col - 1] + 1
    return positions[0] if segments.ndim == 1 else positions

def numpy_block_causal_mask(segment_ids: np.ndarray, *, padding_id: int = -1) -> np.ndarray:
    segments = np.asarray(segment_ids)
    if segments.ndim not in (1, 2):
        raise ValueError("segment_ids must be [T] or [B,T]")
    batch = segments[None, :] if segments.ndim == 1 else segments
    t = batch.shape[-1]
    boundaries = np.ones_like(batch, dtype=bool)
    if t > 1:
        boundaries[:, 1:] = batch[:, 1:] != batch[:, :-1]
    run_ids = np.cumsum(boundaries, axis=-1)
    same = run_ids[:, :, None] == run_ids[:, None, :]
    valid = (batch[:, :, None] != padding_id) & (batch[:, None, :] != padding_id)
    causal = np.arange(t)[None, None, :] <= np.arange(t)[None, :, None]
    out = same & valid & causal
    return out[0] if segments.ndim == 1 else out
```

O NumPy primeiro numera trechos contíguos e, em seguida, permite atenção apenas dentro de um mesmo trecho e somente de forma causal. `position_ids` reinicia em cada limite.

#### 2. A mesma matemática com operações explícitas em PyTorch

```python
def torch_segment_position_ids(segment_ids: torch.Tensor, *, padding_id: int = -1) -> torch.Tensor:
    if segment_ids.ndim not in (1, 2):
        raise ValueError("segment_ids must be [T] or [B,T]")
    batch = segment_ids.unsqueeze(0) if segment_ids.ndim == 1 else segment_ids
    positions = torch.zeros_like(batch, dtype=torch.long)
    for col in range(1, batch.shape[-1]):
        continues = (batch[:, col] != padding_id) & (batch[:, col] == batch[:, col - 1])
        positions[:, col] = torch.where(continues, positions[:, col - 1] + 1, 0)
    return positions[0] if segment_ids.ndim == 1 else positions

def torch_block_causal_mask(segment_ids: torch.Tensor, *, padding_id: int = -1) -> torch.Tensor:
    if segment_ids.ndim not in (1, 2):
        raise ValueError("segment_ids must be [T] or [B,T]")
    batch = segment_ids.unsqueeze(0) if segment_ids.ndim == 1 else segment_ids
    t = batch.shape[-1]
    boundaries = torch.ones_like(batch, dtype=torch.bool)
    if t > 1:
        boundaries[:, 1:] = batch[:, 1:] != batch[:, :-1]
    run_ids = boundaries.to(torch.long).cumsum(dim=-1)
    same = run_ids[:, :, None] == run_ids[:, None, :]
    valid = (batch[:, :, None] != padding_id) & (batch[:, None, :] != padding_id)
    idx = torch.arange(t, device=batch.device)
    causal = idx[None, None, :] <= idx[None, :, None]
    out = same & valid & causal
    return out[0] if segment_ids.ndim == 1 else out
```

O PyTorch constrói os mesmos `run_ids`, a mesma máscara e as mesmas posições no dispositivo do tensor. Trechos contíguos — e não apenas os rótulos numéricos — são importantes, pois um rótulo de segmento pode reaparecer mais adiante.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Limite | mudança no `segment_id` adjacente | mesmo teste booleano |
| Posições | laço sobre T | laço sobre posições no dispositivo de entrada |
| Isolamento | `same_run & causal & valid` | mesma máscara booleana |
| Preenchimento | o segmento `-1` é proibido | mesmo contrato |
| Regressão | A muda; B permanece igual | SDPA verifica os logits/saída de B |

**Verificação executável de paridade e casos extremos**

```python
segments_np = np.array([0,0,0,1,1,1,-1]); np_pos = numpy_segment_position_ids(segments_np); np_mask = numpy_block_causal_mask(segments_np)
t_segments = torch.tensor(segments_np); t_pos = torch_segment_position_ids(t_segments); t_mask = torch_block_causal_mask(t_segments)
np.testing.assert_array_equal(np_pos, t_pos.numpy()); np.testing.assert_array_equal(np_mask, t_mask.numpy())
rng = np.random.default_rng(21); x = torch.tensor(rng.standard_normal((1,1,7,4)), dtype=torch.float64); mask = t_mask[None,None]
out_a = torch.nn.functional.scaled_dot_product_attention(x, x, x, attn_mask=mask)
x_changed = x.clone(); x_changed[..., :3, :] += 1000
out_b = torch.nn.functional.scaled_dot_product_attention(x_changed, x_changed, x_changed, attn_mask=mask)
torch.testing.assert_close(out_a[..., 3:6, :], out_b[..., 3:6, :], rtol=0, atol=0)
repeated = np.array([0,0,1,1,0,0])
np.testing.assert_array_equal(numpy_segment_position_ids(repeated), [0,1,0,1,0,1])
repeat_mask = numpy_block_causal_mask(repeated)
assert not repeat_mask[4,0] and repeat_mask[5,4]
print("B21 packed isolation: PASS")
```

Arquivo executável completo: `m13_sft_bridges.py`

## 7. Contabilidade de computação e hiperparâmetros

O SFT é barato em comparação com o pré-treinamento, mas chamar algo de “barato” exige declarar o cenário.

Considere um modelo com 8,03 bilhões de parâmetros, 200.000 exemplos, média de 1.200 tokens por exemplo e três épocas. Uma época contém

$$
D_{\text{epoch}}=2.4\cdot10^8\ \text{tokens}.
$$

Usando a aproximação de treinamento do Módulo 9,

$$
C_{\text{SFT}}\approx6ND_{\text{epoch}}\cdot3
=3.46896\cdot10^{19}\ \text{FLOP}.
$$

Aqui, $D$ conta todos os tokens processados, inclusive o prompt. A supervisão apenas sobre as respostas do assistente não elimina o processamento desse prompt na passagem direta; portanto, seria incorreto multiplicar a computação por 21/56. A regra $6ND$ aproxima o trabalho de passagem direta e retropropagação de um modelo denso; não é um limite inferior rigoroso e muda quando os parâmetros são congelados. A utilização de FLOPs do modelo (MFU) compara o trabalho útil do modelo com o pico de FLOP/s. Os 40% assumidos são uma entrada deste cenário, não uma eficiência medida.

O cenário de comparação para pré-treinamento usa 15 trilhões de tokens e, por isso, custa $7.227\cdot10^{23}$ FLOP para a mesma quantidade de parâmetros. A razão é aproximadamente 20.833. Trata-se da razão entre duas cargas de trabalho declaradas, não de uma propriedade geral do SFT.

Com pico de 990 TFLOP/s e utilização de FLOPs do modelo assumida em 40%, a estimativa aritmética de tempo de parede é

$$
24.33\ \text{horas}.
$$

![VIZ m13/05 — computação e memória](assets/modern-llms/en/module-13/m13_05_cost_memory.png)
*Ordens de grandeza para os cenários de pré-treinamento, SFT e uma passagem s1, junto com a memória dos estados dos parâmetros para ajuste fino completo e LoRA.*

A estimativa é útil porque muda a estratégia experimental. Se a execução de adaptação for acessível, ablações de dados, verificações do template e avaliações comportamentais em dados reservados merecem mais atenção que uma única execução monolítica.

Faixas iniciais razoáveis não são valores padrão universais:

| Quantidade | Faixa inicial de busca |
|---|---|
| Épocas | 1–3, com monitoramento em dados reservados e comportamental |
| Taxa de aprendizado para ajuste completo | aproximadamente $5\times10^{-6}$ a $2\times10^{-5}$ |
| Taxa de aprendizado para LoRA | frequentemente $10^{-4}$ a $3\times10^{-4}$ |
| Posto do LoRA | 8–64, dependendo da adaptação |
| Lote efetivo | ajuste em tokens, não apenas em exemplos |
| Comprimento máximo | corresponda à distribuição-alvo |
| Cronograma | uma redução suave com aquecimento curto é comum |
| Corte de gradiente | uma proteção, não um substituto para o diagnóstico |

A perda de treinamento é apenas um dos sinais. Uma execução útil também acompanha a validação específica por habilidade, a validade do formato, regressões na capacidade geral e a inspeção humana das saídas geradas.

## 8. Organização dos dados de SFT por capacidade

![VIZ m13/06 — mapa dos dados](assets/modern-llms/en/module-13/m13_06_data_map.svg)
*Dados organizados por função: seguimento geral de instruções, demonstrações de raciocínio, trajetórias de uso de ferramentas e adaptação de domínio ou estilo.*

O nome de um conjunto de dados não é uma estratégia de treinamento. Uma mistura de produção costuma combinar várias categorias funcionais.

### Seguimento geral de instruções

Esta categoria inclui dados conversacionais e multitarefa, como OpenAssistant, UltraChat, conjuntos derivados de WildChat, tarefas derivadas de FLAN, código, matemática, exemplos multilíngues e demonstrações de segurança ou de não conformidade.

A **mistura de SFT Tülu 3** é uma referência aberta útil porque documenta uma mistura declarada em seu cartão como contendo 939.344 exemplos, os subconjuntos que a compõem e ressalvas de licenciamento. Seu valor não está em 939.344 ser um número mágico, mas em sua composição poder ser inspecionada.

A mistura também ilustra por que um cartão e um arquivo são evidências diferentes. Na data da verificação, o cartão do Tülu 3 declara 939.344 amostras, enquanto o visualizador conta 939.343 linhas. Uma reprodução deve fixar uma revisão e contar os registros carregados. A licença da coleção não substitui as licenças dos componentes; o cartão sinaliza explicitamente as partes não comerciais. Usamos esse caso como exemplo de mistura documentada, não como dados incorporados aos exercícios deste módulo.

### Demonstrações de raciocínio

Esses exemplos associam um problema a uma solução mais longa e a uma resposta final. A DeepSeek informa que sua etapa de destilação do R1 usou cerca de 800.000 exemplos selecionados — aproximadamente 600.000 relacionados a raciocínio e 200.000 amostras sem relação com raciocínio. Os checkpoints destilados foram disponibilizados, mas essas 800.000 amostras não devem ser descritas como um conjunto de dados aberto, a menos que uma publicação separada as disponibilize.

Conjuntos abertos de raciocínio, como AM-DeepSeek-R1-Distilled-1.4M, oferecem outra possibilidade, mas exigem as mesmas verificações que qualquer corpus sintético: contaminação de benchmarks, artefatos do professor, qualidade do verificador e padrões duplicados de solução.

### Trajetórias de uso de ferramentas

Os dados de ferramentas incluem definições de funções, solicitações do usuário, chamadas, resultados das ferramentas e, possivelmente, várias etapas dependentes. xLAM-function-calling-60k fornece 60.000 exemplos de turno único. ToolACE cria conversas sintéticas sobre um grande conjunto de APIs e aplica verificação baseada em regras e em modelos. O treinamento de agentes com vários turnos precisa de trajetórias em que cada ação dependa da observação devolvida pelo ambiente.

### Adaptação de domínio e estilo

Um conjunto pequeno de dados especializados pode valer mais que uma mistura genérica muito maior quando o comportamento-alvo é restrito: convenções de redação jurídica, uma política de suporte ao cliente, uma ontologia de produto ou um estilo específico de resposta. A pergunta principal é se as demonstrações cobrem as decisões que o modelo precisa tomar, não se a contagem de linhas se parece com a de outro projeto.

## 9. Como interpretar LIMA corretamente

Divida os dados por família de origem antes de produzir dados derivados. Se um professor reformular um problema cinco vezes, uma divisão aleatória por linha pode colocar quatro versões no treinamento e a quinta na validação. As frases diferem, mas a tarefa subjacente já foi exposta. Mantenha um problema original, suas revisões e todas as respostas sintéticas no mesmo subconjunto. O mesmo raciocínio vale para documentos relacionados, conversas de um único usuário ou testes de um mesmo projeto de software.

O LIMA ajustou um modelo LLaMA de 65 bilhões de parâmetros usando apenas 1.000 pares selecionados de prompt e resposta, sem aprendizado por reforço nem modelagem de preferências. O modelo aprendeu um comportamento sólido de seguimento de instruções e foi competitivo com sistemas contemporâneos muito mais caros em um estudo humano controlado.

A **Hipótese do Alinhamento Superficial** do artigo propõe que o pré-treinamento aprende a maior parte do conhecimento e das capacidades, enquanto uma quantidade relativamente pequena de dados de alinhamento ensina ao modelo qual subdistribuição de comportamento deve expor.

O resultado é importante, mas é fácil generalizá-lo em excesso. O LIMA não prova que todo modelo, idioma, requisito de segurança, protocolo de ferramentas e domínio profissional possa ser coberto com 1.000 exemplos. O resultado depende de um modelo-base grande, demonstrações escolhidas com cuidado e do contexto da avaliação.

Uma lição duradoura é que demonstrações são rótulos multidimensionais. Elas especificam:

- correção;
- relevância;
- estrutura;
- tom;
- nível de detalhe;
- tratamento da incerteza;
- comportamento de recusa;
- comportamento de encerramento.

Exemplos ruins empurram todas essas dimensões na direção errada. Portanto, a limpeza dos dados deve incluir verificações executáveis sempre que possível, deduplicação semântica, buscas por contaminação de benchmarks, análise de comprimento e dificuldade, diagnóstico do estilo do professor e revisão humana estratificada.

O objetivo não é maximizar o tamanho do conjunto de dados. É fazer com que a distribuição empírica do comportamento corresponda ao contrato pretendido para o modelo.

## 10. Dados sintéticos como sistema de busca e filtragem

A geração sintética se torna muito mais confiável quando é tratada como busca de candidatos, em vez de rotulagem automática.

Self-Instruct expande uma coleção inicial. Evol-Instruct modifica exemplos para aumentar a dificuldade. Magpie solicita a um modelo alinhado apenas o lado esquerdo do template de turno do usuário e deixa que o modelo sintetize tanto a solicitação quanto a resposta.

Um pipeline robusto registra mais do que o texto final:

1. origem da tarefa e histórico de transformações;
2. modelo professor e versão exata;
3. parâmetros de amostragem;
4. conjunto de candidatos;
5. decisões do verificador;
6. resultados de deduplicação e análise de contaminação;
7. motivo para manter a amostra.

Em tarefas verificáveis, a estratégia best-of-$N$ torna explícita a relação entre custo e benefício. Suponha que um candidato passe com probabilidade $p_{\mathrm{pass}}=0.3$ e que os candidatos sejam independentes. A probabilidade de pelo menos um entre $N$ candidatos passar é

$$
1-(1-p_{\mathrm{pass}})^N.
$$

| $N$ | Probabilidade de pelo menos um passar | Rendimento esperado por geração se no máximo uma amostra for mantida |
|---:|---:|---:|
| 1 | 0.3000 | 0.3000 |
| 4 | 0.7599 | 0.1900 |
| 8 | 0.9424 | 0.1178 |
| 16 | 0.9967 | 0.0623 |

A cobertura satura enquanto o custo de geração continua crescendo. A dependência pode alterar a cobertura em qualquer direção; apenas as correlações pareadas não a determinam. Se os candidatos repetem a mesma falha, tentativas adicionais podem ampliar pouco a cobertura. Melhorar o prompt da tarefa, escolher um professor melhor ou inserir um verificador intermediário pode valer mais do que aumentar $N$.

Agora considere um **cenário separado de qualidade do verificador**. Seja $p_{\mathrm{correct}}$ a probabilidade de um candidato estar realmente correto, $s$ a fração de candidatos corretos aceitos e $f$ a fração de candidatos incorretos aceitos. A taxa de aprovação e a precisão são

$$
p_{\mathrm{pass}}=p_{\mathrm{correct}}s+(1-p_{\mathrm{correct}})f,
\qquad
P(\mathrm{correct}\mid\mathrm{pass})=
\frac{p_{\mathrm{correct}}s}{p_{\mathrm{pass}}}.
$$

Com $p_{\mathrm{correct}}=0.3$, $s=0.9$ e $f=0.1$, a massa aceita é $0.27+0.07=0.34$. Sua precisão é $0.27/0.34\approx79.4\%$: aproximadamente um em cada cinco candidatos aceitos está errado. Neste cenário, $p_{\mathrm{pass}}=0.34$, enquanto a tabela de cobertura supôs 0.3. Mais candidatos não fazem um filtro imperfeito certificar a correção.

A última coluna da tabela mede os exemplos retidos por geração quando no máximo uma resposta é mantida. Ela divide a cobertura pelas $N$ gerações pagas; não estima a correção da resposta selecionada.

Depois da seleção, vem uma operação diferente. O verificador decide qual resposta entra no conjunto de dados; então o aluno vê uma demonstração e aprende a prever seus tokens-alvo. Nesta receita de SFT, a pontuação não é uma recompensa separada na atualização dos parâmetros — ela já influenciou os dados retidos. Portanto, uma aceitação falsa vira mais do que um erro de filtragem: vira um comportamento que pedimos ao aluno para imitar.

**Segunda análise: correlação pareada não determina cobertura**

Considere três candidatos e atribua à contagem de sucessos $K$ as probabilidades $P(K=0,1,2,3)=(0.1,0.5,0.2,0.2)$. Condicionalmente a $K$, escolha posições bem-sucedidas de forma uniforme. Cada candidato tem então probabilidade de sucesso $E[K]/3=0.5$. Cada par tem probabilidade conjunta de sucesso $E[K(K-1)]/6=4/15>1/4$, portanto as correlações pareadas são positivas. Ainda assim, a cobertura é 0.9, **acima** do valor independente $1-0.5^3=0.875$. A distribuição conjunta completa importa. No outro extremo, resultados perfeitamente idênticos mantêm a cobertura inalterada à medida que candidatos são adicionados. O notebook verifica os dois casos.

> **Conexão com sistemas de RL.** Amostragem de candidatos, filtragem verificável e saídas selecionadas/rejeitadas reaparecem na otimização de preferências e no RLVR. O curso *RL para LLMs* desenvolve esses pipelines em detalhe.

## 11. Demonstrações de raciocínio e o cenário de computação do s1

Um conjunto de dados de raciocínio supervisiona uma sequência de etapas intermediárias, em vez de apenas a resposta final. O aluno pode aprender padrões úteis de decomposição, comportamento de verificação e estrutura de saída — mas também herda os erros, a verbosidade e os artefatos estilísticos do professor.

O relatório DeepSeek-R1 fornece uma referência empírica clara. Os autores ajustaram modelos menores Qwen e Llama usando cerca de 800.000 exemplos selecionados. Sob o protocolo de avaliação deles, o DeepSeek-R1-Distill-Qwen-7B obteve 55,5% de pass@1 no AIME 2024. O modelo de 32B obteve 72,6% no AIME 2024 e 94,3% no MATH-500. Esses são resultados de benchmark relatados pelos autores, não garantias independentes da arquitetura.

O projeto **s1** explorou a eficiência dos dados. Selecionou 1.000 perguntas e rastros de raciocínio, ajustou o Qwen2.5-32B-Instruct por cinco épocas e relatou 26 minutos de treinamento em 16 GPUs H100. Separadamente, o artigo introduziu uma intervenção durante a inferência, chamada **budget forcing**: quando o modelo tenta encerrar o raciocínio, acrescentar `Wait` pode prolongar a trajetória. No experimento relatado, a precisão no AIME 2024 subiu de 50% para 57%.

Essa intervenção não atualiza os pesos do modelo treinado. Ela altera as condições e o orçamento da geração em andamento. Aprender com demonstrações de raciocínio e prolongar o raciocínio durante a implantação são, portanto, efeitos distintos.

O cálculo de computação do módulo responde a uma pergunta mais restrita. Para 1.000 rastros com média de 9.000 tokens, uma passagem contém nove milhões de tokens:

$$
C\approx6\cdot32\cdot10^9\cdot9\cdot10^6
=1.728\cdot10^{18}\ \text{FLOP}.
$$

Com oito aceleradores de 990 TFLOP/s e MFU assumida de 40%, isso equivale a 9,09 minutos.

![VIZ m13/07 — transferência de raciocínio](assets/modern-llms/en/module-13/m13_07_reasoning_sft.svg)
*Transferência de raciocínio de um professor para um aluno, com resultados do DeepSeek-R1-Distill relatados pelos autores e uma estimativa aritmética separada de uma passagem para o cenário do módulo, semelhante ao s1.*

O valor de 9,09 minutos não reproduz o s1. Ele representa uma época sob as hipóteses de vazão declaradas. A execução original usou cinco épocas, 16 dispositivos, FSDP e sua própria implementação. Comparar os números sem igualar as épocas e a utilização efetivamente alcançada seria enganoso.

Rastros longos de raciocínio também alteram o perfil do sistema:

- a memória de ativações aumenta;
- a variância de comprimento afeta o empacotamento;
- etapas intermediárias incorretas viram alvos de supervisão;
- vazamento de benchmarks fica mais fácil;
- o limite entre justificativa visível ao usuário e estado privado do modelo precisa ser especificado explicitamente.

O SFT pode transferir padrões de raciocínio com eficiência. Não certifica que o processo transferido seja fiel, mínimo ou robusto.

## 12. Ensinando um modelo a usar ferramentas

O uso de funções é um problema de política expresso em texto estruturado. O modelo precisa decidir se uma ferramenta é necessária, escolher uma entre as disponíveis no esquema, preencher os argumentos, interpretar a observação retornada e decidir o que fazer em seguida.

Uma trajetória de treinamento contém, portanto, dois tipos distintos de conteúdo legível por máquina:

- uma **ação do assistente**, como uma chamada de ferramenta, que normalmente recebe supervisão;
- uma **observação da ferramenta**, gerada pelo ambiente externo, que normalmente é incluída como contexto, mas mascarada na perda do modelo de linguagem.

Nesta receita, as observações das ferramentas fornecem evidências para a próxima ação do assistente. Mascará-las expressa esse objetivo; outros esquemas de treinamento podem modelar as observações deliberadamente, desde que a execução forneça o resultado real durante a inferência.

Esta é a distinção da Seção 5 aplicada a um novo contexto. Uma observação mascarada na perda continua visível como evidência para a próxima resposta. A máscara separa o que o assistente deve produzir daquilo que deve receber e usar; ela não remove este último da computação.

Um currículo útil cobre pelo menos cinco decisões:

1. se deve chamar alguma ferramenta;
2. qual ferramenta é pertinente;
3. como satisfazer o esquema exatamente;
4. como lidar com dados ausentes ou falhas de execução;
5. se deve fazer outra chamada ou devolver uma resposta final.

xLAM-function-calling-60k é um grande recurso inicial de turno único. ToolACE usa um amplo conjunto de APIs e verificação dupla. Conjuntos de dados com vários turnos acrescentam dependências com estado e recuperação de erros. A avaliação deve separar sintaxe, executabilidade, detecção de pertinência, chamadas paralelas e conclusão da tarefa, em vez de condensar tudo em uma única pontuação.

![VIZ m13/08 — SFT para uso de ferramentas](assets/modern-llms/en/module-13/m13_08_tool_sft.svg)
*Uma trajetória de uso de ferramentas separa a ação supervisionada do assistente da observação do ambiente e prossegue até que o modelo possa responder ou precise pedir esclarecimentos.*

O Berkeley Function-Calling Leaderboard evoluiu de testes de sintaxe com uma única chamada para cenários com vários turnos e agentes no BFCL V4. Essa evolução serve de alerta: um modelo pode formatar corretamente uma chamada JSON e ainda assim falhar no uso de ferramentas como problema de decisão sequencial.

## 13. Código de nível um: rótulos e compartimentos rastreáveis

As pontes B20 e B21 isolaram a seleção de rótulos e a atenção independente. As primitivas a seguir conectam essas operações à preparação dos dados: mensagens serializadas fornecem os IDs-alvo, e compartimentos rastreáveis preservam as associações necessárias para construir os limites dos segmentos. Uma função auxiliar final conta os adaptadores cuja construção examinaremos na Seção 16.

```python
import numpy as np

IGNORE_INDEX = -100

def build_sft_example(messages, special_ids):
    """Build input_ids and labels; supervise assistant content and EOT."""
    role_id = {
        "system": special_ids["role_system"],
        "user": special_ids["role_user"],
        "assistant": special_ids["role_assistant"],
        "tool": special_ids["role_tool"],
    }
    input_ids = [special_ids["bos"]]
    labels = [IGNORE_INDEX]

    for message in messages:
        header = [
            special_ids["start_header"],
            role_id[message["role"]],
            special_ids["end_header"],
            special_ids["newline"],
        ]
        body = [*message["token_ids"], special_ids["eot"]]

        input_ids.extend(header + body)
        labels.extend([IGNORE_INDEX] * len(header))
        labels.extend(
            body
            if message["role"] == "assistant"
            else [IGNORE_INDEX] * len(body)
        )

    return np.asarray(input_ids), np.asarray(labels)

def first_fit_decreasing(lengths, max_length=2048):
    """Keep original example indices in every First-Fit Decreasing bin."""
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
        raise ValueError("max_length must be a positive integer")
    if any(not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)) for n in lengths):
        raise ValueError("lengths must be integers")
    bins = []
    for index in sorted(range(len(lengths)), key=lambda i: (-lengths[i], i)):
        length = lengths[index]
        if length <= 0 or length > max_length:
            raise ValueError("invalid sequence length")

        for bucket in bins:
            if bucket["used"] + length <= max_length:
                bucket["indices"].append(index)
                bucket["used"] += length
                break
        else:
            bins.append({"indices": [index], "used": length})

    return bins

def lora_params(d=4096, d_kv=1024, layers=32, rank=16):
    """Count q/k/v/o LoRA parameters for a GQA transformer."""
    per_layer = rank * (
        (d + d) + (d + d_kv) + (d + d_kv) + (d + d)
    )
    return per_layer * layers

```

Os rótulos contêm IDs reais dos tokens-alvo. Uma máscara booleana de “treinar aqui” não basta para a perda causal de um modelo de linguagem. A função de empacotamento preserva os índices originais para que o pipeline posterior possa construir limites de segmentos e identificar a origem de uma amostra que falhou.

## 15. Canais de destilação

As seções sobre dados sintéticos e raciocínio já usaram um professor para fornecer exemplos. Agora podemos perguntar quanto de suas decisões chega ao aluno. “Destilação” pode significar vários sinais de supervisão diferentes: uma resposta realizada ou a distribuição de probabilidades da qual uma resposta poderia ser extraída.

### Alvos rígidos

O professor gera uma resposta, e o aluno é treinado com essa resposta usando entropia cruzada comum. Isso funciona por meio de uma API e não exige os logits do professor. Também é uma forma com perda de informação: o aluno vê um caminho amostrado, não a incerteza do professor sobre as alternativas.

Do ponto de vista mecânico, este continua sendo o objetivo de SFT desenvolvido anteriormente. O professor muda a origem das demonstrações, não a maneira como seus tokens são previstos. Não é necessário transferir ao aluno os pesos ou gradientes do professor.

A destilação com alvos rígidos se beneficia da diversidade de candidatos, da verificação executável e de metadados cuidadosos. Uma resposta bem elaborada por um modelo poderoso não é automaticamente um rótulo confiável.

### Alvos suaves

A **destilação clássica com alvos suaves** pede que o aluno corresponda a uma distribuição suavizada do professor. A supervisão agora contém mais do que o token que acabou selecionado: para determinado prefixo, ela descreve as preferências do professor entre as continuações disponíveis. Alternativas que desapareceriam em uma única resposta amostrada continuam visíveis. A comparação precisa envolver os mesmos eventos de token no mesmo histórico, não duas continuações cujos prefixos já divergiram.

Um objetivo combina esse sinal distributivo com os alvos demonstrados comuns:

$$
L=(1-\lambda)L_{\text{CE}}
+\lambda T^2\,\mathrm{KL}
\left(p_{\text{teacher}}^{(T)}\Vert p_{\text{student}}^{(T)}\right).
$$

A temperatura $T>0$ divide os logits antes do softmax, e $\lambda\in[0,1]$ define o peso da destilação. O termo de entropia cruzada comum ainda usa o token selecionado da demonstração como rótulo rígido e avalia o aluno na temperatura um. O termo suave usa a mesma temperatura para professor e aluno. Sem rótulos rígidos, o peso da destilação pode ser definido como um, mantendo apenas o termo suave. O professor permanece fixo durante toda esta atualização; estamos treinando o aluno, sem deslocar as duas distribuições uma em direção à outra.

A direção da KL é do professor para o aluno: ela penaliza o aluno por atribuir pouca probabilidade a eventos sustentados pelo professor. Para distribuições discretas, $\mathrm{KL}(p\Vert q)=\sum_i p_i\log(p_i/q_i)$ sobre eventos compartilhados, neste caso tokens. Um $p_i$ igual a zero contribui zero; um $p_i$ positivo com $q_i$ igual a zero produz divergência infinita. Distribuições correspondentes dão divergência zero, e inverter os argumentos geralmente muda o valor.

Para relacionar isso ao aprendizado supervisionado conhecido, escrevemos a distribuição do professor como $p$ e a do aluno como $q$, e expandimos o logaritmo:

$$
\mathrm{KL}(p\Vert q)
=-\sum_i p_i\log q_i+\sum_i p_i\log p_i.
$$

O segundo termo é constante em relação aos parâmetros do aluno. Portanto, sua atualização segue uma entropia cruzada na qual o professor atribui os pesos dos alvos. Um rótulo rígido concentra toda a massa-alvo em um token; um rótulo suave distribui essa massa entre alternativas. A incerteza do professor não certifica a correção, mas é uma informação adicional que uma única resposta realizada não preserva.

**Por que elevar a temperatura ao quadrado.** Multiplicar por $T^2$ compensa uma mudança na escala do gradiente causada pela suavização; isso não torna todas as temperaturas equivalentes. Podemos ver de onde vem o quadrado examinando uma posição supervisionada. Seja $v_i$ o logit fixo do professor, $z_i$ o logit do aluno e $V$ o tamanho do vocabulário compartilhado:

$$
p_i^{(T)}=\frac{e^{v_i/T}}{\sum_j e^{v_j/T}},
\qquad
q_i^{(T)}=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
$$

Derivar a entropia cruzada suave produz duas contribuições. O normalizador logarítmico fornece a probabilidade do aluno; o termo linear nos logits fornece a probabilidade-alvo. A diferença resulta em

$$
\frac{\partial}{\partial z_i}
\mathrm{KL}\bigl(p^{(T)}\Vert q^{(T)}\bigr)
=\frac{q_i^{(T)}-p_i^{(T)}}{T}.
$$

Essa identidade é exata para um professor fixo e qualquer temperatura positiva. Um fator inverso de temperatura aparece explicitamente: a entrada do softmax é o logit dividido pela temperatura. Há também um efeito dentro do numerador. Em temperaturas suficientemente altas, ambas as distribuições se aproximam da uniforme, e suas diferenças também diminuem.

O próximo passo é uma aproximação, portanto sua condição importa. Centralize cada vetor de logits separadamente: $\tilde z_i=z_i-\bar z$ e $\tilde v_i=v_i-\bar v$. Subtrair uma constante comum não muda o softmax. Quando a temperatura é alta em relação à dispersão dos logits centralizados, usamos $e^{\tilde z_i/T}\approx1+\tilde z_i/T$, e o mesmo para o professor. Os termos de primeira ordem somam zero, resultando em

$$
q_i^{(T)}\approx\frac1V+\frac{\tilde z_i}{VT},
\qquad
p_i^{(T)}\approx\frac1V+\frac{\tilde v_i}{VT}.
$$

A diferença entre as probabilidades fornece agora o segundo fator inverso de temperatura. Substituindo-o no gradiente exato, obtemos

$$
\frac{\partial\mathrm{KL}}{\partial z_i}
\approx\frac{\tilde z_i-\tilde v_i}{VT^2},
\qquad
\frac{\partial(T^2\mathrm{KL})}{\partial z_i}
\approx\frac{\tilde z_i-\tilde v_i}{V}.
$$

Os dois fatores têm origens diferentes: a derivação através dos logits escalados e o achatamento das próprias diferenças de probabilidade. Elevar a temperatura ao quadrado na perda remove essa atenuação dominante, de modo que mudar a temperatura não enfraquece o termo suave apenas por alterar sua escala. As aproximações finais exigem o regime de temperatura alta; a identidade anterior para o gradiente não exige. Em temperaturas moderadas, o tratamento relativo das alternativas realmente muda, e $T$ e $\lambda$ continuam sendo escolhas experimentais. Esse é o raciocínio por trás da convenção de escala na [formulação de destilação de Hinton, Vinyals e Dean](https://arxiv.org/abs/1503.02531).

O objetivo exige probabilidades do professor, disponíveis diretamente ou por meio dos logits. A incompatibilidade entre tokenizadores complica o objetivo, pois os dois modelos podem não definir probabilidades sobre os mesmos eventos de token. Pesos abertos, por si só, não alinham esses eventos, os históricos de entrada nem os limites de contexto. Na destilação comum token a token, primeiro estabeleça um histórico comum e saídas comparáveis; em seguida, reduza as perdas sobre as posições supervisionadas selecionadas.

> **Para estudar mais.** Entropia cruzada, divergência KL, temperatura e o conteúdo informacional de uma distribuição completa são abordados em profundidade em *Teoria da Informação para ML*.

### Vários professores

Um pipeline pode direcionar domínios a professores especializados, amostrar vários professores e selecionar com um verificador, ou combinar distribuições quando há logits compatíveis. Vários professores ampliam a cobertura, mas também introduzem inconsistências de estilo, política, licenciamento e calibração.

A decisão de engenharia começa pelo sinal realmente acessível. Uma API que retorna apenas texto permite alvos rígidos. Probabilidades completas ou logits do professor podem permitir alvos suaves sobre eventos compatíveis; uma lista truncada de top-logprobs não fornece, por si só, a distribuição completa do vocabulário. Em uma tarefa verificável, muitas vezes um verificador robusto traz mais benefício do que um professor adicional.

## 16. LoRA e uma contagem concreta de parâmetros

Até aqui, escolhemos a supervisão: tokens demonstrados ou a distribuição de um professor. Agora mantemos esse objetivo e mudamos outra decisão: **quais parâmetros poderão ser atualizados?** As mesmas demonstrações podem servir para o ajuste fino completo ou para um adaptador. A origem do sinal de aprendizado e a parametrização da atualização são escolhas separadas.

O ajuste fino com eficiência de parâmetros (PEFT) atualiza um conjunto restrito de parâmetros. Para deixar o cálculo de memória inequívoco, alocamos 16 bytes por parâmetro treinável: 2 para seu peso bf16, 2 para seu gradiente, 4 para uma cópia-mestre fp32 e 4 para cada um dos dois momentos do Adam. Implementações podem armazenar esses objetos de outras maneiras. O peso do adaptador já está incluído nesses 16 bytes.

O ajuste fino completo armazena pesos treináveis, gradientes e estado do otimizador para cada parâmetro atualizado. Pela contabilidade do módulo, de 16 bytes por parâmetro, um modelo de 8,03 bilhões de parâmetros exige

$$
119.656\ \text{GiB}
$$

apenas para o estado de treinamento relacionado aos parâmetros.

Em vez de reaprender cada coordenada dessa grande transformação, poderíamos mantê-la e aprender uma correção comparativamente pequena? A **Adaptação de Baixa Ordem (LoRA)** congela a matriz-base $W$ e aprende

$$
\Delta W=\frac{\alpha}{r}BA,
$$

com $A\in\mathbb R^{r\times d_{in}}$ e $B\in\mathbb R^{d_{out}\times r}$. A escala escolhida $\alpha$ controla a atualização pelo multiplicador $\alpha/r$.

Interprete a fatoração como uma computação direta. Estas formas de matriz usam uma entrada-coluna $h\in\mathbb R^{d_{in}}$; uma convenção com lotes em linhas expressa a mesma operação com pesos transpostos. A camada produz

$$
y=(W+\Delta W)h
=Wh+\frac{\alpha}{r}B(Ah).
$$

O primeiro ramo continua aplicando toda a transformação pré-treinada. O segundo forma um pequeno conjunto de combinações aprendidas das características de entrada e, em seguida, mapeia esses coeficientes para uma correção de saída. Os dois fatores são aprendidos. Seu espaço intermediário estreito não precisa ser uma decomposição calculada previamente a partir da matriz-base.

É daí que vem a eficiência de parâmetros. Em vez de armazenar cada elemento de uma grande correção de maneira independente, nós a descrevemos por meio de dois fatores menores. Para uma matriz-alvo, o adaptador usa $r(d_{in}+d_{out})$ parâmetros: um fator conecta a entrada ao espaço estreito; o outro conecta esse espaço à saída.

O posto $r$ limita o posto da atualização $BA$, não o da matriz completa $W+BA$. A escala fixa não altera essa distinção. Portanto, LoRA não substitui a matriz pré-treinada por uma aproximação de baixa ordem. A transformação original continua disponível; a restrição recai sobre a maneira de adaptá-la.

Por que uma correção restrita poderia bastar? A hipótese de trabalho é que algumas adaptações úteis têm uma estrutura mais compacta que os pesos que modificam. O [artigo original do LoRA](https://arxiv.org/abs/2106.09685) motiva essa ideia por meio da baixa ordem intrínseca e a investiga empiricamente. A fatoração não prova que toda nova tarefa admita uma boa atualização de baixa ordem. Aumentar o posto ou adaptar mais projeções amplia as mudanças possíveis a um custo maior.

**Como uma atualização nula começa a aprender.** Idealmente, o adaptador deve deixar o modelo pré-treinado inalterado antes da primeira etapa de otimização. Uma inicialização comum torna o primeiro fator aleatório e o segundo igual a zero. O produto é nulo, mas sua sensibilidade em relação ao segundo fator não precisa ser nula: o primeiro fator já formou características intermediárias que o segundo poderá aprender a usar.

As derivadas deixam explícita essa distinção. Seja $\ell$ a perda final do exemplo e $g=\partial\ell/\partial y$ o gradiente que chega à saída da camada. Para uma aplicação do adaptador linear mostrado acima, sem operações adicionais em seu ramo,

$$
\nabla_B\ell=\frac{\alpha}{r}\,g(Ah)^\top,
\qquad
\nabla_A\ell=\frac{\alpha}{r}\,B^\top g h^\top.
$$

Quando várias posições compartilham essas matrizes, suas contribuições de gradiente são somadas. Com o segundo fator igual a zero, inicialmente o primeiro recebe gradiente zero por meio desse ramo. Ainda assim, o segundo pode receber um gradiente não nulo das características intermediárias e do erro de saída. Depois que ele se move, o primeiro também pode começar a receber um sinal. Isso não promete um gradiente não nulo para cada exemplo individual; explica por que uma correção inicialmente nula não precisa congelar o ramo inteiro. Se os dois fatores começarem em zero, ambas as derivadas exibidas serão nulas: cada fator fica sem um parceiro não nulo que lhe permita começar a aprender.

Congelar a matriz-base é uma operação diferente. Não atualizamos seus pesos nem mantemos momentos do Adam para eles, mas seu efeito sobre a entrada continua fazendo parte da rede. Quando essa entrada depende de um adaptador treinável anterior, a retropropagação ainda precisa determinar como uma mudança na entrada afetaria a perda. **Não calcular gradiente para atualizar um peso é diferente de não calcular gradiente através da entrada.** Portanto, a redução de parâmetros treináveis não se traduz diretamente na mesma redução de FLOPs.

Agora aplicamos a contagem ao cenário GQA existente de 32 camadas, com $d=4096$, $d_{kv}=1024$, posto 16 e adaptadores em q/k/v/o. Q e O mapeiam entre dois espaços de largura 4096, então cada adaptador tem 131.072 parâmetros. K e V mapeiam da largura 4096 para 1024, resultando em 81.920 parâmetros por adaptador. Uma camada contribui

$$
n_{\mathrm{layer}}
=2\cdot16(4096+4096)+2\cdot16(4096+1024)
=425\,984.
$$

Multiplicando pelas 32 camadas, obtemos

$$
13,631,488\ \text{parâmetros},
$$

ou 0,1698% dos 8,03 bilhões de parâmetros da base. Com 16 bytes de estado de treinamento por parâmetro do adaptador, isso equivale a 208 MiB. Dividir a estimativa do estado completo pela estimativa do estado do adaptador resulta em aproximadamente 589.

Essa razão é deliberadamente restrita: compara o estado relacionado aos parâmetros segundo uma convenção contábil. Não significa uma redução de 589 vezes na memória total da GPU. O LoRA comum ainda armazena a base congelada, cuja carga de pesos deve ser somada aos 208 MiB. O estado de atualização do modelo-base desaparece; os pesos dele, não.

QLoRA armazena a base congelada em formato de 4 bits enquanto retropropaga gradientes para os adaptadores LoRA. O limite simplificado deste módulo é:

- carga bruta da base de 4 bits: 3,739 GiB;
- estado de treinamento dos adaptadores: 208 MiB, incluindo 26 MiB de pesos bf16 dos adaptadores;
- limite inferior do estado total dos parâmetros: 3,942 GiB.

Escalas de quantização, ativações, buffers temporários de desquantização, sobrecarga do alocador e metadados do treinamento distribuído aumentam o requisito real.

![VIZ m13/09 — contabilidade do LoRA](assets/modern-llms/en/module-13/m13_09_peft.svg)
*A atualização de baixa ordem, o cálculo de 13,63 milhões de parâmetros e a distinção entre a contabilidade do estado dos parâmetros e a memória total de treinamento.*

LoRA é uma forte referência inicial, não um teorema de equivalência ao ajuste fino completo. O posto, os módulos-alvo, a quantização, a escala dos dados e a profundidade da mudança de distribuição desejada determinam a diferença.

### 16.1. Tinker e Inkling: controle sem possuir o cluster

A Thinking Machines lançou **Inkling** em julho de 2026 como um modelo MoE de pesos abertos, com 975 bilhões de parâmetros totais e 41 bilhões ativos. Sua plataforma **Tinker** expõe uma API de treinamento gerenciada, construída em torno de operações como `forward_backward`, `optim_step`, `sample` e salvamento de estado.

Essa interface separa o projeto do algoritmo da execução distribuída. O usuário pode definir um ciclo de SFT, LoRA, destilação ou RL enquanto o serviço gerencia o cluster subjacente.

Esse arranjo ajuda a esclarecer o significado de “aberto”:

1. Os pesos do modelo podem ser baixados?
2. O usuário pode implementar um objetivo de treinamento personalizado?
3. A própria pilha de execução distribuída pode ser reproduzida?

Inkling responde afirmativamente à primeira pergunta. Tinker oferece controle substancial sobre a segunda. A terceira continua sendo um limite do serviço gerenciado.

## 17. Reconstruindo uma receita de SFT a partir de um checkpoint

Um diretório de checkpoint costuma revelar mais do que o cartão do modelo em destaque.

**Arquivos do tokenizador.** Inspecione `chat_template`, os tokens adicionados, os mapas de tokens especiais e os IDs de parada. Renderize conversas reais em vez de deduzir o formato a partir do nome de um único token.

Três detalhes de bibliotecas merecem uma verificação literal no nível dos tokens. Uma conversa completa de treinamento normalmente não precisa de um cabeçalho vazio para o próximo turno do assistente. Se um template for primeiro renderizado como texto e depois tokenizado, não se devem adicionar tokens especiais uma segunda vez. Por fim, a máscara do assistente deve vir de trechos válidos no template efetivamente usado: o modo somente para o assistente do TRL precisa de regiões de geração compatíveis, geralmente marcadas por blocos Jinja `generation`. Confira essas convenções na biblioteca instalada e no tokenizador oficial; em seguida, inspecione vários exemplos serializados.

**Configuração do adaptador.** `adapter_config.json` pode revelar `r`, `lora_alpha`, os módulos-alvo, o dropout, as flags DoRA e o modelo-base esperado. Esses campos bastam para reproduzir a contagem de parâmetros das projeções padrão de um transformer.

**Configuração de geração.** Sequências de parada e padrões de decodificação descrevem o comportamento na implantação, mas não comprovam como o modelo foi treinado.

**Cartão do modelo e declaração de dados.** Procure os conjuntos de dados de origem, licenças, filtragem, número de épocas, comprimento de contexto, harness de avaliação e verificações de contaminação. Pesos publicados sem uma receita de dados são úteis, mas não são totalmente reproduzíveis.

Uma sequência disciplinada de inspeção é:

1. renderizar o template oficial;
2. identificar os papéis supervisionados e os tokens de encerramento;
3. calcular o tamanho do adaptador;
4. auditar as fontes de dados e as licenças;
5. reproduzir pelo menos um subconjunto da avaliação;
6. só então interpretar as alegações agregadas sobre benchmarks.

## 20. Principais conclusões e fontes

![VIZ m13/10 — SFT em sessenta segundos](assets/modern-llms/en/module-13/m13_10_cheatsheet.svg)
*Mapa compacto do módulo: contrato do template, posições supervisionadas, empacotamento seguro, computação, curadoria, síntese, demonstrações de raciocínio e uso de ferramentas, destilação e LoRA.*

Para o modelo autorregressivo estudado aqui, o SFT continua sendo treinamento do próximo token, mas o protocolo serializado, a máscara dos alvos e a distribuição das demonstrações o transformam em adaptação comportamental.

- O template de chat faz parte do contrato do checkpoint.
- A perda apenas nas respostas do assistente é uma escolha de projeto que deve ser verificada token a token.
- O empacotamento remove preenchimento somente quando os exemplos permanecem isolados na atenção.
- As razões de computação do módulo são cálculos específicos de cenários, não constantes universais.
- O LIMA defende curadoria e cobertura, não um tamanho mínimo fixo para conjuntos de dados.
- Dados sintéticos são mais úteis quando a geração vem acompanhada de proveniência e verificação.
- Rastros de raciocínio transferem estratégias e artefatos em conjunto.
- O uso de ferramentas exige seleção de ações, conformidade com o esquema, tratamento de observações e encerramento.
- LoRA altera drasticamente a economia do estado dos parâmetros, mas a contabilidade completa da memória é mais abrangente.

**Referências primárias:**

- [FLAN: Modelos de linguagem ajustados são aprendizes de zero exemplos](https://arxiv.org/abs/2109.01652)
- [Treinando modelos de linguagem para seguir instruções com feedback humano](https://arxiv.org/abs/2203.02155)
- [Self-Instruct](https://arxiv.org/abs/2212.10560)
- [LIMA: Menos é mais para alinhamento](https://arxiv.org/abs/2305.11206)
- [Magpie](https://arxiv.org/abs/2406.08464)
- [Tülu 3](https://arxiv.org/abs/2411.15124)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [s1: Escalonamento simples no momento do teste](https://arxiv.org/abs/2501.19393)
- [ToolACE](https://arxiv.org/abs/2409.00920)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [Especificação OpenAI Harmony](https://github.com/openai/harmony)
- [Anúncio do modelo Inkling](https://thinkingmachines.ai/news/introducing-inkling/)
- [API de treinamento Tinker](https://tinker-docs.thinkingmachines.ai/tinker/)

- [Transformers: templates de chat](https://huggingface.co/docs/transformers/chat_templating)
- [TRL: treinador SFT](https://huggingface.co/docs/trl/sft_trainer)
- [Cartão da mistura de SFT Tülu 3](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture)

**Próximo:** o Módulo 14 passa das demonstrações para preferências e recompensas. O SFT fornece a política inicial e a gramática das respostas; DPO, RLHF e RLVR usarão rótulos comparativos e recompensas. O DPO pode trabalhar com um conjunto fixo de pares, enquanto o aprendizado por reforço costuma atualizar as amostras geradas pelo modelo.

---

*Revisão editorial e das fontes: 11 de outubro de 2026. Alegações sobre formato, conjuntos de dados e serviços foram conferidas em fontes primárias. Os cenários numéricos são reproduzidos por código local; os resultados de benchmarks mantêm a atribuição e o protocolo de seus autores originais.*

