# Módulo 6. O LLM como política: tokens, log-probabilidades e KL

> **Versão do material:** 2026.11  
> **Revisão do texto:** 2026-10-26  
> **Recorte factual:** 2026-08-05  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — navegador e CPU; nível B — Colab T4 gratuito  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 8–10 horas, sem contar a execução opcional com modelo real

Os cinco primeiros módulos desenvolveram o conjunto de ferramentas gerais de RL. Agora vamos conectá-lo aos objetos concretos de um modelo autorregressivo: tokens, logits, máscaras, log-probabilidades e configurações de geração. É aqui que costumam aparecer erros ocultos por uma fórmula compacta de PPO ou GRPO: deslocamento de um token, máscara de resposta errada, log-probabilidade da política incorreta ou confusão entre término natural e limite de comprimento.

A pergunta prática é simples: **como garantir que o gerador, o rollout salvo e o treinador descrevam as mesmas ações e probabilidades da política?**

Neste módulo, KL significa divergência de Kullback–Leibler. O desenvolvimento mais amplo pela teoria da informação está em *Teoria da informação para ML*, Módulo 3, “Entropia cruzada e divergência KL” ([abrir módulo](/courses/information-theory-for-ml/module-03/)). Este módulo permanece autossuficiente: deriva e mede KL no contexto de uma política de tokens, enquanto a referência cruzada fornece a perspectiva mais ampla de entropia e codificação.

**Objetivos de aprendizagem.** Ao fim do módulo, você será capaz de:

1. definir um processo de decisão de Markov (MDP) em nível de token para geração comum e declarar seus limites com precisão;
2. distinguir término natural da resposta, parada definida por regra e truncamento técnico;
3. obter log-probabilidades dos tokens selecionados de um tensor de logits sem erro de indexação;
4. calcular log-probabilidade da resposta, log-probabilidade média e perplexidade;
5. explicar a regra da cadeia para KL entre políticas autorregressivas;
6. distinguir KL condicional exata, razão de log-probabilidades amostrada e estimadores k1, k2 e k3;
7. reconstruir a política de comportamento real após transformações de logits como temperatura, top-k e top-p;
8. verificar se amostragem, log-probabilidades salvas e denominador de uma razão de probabilidades se referem à mesma política;
9. descrever um contrato mínimo para lote de rollouts no treinamento de um LLM com recompensa verificável;
10. reproduzir essas medições num modelo aberto de 0,6 bilhão de parâmetros no Colab.

Exercícios, perguntas de questionário e prática executável estão em páginas separadas do módulo. Soluções comentadas apoiam uma primeira tentativa independente. A [seção de fontes](#fontes-e-leituras-adicionais) identifica as referências primárias e o escopo de uso.

---

> **Percurso prático.** [Exercícios](/courses/rl-for-llm/module-06/exercises/), [perguntas de questionário](/courses/rl-for-llm/module-06/tests/) e [prática executável](/courses/rl-for-llm/module-06/notebooks/) estão em páginas separadas. A aula é autossuficiente.

## Aula 6.1. Um MDP em nível de token sem hipóteses ocultas

Primeiro, estabeleça o que conta como ação e como resposta concluída. O mesmo texto visível pode ocultar trajetórias de tokens diferentes. Até resolvermos essa distinção, até a expressão “probabilidade da resposta” é imprecisa.

### Etapa 6.1.1 — Por que repetir “o LLM é uma política”?

O Módulo 1 estabeleceu a correspondência exata

$$
\pi_\theta(y_t\mid x,y_{<t}),
$$

que define uma distribuição sobre o próximo token. Lá, introduzimos a linguagem de RL. Aqui, a mesma equação se torna a interface entre quatro partes de um sistema:

1. o modelo calcula logits;
2. o procedimento de geração transforma esses logits numa distribuição real de ações;
3. o mecanismo de rollout seleciona um token e registra os dados;
4. o treinador recalcula probabilidades e constrói uma perda.

Um erro em qualquer transição altera a política matemática, mesmo que o programa continue executando. Portanto, o objetivo não é repetir um slogan, mas responder a uma pergunta de engenharia:

> **Que objeto nos tensores e registros corresponde à política que realmente gerou os tokens?**

![MDP em nível de token](assets/rl-for-llm/en/module-06/M6_token_mdp_EN.png)

A figura separa duas setas. O transformador emite logits-base, mas a ação só é selecionada depois que todas as transformações de geração foram aplicadas. Sem transformação, a política de comportamento é simplesmente a softmax dos logits-base. Num sistema real, essa igualdade precisa ser verificada, não presumida.

---

### Etapa 6.1.2 — Modelo formal para uma resposta textual comum

Seja $x$ o prompt preparado, incluindo a mensagem de sistema e o template de chat, e seja $y_{<t}=(y_1,\ldots,y_{t-1})$ o prefixo gerado da resposta. Podemos definir

$$
s_t=(x,y_{<t}),
\qquad
a_t=y_t.
$$

Na geração puramente autorregressiva, a transição é determinística:

$$
s_{t+1}=s_t\oplus a_t,
$$

em que $\oplus$ acrescenta o token ao prefixo. A aleatoriedade está na política do próximo token, não na concatenação.

Sob esta abstração:

- o espaço de ações é o conjunto de identificadores de tokens admissíveis;
- a distribuição do estado inicial vem da distribuição de prompts e das regras de preparação de prompts;
- recompensas intermediárias costumam ser zero;
- uma recompensa terminal é atribuída à resposta concluída;
- o horizonte é aleatório quando a política pode selecionar um token de término.

A palavra *admissível* importa. O vocabulário do tokenizador e o conjunto real de ações não precisam coincidir. Uma máscara pode proibir alguns tokens; EOS pode ser proibido antes de um comprimento mínimo; um decodificador com restrição gramatical pode permitir apenas tokens compatíveis com o prefixo atual.

**Limite do modelo.** O estado $(x,y_{<t})$ é suficiente apenas quando nenhum estado externo oculto muda entre tokens. Chamadas a ferramentas, resultados de busca, respostas do usuário e memória persistente precisam ser incluídos como observações ou variáveis de estado. O Módulo 11 desenvolve esse cenário.

> **Extensão de arquitetura:** *LLMs modernos*, Módulo 2, “Tokenização e embeddings” ([abrir módulo](/courses/modern-llms/module-02/)), aborda tokenização, tokens especiais e templates de chat. Este módulo permanece autossuficiente ao tratar $x$ como uma sequência inicial já tokenizada.

---

### Etapa 6.1.3 — EOS, tokens de parada, strings de parada e limites de comprimento

O token de fim de sequência (EOS) pode ser uma ação comum da política. Se o contrato da tarefa tratar EOS selecionado pelo modelo como fim natural da resposta, a transição após essa ação é terminal. Essa convenção útil não deve ser generalizada para todos os motivos pelos quais um mecanismo de inferência para de emitir tokens.

| Evento de parada | O que ocorreu no sistema | Interpretação em RL |
|---|---|---|
| o modelo selecionou EOS | a política produziu a ação de limite | geralmente término da tarefa quando EOS faz parte do contrato |
| um token de parada permitido ou uma string de vários tokens correspondeu | uma regra de tarefa ou geração reconheceu um limite | pode ser término; quem decide é o contrato, não a palavra `stop` |
| `max_new_tokens` foi atingido | o orçamento técnico de geração se esgotou | geralmente truncamento: o processo poderia ter continuado |
| timeout, filtro de segurança ou cancelamento manual interrompeu | um componente externo interrompeu a geração | mantenha um motivo separado; semântica terminal ou de truncamento depende da tarefa |

![Motivo da parada e semântica do episódio](assets/rl-for-llm/en/module-06/M6_stopping_semantics_EN.png)

Assim, duas camadas de metadados devem permanecer separadas.

1. `stop_reason` registra **por que o mecanismo parou**: `eos`, `stop_token`, `stop_string`, `length`, `timeout`, `safety` e assim por diante.
2. `terminated` e `truncated` registram **como a tarefa de RL interpreta esse limite**. `terminated=True` significa que não há continuação na tarefa; `truncated=True` significa que a coleta terminou por um limite externo, embora o processo pudesse continuar.

Uma regra codificada como “toda string de parada é terminal” é insegura. Um marcador de tarefa como `</answer>` pode definir a conclusão, enquanto um delimitador da camada de transporte pode apenas interromper o streaming. Da mesma forma, uma interrupção de segurança pode encerrar uma solicitação do produto e ainda ser truncamento externo no ambiente estudado.

O comprimento retornado não permite recuperar a causalidade. Uma resposta pode terminar naturalmente exatamente no limite, ser cortada por ele, terminar num padrão de vários tokens ou perder um EOS de serviço durante a detokenização. Armazene o motivo de parada legível por máquina independentemente das sinalizações de limite do episódio.

---

### Etapa 6.1.4 — Probabilidade de uma resposta de comprimento variável

Para $y=(y_1,\ldots,y_T)$, a fatoração autorregressiva é

$$
\pi_\theta(y\mid x)
=
\prod_{t=1}^{T}
\pi_\theta(y_t\mid x,y_{<t}).
$$

Se uma sequência só está completa depois de EOS, EOS faz parte do produto como ação final. Um mecanismo de geração pode removê-lo da string exibida, mas seu identificador de token ainda pertence ao registro de máquina sempre que sua probabilidade contribuir para o objetivo de treinamento.

Tomar logaritmos transforma o produto numa soma:

$$
\log\pi_\theta(y\mid x)
=
\sum_{t=1}^{T}
\log\pi_\theta(y_t\mid x,y_{<t}).
$$

O produto descreve uma resposta completa específica sob a convenção de parada escolhida. **Respostas de comprimentos diferentes podem ser comparadas matematicamente** quando pertencem à mesma distribuição. Uma resposta mais provável não é, por isso, mais útil ou correta: a probabilidade descreve a tendência da política de produzi-la, não um critério de qualidade externa.

A questão do comprimento é mais precisa do que uma proibição geral. Estender um prefixo dado multiplica sua probabilidade por fatores menores ou iguais a um. O evento “este prefixo seguido desta continuação” não pode ser mais provável que o próprio evento do prefixo. Isso não estabelece uma ordenação entre toda resposta longa e toda resposta curta: respostas diferentes seguem ramos diferentes da distribuição.

A Aula 6.2 também introduzirá a log-probabilidade média por token ativo. Ela responde a outra pergunta — quão surpreendentes foram os tokens em média —, mas já não é a log-probabilidade da resposta inteira. No Módulo 4, a soma vinha da fatoração exata. Dividir pelo comprimento num objetivo de treinamento altera o peso relativo de respostas curtas e longas; não é apenas corrigir a mesma quantidade. Nenhuma das duas estatísticas, por si só, determina a qualidade da resposta.

Uma string de parada cria outro caso de limite: a saída pode terminar depois de um padrão de vários tokens, não de uma única ação designada. Um modelo probabilístico estrito precisa incluir a regra de parada no ambiente ou manter os tokens originais antes de remover a string de parada.

---

### Etapa 6.1.5 — Onde a recompensa fica numa trajetória de tokens

Tarefas com resultados verificáveis costumam usar recompensa terminal esparsa. A notação a seguir numera transições de $t=0$ a $T-1$, seguindo a convenção MDP anterior: a transição $t$ produz o token $y_{t+1}$ e a recompensa $r_{t+1}$. Assim, a última das $T$ transições carrega $r_T$:

$$
r_{t+1}=0\quad (t<T-1),
\qquad
r_T=R(x,y).
$$

Por exemplo, $R$ pode indicar se o código gerado passou nos testes ou se uma resposta numérica correspondeu à referência. Com $\gamma=1$, cada token da resposta recebe o mesmo retorno $R(x,y)$.

Isso não prova que todos os tokens tenham sido igualmente úteis. Um escalar compartilhado é uma propriedade do estimador, não uma decomposição causal. O Módulo 4 mostrou como um gradiente de política para a resposta inteira aplica um coeficiente à soma das log-probabilidades dos tokens. O Módulo 9 retoma estimativas por grupo, normalização por comprimento e atribuição aos tokens.

Um sistema também pode usar termos locais:

- custo por token gerado;
- penalidade por formato inválido;
- resultado intermediário de uma ferramenta;
- regularização KL por token;
- pontuação de recompensa de processo.

Cada adição altera a tarefa. Portanto, o registro deve separar a recompensa bruta da tarefa dos termos de shaping e dos regularizadores.

---

## Aula 6.2. Logits, máscaras e log-probabilidades

Agora podemos acompanhar ações registradas até os tensores do modelo. O objetivo não é guardar todos os números que um modelo pode emitir, mas recuperar a probabilidade de cada token escolhido sob o prefixo do qual foi escolhido.

### Etapa 6.2.1 — Dos logits à probabilidade do token selecionado

Suponha que o modelo retorne logits $z_t\in\mathbb R^V$ na posição $t$, com vocabulário de tamanho $V$. A distribuição-base é

$$
\pi_\theta(v\mid s_t)
=
\frac{\exp z_{t,v}}{\sum_{u=1}^{V}\exp z_{t,u}}.
$$

Na prática, normalmente precisamos da log-probabilidade

$$
\log\pi_\theta(v\mid s_t)
=
z_{t,v}-\operatorname{LSE}(z_t),
$$

em que

$$
\operatorname{LSE}(z_t)
=
m_t+\log\sum_u\exp(z_{t,u}-m_t),
\qquad
m_t=\max_u z_{t,u}.
$$

Subtrair o máximo mantém a distribuição inalterada e evita overflow exponencial. No PyTorch, `torch.log_softmax` calcula a normalização e `gather` seleciona a coluna da ação realmente tomada.

Mantenha distintos três tensores:

1. logits de todos os tokens, com forma $[B,L,V]$;
2. log-probabilidades de todos os tokens, com a mesma forma;
3. log-probabilidades dos tokens selecionados, com forma $[B,L]$.

PPO ou GRPO normalmente precisa do terceiro tensor e de uma máscara de resposta. Distribuições completas são necessárias para quantidades como a KL condicional exata sobre o vocabulário.

Aqui, $L$ conta as posições cujas distribuições estão sendo consideradas. Reavaliar uma string completa salva exige deslocar e descartar posições, para que cada previsão seja emparelhada ao próximo token real. O tensor resultante fica mais curto, mas `gather` continua selecionando a coluna da ação escolhida. O símbolo $m_t$ em LSE denota o logit máximo; a máscara binária apresentada a seguir é outro objeto, apesar de usar a mesma letra.

---

### Etapa 6.2.2 — O deslocamento de um token e a máscara da resposta

Na posição $i$, um modelo causal prevê o **próximo** token $u_{i+1}$. Para

$$
(u_0,u_1,\ldots,u_{L-1}),
$$

os pares alinhados são

$$
\text{logits}[:,i,:]
\longleftrightarrow
\text{input\_ids}[:,i+1].
$$

![Deslocamento dos logits e máscara da resposta](assets/rl-for-llm/en/module-06/M6_tensor_alignment_EN.png)

Uma implementação típica é

```python
shifted_logits = logits[:, :-1, :]
shifted_tokens = input_ids[:, 1:]
logp_all = torch.log_softmax(shifted_logits.float(), dim=-1)
selected_logp = logp_all.gather(-1, shifted_tokens[..., None]).squeeze(-1)
```

Nesta listagem, $L$ é o comprimento total de `input_ids`. O fatiamento deixa $L-1$ pares de previsão e alvo: `shifted_logits` tem forma $[B,L-1,V]$, enquanto `selected_logp` tem forma $[B,L-1]$. O token de entrada final não tem rótulo de próximo token dentro desta string. A máscara precisa acompanhar os **tokens-alvo** deslocados, em vez de ser aplicada sem alteração às posições originais da entrada.

O limite entre prompt e resposta é o caso crucial. **A última posição do prompt prevê o primeiro token da resposta.** Essa posição de logit não é excluída só porque seu token de entrada pertencia ao prompt: a ação-alvo já pertence à resposta. Cada token de resposta posterior é pontuado pela mesma regra, sob seu próprio prefixo anterior.

Depois, aplica-se uma máscara. Ela responde a uma pergunta semântica: **quais ações pertencem à política otimizada por este objetivo?**

Para SFT comum ou RL em nível de resposta:

- tokens de sistema e do prompt não contribuem para a perda da política;
- tokens da resposta contribuem;
- preenchimento não contribui;
- EOS contribui quando foi uma ação do modelo e é mantido na sequência;
- posições após o término não contribuem.

Um erro de uma posição é perigoso porque todos os tensores ainda podem ter formas plausíveis, embora cada ação esteja emparelhada à probabilidade do token vizinho. Um bom teste usa, portanto, um exemplo pequeno verificável à mão, não apenas verificações de forma.

---

### Etapa 6.2.3 — Soma, média e perplexidade

Seja $m_t\in\{0,1\}$ a máscara de tokens ativos e $\ell_t$ uma log-probabilidade selecionada. Definimos

$$
L_{\mathrm{seq}}
=
\sum_t m_t\ell_t,
$$

$$
\bar\ell
=
\frac{\sum_t m_t\ell_t}{\sum_t m_t},
$$

e a perplexidade (PPL) como

$$
\operatorname{PPL}=\exp(-\bar\ell).
$$

Com logaritmos naturais, PPL é a exponencial da entropia cruzada média em nats por token. Se todo token ativo tivesse probabilidade $1/K$, PPL seria igual a $K$. Isso motiva a intuição de “número efetivo de opções igualmente prováveis”, mas não é uma contagem literal para uma distribuição geral.

A média e a PPL exigem pelo menos um token ativo; uma máscara vazia não deve se tornar silenciosamente um resultado comum pela substituição por zero. A soma $L_{\mathrm{seq}}$ é log-probabilidade da resposta completa apenas quando a máscara inclui todas as ações dessa resposta segundo o contrato escolhido. Remover ações do meio deixa uma soma parcial, não automaticamente a probabilidade de uma string encurtada: as probabilidades condicionais ainda foram calculadas sobre os prefixos originais.

Três limitações são essenciais.

1. **PPL depende do tokenizador.** Tokenizações diferentes produzem contagens distintas de tokens; portanto, valores de PPL não formam uma escala física universal.
2. **PPL depende da máscara e do template.** PPL apenas da resposta, do diálogo inteiro e dos tokens de conteúdo são quantidades diferentes.
3. **PPL não é utilidade da resposta.** Um modelo pode atribuir alta probabilidade a uma continuação banal ou incorreta.

> **Extensão matemática:** *Teoria da informação para ML*, Módulo 3, “Entropia cruzada e divergência KL” ([abrir módulo](/courses/information-theory-for-ml/module-03/)), desenvolve entropia cruzada, KL e a interpretação em comprimento de código.

---

### Etapa 6.2.4 — Três papéis para log-probabilidades

Sistemas de pós-treinamento costumam manter vários modelos ou snapshots de um mesmo modelo lado a lado.

![Papéis das log-probabilidades](assets/rl-for-llm/en/module-06/M6_logprob_roles_EN.png)

- $\log\pi_{\mathrm{old}}$ é a probabilidade sob a política que gerou o rollout. Ela entra no denominador de uma razão PPO.
- $\log\pi_\theta$ é a probabilidade sob os parâmetros treináveis atuais. O treinador a recalcula e diferencia através dela.
- $\log\pi_{\mathrm{ref}}$ é a probabilidade sob uma política de referência congelada. Ela ancora um termo KL.

Os três não são intercambiáveis mesmo quando todos os modelos partiram do mesmo checkpoint. Aqui, $\pi_{\mathrm{old}}$ denota a política antiga **real**, incluindo suas regras de amostragem, e não apenas os pesos antigos. A Aula 6.4 nomeará essa distribuição explicitamente como $\mu_{\theta_{\mathrm{old}},\psi}$. As log-probabilidades atuais e de referência também precisam ter uma interpretação declarada: distribuições-base ou distribuições após transformações especificadas.

Há também dois modos de cálculo.

1. **Amostragem.** Um token é sorteado da política real de comportamento e sua log-probabilidade é registrada durante o rollout.
2. **Reavaliação de uma sequência conhecida.** A sequência inteira é passada pelo modelo com teacher forcing, e as probabilidades dos tokens selecionados são extraídas em paralelo.

Na reavaliação, o prefixo fornecido é **registrado**, não necessariamente escrito por especialista nem correto. Não pedimos ao modelo que escolha o token outra vez. Apresentamos a sequência existente e perguntamos qual probabilidade ele atribui a cada ação registrada. A máscara causal preserva o prefixo disponível naquela posição; o token-alvo não passa a fazer parte do contexto usado para prevê-lo.

As log-probabilidades antigas armazenadas e reavaliadas devem coincidir quando pesos, tokens de entrada, convenções posicionais e de contexto e **todas as transformações da distribuição** coincidirem. Uma passagem direta pelos logits não escalados não reproduz probabilidades de geração com temperatura ou truncamento. Execução distribuída pode acrescentar diferenças numéricas, de kernel e de mecanismo. Meça e explique pequenas discrepâncias, mas primeiro estabeleça que os dois caminhos se referem ao mesmo objeto matemático.

---

### Etapa 6.2.5 — Precisão numérica e um protocolo reproduzível

Diferenças de log-probabilidade podem se acumular em sequências longas. A raridade, por si só, não amplifica uma perturbação de logits uniformemente limitada: se $\max_i|\Delta z_i|\le\epsilon$, então $|\Delta\log p_i|\le2\epsilon$ para todo token sob uma softmax sem truncamento. Um protocolo reproduzível registra:

- o commit ou revisão resolvida do modelo;
- a revisão do tokenizador;
- o modo exato do template de chat;
- cada transformação dos logits e sua ordem;
- o tipo numérico usado em `log_softmax` e na acumulação;
- parâmetros de geração, semente aleatória e metadados de parada;
- versões do mecanismo de geração, Transformers/TRL e treinador.

Uma salvaguarda útil é normalizar a softmax e acumular somas longas em pelo menos FP32 mesmo quando operações matriciais usam BF16. Isso não força saídas idênticas byte a byte entre kernels e dispositivos, mas remove uma fonte comum de erro evitável.

APIs de inferência diferem tanto na quantidade de informação que retornam quanto no significado desses números. Na descrição de `SamplingParams` do vLLM, pedir `logprobs` inclui o token selecionado mesmo que ele esteja fora das alternativas superiores solicitadas; `-1` pede o vocabulário inteiro quando os limites do mecanismo permitem. Isso estabelece **quais entradas do vocabulário são retornadas**, não qual distribuição forneceu suas probabilidades.

Verifique separadamente se os valores vêm antes ou depois das transformações de geração. A documentação versionada do vLLM 0.11.1, por exemplo, distingue `raw_logprobs` de `processed_logprobs`: valores antes dos processadores versus depois deles, incluindo temperatura e top-k/top-p. Disponibilidade e configuração dependem da versão. Um campo chamado `logprobs` não é, apenas pelo nome, um denominador válido da política de comportamento. Saída do vocabulário completo também pode ser cara em memória e largura de banda; volume e semântica da saída são questões separadas.

Transformers, do Hugging Face, fornece `compute_transition_scores` para recuperar escores dos tokens selecionados durante a geração. A opção `normalize_logits=True` normaliza os escores fornecidos. Se eles já passaram por processadores, normalizar não desfaz temperatura, penalidades ou truncamento, nem recupera a softmax original.

Uma verificação independente com teacher forcing tem, então, dois regimes claros: desativar transformações e comparar a política-base, ou reaplicar as mesmas transformações, na mesma ordem e nos mesmos prefixos. O segundo inclui regras dependentes do histórico, como penalidades de repetição. Só então a concordância é uma invariável significativa. O percurso opcional usa `normalize_logits=True` e reavaliação independente; essas operações devem ser comparadas sob esse contrato comum, sem presumir que quaisquer dois vetores retornados precisam coincidir.

> **Extensão de engenharia:** cache KV, batching e inferência autorregressiva eficiente são abordados em *LLMs modernos*, Módulo 10, “Caches KV e inferência eficiente” ([abrir módulo](/courses/modern-llms/module-10/)).

---

## Aula 6.3. KL em relação a uma política de referência

A probabilidade de uma resposta ainda não é uma divergência entre políticas. Primeiro identificamos as respostas e os prefixos sobre os quais KL é calculada; depois distinguimos medir esse número de construir uma atualização que o reduza.

### Etapa 6.3.1 — Um custo para a deriva da política, não um certificado de qualidade

Para um prompt fixo $x$, considere

$$
J_x(\theta)
=
\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}[R(x,y)]
-
\beta D_{\mathrm{KL}}\!\left(
\pi_\theta(\cdot\mid x)
\middle\|\,
\pi_{\mathrm{ref}}(\cdot\mid x)
\right).
$$

O primeiro termo favorece a recompensa. O segundo torna custoso afastar-se da política de referência. O coeficiente $\beta>0$ controla essa troca.

Uma âncora KL pode:

- limitar a velocidade com que a distribuição de respostas muda;
- preservar parte do comportamento do modelo inicial;
- reduzir o incentivo a explorar regiões extremas nas quais um estimador de recompensa não é confiável;
- fornecer um diagnóstico de deriva.

KL pequena não prova veracidade, segurança ou utilidade. A política de referência pode estar errada, e uma pequena mudança de probabilidade ainda pode alterar um comportamento raro, mas importante. Isso também não é o mesmo que o pessimismo de RL off-line do Módulo 5: aquele mecanismo responde a valores incertos fora da cobertura dos dados; KL impõe um custo geométrico à mudança da distribuição.

A derivação variacional completa de um ótimo regularizado por KL está em *Teoria da informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)). Aqui, focamos em como calcular a medida para um LLM autorregressivo.

---

### Etapa 6.3.2 — Regra da cadeia para KL de sequências

Para duas políticas autorregressivas $\pi$ e $\pi_{\mathrm{ref}}$,

$$
\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
=
\sum_{t=1}^{T}
\log\frac{\pi(y_t\mid x,y_{<t})}
{\pi_{\mathrm{ref}}(y_t\mid x,y_{<t})}.
$$

Calcular a esperança sob $y\sim\pi$ dá a KL da sequência:

$$
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}}\mid x)
=
\mathbb{E}_{y\sim\pi}
\left[
\sum_{t=1}^{T}
\log\frac{\pi(y_t\mid s_t)}
{\pi_{\mathrm{ref}}(y_t\mid s_t)}
\right].
$$

Para substituir razões de log-probabilidades amostradas por KL condicional, pare num prefixo $s_t$ já alcançado. Calcular a média do próximo token sob $\pi(\cdot\mid s_t)$ resulta em

$$
\mathbb E_{a\sim\pi(\cdot\mid s_t)}
\left[\left.\log\frac{\pi(a\mid s_t)}{\pi_{\mathrm{ref}}(a\mid s_t)}\right|s_t\right]
=
\sum_v\pi(v\mid s_t)\log\frac{\pi(v\mid s_t)}{\pi_{\mathrm{ref}}(v\mid s_t)}.
$$

O lado direito é a KL entre duas distribuições do próximo token no **mesmo** prefixo. Ainda precisamos calcular a média sobre os prefixos visitados pela política $\pi$. Isso é esperança iterada, não independência entre posições dos tokens. Portanto, a expressão equivalente em nível de sequência é

$$
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}}\mid x)
=
\mathbb{E}_{y\sim\pi}
\left[
\sum_{t=1}^{T}
D_{\mathrm{KL}}\bigl(
\pi(\cdot\mid s_t)
\|\,
\pi_{\mathrm{ref}}(\cdot\mid s_t)
\bigr)
\right].
$$

![Regra da cadeia para KL](assets/rl-for-llm/en/module-06/M6_kl_chain_rule_EN.png)

Leia a equação com atenção. Um token inicial altera não apenas sua razão local de log-probabilidade, mas também o prefixo futuro e, portanto, cada KL condicional posterior. Regularização de sequência é uma propriedade das distribuições de trajetórias, não uma soma de posições independentes pré-atribuídas.

Com comprimento aleatório, podemos modelar EOS como transição para um estado terminal absorvente ou somar apenas sobre a máscara ativa. Qualquer convenção exige regras de parada compatíveis para as duas distribuições comparadas, ou uma representação explícita dessas regras no processo.

---

### Etapa 6.3.3 — KL condicional exata e razão de log-probabilidades amostrada

Num prefixo visitado $s_t$, a KL condicional exata é

$$
D_t
=
\sum_{v=1}^{V}
\pi(v\mid s_t)
\log\frac{\pi(v\mid s_t)}{\pi_{\mathrm{ref}}(v\mid s_t)}.
$$

Ela exige as distribuições completas sobre o vocabulário e é sempre não negativa. “Exata” descreve a soma sobre as ações **neste $s_t$ fixo**. Isso não significa que todos os prefixos possíveis foram enumerados. Calcular essas somas num lote antigo ainda usa prefixos visitados pela política de coleta do lote, não automaticamente pela política atual.

Se $a_t$ for amostrado de $\pi(\cdot\mid s_t)$, podemos calcular, em vez disso,

$$
\widehat D_t^{(1)}
=
\log\pi(a_t\mid s_t)
-
\log\pi_{\mathrm{ref}}(a_t\mid s_t).
$$

Sua esperança condicional é $D_t$, mas um valor individual pode ser negativo. Isso não é “KL negativa”; é a contribuição assinada de uma ação aleatória.

Ao longo de uma trajetória,

$$
\sum_t\widehat D_t^{(1)}
=
\log\pi(y\mid x)-\log\pi_{\mathrm{ref}}(y\mid x)
$$

é um estimador não enviesado da KL de sequência **quando a trajetória é amostrada de $\pi$**. Se outra política de comportamento $\mu$ produziu os dados, a média sem correção estima outro objeto.

Essa distinção — exata sobre ações em prefixos visitados versus amostrada sobre ações e prefixos — reaparece em algoritmos posteriores.

---

### Etapa 6.3.4 — Estimadores k1, k2 e k3

Por ora, separe o estimador do modelo de linguagem. Na notação abstrata a seguir, $x$ é um resultado amostrado, **não o prompt** mencionado antes. Para uma KL condicional, ele pode ser o próximo token: $q$ é a distribuição de amostragem e $p$ a distribuição de comparação. Estimar $D_{\mathrm{KL}}(\pi_\theta\|\pi_{\mathrm{ref}})$ com ações da política atual significa $q=\pi_\theta$ e $p=\pi_{\mathrm{ref}}$. A razão $p/q$ abaixo não deve ser confundida com a razão atual/antiga de PPO.

Seja $x\sim q$ e suponha que a quantidade alvo seja

$$
D_{\mathrm{KL}}(q\|p)
=
\mathbb{E}_{x\sim q}\left[\log\frac{q(x)}{p(x)}\right],
$$

com

$$
r(x)=\frac{p(x)}{q(x)}
$$

no suporte de $q$. Três valores amostrais comuns são

$$
k_1=-\log r,
\qquad
k_2=\frac12(\log r)^2,
\qquad
k_3=(r-1)-\log r.
$$

As três expressões surgem por motivos diferentes. $k_1$ é o integrando da definição de KL. Para formar $k_3$, somamos $r-1$. Se essa adição tiver esperança zero, ela muda as amostras individuais sem mudar sua média. Essa é a ideia de variável de controle do Módulo 4, aplicada agora à medição de KL, e não à centralização de recompensas.

A motivação de $k_2$ é local. Para uma razão de log próxima de zero, entre distribuições quase coincidentes,

$$
u=\log r,
\qquad
k_3=e^u-1-u=\frac12u^2+O(u^3),
\qquad
k_2=\frac12u^2.
$$

A parte quadrática aproxima $k_3$ perto de $r=1$; não é igual a ela para razões arbitrárias. Levar uma aproximação local para dentro de uma esperança exige controlar as caudas: razões grandes e raras podem dominar o erro e a variância. Portanto, semelhança perto de um não substitui condições de suporte nem verificação de dispersão. Podemos agora declarar essas condições com precisão.

![Estimadores de KL](assets/rl-for-llm/en/module-06/M6_kl_estimators_EN.png)

| Estimador | Não negativo por amostra | Situação da esperança | Qualificação prática |
|---|---:|---|---|
| $k_1$ | não | não enviesado para $D_{\mathrm{KL}}(q\|p)$ quando a quantidade é finita | amostras individuais podem ter qualquer sinal |
| $k_2$ | sim | geralmente enviesado; aproximação quadrática local | útil como diagnóstico próximo à política, não identidade exata |
| $k_3$ | sim | não enviesado sob as condições de suporte compatível abaixo | a variável de controle não garante baixa variância em caudas pesadas de razão |

A desigualdade pontual $\log r\le r-1$ prova que $k_3\ge0$. Sua imparcialidade exige mais cuidado do que sugere a expressão “condição de suporte”. Finiteza de $k_1$ sob amostras de $q$ exige

$$
q\ll p:
\qquad
q(x)>0\Rightarrow p(x)>0.
$$

A identidade adicional

$$
\mathbb{E}_q[r]
=
\sum_{x:q(x)>0}q(x)\frac{p(x)}{q(x)}
=1
$$

também exige que $p$ não tenha massa fora do suporte de $q$, isto é, $p\ll q$. Portanto, a imparcialidade exata de $k_3$ nessa forma supõe suporte comum compatível — continuidade absoluta mútua na formulação geral. Se $p$ tiver massa onde $q=0$, a variável de controle não consegue vê-la; se $q>0$ onde $p=0$, o logaritmo diverge.

Distribuições softmax com logits finitos compartilham suporte completo. Truncamento rígido top-k ou top-p cria zeros, então a prova precisa ser reavaliada depois da transformação de geração, em vez de ser herdada pelo nome do estimador.

![Quando k3 ajuda e quando fica ruidoso](assets/rl-for-llm/en/module-06/M6_kl_variance_stress_EN.png)

Um exemplo sintético finito mostra os dois regimes. Para duas distribuições próximas de quatro pontos, $k_3$ tem desvio padrão pequeno. Com $q=(0{,}999,0{,}001)$ e $p=(0{,}9,0{,}1)$, um evento raro cria uma cauda pesada de razões: a KL exata continua finita, mas o desvio padrão de $k_3$ é cerca de $2{,}98$, comparado a cerca de $0{,}15$ para $k_1$. São momentos exatos de duas distribuições finitas, não um benchmark externo. Uma variável de controle pode reduzir localmente a variância sem tornar $k_3$ universalmente superior.

---

### Etapa 6.3.5 — Estimar um número e diferenciar o objetivo correto são tarefas distintas

As fórmulas $k_1$–$k_3$ respondem a uma pergunta sobre o **valor da KL**. O treinamento faz outra pergunta: como esse valor muda quando os parâmetros da política mudam? Quando esses parâmetros também determinam quais amostras são observadas, calcular a média das derivadas de números registrados não equivale a derivar sua esperança.

O Módulo 4 já forneceu a regra relevante. Há uma contribuição da mudança na distribuição dos resultados e outra da mudança do integrando para um resultado fixo. Agora podemos aplicar essa regra à KL, em vez de escolher uma perda apenas porque seus valores parecem convenientes.

**Comece com um prefixo fixo.** Mantenha $s$ fixo, considere a referência independente de $\theta$ e suponha que ambas as políticas atribuam probabilidade positiva a todas as ações num vocabulário finito. Escreva $c_\theta(a)=\log\pi_\theta(a\mid s)-\log\pi_{\mathrm{ref}}(a\mid s)$ e $g_\theta(a)=\nabla_\theta\log\pi_\theta(a\mid s)$. A quantidade a derivar é $D(\theta)=\mathbb E_{a\sim\pi_\theta}[c_\theta(a)]$. Aplicar a regra do Módulo 4 fornece

$$
\begin{aligned}
\nabla_\theta D(\theta)
&=\mathbb E_{a\sim\pi_\theta}
\left[c_\theta(a)g_\theta(a)+\nabla_\theta c_\theta(a)\right]\\
&=\mathbb E_{a\sim\pi_\theta}
\left[c_\theta(a)g_\theta(a)\right],
\qquad
\mathbb E_{a\sim\pi_\theta}[g_\theta(a)]=0.
\end{aligned}
$$

A segunda igualdade não autoriza descartar toda derivada direta. Aqui, essa derivada é $g_\theta(a)$ porque a referência é fixa, e sua esperança desaparece porque a política atual é normalizada. Incluímos ambos os termos antes de estabelecer que um deles tem média zero. Uma referência dependente de parâmetros, um suporte variável ou outra quantidade regularizada exigem uma nova demonstração.

**O que acontece quando o autograd diferencia apenas $k_1$?** Nesta notação, $k_1=c_\theta(a)$. Depois que a amostragem ocorre, o identificador da ação é dado fixo. O autograd pode diferenciar sua log-probabilidade, mas o identificador salvo não informa quantas vezes outras ações teriam sido amostradas sob outros parâmetros. Consequentemente, para amostras on-policy,

$$
\mathbb E_{a\sim\pi_\theta}[\nabla_\theta k_1(a)]
=
\mathbb E_{a\sim\pi_\theta}[g_\theta(a)]
=0.
$$

A média dos valores de $k_1$ estima corretamente a KL; a média de sua derivada direta escalar não é o gradiente geral da KL. Um lote finito pode produzir uma derivada diferente de zero, mas isso não recupera o termo ausente: é variação amostral em torno de uma esperança zero. Quando as distribuições coincidem, o gradiente verdadeiro também pode ser zero. A falha é a falta do sinal necessário fora desse caso especial.

A contribuição correta para um prefixo fixo acima é $c_\theta(a)g_\theta(a)$. Uma maneira de obtê-la é derivar o produto de um coeficiente $c_\theta(a)$ com stop-gradient e $\log\pi_\theta(a\mid s)$. O valor numérico desse produto substituto não precisa ser igual à KL. Seu propósito é produzir a derivada desejada, assim como uma perda REINFORCE é construída para gerar o gradiente apropriado.

**Como um $k_2$ enviesado em valor pode produzir o gradiente correto?** Sob as mesmas hipóteses, $k_2=\tfrac12 c_\theta(a)^2$; portanto, derivar diretamente fornece

$$
\mathbb E_{a\sim\pi_\theta}
\left[\nabla_\theta\frac12c_\theta(a)^2\right]
=
\mathbb E_{a\sim\pi_\theta}[c_\theta(a)g_\theta(a)]
=
\nabla_\theta D(\theta).
$$

Não há contradição: corresponder à esperança de um valor e corresponder à esperança de sua derivada são propriedades diferentes. O resultado supõe **prefixo fixo, referência fixa e amostras da política atual**. Reutilizar ações coletadas por outra política não preserva automaticamente o argumento. Nem uma derivada local correta resolve o problema sequencial.

**Agora restaure a sequência.** Considere a KL de uma resposta completa para um prompt fixo $x$. Para isolar a derivada, use um processo finito de geração com regras de parada compatíveis e suporte comum; inclua EOS quando ele for uma ação da política. A referência permanece fixa. Para uma resposta registrada, escreva $c_{\theta,t}=\log\pi_\theta(y_t\mid s_t)-\log\pi_{\mathrm{ref}}(y_t\mid s_t)$, $g_{\theta,t}=\nabla_\theta\log\pi_\theta(y_t\mid s_t)$ e $C_\theta(y)=\sum_t c_{\theta,t}$. Cada derivada mantém fixo o prefixo registrado. Mudanças na frequência de visita aos prefixos entram pela distribuição da resposta completa:

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{seq}}(\theta)
&=\mathbb E_{y\sim\pi_\theta}\left[
C_\theta(y)\sum_{t=1}^{T}g_{\theta,t}
+\sum_{t=1}^{T}g_{\theta,t}
\right]\\
&=\mathbb E_{y\sim\pi_\theta}\left[
C_\theta(y)\sum_{t=1}^{T}g_{\theta,t}
\right].
\end{aligned}
$$

Este é o argumento de prefixo fixo aplicado à resposta inteira como um único objeto aleatório. Novamente, o termo direto tem esperança zero: é o escore esperado de uma distribuição normalizada sobre respostas completas. Comprimento aleatório exige um modelo de término correto e condições que permitam diferenciar sob a esperança. Apenas descartar uma cauda não observada não estabelece essas condições.

Expandir o produto restante revela a dependência sequencial. O escore de um token inicial multiplica não apenas sua razão de log local, mas também razões de log posteriores. Sua escolha altera quais prefixos seguintes se tornam possíveis. Termos que ocorrem **antes** da ação atual já estão fixos pelo histórico e desaparecem na esperança condicional. Assim, o argumento de causalidade que produziu o retorno a partir do instante atual no Módulo 4 fornece

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{seq}}(\theta)
&=\mathbb E_{y\sim\pi_\theta}\left[
\sum_{t=1}^{T}
\left(\sum_{j=t}^{T}c_{\theta,j}\right)g_{\theta,t}
\right],\\
\nabla_\theta J_x(\theta)
&=\mathbb E_{y\sim\pi_\theta}\left[
\sum_{t=1}^{T}
\left(R(x,y)-\beta\sum_{j=t}^{T}c_{\theta,j}\right)g_{\theta,t}
\right].
\end{aligned}
$$

A segunda linha retorna à Etapa 6.3.1. A recompensa terminal $R(x,y)$ não depende diretamente dos parâmetros, $\gamma=1$ e KL entra com coeficiente $-\beta$. Temos agora um caminho consistente do objetivo regularizado ao gradiente. Uma perda substituta que implemente esse estimador trata o coeficiente calculado de cada escore como peso numérico; não diferencia o mesmo coeficiente uma segunda vez.

Em contraste, diferenciar uma soma de valores $k_2$ por token em prefixos salvos mantém apenas os produtos locais $c_{\theta,t}g_{\theta,t}$. Faltam as contribuições das razões de log posteriores. Somar sobre todo o vocabulário também dá a derivada exata da KL **condicional** num prefixo fixo, mas não diferencia, por si só, a distribuição dos prefixos visitados. Uma soma local exata não remove a parte sequencial do problema.

Não existe uma proibição geral de diferenciar estimadores. A obrigação é estabelecer qual objetivo e qual distribuição de amostragem uma derivada proposta representa. Para $k_1$, identificamos um termo ausente; para $k_2$, um resultado válido de prefixo fixo com limite claro; para uma sequência, a necessidade de considerar contribuições futuras. Tang e Munos e a análise posterior de regularização KL listadas nas fontes examinam essas distinções.

No percurso computacional deste módulo, $k_1$–$k_3$ permanecem **diagnósticos com stop-gradient e estimadores numéricos**. A derivação explica por que a perda de treinamento precisa ser projetada a partir do gradiente pretendido. Um escalar de diagnóstico e um substituto usado para atualizar parâmetros podem usar expressões relacionadas, mas respondem a perguntas diferentes.

> **Recorte de 2026-08-05.** A documentação atual do treinador PPO do TRL descreve `k1` como estimador de registro padrão e oferece `k3` como alternativa não negativa, caracterizada pela documentação como de menor variância. Isso é uma descrição de implementação, não um teorema universal: caudas pesadas de razão de probabilidades podem deixar $k_3$ muito mais ruidoso. A posição completa das políticas antiga, atual e de referência em PPO, DPO, RLOO e GRPO é abordada em *LLMs modernos*, Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)).

---

## Aula 6.4. A política de comportamento real durante a geração

Depois de estabelecer o que uma probabilidade significa, podemos reconstruir a distribuição da qual o gerador realmente amostrou. Temperatura e filtros afetam mais do que a variedade textual: eles determinam denominadores de razões de probabilidade e a cobertura disponível para um estimador.

### Etapa 6.4.1 — Softmax-base versus política após a decodificação

Seja $z_\theta(s)$ o vetor de logits emitido por um transformador. A distribuição-base

$$
\pi_\theta(\cdot\mid s)=\operatorname{softmax}(z_\theta(s))
$$

pode passar por:

- escala de temperatura;
- penalidades de repetição;
- proibições de tokens;
- restrições gramaticais;
- truncamento top-k, top-p ou min-p;
- EOS forçado ou proibido.

Seja $\psi$ o conjunto de todas as configurações e regras de geração. A política real de comportamento é

$$
\mu_{\theta,\psi}(\cdot\mid s)
=
\mathcal G_\psi[z_\theta(s)],
$$

que pode ser diferente de $\pi_\theta$.

![Dos logits à política de comportamento](assets/rl-for-llm/en/module-06/M6_decoding_policy_EN.png)

Transformers, do Hugging Face, separa processadores de logits de critérios de parada, enquanto vLLM expõe controles de temperatura, top-p, top-k, min-p, token de parada e string de parada. A ordem das operações faz parte da especificação do mecanismo. Portanto, “amostrado com top-p 0,9” é incompleto sem a versão e o restante da configuração.

---

### Etapa 6.4.2 — Temperatura positiva preserva suporte completo

Para $\tau>0$,

$$
\pi_{\theta,\tau}(v\mid s)
=
\frac{\exp(z_v/\tau)}{\sum_u\exp(z_u/\tau)}.
$$

Para logits finitos fixos:

- $\tau<1$ torna a distribuição mais concentrada;
- $\tau>1$ a torna mais plana;
- todo token mantém probabilidade positiva.

O último ponto importa para razões de probabilidade: temperatura positiva altera a massa, mas não o suporte. Essa é uma afirmação matemática sobre softmax com logits finitos; underflow numérico é outra questão. Suportes iguais não implicam distribuições iguais: políticas-base e escaladas por temperatura geralmente atribuem probabilidades diferentes aos mesmos tokens admissíveis. Temperatura zero é outra regra, normalmente `argmax` guloso, e não um membro comum da família softmax de temperatura positiva.

Uma log-probabilidade registrada sob temperatura $\tau$ é

$$
\log\pi_{\theta,\tau}(v\mid s)
=
\frac{z_v}{\tau}-\operatorname{LSE}(z/\tau).
$$

Armazenar a temperatura e depois recalcular log-probabilidades a partir de logits não escalados cria o denominador errado, ainda que o token selecionado seja perfeitamente válido sob ambas as distribuições.

No Módulo 4, a razão PPO inicial era um porque numerador e denominador descreviam a mesma política antes da atualização. Numerador de softmax-base e denominador de comportamento escalado por temperatura podem não dar um mesmo com pesos idênticos. Essa reponderação pode ser estudada, mas não é silenciosamente a mesma construção on-policy. Quando a política escalada por temperatura é a própria política otimizada, seu gradiente também precisa usar logits escalados e normalizados.

---

### Etapa 6.4.3 — Top-k e top-p são truncamento seguido de renormalização

Top-k retém os $k$ tokens mais prováveis:

$$
\widetilde p(v)
=
\frac{p(v)\mathbf 1\{v\in S_k\}}
{\sum_{u\in S_k}p(u)}.
$$

Top-p, ou amostragem de núcleo, ordena os tokens por probabilidade e escolhe o menor prefixo $S_p$ cuja massa atinge o limiar $p_0$:

$$
\sum_{v\in S_p}p(v)\ge p_0.
$$

A distribuição é então renormalizada sobre $S_p$. Amostragem de núcleo foi introduzida como maneira dinâmica de remover uma cauda pouco confiável; o tamanho do suporte muda de uma posição para outra.

Uma implementação reproduzível precisa especificar:

- como empates são desfeitos;
- se o token que ultrapassa o limiar é incluído;
- a ordem de top-k e top-p quando ambos são usados;
- se o truncamento ocorre antes ou depois da escala de temperatura.

Os exercícios usam ordenação decrescente estável, com IDs de token menores para desempatar, seguida de temperatura, depois top-k e, então, top-p.

Isso aprofunda a conexão com o Módulo 3. Temperatura positiva preserva a ordenação de logits finitos, então um conjunto top-k com a mesma regra de desempate permanece inalterado. A massa cumulativa de probabilidades, porém, muda: recalcular top-p depois de aplicar temperatura pode alterar o conjunto retido. Um token excluído por uma proibição fixa separada não reaparece apenas porque a temperatura mudou. A ordem das operações determina qual afirmação se aplica a uma execução.

---

### Etapa 6.4.4 — Divergência entre log-probabilidades e condição de suporte

Seja $S$ o conjunto de tokens retidos e

$$
Z_S=\sum_{v\in S}p(v).
$$

Para um token retido,

$$
\log\widetilde p(v)=\log p(v)-\log Z_S.
$$

Se o token foi amostrado de $\widetilde p$, mas o log armazenado foi $\log p(v)$, o denominador está errado por $-\log Z_S$. Para tokens fora de $S$,

$$
\widetilde p(v)=0,
$$

embora a softmax-base lhes atribua probabilidade positiva e finita.

Isso não é apenas um problema de arredondamento. Avaliar usando dados gerados por uma política de comportamento $\mu$ exige uma condição de suporte: todo evento da política alvo avaliado por razões de probabilidade precisa estar onde $\mu>0$. O truncamento rígido pode violar essa condição.

Por exemplo, suponha que a política de comportamento retenha tokens com massa-base total $0{,}85$. A log-probabilidade correta de cada token retido é maior que sua log-probabilidade-base por

$$
-\log 0{,}85\approx0{,}1625.
$$

O erro se repete em cada posição e é exponenciado numa razão de probabilidades de sequência.

Corrigir a log-probabilidade de uma ação retida e restaurar cobertura ausente são tarefas diferentes. A correção $-\log Z_S$ resolve a primeira. Ela não fornece observações para tokens fora de $S$. Como no Módulo 5, um cálculo mais preciso em registros existentes não transforma um resultado não observado em observado. Mesmo com suporte compartilhado, probabilidades comportamentais pequenas e razões grandes podem produzir alta variância: um peso bem definido ainda não é uma estimativa confiável com amostra finita.

---

### Etapa 6.4.5 — Uma regra prática de consistência

Não existe um mandamento universal de que “top-p é sempre proibido durante o treinamento”. A regra mais precisa é:

> **Identifique a política que coletou os dados, a política que está sendo otimizada e por que as probabilidades armazenadas justificam o estimador escolhido.**

As duas políticas não precisam ser idênticas. A descrição da fonte de dados precisa corresponder às probabilidades reais. Quando o alvo difere, essa diferença exige tratamento matemático sob as condições de suporte pertinentes. Um denominador local correto, por si só, não constitui uma correção off-policy completa para uma sequência.

O regime mais simples usa suporte completo, temperatura positiva fixa e nenhum truncamento rígido. Então, uma razão está definida para cada token amostrado, e os suportes da distribuição-base e da política de comportamento coincidem.

Quando há truncamento, o sistema precisa:

1. registrar a log-probabilidade depois de todas as transformações;
2. armazenar os parâmetros e a ordem das transformações;
3. definir se está otimizando a política-base ou a política transformada;
4. verificar a condição de suporte do estimador pretendido;
5. considerar a dependência discreta dos limites top-k/top-p em relação aos logits.

Decodificação gulosa e busca em feixe são procedimentos de busca, não amostragem comum de uma política estocástica de suporte completo. São úteis no momento da inferência, mas exigem uma formalização separada para REINFORCE ou PPO padrão. Best-of-N e busca guiada por verificador são abordados no Módulo 10.

---

## Aula 6.5. Um contrato de rollout para RL com recompensas verificáveis

As distinções anteriores agora se tornam um registro de rollout. Ele precisa preservar informação suficiente para que o treinador recupere o significado de cada ação, probabilidade e limite de episódio — não apenas o texto que por acaso foi gerado.

### Etapa 6.5.1 — Um sistema com cinco componentes

Uma configuração limpa de aprendizado por reforço com recompensas verificáveis (RLVR) pode ser dividida em cinco funções:

1. **Amostrador de prompts** escolhe os estados iniciais.
2. **Motor de rollout** gera respostas segundo a política de comportamento real.
3. **Verificador ou modelo de recompensa** calcula o feedback.
4. **Treinador** recalcula as log-probabilidades atuais e de referência e atualiza os parâmetros.
5. **Sincronização de pesos** envia uma nova versão da política ao motor.

Essa divisão revela três tipos de atraso: os prompts podem ser selecionados de antemão; a recompensa pode ser avaliada de forma assíncrona; e o motor pode continuar gerando com uma versão antiga dos pesos. O Módulo 12 trata da infraestrutura distribuída. O objetivo imediato é identificar os dados sem os quais nem sequer se consegue definir o objetivo de treinamento.

---

### Etapa 6.5.2 — Um esquema mínimo de lote

Um item de rollout costuma precisar destes campos:

| Campo | Por que é necessário |
|---|---|
| `prompt_id` e prompt bruto | reprodutibilidade e análise de cobertura |
| `prompt_ids` | contexto inicial exato após tokenização |
| `response_ids` | ações da política, incluindo tokens especiais conforme a convenção adotada |
| `attention_mask` | posições válidas na entrada |
| `response_mask` | posições incluídas na perda da política |
| `old_logprobs` | denominador correspondente à política real de comportamento |
| `ref_logprobs` ou versão da política de referência | cálculo de KL e nova pontuação |
| `reward_raw` | recompensa bruta da tarefa |
| termos adicionais de recompensa | comprimento, formato, shaping e KL mantidos separados |
| `terminated`, `truncated`, `stop_reason` | tratamento correto dos limites do episódio |
| `sampling_config` | temperatura, truncamento, regras de parada e semente |
| `policy_version` | pesos que geraram a resposta |
| metadados do verificador | versão, resultado e diagnósticos |

Alguns campos podem ser reconstruídos, mas isso aumenta a dependência de versões externas. Retokenizar uma string depois de uma atualização do template pode alterar a sequência; por isso, é mais seguro guardar os identificadores dos tokens.

É preferível armazenar log-probabilidades por token em vez de apenas uma soma por sequência: PPO, máscaras, análise de comprimento e diagnósticos locais precisam das informações posicionais.

Siga uma resposta pelo registro. O gerador cria `response_ids`, registra as probabilidades das escolhas reais e informa por que a geração parou. O verificador acrescenta uma pontuação e os metadados da própria versão sem reescrever a origem das ações. O treinador recebe uma trajetória já executada, constrói uma máscara alinhada e recalcula as log-probabilidades atuais e, quando necessário, os valores de referência. Reavaliar com o modelo de hoje não muda qual política produziu originalmente a resposta. O registro preserva essa distinção entre os dados observados e sua avaliação atual.

---

### Etapa 6.5.3 — Onde a concatenação determinística deixa de bastar

Para uma resposta simples, sem ferramentas, o ambiente pode realmente implementar

$$
s_{t+1}=s_t\oplus a_t.
$$

Um verificador atribui a recompensa terminal depois da trajetória. Nessa aproximação, a maior parte da aleatoriedade da resposta vem da política e da seleção do prompt.

Quando uma ação invoca uma ferramenta, porém,

$$
P(s_{t+1}\mid s_t,a_t)
$$

pode depender da aleatoriedade de um navegador, sistema de arquivos, rede, usuário ou simulador. A saída da ferramenta é uma observação, não um token escolhido livremente pelo modelo. Ela não deve ser incluída em `response_mask` como ação da política só por aparecer dentro de uma transcrição serializada.

Essa distinção prepara um tema central do Módulo 11: a máscara do gradiente precisa separar as ações do agente das observações do ambiente.

---

### Etapa 6.5.4 — Prática de nível B: logits reais de um modelo 0,6B

Os dois notebooks específicos de linguagem estão disponíveis na [página de prática executável](/courses/rl-for-llm/module-06/notebooks/). Eles compartilham o núcleo computacional, mas têm explicações e rótulos escritos separadamente. Há três perfis: `smoke`, `full` e `real-model`. A versão canônica executa apenas os perfis sintéticos locais; o download de pesos vem desativado por padrão (`RUN_REAL_MODEL=False`). Assim, a verificação de lançamento funciona sem conexão e é reprodutível, sem apresentar como validado um ramo de modelo que não foi executado.

O perfil opcional `real-model` usa a entrada pública de pesos abertos `Qwen/Qwen3-0.6B`, configurada em `configs/models.yaml`. A ficha oficial do modelo informa que se trata de um modelo causal de linguagem 0,6B, com 28 camadas e contexto de 32.768 tokens, e observa que versões do Transformers anteriores à 4.51.0 não reconhecem `qwen3`. São propriedades registradas na ficha do modelo, não uma afirmação de que ele seja o melhor ou adequado a toda tarefa.

A execução opcional:

1. aplica o template de chat e guarda os `prompt_ids` exatos;
2. gera uma resposta curta com `return_dict_in_generate=True` e `output_scores=True`;
3. obtém as pontuações dos tokens selecionados por `compute_transition_scores(..., normalize_logits=True)`;
4. reavalia independentemente os mesmos prefixos registrados e confere o deslocamento de um token; as probabilidades são comparadas sob transformações correspondentes, como na Etapa 6.2.5;
5. calcula soma, média e PPL somente sobre `response_mask`;
6. compara a KL condicional exata entre duas distribuições com temperatura nos prefixos visitados;
7. mede o suporte de top-p e sua correção de renormalização;
8. monta um registro JSON mínimo de rollout com metadados resolvidos do software e da geração.

Uma chamada direta a `transformers.generate()` retorna sequências e pontuações de forma confiável, mas não fornece um contrato de `stop_reason` pronto para produção equivalente ao motivo de término de um motor de serving. Por isso, o notebook marca o motivo como **inferido** a partir de EOS e do comprimento gerado. Quando for necessário um motivo explícito, use uma API de serving que o forneça e registre a versão dessa API.

O perfil real registra as revisões resolvidas do modelo e do tokenizador, o modo do template de chat, as versões das bibliotecas, o dispositivo, o tipo numérico, as configurações de geração e a semente aleatória. As saídas podem mudar com qualquer um desses elementos; as asserções verificam alinhamento e identidades de probabilidade, não uma resposta textual predeterminada.

Isso descreve uma rota opcional de verificação, não um substituto para executá-la. Comparar distribuições-base e comparar distribuições de geração após transformações respondem a perguntas diferentes; cada execução precisa dizer qual delas está testando. Extrair um tensor com sucesso, por si só, não valida a KL em nível de sequência nem o gradiente de um algoritmo de treinamento posterior.

### Etapa 6.5.5 — Mapa do módulo

O fluxo central de dados agora é

$$
\text{logits}
\longrightarrow
\text{política de geração real}
\longrightarrow
\text{tokens e log-probabilidades antigas}
\longrightarrow
\text{recompensa}
\longrightarrow
\text{nova pontuação pelas políticas atual e de referência}.
$$

Sete perguntas bastam para auditar uma implementação:

1. Quais são o estado e a ação?
2. O que conta como término e o que conta como truncamento?
3. De qual posição dos logits veio a probabilidade de cada token?
4. Quais posições pertencem a `response_mask`?
5. Qual política realmente amostrou as ações, depois de todas as transformações?
6. Cada `old_logprob` armazenada corresponde a essa política?
7. Foram registradas as versões do modelo e do tokenizador, o template e o motivo de parada?

Três equações devem poder ser recuperadas sem consulta:

$$
\log\pi(y\mid x)=\sum_t\log\pi(y_t\mid x,y_{<t}),
$$

$$
D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})
=\mathbb{E}_{y\sim\pi}\left[\log\pi(y)-\log\pi_{\mathrm{ref}}(y)\right],
$$

$$
\log\widetilde p(v)=\log p(v)-\log Z_S
\quad\text{para }v\in S.
$$

O Módulo 7 preenche o próximo bloco do sistema: de onde vem a recompensa, como os dados de preferência são construídos, como funciona o modelo de Bradley–Terry e por que a qualidade de um modelo de recompensa não pode ser reduzida a um único número de acurácia em dados de validação.

---

## Roteiro de prática

O conjunto principal contém [20 exercícios](/courses/rl-for-llm/module-06/exercises/): 8 questões conceituais, 6 problemas analíticos e 6 microtarefas de programação. Outras [12 questões de quiz](/courses/rl-for-llm/module-06/tests/) abordam semântica de parada, contabilização de EOS, ordem dos processadores, suporte dos estimadores e mascaramento das observações de ferramentas. As soluções comentadas dos exercícios são expandidas sob solicitação.

## Fontes e leituras complementares

As referências abaixo dão suporte às afirmações matemáticas e de implementação do módulo. O escopo e as limitações são indicados junto às explicações pertinentes. A referência factual do curso foi mantida; a referência do vLLM, versionada separadamente, deixa explícito por que o nome de um campo não determina a semântica universal das probabilidades.

1. [Hugging Face Transformers: Generation](https://huggingface.co/docs/transformers/main_classes/text_generation) — `compute_transition_scores`, estruturas das pontuações de geração e `normalize_logits`; usada para a verificação cruzada dos tokens selecionados.
2. [Hugging Face Transformers: utilitários internos de geração](https://huggingface.co/docs/transformers/internal/generation_utils) — separação entre processadores de logits e critérios de parada. A API não define por você a semântica de um limite para RL.
3. [vLLM SamplingParams](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/) — temperatura, top-k/top-p, regras de parada e `logprobs`; o token amostrado está incluído e `-1` solicita log-probabilidades de todo o vocabulário, sujeitas aos limites do motor.
4. [John Schulman, “Approximating KL Divergence”](https://joschu.net/blog/kl-approx.html) — estimadores de valor k1, k2 e k3. Suporte e comportamento nas caudas ainda precisam ser verificados explicitamente.
5. [Tang & Munos, “On a few pitfalls in KL divergence gradient estimation for RL”](https://arxiv.org/abs/2506.09477) — por que uma expectativa escalar correta não produz automaticamente o gradiente de KL pretendido.
6. [“Rethinking KL Regularization in RLHF: From Value Estimation to Gradient Optimization”](https://arxiv.org/abs/2510.01555) — análises adicionais de suporte, variância e diferenças entre valor e gradiente.
7. [Holtzman et al., “The Curious Case of Neural Text Degeneration”](https://arxiv.org/abs/1904.09751) — artigo original sobre amostragem nucleus; define o mecanismo, mas não torna uma configuração top-p universalmente adequada para RL.
8. [Ficha oficial do Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — metadados de arquitetura e requisito do Transformers para o modelo opcional de pesos abertos.
9. [vLLM 0.11.1: `logprobs_mode`](https://docs.vllm.ai/en/v0.11.1/api/vllm/config/#vllm.config.ModelConfig.logprobs_mode) — distinção versionada entre `raw_logprobs` e `processed_logprobs`; a cobertura de saída, sozinha, não especifica qual distribuição foi pontuada.

Para links mais detalhados dentro da série:

- *Teoria da Informação para ML*, Módulo 3 “Entropia cruzada e divergência KL” ([abrir módulo](/courses/information-theory-for-ml/module-03/)) — entropia, entropia cruzada, KL e perplexidade;
- *Teoria da Informação para ML*, Módulo 8 “Entropia máxima, modelos exponenciais e regularização KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)) — lógica variacional de uma âncora KL;
- *LLMs modernos*, Módulo 2 “Tokenização e embeddings” ([abrir módulo](/courses/modern-llms/module-02/)) — tokenizadores, tokens especiais e templates;
- *LLMs modernos*, Módulo 10 “Caches KV e inferência eficiente” ([abrir módulo](/courses/modern-llms/module-10/)) — mecânica de geração eficiente;
- *LLMs modernos*, Módulo 14 “Aprendizado com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)) — papéis das políticas antiga, atual e de referência no ciclo de treinamento completo.

