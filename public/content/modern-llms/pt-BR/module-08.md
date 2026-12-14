# Módulo 8. Além do Transformer: SSMs, Mamba e modelos híbridos de sequência

*Curso “Modern LLMs” · Aula do Módulo 8 · edição 2026.10.25*

> **Sobre este módulo.** A atenção softmax mantém o passado como um cache KV endereçável. Isso preserva posições acessíveis separadamente, mas o cache cresce a cada token. Um **modelo de espaço de estados (SSM)** faz o compromisso oposto: após cada token, atualiza um estado de tamanho fixo. Começaremos com um sistema linear contínuo e a discretização exata por retenção de ordem zero, depois passaremos pela seletividade do Mamba, pela dualidade de espaço de estados do Mamba-2, por memórias com regra delta e por arquiteturas híbridas atuais. A pergunta recorrente não é se a recorrência “supera” a atenção. É **quais partes do passado podem ser comprimidas em um estado fixo e quais ainda exigem armazenamento endereçável**.
>
> **Pré-requisitos.** O Módulo 5 apresentou a geometria do cache KV; o Módulo 6 cobriu o bloco residual; o Módulo 7 é útil para os híbridos MoE mais adiante na aula. Tudo que é necessário ao argumento é reapresentado aqui.

---

### Caminhos de leitura

**Primeira leitura:** seção 1 → seções 3–4 → seções 6–11 → seção 19, seguidas dos [testes existentes do módulo](/courses/modern-llms/module-08/tests/). Na seção 4, compreenda primeiro a recorrência discreta e suas matrizes; deixe a derivação dos coeficientes exatos e o [exercício E1](/courses/modern-llms/module-08/exercises/) para a segunda leitura. Os exercícios E2–E3 na mesma página fornecem os primeiros cálculos de memória. Acompanhe a mudança de uma lista de tokens anteriores para um estado fixo e depois estude escrita, esquecimento e híbridos. Retorne aos números de memória iniciais ao chegar à seção 10.

**Segunda leitura:** seções 4–5, seção 7 e seções 12 e 14 com o [notebook do módulo](/courses/modern-llms/module-08/notebooks/). Derive a atualização discreta e teste composição, limites de blocos e limites numéricos.

**Consulta:** seções 2, 15 e 20 fornecem história, especificações de modelos e fontes. Elas introduzem nomes como indicações; os mecanismos são desenvolvidos nas seções 3–11.

## 1. Dois custos de um contexto longo

Um Transformer paga pelo comprimento em dois lugares relacionados, porém diferentes. Durante o prefill denso, a atenção considera pares de tokens e sua aritmética central é quadrática no comprimento da sequência. Durante o decode autorregressivo, cada nova consulta lê as chaves e os valores acumulados, portanto tanto o trabalho por etapa quanto o tamanho do cache crescem com o contexto anterior.

Nos módulos anteriores, geralmente acompanhamos uma representação de token pela profundidade da rede. Cada bloco lia o fluxo residual e acrescentava uma atualização. Aqui olhamos em outra direção: mantemos uma camada fixa e perguntamos o que ela transporta de um token para o seguinte. Esse estado entre posições da sequência é distinto da representação passada entre camadas.

Um SSM armazena o histórico em outra forma:

$$
h_t=f(h_{t-1},x_t),
$$

em que $h_t$ tem dimensões fixas. Cada novo token altera o conteúdo desse estado em vez de acrescentar um registro armazenado separadamente. Com as dimensões das camadas fixas, a sequência exige trabalho linear para ser processada, e o cache recorrente não se expande à medida que a conversa continua. Essa é uma afirmação sobre estado de inferência; manter cálculos intermediários para treinamento é uma questão separada de memória.

Essa economia de recursos não é gratuita. Um cache KV se assemelha a uma coleção indexada: uma consulta posterior pode apontar para um registro específico. Um estado recorrente se aproxima mais de um resumo continuamente reescrito. Ele pode preservar as estatísticas que o treinamento torna úteis, mas fatos independentes podem interferir entre si, e a recuperação exata arbitrária não vem de graça.

Nosso primeiro cálculo de memória já mostra por que a alternativa importa. Para uma pilha de 32 camadas no estilo Mamba com $d_{inner}=8192$, $d_{state}=16$, largura de convolução quatro e estado bf16, o cache principal de SSM ocupa 8 MiB e o cache de convolução causal ocupa outros 2 MiB. O cache fixo completo é, portanto, de 10 MiB. Um cache Transformer de referência com 128 KiB por token atinge o mesmo tamanho após apenas 80 tokens.

Para uma geometria didática semelhante à do Mamba-2 com $d_{state}=128$, o cache completo é de 66,0625 MiB. O ponto de cruzamento exato é 528,5 tokens; o token 529 é a primeira posição inteira além dele. Esses valores não são constantes universais de modelos. Eles demonstram por que o contrato de cache deve incluir todo estado persistente, não apenas o tensor chamado `ssm_state`.

## 2. Da teoria de controle aos modelos híbridos de linguagem

![VIZ m8/01 — o segundo ramo arquitetural](assets/modern-llms/en/module-08/m8_01_ssm_timeline.svg)
*Sistemas clássicos de espaço de estados → HiPPO/S4 → Mamba seletivo → Mamba-2/SSD e DeltaNet → híbridos Jamba, Falcon-H1, Qwen3.5 e Kimi → novos ramos recorrentes e esparsos em 2026.*

Sistemas de espaço de estados antecedem em muito os modelos neurais de linguagem. Em controle e filtragem, um estado oculto compacto é projetado para reter o necessário à previsão futura. **S4 — Structured State Spaces for Sequence Modeling** levou essa ideia aos modelos profundos de sequência e usou dinâmicas estruturadas para tornar tratáveis convoluções muito longas.

A fraqueza dos primeiros SSMs aprendidos não era simplesmente o comprimento da memória. Sua lei de atualização mudava pouco com o conteúdo. O **Mamba** tornou o mapeamento de entrada, o mapeamento de saída e o tamanho efetivo do passo dependentes do token atual. O modelo podia então decidir que um símbolo deveria ser registrado fortemente enquanto outro deveria passar com pouco efeito. Uma varredura seletiva sensível ao hardware tornou prática essa recorrência dependente da entrada em GPUs. O artigo relata melhora de vazão de até cinco vezes em relação às configurações Transformer comparadas; esse é um resultado da implementação e do protocolo dos autores, não um multiplicador genérico para toda pilha.

O **Mamba-2** introduziu a **dualidade de espaço de estados (SSD)**. Para uma classe estruturada de transições, o mesmo operador de sequência pode ser expresso como uma recorrência ou como uma matriz mascarada semisseparável, intimamente relacionada à atenção linear. Isso abriu caminho para trabalho matricial denso dentro de blocos, transportando apenas estado compacto entre seus limites. Os autores relatam aceleração de 2–8 vezes na camada central em relação ao Mamba-1 em suas configurações.

Em paralelo, pesquisas em atenção linear revisitaram como a memória deveria ser escrita. O artigo **DeltaNet** de junho de 2024 desenvolveu treinamento paralelo eficiente para uma memória que usa a regra delta para corrigir uma associação existente em vez de apenas somar outro produto externo. O **Gated DeltaNet**, publicado depois em dezembro de 2024, combinou esse mecanismo com esquecimento adaptativo.

Grandes sistemas então convergiram para híbridos, em vez de uma substituição universal. Jamba intercalou componentes Transformer, Mamba e MoE. Falcon-H1 executou Mamba-2 e atenção em paralelo. Qwen3.5 usou três camadas Gated DeltaNet seguidas por uma camada de atenção completa em cada unidade repetida. Kimi K3 combinou 69 camadas KDA com 24 camadas Gated MLA. A lição recorrente de projeto é mais duradoura que qualquer proporção específica: **o estado fixo é atraente como portador de baixo custo, enquanto mecanismos endereçáveis são mantidos onde a compressão não basta**.

## 3. Três leituras da mesma recorrência

Há três maneiras úteis de examinar uma memória compacta. Podemos especificar como seu estado evolui, perguntar quais escalas de tempo essa evolução preserva ou organizar o estado para armazenar associações. As duas primeiras perspectivas descrevem o mesmo sistema linear. A terceira introduz uma construção relacionada de memória matricial; a SSD nos dirá depois quando há uma correspondência precisa.

### Um sistema dinâmico

O tempo contínuo pode parecer um ponto de partida estranho para um fluxo de tokens. Seu valor é nos dar uma linguagem para taxas de mudança e decaimento. Podemos especificar essas taxas primeiro e depois perguntar o que elas fazem ao longo de um passo discreto. Esse é um modelo de dinâmica interna, não uma hipótese de que os intervalos entre palavras escritas sejam intervalos de tempo físico.

Um SSM linear contínuo é:

$$
\dot h(t)=Ah(t)+Bx(t),
\qquad
y(t)=Ch(t)+Dx(t).
$$

$A$ controla a evolução interna, $B$ escreve a entrada, $C$ lê o estado e $D$ fornece um caminho direto da entrada à saída.

Atualizar a memória e ler uma saída dela são operações separadas. Informações armazenadas anteriormente podem evoluir mesmo quando nenhuma nova entrada chega. A entrada atual contribui para essa evolução, enquanto a leitura determina qual parte do estado resultante é exposta. O caminho direto também permite que a entrada atual afete a saída sem primeiro ser armazenada.

O estado $h\in\mathbb R^n$, a entrada $x\in\mathbb R^p$ e a saída $y\in\mathbb R^r$ fixam as dimensões das matrizes: $A:n\times n$, $B:n\times p$, $C:r\times n$ e $D:r\times p$. O ponto indica uma derivada em tempo contínuo; tokens, por sua vez, indexarão atualizações discretas.

### Um conjunto de filtros temporais

Se todo autovalor de $A$ tiver parte real negativa, o estado sem estímulo externo tende a zero com o tempo: o sistema é assintoticamente estável. Isso não exige que cada coordenada diminua monotonicamente; uma matriz geral pode produzir crescimento transitório. Nos exemplos diagonais abaixo, coeficientes negativos individuais definem diretamente diferentes tempos de decaimento. O sistema pode então ser interpretado como um conjunto de filtros temporais rápidos e lentos.

A perspectiva de filtros não é um mecanismo adicional associado à dinâmica. Ela descreve o mesmo cálculo em termos de por quanto tempo uma entrada continua a influenciar a saída. Taxas diferentes de decaimento permitem que um único estado responda a mudanças recentes enquanto mantém vestígios de um histórico mais longo.

### Uma memória associativa

Agora faça uma pergunta mais específica sobre memória: como um estado pode manter uma relação entre uma chave e um valor? Uma matriz fornece uma resposta. Em vez de alocar uma nova linha em uma tabela KV crescente, cada escrita muda o mesmo array que já representa associações anteriores.

Uma memória de atenção linear é frequentemente escrita como:

$$
S_t=S_{t-1}+v_tk_t^\top,
\qquad y_t=S_tq_t.
$$

A chave seleciona uma direção de escrita, o valor fornece o conteúdo e a consulta lê a matriz resultante. Essa leitura combina contribuições armazenadas em um objeto compartilhado em vez de recuperar uma linha isolada. Direções de chave não ortogonais podem, portanto, interferir umas nas outras. A seção 9 examinará essa interferência explicitamente.

Para a forma associativa, $k_t,q_t\in\mathbb R^{d_k}$, $v_t\in\mathbb R^{d_v}$ e $S_t\in\mathbb R^{d_v\times d_k}$. O produto externo escreve uma associação; a multiplicação pela consulta lê um vetor do tamanho de um valor. Essa é atenção linear não normalizada, sem softmax.

Essas perspectivas são complementares. A dinâmica explica estabilidade e esquecimento; filtros explicam escalas de tempo; memória associativa explica escrita e recuperação. O Mamba-2 torna essa conexão mais que retórica para sua classe estruturada de operadores.

## 4. Discretização com retenção de ordem zero

Depois de escolher uma descrição contínua, precisamos transformá-la em uma operação realizada uma vez por elemento de entrada. Poderíamos ter definido diretamente uma recorrência discreta; derivá-la de um sistema contínuo, em vez disso, torna seus coeficientes interpretáveis. A pergunta é o que acontece ao estado existente e quanto a nova entrada contribui durante um único passo. Na **retenção de ordem zero (ZOH)**, a entrada é tratada como constante por um intervalo de duração $\Delta$.

Essa duração é um passo na dinâmica interna do modelo. Manter a entrada fixa não congela o estado: ele continua evoluindo durante todo o intervalo, sob sua dinâmica anterior e a entrada sustentada. Ao final do intervalo, a atualização se separa em dois termos:

$$
h_t=\bar A h_{t-1}+\bar Bx_t,
$$

As barras distinguem matrizes discretas de um passo do sistema contínuo: $\bar A$ propaga o estado anterior, enquanto $\bar B$ acrescenta a entrada atual. O primeiro termo transporta o passado; o segundo contabiliza a entrada presente. Mas essa entrada não é aplicada apenas no instante final. Uma contribuição introduzida cedo no intervalo também evolui antes que ele termine. O coeficiente exato de escrita precisa reunir todas essas contribuições. A recorrência basta para uma primeira leitura do Mamba; as equações seguintes explicam a origem dos coeficientes:

$$
\bar A=e^{\Delta A},
\qquad
\bar B=\int_0^\Delta e^{uA}B\,du.
\quad (\text{any }A)
$$

Para $A$ invertível, a integral é igual a $A^{-1}(e^{\Delta A}-I)B$. A integral também cobre matrizes singulares. Os exemplos numéricos definem o caminho direto $D$ como zero.

A exponencial matricial propaga o estado existente por todo o intervalo. A integral acumula a entrada mantida constante, permitindo que cada contribuição evolua pelo tempo restante. Assim, o coeficiente de escrita depende tanto da dinâmica quanto do comprimento do passo; não é apenas o mapeamento de entrada multiplicado por uma duração.

Para $A$ diagonal, o cálculo é feito elemento a elemento. Quando uma entrada diagonal é zero, a expressão de $\bar B$ parece singular, mas o limite está bem definido:

$$
\lim_{a\to0}\frac{e^{\Delta a}-1}{a}=\Delta.
$$

O código do módulo trata esse limite explicitamente para que um modo zero raro não crie um `NaN` oculto.

A fórmula ZOH exata e uma parametrização de produção do Mamba não são o mesmo objeto. Na implementação aberta do Mamba-2, a atualização de entrada usa um termo da forma $\Delta Bx$ dentro de sua formulação eficiente, em vez de materializar a matriz exata de entrada ZOH acima. O modelo contínuo fornece intuição; a arquitetura escolhe uma atualização discreta treinável que pode ser implementada eficientemente.

A precisão em relação a um sistema contínuo prescrito é, portanto, uma pergunta diferente da qualidade de um modelo de linguagem treinado. Um modelo com outra atualização discreta é treinado com essa atualização em vigor. O próximo exemplo isola a primeira pergunta: quanto dois coeficientes de entrada diferem quando a dinâmica contínua original e o passo são mantidos fixos.

## 5. Exemplo resolvido: o custo de substituir a ZOH exata por $\Delta B$

Considere um modo escalar estável:

$$
a=-1,
\qquad B=1.
$$

O coeficiente exato de entrada é:

$$
\bar B_{ZOH}=1-e^{-\Delta},
$$

enquanto a aproximação de passo pequeno é $\Delta$. Seu erro relativo é:

$$
\varepsilon(\Delta)=\frac{\Delta}{1-e^{-\Delta}}-1.
$$

| $\Delta$ | Exato | Aproximação | Erro relativo |
|---:|---:|---:|---:|
| 0,1 | 0,09516 | 0,1 | 5,08% |
| 0,5 | 0,39347 | 0,5 | 27,07% |
| 1,0 | 0,63212 | 1,0 | 58,20% |

Resolver:

$$
\frac{\Delta}{1-e^{-\Delta}}-1=0.1
$$

fornece:

$$
\boxed{\Delta\approx0.193747558}.
$$

O ponto não é que todo SSM seletivo deva implementar a ZOH completa. É que $\Delta B$ e o coeficiente exato para entrada mantida constante são afirmações distintas; uma aula ou base de código deve dizer qual utiliza.

![VIZ m8/03 — discretização à mão](assets/modern-llms/en/module-08/m8_03_zoh_trace.svg)
*Um percurso ZOH exato com dois modos, o limite de autovalor zero e o crescimento do erro de aproximação de $\Delta B$.*

## 6. O que a seletividade muda no Mamba

Um sistema linear invariante no tempo já responde ao conteúdo: vetores de entrada diferentes produzem atualizações diferentes. O que permanece fixo é a regra que escreve a entrada, transporta o estado antigo e lê o resultado. A seletividade permite que o conteúdo influencie essas próprias regras. Um nome, um colchete de fechamento e um artigo frequente podem exigir tratamentos diferentes da memória, não apenas vetores diferentes passando pelo mesmo tratamento. O Mamba prevê mapeamentos de escrita e leitura e um passo positivo a partir da entrada atual. Aqui, $\operatorname{softplus}(u)=\log(1+e^u)$ garante um passo positivo; a expressão é esquemática:

$$
B_t=B(x_t),
\qquad C_t=C(x_t),
\qquad \Delta_t=\operatorname{softplus}(W_\Delta x_t).
$$

$B_t$ controla a escrita, $C_t$ controla a leitura e $\Delta_t$ define quanto o sistema avança em sua dinâmica interna. Para os modos diagonais estáveis considerados aqui, um passo maior atenua mais fortemente o estado anterior; um menor o mantém mais próximo de seu valor anterior. O tamanho da mudança final também depende da nova entrada, portanto um passo maior não precisa significar uma norma maior da atualização. Mudar o mapeamento de leitura pode expor características diferentes da mesma memória sem primeiro reescrevê-la por completo.

Os três papéis do modelo linear — transportar, escrever e ler — continuam reconhecíveis, mas seu uso agora depende do conteúdo. A recorrência é apenas a operação central do bloco neural, porém: sua entrada também precisa ser preparada e sua saída passada adiante.

Uma pequena convolução causal em profundidade aparece antes da recorrência seletiva. É melhor entendê-la como um viés indutivo local explícito, não como evidência de que a recorrência não possa representar ordem. A convolução trata padrões próximos a baixo custo; o SSM transporta dinâmicas mais longas.

Esse caminho local também possui estado persistente durante o decode. Uma implementação de atendimento deve manter tanto o tensor SSM quanto a cauda da convolução. Qualquer estimativa de memória que conte apenas o primeiro é incompleta.

![VIZ m8/04 — um bloco Mamba seletivo](assets/modern-llms/en/module-08/m8_04_mamba_block.svg)
*A projeção de entrada divide um caminho local e um gate; a convolução alimenta o SSM seletivo, cuja saída é multiplicada pelo gate. Os dois caches persistentes são mostrados separadamente.*

## 7. Mamba-2 e o alcance da dualidade de espaço de estados

Durante a geração, a recorrência se ajusta à carga de trabalho: chega um novo token, o estado é atualizado e uma saída é lida. Durante o treinamento, a camada já tem representações de entrada para toda a sequência. Seus estados ainda precisam ser avaliados um por vez ou a mesma dependência do passado pode ser organizada de outra maneira?

O Mamba-1 já usa uma varredura seletiva paralela. O Mamba-2 não introduz a recorrência paralela do zero; ele conecta uma estrutura específica de transição a um cálculo matricial especialmente útil. Sua matriz de sequência é semisseparável, uma propriedade que interpretaremos acompanhando como uma entrada chega a uma saída posterior. O mesmo operador estruturado pode ser avaliado como:

1. uma recorrência sequencial;
2. uma varredura paralela associativa;
3. um cálculo matricial em blocos semelhante à atenção linear mascarada.

O obstáculo aparente é que cada estado precisa do anterior. Mas um estado e a descrição de uma transformação são objetos diferentes. Depois que os coeficientes de transição são calculados a partir da sequência de entrada, duas transformações vizinhas podem ser compostas sem conhecer o estado que entrará nelas. Sua composição é outra transformação, com exatamente o efeito de aplicar a primeira e depois a segunda.

Uma *varredura* (*scan*) calcula cada estado de prefixo, não apenas o estado final. Represente o passo afim $h\mapsto ah+b$ por $(a,b)$. A composição fornece:
$$
(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,\;a_2b_1+b_2).
$$
A associatividade permite reagrupar, não reordenar: $(2,1)$ seguido de $(3,4)$ produz $(6,7)$, enquanto a ordem inversa produz $(6,9)$.

Podemos, portanto, combinar pares vizinhos e depois trechos maiores para obter a transformação associada a cada prefixo. Aplicar cada transformação de prefixo ao estado inicial fornece o estado correspondente. A dependência do passado não desapareceu. O que mudou foi a programação da composição das transformações, permitindo trabalho paralelo e preservando a ordem dos tokens.

Uma segunda perspectiva pergunta quanto cada entrada contribui para cada saída posterior. Expandir a recorrência produz uma matriz de conexões entre posições da sequência. Para esse cálculo, trate os coeficientes da sequência atual como já conhecidos. Isso não torna o modelo seletivo completo linear na entrada original: os próprios coeficientes podem depender da entrada.

Para essa representação, considere entrada escalar $x_t$ e saída $y_t$, estado $h_t\in\mathbb R^n$ e vetores $B_t,C_t\in\mathbb R^n$. A leitura é $y_t=C_t^\top h_t$; o vetor $C_t$ representa a linha de leitura usada na seção 3. Com transição $a_tI$ e estado inicial zero, o coeficiente que mapeia a entrada $j$ para a saída $i\ge j$ é:
$$
M_{ij}=C_i^\top B_j\prod_{r=j+1}^{i}a_r.
$$
Leia a equação como a jornada de uma única contribuição. O vetor de escrita na posição anterior coloca a entrada escalar no estado. Cada transição intermediária a transporta ou atenua. O vetor de leitura na posição posterior determina o que chega à saída. O produto das transições contabiliza toda essa jornada entre escrita e leitura.

Agora coloque um limite entre um trecho anterior e um posterior. Tudo que as entradas anteriores podem contribuir para saídas posteriores passa pelo estado nesse limite. Essas entradas não precisam cruzá-lo como registros separados. Consequentemente, o bloco correspondente abaixo da diagonal se fatora por um espaço de dimensão fixa. Esse posto limitado dos blocos que cruzam o limite é o significado útil de *semisseparável* aqui; não exige que toda a matriz de sequência tenha posto baixo.

Isso sugere o cálculo em blocos. Operações matriciais densas tratam interações dentro de um trecho curto. Contribuições de trechos anteriores chegam por um estado de fronteira, e o trecho atual prepara um estado para os seguintes. Partes diferentes do trabalho usam formas computacionais diferentes, sem mudar o operador nem materializar uma matriz completa arbitrária de interações.

![VIZ m8/02 — o alcance da SSD](assets/modern-llms/en/module-08/m8_02_duality.svg)
*Um operador estruturado, três formas de execução. SSD é uma dualidade para uma classe definida, não uma identidade entre todo SSM e todo método de atenção linear.*

A distinção importa. O slogan “Transformers são SSMs” não significa que qualquer sistema dinâmico contínuo arbitrário seja intercambiável com a atenção softmax padrão. O teorema depende de uma classe específica de matrizes estruturadas.

Também não se deve confundir equivalência numérica com igualdade bit a bit. Uma recorrência, uma varredura e uma implementação em blocos baseada em GEMM podem avaliar o mesmo operador matemático enquanto acumulam erros de ponto flutuante em ordens diferentes.

A vantagem de sistemas depende da fase. Trabalho denso em blocos é atraente durante o treinamento; recorrência é atraente durante o decode. A melhora citada de 2–8 vezes diz respeito à camada central do Mamba-2 nas configurações medidas no artigo, não à latência total de todo modelo construído ao seu redor.

## 8. Memória com regra delta e esquecimento adaptativo

Até agora perguntamos como transportar um estado pela sequência e calcular o resultado eficientemente. Volte agora à própria operação de escrita. O que deve acontecer quando uma nova informação corrige uma associação existente? Uma implementação mais rápida do cálculo antigo não responde a essa pergunta; a memória precisa de uma regra de atualização apropriada.

Uma memória aditiva escreve:

$$
S_t=S_{t-1}+v_tk_t^\top.
$$

Reutilizar uma chave soma o novo valor ao antigo. A regra delta, em vez disso, corrige a previsão atual:

$$
S_t=S_{t-1}
+
\beta_t\bigl(v_t-S_{t-1}k_t\bigr)k_t^\top.
$$

Para uma chave normalizada e $\beta_t=1$, a leitura nessa direção se torna exatamente $v_t$. Um $\beta_t$ entre zero e um realiza uma atualização parcial. Trabalhos anteriores já haviam usado a regra delta para memória associativa.

Sejam:

$$
k=(1,0)^\top,
\quad v_1=(1,2)^\top,
\quad v_2=(3,4)^\top.
$$

Após escrever $v_1$, uma segunda escrita aditiva retornaria $(4,6)$ para a mesma chave. A atualização delta retorna $(2,3)$ com $\beta=0.5$ e exatamente $(3,4)$ com $\beta=1$.

O DeltaNet desenvolve essa forma de correção direcionada e um algoritmo de treinamento paralelo. O Gated DeltaNet acrescenta um gate separado de esquecimento. Os mecanismos resolvem problemas diferentes: a atualização delta corrige uma associação selecionada; o gating pode apagar conteúdo antigo de maneira mais ampla.

Seja $\gamma_t\in[0,1]$ o controle de esquecimento global. O decaimento precede a correção direcionada:
$$
S_t=\gamma_t S_{t-1}+\beta_t(v_t-\gamma_t S_{t-1}k_t)k_t^\top.
$$
Para uma chave unitária, a leitura é $(1-\beta_t)\gamma_t S_{t-1}k_t+\beta_t v_t$, portanto $\beta_t=1$ a substitui exatamente mesmo quando $\gamma_t<1$. Outras direções de chave não ortogonais também podem mudar; uma atualização direcionada não torna todas as associações independentes.

![VIZ m8/05 — memória associativa editável](assets/modern-llms/en/module-08/m8_05_delta_trace.svg)
*Escrita aditiva, correção parcial, substituição exata e atualização com gate para uma direção de chave.*

## 9. O que um estado fixo pode e não pode preservar

A regra delta mostrou que a política de escrita importa. Para isolar a interferência em um estado compartilhado, agora voltamos deliberadamente à memória aditiva mais simples. O próximo experimento não é um benchmark da atualização DeltaNet recém-descrita. Ele examina uma fonte de erro: associações sobrepostas em uma única matriz:

$$
S=\sum_{i=1}^{m}v_i k_i^\top,
\qquad \hat v_i=Sk_i.
$$

Chaves aleatórias normalizadas não são mutuamente ortogonais, portanto os termos cruzados se acumulam. No cenário fixo com $d_k=d_v=32$, o erro quadrático médio sobe de cerca de 0,14 com quatro pares armazenados para cerca de 4,14 com 128.

![VIZ m8/06 — a capacidade de uma memória matricial fixa](assets/modern-llms/en/module-08/m8_06_recall.png)
*Interferência em uma memória associativa linear aditiva de exemplo. Isso não é um benchmark do Mamba nem um teorema sobre todo SSM.*

Um controle softmax de baixa temperatura (temperatura 0,05, ou multiplicador de logits 20) quase recupera os valores explícitos nessa configuração sintética porque mantém toda a tabela de chave/valor. Isso não prova que todo Transformer recupere perfeitamente; isola a diferença entre uma tabela endereçável e compressão de tamanho fixo.

A conclusão defensável é:

> Com precisão numérica fixa, um estado fixo cria um gargalo de informação; a qualidade da recuperação depende do tamanho e da estrutura do estado, da regra de atualização, do treinamento e da tarefa.

Modelos mais recentes como Mamba-3 aumentam a expressividade recorrente e melhoram o acompanhamento de estado em seus experimentos. Eles podem deslocar essa fronteira sem transformar um estado finito em um banco de dados exato e ilimitado.

Os métodos apresentados no gráfico compartilham as mesmas chaves e valores aleatórios em cada carga. Para chaves unitárias isotrópicas independentes em $d_k$ dimensões e coordenadas de valor independentes com média zero e variância unitária, o MSE esperado da memória aditiva por coordenada é $(m-1)/d_k$. A linha tracejada mostra essa expectativa, não uma afirmação de que uma amostra com semente deva ser igual a ela.

A dependência tem uma interpretação direta. Quando um par é lido, todos os outros contribuem com termos cruzados. Mais pares armazenados criam mais desses termos; um espaço maior de chaves aleatórias enfraquece sua sobreposição média. A fórmula descreve esse mecanismo sob as hipóteses declaradas, não uma curva universal de qualidade para modelos recorrentes.

## 10. Contabilidade de memória e aritmética apenas do núcleo

### Cache recorrente completo

Agora podemos voltar aos números iniciais de memória com um inventário mais claro do que deve sobreviver entre tokens. A comparação é entre geometrias de cache escolhidas explicitamente, não entre modelos que já se sabe fornecerem qualidade igual.

Todos os tamanhos abaixo cobrem uma sequência e a pilha de camadas declarada, excluindo pesos do modelo e espaços de trabalho. Seja $L$ a quantidade de camadas, $H_{kv}$ a quantidade de cabeças KV, $d_h$ a largura da cabeça e $b$ o número de bytes por valor. Use $L=32$, $H_{kv}=8$, $d_h=128$ e $b=2$. A geometria recorrente usa $d_{inner}=8192$ canais, $d_{state}$ coordenadas de estado por canal e largura de convolução armazenada $d_{conv}=4$. Aqui, K=1024 e M=1024² tokens.

Para o Transformer de referência:

$$
M_{KV/token}=2LH_{kv}d_hb=128\text{ KiB/token}.
$$

Para a pilha semelhante ao Mamba-1:

$$
M_{SSM}=L d_{inner}d_{state}b=8\text{ MiB},
\qquad M_{conv}=L d_{inner}d_{conv}b=2\text{ MiB},
$$

$$
M_{recurrent}=10\text{ MiB},
\qquad N^*=80.
$$

Para a geometria semelhante ao Mamba-2, use $d_{state}=128$: $L d_{inner}d_{state}b=64$ MiB. A implementação aberta pode armazenar em cache x mais canais B/C. Com um grupo B/C, isso fornece $8192+2\cdot128=8448$ canais de convolução e $L\cdot8448\cdot d_{conv}\cdot b=2.0625$ MiB:

$$
M_{recurrent}=66.0625\text{ MiB}.
$$

A diferença entre esses exemplos recorrentes vem da geometria do estado, não da quantidade de texto já lida. O segundo estado é mais largo, e seu cache de convolução inclui canais adicionais. Tamanho fixo significa independente do comprimento da sequência; não significa que todo SSM use a mesma quantidade de bytes.

O cruzamento exato é de 528,5 tokens, e a primeira posição inteira depois dele é 529.

Um híbrido de 32 camadas com quatro camadas de atenção em um contexto de 256K mantém 4 GiB de cache KV mais 8,75 MiB de estado recorrente nas outras 28 camadas. A memória permanece $O(N)$ porque algumas camadas ainda mantêm registros endereçáveis por token; o coeficiente é apenas muito menor.

### Aritmética do operador central

Até agora contamos o que permanece na memória entre etapas. Agora mudamos a pergunta para a aritmética necessária a uma nova entrada, especificando separadamente as dimensões e o limite da operação contabilizada.

Conte uma camada em uma etapa de decode. Defina $d_{model}=4096$, $d_{inner}=8192$ e $d_{state}=16$, retornando à largura de estado semelhante à do Mamba-1 para este exemplo aritmético separado. Seja $N$ o número de chaves visíveis. Conte uma multiplicação e uma adição como duas operações, mesmo que o hardware as funda.

A atenção realiza produtos escalares QK e uma soma ponderada de V, cada um custando aproximadamente $2Nd_{model}$ operações. Para um SSM diagonal com seus coeficientes já disponíveis, $h^+=a\odot h+b\odot x$ custa duas multiplicações e uma adição por coordenada de estado. A leitura $y=C h^+$ contribui com aproximadamente mais duas operações por coordenada. Assim, as estimativas principais são:

$$
4Nd_{model}
\quad\text{versus}\quad
5d_{inner}d_{state}
$$

fornecendo razões de 25,6 vezes em 1K, 819,2 vezes em 32K e 26.214,4 vezes em 1M. Uma contagem escalar exata usa uma adição a menos na leitura por canal; a estimativa principal descarta essa pequena correção. Essas são **comparações aritméticas restritas**. Elas excluem preparação de coeficientes SSM, softmax, projeções, convolução, gates, FFNs, movimentação de pesos e eficiência de execução, portanto não preveem a velocidade do modelo inteiro.

![VIZ m8/07 — memória de estado e aritmética central](assets/modern-llms/en/module-08/m8_07_crossover.png)
*Acima: cache recorrente completo versus cache KV crescente. Abaixo: apenas a aritmética central de mistura de tokens, não a latência de ponta a ponta.*

O exemplo Mamba-2 pressupõe um grupo B/C e todos os 8192 canais atribuídos ao SSM. Em geral, a convolução tem $d_{ssm}+2g d_{state}$ canais para $g$ grupos. Estados SSM e de convolução podem usar tipos numéricos diferentes; usar bf16 para ambos é uma hipótese do cenário.

## 11. Três padrões híbridos

Agora podemos ver os dois lados do compromisso. O estado compacto torna a continuação mais barata, mas não substitui registros endereçáveis individualmente para toda tarefa. Um híbrido mantém ambos os mecanismos. Seu projeto depende não apenas de suas proporções, mas também de onde eles se encontram: em profundidades diferentes ou dentro do mesmo bloco.

### Camadas intercaladas

Jamba intercala componentes Transformer, Mamba e MoE. Qwen3.5-35B-A3B documenta um padrão exato de repetição:

$$
10\times
\left[
3\times(\text{Gated DeltaNet}\to\text{MoE})
+
1\times(\text{Gated Attention}\to\text{MoE})
\right].
$$

Portanto, 75% das camadas transportam estado recorrente ou linear, enquanto um quarto mantém um cache de atenção completa.

### Ramos paralelos

Falcon-H1 executa Mamba-2 e atenção dentro do mesmo bloco. Isso permite que representações endereçáveis e comprimidas interajam em cada profundidade, mas também executa o ramo de atenção com mais frequência. Ablações de um checkpoint treinado podem revelar forte especialização entre ramos, mas não estabelecem uma atribuição universal de papéis para toda arquitetura híbrida.

### Misturas especializadas

Kimi K3 tem 93 camadas: 69 camadas Kimi Delta Attention e 24 camadas Gated MLA. Attention Residuals é um mecanismo separado de mistura ao longo da profundidade, não o nome do ramo MLA. Nemotron 3 Super e Ultra combinam Mamba, atenção, LatentMoE e previsão de múltiplos tokens em escalas diferentes — 120B/12B e 550B/55B.

MiniMax demonstra por que nomes de família não são perfis completos de arquitetura. MiniMax-01 e M1 usaram Lightning Attention. MiniMax M2 passou para atenção completa depois que a empresa relatou qualidade insuficiente em contexto longo da alternativa híbrida em seus experimentos. MiniMax M3 introduziu depois MiniMax Sparse Attention, um ramo de atenção esparsa em vez de um estado recorrente fixo.

![VIZ m8/08 — três maneiras de combinar mecanismos de memória](assets/modern-llms/en/module-08/m8_08_hybrid_layouts.svg)
*Pilhas intercaladas, ramos paralelos e híbridos especializados. Proporções de camadas são propriedades do checkpoint, não padrões universais.*

## 12. Código de nível 1: discretização exata, atualização delta e composição de varredura


```python
import numpy as np

def zoh_diagonal(a, b, delta):
    """Diagonal A: [n], B: [n,p], positive scalar step; caller validates shapes."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    transition = np.exp(delta * a)
    factor = np.full_like(a, float(delta))
    np.divide(np.expm1(delta * a), a, out=factor, where=a != 0)
    return transition, factor[:, None] * b

def delta_step(state, key, value, beta, decay=1.0):
    """State [dv,dk], unit key [dk], value [dv]; decay before correction."""
    base = decay * state
    prediction = base @ key
    return base + beta * np.outer(value - prediction, key)

def compose_affine_pair(later, earlier):
    """Elementwise transforms; returns later(earlier(h)), not the reverse."""
    a2, b2 = later
    a1, b1 = earlier
    return a2 * a1, a2 * b1 + b2

```

As funções representam três afirmações diferentes. A primeira é a discretização exata de um sistema contínuo declarado. A segunda é uma memória matricial editável. A terceira fornece o operador associativo necessário para uma varredura paralela.

Um kernel de produção acrescenta dimensões em lote, parâmetros dependentes da entrada, convolução causal fundida, organizações para Tensor Cores e engenharia de precisão. A implementação didática é intencionalmente transparente, não rápida.

## 14. Leitura da implementação aberta do Mamba

Um cache de inferência Mamba-1 normalmente contém:

- `conv_state` com dimensões semelhantes a `[batch, d_inner, d_conv]`;
- `ssm_state` com dimensões `[batch, d_inner, d_state]`.

O Mamba-2 armazena o estado SSM como `[batch, nheads, headdim, d_state]`, em que `nheads * headdim = d_ssm`. Os canais de convolução podem incluir x mais componentes B/C, com largura `d_ssm + 2 * ngroups * d_state`. Essas dimensões e o número de grupos determinam o cache; o `d_state` destacado, sozinho, é insuficiente.

O código-fonte também separa a inspiração matemática da atualização executada. O ramo eficiente de entrada do Mamba-2 usa um termo $\Delta Bx$. Uma auditoria do código deve, portanto, perguntar ambas as coisas:

1. qual perspectiva de tempo contínuo motiva o modelo;
2. qual parametrização discreta e qual kernel o checkpoint realmente executa.

![VIZ m8/09 — leitura da geometria do cache recorrente](assets/modern-llms/en/module-08/m8_09_config_hybrid.svg)
*Um perfil de atendimento recorrente: tipos de camada, estado SSM, estado de convolução, número de canais, largura de estado e tipo numérico.*

## 15. Um perfil de arquiteturas atuais

| Família | Mecanismo de sequência | Contrato publicado | Contexto | Evidência |
|---|---|---|---|---|
| Mamba | SSM seletivo | modelo principal sem atenção no trabalho original | até 1M nos experimentos dos autores | artigo + código |
| Mamba-2 | SSD/SSM | recorrência e forma matricial em blocos | depende do checkpoint | artigo + código |
| Jamba | Mamba + atenção + MoE | híbrido intercalado | até 256K | artigo/lançamento |
| Falcon-H1 | Mamba-2 ∥ atenção | híbrido paralelo, 0,5B–34B | até 256K | relatório técnico |
| Qwen3.5-35B-A3B | 3 Gated DeltaNet : 1 atenção completa | 40 camadas, 35B/3B, MoE | 262K nativo, extensão de ~1,01M | cartão/configuração oficiais |
| Kimi K3 | 69 KDA + 24 Gated MLA | AttnRes é separado, 2,8T/104B | 1M | relatório/repositório |
| Nemotron 3 Super | Mamba–atenção + LatentMoE + MTP | 120B/12B | até 1M | relatório oficial |
| Nemotron 3 Ultra | Mamba–atenção + LatentMoE + MTP | 550B/55B | até 1M | relatório oficial |
| MiniMax M2 | atenção completa | não é continuação do Lightning | cerca de 196K na configuração aberta | nota/configuração oficial |
| MiniMax M3 | atenção esparsa | MSA, não estado recorrente fixo | configuração de 1M no relatório | artigo/resultado do desenvolvedor |
| Mamba-3 | SSM recorrente expressivo | estado complexo/dependente dos dados, MIMO | cenário de pesquisa | artigo |
| SISA | termo derivado de SSM dentro da SDPA | mantém o cache KV | cenário de pesquisa | artigo |

A coluna de evidências faz parte da descrição da arquitetura. Para um modelo fechado ou relatório incompleto, “não divulgado” é mais preciso que inferir um mecanismo interno a partir de um número de janela de contexto.

## 16. Áudio, vídeo e outros fluxos longos

Portadores recorrentes são atraentes quando uma modalidade cria muitas etapas temporais sequenciais: áudio, vídeo, registros de sensores, genômica ou trajetórias longas de agentes. O estado fixo permite que o modelo continue processando sem um cache que cresce linearmente com o tempo decorrido.

Essas modalidades não são necessariamente uniformes e ainda podem precisar de recuperação exata de um evento específico. Um único estado recorrente dificulta o acesso aleatório arbitrário. Os sistemas podem responder com atenção ocasional, recuperação externa, memórias hierárquicas, índices de eventos ou ramos paralelos recorrentes e endereçáveis.

Um perfil de atendimento multimodal deve, portanto, declarar tanto o tamanho do estado recorrente quanto o mecanismo usado para revisitar eventos passados individuais.

## 19. Principais conclusões

![VIZ m8/10 — resumo de SSMs e híbridos](assets/modern-llms/en/module-08/m8_10_cheatsheet.svg)
*Discretização exata, seletividade, dois estados de cache, SSD, regra delta, gargalos de estado fixo e organizações híbridas em uma página.*

- Um SSM substitui uma lista crescente de tokens anteriores por um estado de tamanho fixo.
- O Mamba torna escrita, leitura e esquecimento dependentes da entrada.
- Um cache de atendimento inclui tanto o estado SSM quanto o da convolução causal.
- A SSD fornece múltiplas formas de execução para uma classe estruturada de SSMs.
- A regra delta edita uma associação; o gating acrescenta esquecimento adaptativo.
- O estado fixo economiza memória, mas cria um gargalo de informação.
- Híbridos com camadas de atenção completa mantêm caches KV dependentes do comprimento; janelas locais fixas fornecem outro limite de memória.
- FLOPs do operador central não são latência de ponta a ponta.
- Nomes de famílias de produtos não garantem continuidade arquitetural.
- Um modelo deve ser lido por tipos de camada, dimensões dos caches, geometria do estado e qualidade das fontes.

## 20. Fontes primárias

- Gu e Dao, [Mamba](https://arxiv.org/abs/2312.00752)
- Dao e Gu, [Mamba-2 / State Space Duality](https://arxiv.org/abs/2405.21060)
- Yang et al., [DeltaNet](https://arxiv.org/abs/2406.06484)
- Yang et al., [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- Lieber et al., [Jamba](https://arxiv.org/abs/2403.19887)
- [Implementação aberta do Mamba](https://github.com/state-spaces/mamba)
- [Cartão do modelo Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B)
- [Repositório e relatório do Kimi K3](https://github.com/MoonshotAI/Kimi-K3)
- [Nemotron 3 Super](https://research.nvidia.com/labs/nemotron/Nemotron-3-Super/)
- [Nemotron 3 Ultra](https://research.nvidia.com/labs/nemotron/Nemotron-3-Ultra/)
- [Por que MiniMax M2 usa atenção completa](https://www.minimax.io/news/why-did-m2-end-up-as-a-full-attention-model)
- [MiniMax M3](https://arxiv.org/abs/2606.13392)
- [Falcon-H1](https://arxiv.org/abs/2507.22448)
- [Mamba-3](https://arxiv.org/abs/2603.15569)
- [SISA](https://arxiv.org/abs/2606.02332)

**Próximo:** o Módulo 9 transforma a arquitetura em um modelo treinado: seleção de dados, alocação de computação e otimização. O Módulo 10 conectará o desempenho de atendimento à largura de banda de memória e ao raciocínio roofline.

*Fontes verificadas novamente em 11 de outubro de 2026. Os números de memória são cenários didáticos; as medições relatadas pelos autores mantêm suas condições originais.*
