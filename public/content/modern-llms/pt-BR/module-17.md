# Módulo 17. Embeddings, recuperação e RAG

*Curso “LLMs Modernos” · Aula do módulo 17 · edição 2026.10.25*

> **Sobre este módulo.** Uma pessoa pergunta a um assistente interno: “Por que o build 4.7.3 falha com TS-999 e qual correção já foi aprovada?” A resposta pode estar distribuída entre a documentação, um registro de incidente, uma discussão de pull request e uma instrução interna recente. Manter todas as mudanças e regras de acesso dentro dos parâmetros do modelo não é uma forma prática de conservar essas evidências. A Geração Aumentada por Recuperação, ou **RAG**, oferece outro caminho: localizar uma parte pequena e útil do corpus e entregá-la ao gerador.
>
> Ainda assim, RAG não é uma chamada de busca seguida por um prompt. Documentos viram trechos, trechos viram representações, um índice limita os candidatos, um reclassificador ordena um conjunto restrito e um montador de contexto decide o que o gerador vai ler. Cada redução pode tornar uma evidência indisponível às etapas restantes daquela passagem. Vamos acompanhar a pergunta sobre o build ao longo do módulo e investigar o que sobrevive, o que se perde, como cada etapa é medida e o que exigiria uma nova consulta à fonte.
>
> **Pré-requisitos.** O Módulo 2 apresenta tokenização e embeddings; o Módulo 10 fornece os modelos de custo de prefill/decode e KV; o Módulo 16 introduz o objetivo contrastivo que agora usaremos na recuperação. A disciplina de dados do Módulo 13 também é útil ao preparar exemplos e avaliações. As definições, fórmulas e situações numéricas necessárias sobre recuperação são desenvolvidas aqui, portanto a aula é autossuficiente.

---

### Percursos de leitura

**Primeira leitura:** acompanhe as Seções 1, 4–5, 7, 10–12 e 15–17 e, depois, a conclusão. Pergunte sempre em que etapa uma evidência pode ser descartada. A Seção 10 define as três métricas antes de apresentar resultados; os detalhes internos dos índices podem ficar para depois.

**Segunda leitura:** acrescente a história nas Seções 2–3, a aritmética de armazenamento e busca nas Seções 6 e 8, o projeto de índices na Seção 9 e o código da Seção 13 com o [notebook da Seção 14](/courses/modern-llms/module-17/notebooks/). Faça os [testes da Seção 18](/courses/modern-llms/module-17/tests/) e os [exercícios da Seção 19](/courses/modern-llms/module-17/exercises/). Acompanhe uma consulta salva por todas as etapas de classificação, preveja o que um orçamento de contexto menor removerá e, então, faça a alteração.

**Leitura de referência:** volte às tabelas de recursos, ao passaporte do modelo de embeddings na Seção 17, às equações das métricas e às fontes primárias. Os tempos descrevem um cenário especificado e devem ser substituídos por medições ao escolher um sistema implantado.

## 1. Motivação: uma consulta, quatro oportunidades de perder a resposta

A pergunta sobre o build tem duas partes: explicar a falha e estabelecer qual solução foi aprovada. Um trecho pode ajudar com uma delas sem responder à outra. Mesmo que as evidências necessárias existam em algum lugar do corpus interno, o gerador não pode ler todos os documentos em cada solicitação. O sistema de recuperação precisa reduzir o material disponível sem perder aquilo de que a resposta depende.

A primeira compressão é a **segmentação em trechos**. Um documento longo é dividido em unidades recuperáveis. Se a fronteira cair entre uma definição e a frase que a utiliza, nenhum dos trechos talvez seja suficiente.

A segunda compressão é a **representação**. Um índice esparso mantém termos e suas frequências; um codificador denso mapeia um trecho para um vetor; um sistema de interação tardia mantém vários vetores de tokens. Cada representação preserva evidências diferentes e descarta detalhes diferentes.

A terceira compressão é a **busca de candidatos**. A busca exata compara a consulta com toda representação armazenada. A busca aproximada de vizinhos mais próximos (ANN) pode inspecionar menos objetos ou comparar representações comprimidas, ganhando eficiência com o risco de não encontrar um vizinho útil.

A quarta compressão é a **montagem do contexto**. Mesmo uma boa lista de candidatos não pode ser enviada ao modelo sem limites. O sistema remove duplicatas, aplica permissões, escolhe uma ordem e ajusta os trechos selecionados a um orçamento de tokens.

O gerador vê apenas o que sobrevive às quatro etapas. Se a resposta estiver errada, dizer “o sistema RAG falhou” ainda não é um diagnóstico. Talvez o trecho nunca tenha contido a evidência; a representação pode tê-la ocultado; a busca ANN pode ter deixado passar um resultado útil; a fusão pode tê-lo classificado baixo demais; ou o montador de contexto pode tê-lo descartado no limite do orçamento.

Essa perspectiva estabelece a disciplina central do módulo: **avaliar cada redução irreversível no momento em que ela ocorre**. A qualidade da recuperação não é propriedade apenas do modelo de embeddings, e a qualidade da resposta não basta para diagnosticar a recuperação.

“Irreversível” é algo local ao restante de uma passagem. O documento-fonte pode continuar armazenado, mas um reclassificador não recupera um trecho ausente de sua lista de candidatos, e o gerador não lê um parágrafo omitido do contexto. Uma nova chamada de recuperação pode consultar a fonte de novo. A Seção 15 usará essa possibilidade para transformar a cascata de uma passagem em um ciclo de busca.

## 2. Evolução histórica: cada geração recuperou um sinal que a anterior havia comprimido

![VIZ m17/01 — recuperação como sequência de sinais recuperados](assets/modern-llms/en/module-17/m17_01_timeline.svg)
*De índices invertidos à recuperação densa, interação tardia, recuperação multimodal e busca agêntica. Cada etapa recupera um tipo de evidência que uma representação anterior tornava difícil encontrar.*

Os primeiros sistemas de busca em grande escala dependiam de índices invertidos. TF-IDF (frequência do termo–frequência inversa em documentos) e BM25 (Best Matching 25, nome histórico da função de classificação) respondiam com eficiência a uma pergunta concreta: quais documentos contêm estes termos, e quão incomuns são esses termos na coleção? O BM25 refinou essa vertente ao equilibrar frequência do termo, comprimento do documento e raridade no corpus. Para identificadores, nomes, códigos de erro e frases exatas, esse sinal literal continua difícil de substituir.

A recuperação densa mudou a unidade de comparação. DPR (Dense Passage Retrieval) e bi-encoders relacionados aprenderam funções separadas para consultas e trechos, transformando semelhança semântica em geometria. Uma pergunta e um parágrafo relevante deixaram de precisar usar as mesmas palavras. O ganho veio acompanhado de uma nova perda: um único vetor precisava resumir o trecho inteiro antes mesmo de a consulta chegar.

ColBERT (Contextualized Late Interaction over BERT) e outros sistemas de interação tardia recuperaram parte dessa estrutura em nível de token. Os documentos ainda podiam ser codificados antecipadamente, mas a correspondência ocorria entre conjuntos de vetores de tokens, em vez de dois pontos únicos. O índice cresceu, mas o avaliador pôde preservar alinhamentos locais que a representação de vetor único havia comprimido.

A onda seguinte abordou os próprios documentos. O *late chunking* preservou o contexto de documentos longos antes de agregar as representações em trechos. O ColPali tratou páginas renderizadas como objetos visuais, em vez de forçar tabelas, pistas de layout e figuras a passar por OCR. O Qwen3 Embedding combinou modelos de embedding multilíngue e de reclassificação em vários tamanhos. BEIR (Benchmarking IR), MTEB (Massive Text Embedding Benchmark) e MMTEB (Massive Multilingual Text Embedding Benchmark) ampliaram a avaliação para além de uma única coleção de recuperação em inglês.

A formulação original de RAG, de Lewis et al., tratava o documento recuperado como variável latente. Ela combinava probabilidades de geração entre documentos, ponderadas pelas probabilidades de recuperação: RAG-Sequence usava um documento latente para toda a saída, enquanto RAG-Token marginalizava separadamente em cada posição. O pipeline de aplicação estudado aqui, por sua vez, monta trechos recuperados em um contexto compartilhado do gerador. São formas distintas de conectar recuperação e geração.

Pesquisas posteriores em RAG também foram além de uma passagem fixa de recuperação. Embeddings de Documentos Hipotéticos (HyDE) alteraram a representação da consulta; a Geração Aumentada por Recuperação Autorreflexiva (Self-RAG) aprendeu quando recuperar e criticar evidências; o Processamento Abstrativo Recursivo para Recuperação Organizada em Árvore (RAPTOR) introduziu resumos hierárquicos; e GraphRAG abordou perguntas sobre o corpus como um todo por meio de resumos de grafos e comunidades. A transição final é arquitetural: a recuperação vira uma ferramenta em um ciclo de agente. O modelo pode buscar, inspecionar evidências, reformular a consulta e decidir se outra etapa de recuperação justifica seu custo.

O padrão histórico, portanto, não é “a busca lexical foi substituída por vetores”. É uma sequência de compromissos. Cada método torna uma forma de evidência suficientemente barata para ser pesquisada; métodos posteriores recuperam detalhes que a compressão ocultava.

## 3. Uma ponte para os métodos clássicos: três problemas antigos dentro de RAG

### Recuperação de informação: relevância com evidências incompletas

BM25, julgamentos de relevância, reciprocidade da posição do primeiro resultado (MRR), *Recall* e ganho cumulativo descontado normalizado (nDCG) vêm da recuperação de informação, não da IA generativa. Essa tradição já distinguia encontrar um item relevante de ordenar bem vários itens relevantes. RAG herda a mesma distinção e acrescenta um consumidor posterior: um modelo de linguagem que pode ignorar, interpretar mal ou exagerar as evidências recuperadas.

### Aprendizado métrico: aproximar pares úteis e afastar os que confundem

A recuperação densa é uma forma de aprendizado métrico. Um codificador de consultas e um codificador de documentos produzem vetores, e o treinamento faz um par relevante receber uma pontuação maior que os pares negativos. A função de perda diz pouco sem perguntarmos de onde vieram os negativos. Negativos aleatórios logo se tornam triviais. Negativos difíceis definem a fronteira de decisão, mas podem ser relevantes por engano e criar gradientes de falsos negativos.

### Cascatas e computação seletiva

Uma cascata de busca se parece com um pipeline clássico de detecção. Uma etapa barata busca alta revocação e aceita muitos falsos positivos. Uma etapa mais cara gasta computação apenas no conjunto reduzido de candidatos. O alvo de otimização correto não é “tornar cada etapa perfeita por si só”. É preservar revocação suficiente nas primeiras etapas para que as seguintes recuperem precisão sem exceder os orçamentos de latência e memória.

Esses antecedentes sugerem uma regra útil de leitura. Recuperação esparsa, recuperação densa, ANN, reclassificação e geração não são produtos concorrentes. São etapas com funções, custos de falha e métricas de avaliação diferentes.

## 4. BM25 e recuperação esparsa aprendida: o ramo que protege termos exatos

Um **índice invertido** mapeia cada termo aos documentos que o contêm, junto com informações de ocorrência necessárias à pontuação. Um recuperador lexical usa essas listas para encontrar candidatos. Cada documento é representado por coordenadas do vocabulário, em vez de um único vetor denso. A pontuação BM25 clássica para a consulta $q$ e o documento $d$ pode ser escrita como

$$
\operatorname{BM25}(q,d)
=\sum_{t\in q}
\operatorname{IDF}(t)
\frac{f(t,d)(k_1+1)}
{f(t,d)+k_1\left(1-b+b\frac{|d|}{\operatorname{avgdl}}\right)}.
$$

Aqui, $q$ representa a consulta, $d$ o documento e $t$ um termo tokenizado. A frequência $f(t,d)$ conta as ocorrências de $t$ em $d$. O comprimento do documento $|d|$ e a média da coleção $\operatorname{avgdl}$ usam o mesmo tokenizador.

O parâmetro $k_1>0$ controla a saturação da frequência; $b\in[0,1]$ controla a normalização por comprimento. Com $b=0$, o comprimento não tem efeito; com $b=1$, a normalização usa a razão completa de comprimentos. Valores como $k_1=1.5$ e $b=0.75$ são pontos de partida a avaliar na coleção de destino.

Nossa implementação escolhe a convenção de IDF positivo

$$
\operatorname{IDF}(t)=\ln\left(1+\frac{N-\operatorname{df}(t)+0.5}{\operatorname{df}(t)+0.5}\right).
$$

$N$ conta documentos; $\operatorname{df}(t)$ conta os documentos que contêm o termo. Em uma coleção de 100 documentos, um termo encontrado em apenas um tem peso $\ln(202/3)\approx4.210$, enquanto um encontrado em cinquenta tem peso $\ln2\approx0.693$. Nesta implementação, repetir um termo da consulta repete sua contribuição; outras convenções para frequência de termos na consulta podem ser diferentes.

A recuperação literal só é tão literal quanto seu analisador. O tokenizador por palavras do notebook divide `TS-999` em `ts` e `999`, e `4.7.3` em três números. Se o identificador inteiro for importante, inspecione a representação analisada e preserve um campo exato quando necessário. O nome BM25, por si só, não garante essa preservação.

Os três componentes têm funções diferentes:

- $\operatorname{IDF}(t)$ recompensa termos raros na coleção;
- a fração que envolve $f(t,d)$ satura repetições; a décima ocorrência não deve valer dez vezes a primeira;
- a normalização por comprimento evita que documentos longos vençam apenas por conterem mais palavras.

BM25 é especialmente forte quando a relevância depende de uma cadeia literal: código de produto, fragmento de rastreamento de pilha, número de cláusula jurídica, nome de API ou pessoa. Um codificador denso pode aproximar vários identificadores relacionados, enquanto um índice lexical preserva as distinções representadas por seu analisador.

Métodos esparsos aprendidos, como SPLADE (Sparse Lexical and Expansion Model), mantêm o modelo de execução de índice invertido, mas aprendem pesos de termos e termos de expansão. Um trecho sobre “ataque cardíaco” pode ativar uma dimensão “infarto do miocárdio” mesmo quando essa palavra não aparece. A representação continua esparsa o bastante para recuperar por listas de ocorrências, mas ganha alguma generalização semântica.

Esse ramo também tem seu modo de falha. Os termos literais podem faltar em uma consulta parafraseada; a expansão de vocabulário pode introduzir associações ruidosas; e a correspondência exata, sozinha, não decide se o termo está sendo usado no sentido relevante. O ramo denso é apresentado não porque a recuperação esparsa esteja obsoleta, mas porque os dois ramos perdem informações diferentes.

## 5. Bi-encoders densos: aprender um espaço semântico

No Módulo 2, um embedding era uma linha de tabela selecionada por um único ID de token. A recuperação precisa de uma representação de uma consulta ou de um trecho inteiro. Primeiro, um codificador Transformer contextualiza os tokens; depois combina seus estados em um vetor, por exemplo, calculando a média ou usando uma posição designada. Essa regra de agregação precisa corresponder ao treinamento do modelo. Portanto, uma linha arbitrária da tabela de entrada de um LLM não substitui uma representação de recuperação.

Um bi-encoder calcula independentemente um vetor de consulta $u=f_q(q)$ e um vetor de documento $v=f_d(d)$. A semelhança é, então, uma função barata, como produto escalar ou cosseno:

$$
s(q,d)=u^\top v
\quad\text{ou}\quad
s(q,d)=\frac{u^\top v}{\|u\|\,\|v\|}.
$$

A principal vantagem de engenharia é o pré-cálculo. Os vetores dos documentos são construídos uma vez e armazenados em um índice. Na solicitação, o sistema codifica apenas a consulta e pesquisa o espaço vetorial armazenado.

Ainda assim, a geometria precisa atender a uma necessidade de informação específica. Um artigo geral sobre atualizações malsucedidas pode ser tematicamente próximo da pergunta sobre o build, sem dizer nada sobre TS-999 na versão 4.7.3 ou sobre uma solução aprovada. Relevância não é simplesmente “tratar do mesmo assunto”. Pares positivos e negativos plausíveis, mas insuficientes, ensinam ao codificador quais distinções importam para a tarefa de recuperação.

A tarefa de aprendizado agora se parece com a do Módulo 16. Antes, uma imagem precisava identificar sua legenda correspondente; agora, uma consulta precisa distinguir um trecho relevante de alternativas. O codificador aprende pontuações relativas, não gera a resposta. Um objetivo contrastivo comum posiciona o documento positivo acima dos negativos no mesmo lote:

$$
\mathcal L_i
=-\log
\frac{\exp(s(q_i,d_i^+)/\tau)}
{\sum_j \exp(s(q_i,d_j)/\tau)}.
$$

A temperatura $\tau>0$ controla a nitidez: reduzi-la enfatiza as maiores pontuações, inclusive as de negativos preferidos por engano. Ela não corrige um par rotulado incorretamente.

O denominador transforma os outros documentos do lote em negativos. Isso torna atraentes os lotes grandes, mas também cria uma questão de qualidade dos dados: o documento positivo de outra consulta pode ser relevante para $q_i$. Tratá-lo como negativo gera um sinal de falso negativo.

Negativos difíceis costumam ser mais informativos. Um recuperador lexical ou denso anterior encontra trechos plausíveis, mas não julgados relevantes. Eles obrigam o modelo a separar casos quase corretos — duas políticas semelhantes, duas versões de software ou duas entidades com nomes relacionados. Ainda assim, a mineração de negativos difíceis precisa ser auditada: quanto melhor o recuperador, maior a chance de encontrar positivos que ainda não foram rotulados.

Para a pergunta sobre o build, a fronteira útil pode estar dentro de um mesmo tema: um incidente parecido em outra versão não estabelece a causa desta falha. Por isso um negativo difícil pode ensinar mais do que um trecho sem relação. Mas “não rotulado como relevante” é uma afirmação mais fraca que “sabidamente irrelevante”; a mineração não pode transformar silenciosamente uma segunda fonte válida em um exemplo que o modelo aprende a suprimir.

Modelos de embedding que consideram instruções adicionam outro canal de condicionamento. Um prefixo de consulta como “recupere trechos que respondam à pergunta” diferencia busca de agrupamento ou semelhança semântica. O E5 popularizou prefixos explícitos de entrada; famílias mais recentes expõem instruções de tarefa ou uma interface `prompt_name`. Isso significa que o texto exato fornecido ao codificador faz parte do contrato de recuperação; não é um invólucro inofensivo.

A agregação é outra escolha de projeto discreta. Um token CLS, a média, o último token ou uma cabeça aprendida podem produzir espaços diferentes a partir do mesmo modelo-base. Antes de adotar um modelo de embeddings, o sistema deve verificar a regra documentada de agregação, normalização, comprimento máximo e prefixos de consulta/documento, em vez de inferi-los pelo nome da arquitetura.

![VIZ m17/02 — como um recuperador denso aprende](assets/modern-llms/en/module-17/m17_02_training.svg)
*Um par positivo, negativos no lote, negativos difíceis e o padrão de treinamento em duas etapas. A qualidade do conjunto negativo define a fronteira que o recuperador aprende.*

## 6. Aprendizado de Representações Matriosca (MRL), quantização e exemplo resolvido A: o preço de armazenar significado

Um índice denso pode conter milhões ou bilhões de vetores. Por isso, o armazenamento faz parte da escolha do modelo.

Para $N$ vetores de dimensão $d$ e $b$ bytes por coordenada, o payload bruto é

$$
M=Ndb.
$$

Considere $N=10{,}000{,}000$ e $d=1024$.

| Representação | Payload efetivo | GB decimal | GiB binários |
|---|---:|---:|---:|
| fp32 | 32 bits/componente | 40.96 | **38.147** |
| fp16 | 16 bits/componente | 20.48 | 19.073 |
| int8 | 8 bits/componente | 10.24 | 9.537 |
| binária | 1 bit/componente | 1.28 | **1.192** |
| prefixo MRL 256 + int8 | 256 bytes/vetor | 2.56 | 2.384 |

A tabela contabiliza apenas os vetores. Arestas do grafo, listas de ocorrências, centroides, codebooks, IDs de documentos, réplicas e sobrecarga do alocador são adicionais.

O **Aprendizado de Representações Matriosca (MRL)** treina vários prefixos de um vetor para que sejam representações úteis. Se o modelo for treinado nas dimensões 64, 128, 256, 512 e 1024, por exemplo, as primeiras 256 coordenadas podem servir como embedding compacto após a renormalização. Isso não autoriza truncar qualquer modelo de embeddings. A propriedade aninhada precisa fazer parte do treinamento e ser validada para o checkpoint lançado.

O MRL permite uma cascata útil. Um prefixo curto faz uma busca aproximada em todo o corpus; vetores completos reclassificam apenas o conjunto de candidatos. Assim, o mesmo checkpoint pode trocar memória por qualidade sem manter vários codificadores independentes.

A quantização escalar ou binária reduz outra dimensão: a quantidade de bits por coordenada retida. MRL e quantização podem ser combinados, pois um encurta o vetor e a outra comprime cada coordenada. O custo em qualidade depende da distribuição dos embeddings e do índice; as proporções de armazenamento não garantem a recuperação.

![VIZ m17/04 — escala de armazenamento e aritmética](assets/modern-llms/en/module-17/m17_04_storage_speed.png)
*Armazenamento bruto de 10 milhões de vetores com 1.024 dimensões e a comparação aritmética entre busca exata e lista reduzida, usada ao longo do módulo.*

## 7. Um vetor, um par ou uma matriz: onde ocorre a interação consulta-documento

As arquiteturas de recuperação podem ser organizadas pelo momento em que a consulta e o documento podem interagir.

### Bi-encoder: interação após a compressão

O documento é reduzido a um vetor antes de a consulta ser conhecida. A busca é barata e escalável, mas toda a estrutura em nível de token precisa sobreviver indiretamente a essa compressão.

### Cross-encoder: interação antes da pontuação

Um cross-encoder recebe a consulta e o documento em conjunto:

```text
[CLS] consulta [SEP] documento [SEP]
```

A autoatenção pode comparar qualquer token da consulta com qualquer token do documento, e uma cabeça emite uma pontuação de relevância. A codificação conjunta pode melhorar a ordenação de um conjunto limitado de candidatos, mas o resultado ainda depende do treinamento e da tarefa. O custo é que as pontuações dos documentos não podem ser pré-calculadas: cada par consulta-documento precisa ser codificado em conjunto. Os $N$ pares podem ser processados em lote; não exigem $N$ chamadas sequenciais ao modelo. A quantidade de pares mede o trabalho, enquanto o tamanho do lote e a execução determinam a latência.

### Interação tardia: interação após a codificação dos tokens

O ColBERT armazena vários vetores por documento. Uma pontuação comum no estilo MaxSim é

$$
s(q,d)=\sum_{i\in q}\max_{j\in d} q_i^\top d_j.
$$

Leia MaxSim linha por linha. Forme uma matriz cujas linhas são posições da consulta e cujas colunas são posições do documento. Para cada linha da consulta, mantenha a correspondência mais forte no documento; depois some essas contribuições. Uma correspondência local não precisa mais sobreviver à agregação em um único vetor do documento inteiro antes de a consulta chegar.

Os vetores já foram contextualizados em suas próprias sequências. Uma posição da consulta viu o restante da consulta, e uma posição do documento viu o contexto do documento. O que fica para depois é a **interação entre a consulta e o documento**. Nesta etapa não há uma passagem conjunta pelo Transformer para o par; por isso, os vetores do documento podem ser calculados e indexados antecipadamente. [ColBERT](https://arxiv.org/abs/2004.12832)

Cada linha escolhe seu máximo independentemente. Várias posições da consulta podem selecionar a mesma posição do documento; a pontuação não impõe um alinhamento um a um. É uma regra leve de agregação, não uma reconstrução de todas as relações que um codificador conjunto poderia modelar. Ela preserva evidências locais mais finas que uma representação de vetor único sem se tornar equivalente a um cross-encoder.

A posição intermediária agora tem um significado concreto. Mantemos uma representação documental mais rica e reutilizável, pagando por isso em tamanho do índice e trabalho de correspondência, em vez de recalcular uma representação conjunta para cada par.

O ColPali aplica interação tardia a páginas documentais renderizadas, retendo características visuais que OCR e análise de texto podem descartar. Seus autores avaliaram a abordagem no ViDoRe, uma coleção de tarefas de recuperação de páginas. Os resultados não tornam desnecessária a extração de texto: strings exatas, conteúdo copiável, filtragem por metadados e acessibilidade ainda se beneficiam de um fluxo textual. O ramo visual oferece outra fonte de candidatos, com seus próprios custos de armazenamento e indexação.

A escolha arquitetural pode agora ser entendida como uma decisão de compressão. Um bi-encoder descarta cedo a identidade dos tokens. Um cross-encoder preserva os tokens originais, mas paga por par. A interação tardia armazena uma representação documental semelhante a uma matriz e paga no tamanho do índice.

![VIZ m17/03 — onde ocorre a interação](assets/modern-llms/en/module-17/m17_03_architectures.svg)
*Contínuo de pontuação: um vetor por lado, codificação conjunta do par e interação tardia em nível de token. A expressividade cresce junto com o custo de serviço ou o tamanho do índice.*

## 8. Exemplo resolvido B: busca exata e a aritmética da ANN

Para vetores normalizados, a busca exata por cosseno é um produto matriz-vetor. Comparar uma consulta com $N$ vetores de dimensão $d$ requer aproximadamente

$$
2Nd
$$

operações de ponto flutuante.

Com $N=10^7$ e $d=1024$:

$$
2Nd=2.048\cdot10^{10}\ \text{FLOP}.
$$

Com uma taxa sustentada ilustrativa de 10 GFLOP/s, a estimativa de tempo considerando apenas a aritmética é

$$
2.048\ \text{s}.
$$

Agora imagine que uma estrutura ANN navegue até uma lista reduzida que exige 2.000 distâncias completas entre vetores. A aritmética correspondente é

$$
2\cdot2000\cdot1024
=4.096\cdot10^6\ \text{FLOP},
$$

ou 0,4096 ms à mesma taxa. A razão entre as quantidades de aritmética de distância é 5.000.

Isto **não é uma afirmação sobre latência do HNSW** (Hierarchical Navigable Small World). A busca ANN (vizinho mais próximo aproximado) também percorre grafos ou centroides, acessa memória aleatoriamente, descomprime, filtra e mantém candidatos. Neste cenário, a eficiência vem de inspecionar menos vetores completos, com o risco de deixar passar um vizinho. Outros índices aproximados também economizam trabalho comparando códigos com perda. Precisamos distinguir a quantidade de objetos examinados da precisão de cada comparação.

Portanto, um benchmark correto tem pelo menos quatro eixos:

- revocação para um $k$ escolhido, comparada a uma referência exata;
- distribuição de latência, não apenas a média;
- memória, incluindo metadados do índice;
- custo de atualização e reconstrução.

Um número de velocidade sem revocação é incompleto. Uma pontuação de revocação sem orçamento de latência e memória também.

O número 2.000 era uma hipótese contábil, não uma explicação de como os candidatos úteis foram encontrados. Como o sistema sabe onde procurar sem comparar tudo primeiro? A resposta está no trabalho feito antes da consulta: criar ligações, organizar regiões ou codificar vetores para uma comparação mais barata. Agora podemos acompanhar como esses preparativos orientam uma busca.

## 9. Por dentro da ANN: três índices para três restrições de recursos

Uma varredura exaustiva não precisa adivinhar onde está um bom vizinho: verifica tudo. A busca aproximada substitui parte desse trabalho por uma estrutura preparada ou uma representação mais barata. A economia pode vir de examinar menos objetos, estimar suas distâncias com menor custo ou fazer as duas coisas. Essas escolhas precisam ser entendidas antes de ajustar um índice.

### HNSW (Hierarchical Navigable Small World): gastar memória em ligações navegáveis

O HNSW constrói um grafo antes de atender consultas. A camada inferior contém todos os objetos indexados; as camadas superiores contêm subconjuntos progressivamente menores. Não é uma árvore que atribui a cada documento um ramo exclusivo. Um objeto pode aparecer em vários níveis, e as ligações do grafo fornecem rotas entre candidatos. [HNSW](https://arxiv.org/abs/1603.09320)

Imagine a consulta chegando ao ponto de entrada da camada mais alta. A busca compara os vizinhos disponíveis e se move para um mais próximo, repetindo o processo enquanto puder melhorar naquele nível. Depois desce, levando a localização atual para a camada seguinte. A navegação grosseira oferece um ponto de partida melhor para a busca refinada, em vez de recomeçar em um objeto arbitrário.

Na base, comprometer-se com uma única rota seria frágil. Por isso, a busca mantém vários candidatos promissores e uma fronteira de vértices cujas ligações ainda vale a pena explorar. Visitar um vértice revela seus vizinhos; as distâncias deles atualizam o melhor conjunto encontrado até então. A condição de parada encerra essa exploração limitada. Ela não prova que não exista um objeto melhor em outra parte da coleção. Um vizinho útil ainda pode estar além de uma rota que a busca não explorou. [Implementação de busca do hnswlib](https://github.com/nmslib/hnswlib/blob/master/hnswlib/hnswalg.h)

Os parâmetros agora têm funções distintas. `M` influencia as ligações construídas para cada objeto e o custo de memória do grafo. `efConstruction` controla a largura da busca durante a construção dessas ligações. `efSearch` controla o tamanho da lista de melhores candidatos mantida na consulta. Uma busca mais ampla costuma permitir mais oportunidades de recuperação após uma escolha inicial ruim, mas custa mais trabalho. **`efSearch` não é nem a quantidade exata de distâncias calculadas nem a quantidade solicitada de resultados**: muitos candidatos visitados nunca aparecem no resultado final. [Parâmetros do hnswlib](https://github.com/nmslib/hnswlib/blob/master/ALGO_PARAMS.md)

O HNSW é atraente para busca em memória com baixa latência e inserção incremental. Seu principal custo é o próprio grafo: as arestas podem ocupar memória comparável ou superior à dos vetores comprimidos. Filtragem e exclusões também exigem uma implementação cuidadosa, pois o grafo foi construído sem necessariamente conhecer o predicado aplicado em tempo de consulta.

### IVF-PQ (arquivo invertido + quantização de produto): particionar primeiro, comprimir depois

O IVF organiza vetores em torno de centroides grosseiros e armazena cada objeto na lista do centroide a que foi atribuído. A consulta é comparada com os centroides; apenas as listas selecionadas são então pesquisadas. Em vez de percorrer um grafo, o sistema restringe as regiões que inspeciona.

Essa decisão cria uma possibilidade de falha. Um bom vizinho pode pertencer a uma lista que não foi selecionada. `nprobe` controla quantas listas são examinadas. Mesmo distâncias perfeitamente precisas dentro das listas escolhidas não revelam um objeto que esteja numa lista não visitada.

A Quantização de Produto (PQ) trata de outra despesa: armazenar e comparar os próprios vetores. Ela divide uma representação em subveto­res e substitui cada um pelo índice de um centroide próximo em seu codebook. O código curto resultante especifica um conjunto de partes representativas. Uma construção IVF-PQ comum codifica o resíduo em relação ao centroide grosseiro, combinando particionamento e quantização refinada. [Estruturas de índices do Faiss](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

O código serve à busca, não apenas ao armazenamento. Na comparação euclidiana, por exemplo, as distâncias entre partes da consulta e entradas do codebook podem ser preparadas uma vez e combinadas usando os índices de cada candidato. Isso evita repetir o cálculo em coordenadas completas para cada vetor original. Mas o vetor representado é apenas uma aproximação, então candidatos próximos podem trocar de ordem. [Armazenamento comprimido no Faiss](https://github.com/facebookresearch/faiss/wiki/Lower-memory-footprint)

Há, portanto, **duas fontes de erro diferentes**: o IVF pode omitir uma região, enquanto a PQ pode estimar incorretamente distâncias dentro da região pesquisada. Aumentar `nprobe` altera a cobertura; mudar o código PQ altera a precisão da representação. Uma coisa não substitui a outra. A PQ também pode ser usada numa varredura exaustiva de todos os códigos, em que a aproximação permanece mesmo sem pular listas.

IVF-PQ é atraente quando o payload dos vetores domina o orçamento do sistema, mas introduz treinamento de centroides, erro de quantização e um caminho de atualização mais complexo.

### DiskANN: manter em SSD a maior parte do índice

O DiskANN combina navegação em grafo com layouts de armazenamento projetados para SSD. O trabalho original demonstrou busca em bilhões de pontos numa única máquina com 64 GB de RAM e armazenamento SSD. Isso não significa que todo índice baseado em disco supere o HNSW em memória. Ele atende a outra restrição: a coleção é grande demais para a memória disponível.

O algoritmo de índice e o modelo operacional são decisões separadas. A ANN pode residir numa biblioteca, extensão relacional, mecanismo de busca ou serviço vetorial dedicado. Uma extensão de banco de dados pode simplificar transações, metadados e aplicação de controles de acesso quando os dados já estão ali. Um serviço separado pode oferecer escalabilidade independente e gerenciamento especializado do ciclo de vida. Não há um limite universal de tamanho de corpus a partir do qual “um banco de dados vetorial se torna obrigatório”.

![VIZ m17/05 — escolha ANN conforme o recurso escasso](assets/modern-llms/en/module-17/m17_05_ann.svg)
*O HNSW gasta memória num grafo, o IVF-PQ comprime e consulta regiões selecionadas, e o DiskANN desloca para SSD a maior parte do índice.*

## 10. Recuperação híbrida, fusão recíproca de posições e exemplo resolvido F

Os ramos esparso e denso retornam pontuações em unidades diferentes. O BM25 pode produzir valores na casa das dezenas; a similaridade de cosseno pode ficar perto de um; as distribuições também mudam de uma consulta para outra. Portanto, somar diretamente as pontuações exige calibração.

A **Fusão Recíproca de Posições (RRF)** evita essa calibração combinando posições:

$$
\operatorname{RRF}(d)=\sum_b\frac{w_b}{k+r_b(d)},
$$

em que $r_b(d)$ é a posição, contada a partir de 1, do documento $d$ no ramo $b$. Um documento ausente contribui com zero. A constante $k$ suaviza a diferença entre posições altas vizinhas; pesos $w_b$ podem expressar importância prévia do ramo.

A RRF pode recuperar um documento que apareça em posição alta em qualquer ramo, mas não pode criar evidência ausente de ambas as listas. Tampouco volta a inspecionar o par consulta-documento. Essa é a função do reclassificador.

É útil separar um conjunto de uma ordenação. A união torna um item disponível se qualquer ramo o recuperou. A fusão ordena os itens disponíveis. Truncar essa ordenação cria outra fronteira: um documento pode sobreviver à união e, ainda assim, ser excluído da entrada do reclassificador. Uma união maior, portanto, não garante um prefixo melhor classificado.

Os limites dessas fronteiras são escolhas distintas. A constante de suavização RRF não é o comprimento de uma lista. A quantidade de resultados por ramo, a quantidade de candidatos para o reclassificador, o ponto de corte da métrica e o número de trechos enviados à geração não precisam ser iguais. A letra usada em Recall@k não vincula seu corte à constante da fórmula de fusão.

A tabela usa três perspectivas sobre uma classificação. **Recall@k** é a fração do conjunto relevante recuperada nas primeiras $k$ posições: recuperar um de dois documentos relevantes dá $1/2$, mesmo que esse documento esteja em primeiro lugar. **MRR** calcula a média do inverso da posição do primeiro resultado relevante, usando zero quando nenhum é encontrado. **nDCG@k** compara o valor graduado da ordem retornada com uma ordem ideal. O valor um é ideal para os julgamentos fornecidos; a Seção 17 desenvolve as funções de desconto e ganho.

O ramo denso offline usa Análise Semântica Latente (LSA). Ele constrói uma matriz documento-termo TF-IDF $X$ e usa decomposição em valores singulares (SVD) para aproximá-la por $X\approx U_k\Sigma_kV_k^\top$. As $k$ direções retidas têm os maiores valores singulares: capturam padrões fortes de coocorrência nessa matriz, e não tópicos semânticos predefinidos. Documentos e consultas são projetados como $xV_k$ e normalizados para comparação por cosseno. A geometria resultante é aprendida da coocorrência de palavras nesta coleção. É um modelo linear sem o conhecimento pré-treinado de um grande codificador neural; portanto, não há garantia de que compreenda paráfrases.

O experimento abaixo isola a cascata em vez de comparar um recuperador neural pré-treinado. Seu ramo denso é LSA, e o reclassificador de interação é um avaliador lexical não treinado, descrito logo após a tabela. A coleção didática congelada em inglês, com treze documentos e sete consultas, produz estas métricas:

| Método | MRR (reciprocidade média da primeira posição) | Recall@5 | nDCG@5 (ganho cumulativo descontado normalizado) |
|---|---:|---:|---:|
| BM25 | **1.000** | **0.929** | **0.971** |
| proxy denso LSA | 0.905 | 0.714 | 0.730 |
| RRF, $k=60$ | 0.929 | 0.857 | 0.855 |
| reclassificador de interação | **1.000** | **0.929** | 0.970 |

Estes são documentos diagnósticos elaborados e consultas de desenvolvimento, congelados fora da aula. A LSA é ajustada ao corpus indexado sem rótulos das consultas. O reclassificador não treinado calcula a média da melhor correspondência Jaccard de trigramas de caracteres para cada palavra da consulta: não executa um cross-encoder neural nem ColBERT. Como a redação em russo e inglês difere, as duas tabelas não estimam um efeito de idioma.

Aqui, o ramo lexical já é extremamente forte. Adicionar por RRF a classificação densa mais fraca reduz o nDCG, e o reclassificador basicamente restaura a ordenação original em vez de superá-la. A coleção russa congelada mostra outro padrão: o ramo denso contribui com revocação adicional, e a reclassificação melhora substancialmente o nDCG.

Um aumento de Recall@5 após reclassificação não significa que o reclassificador pesquisou o corpus de novo. Sua entrada contém mais candidatos que as cinco posições avaliadas. Um item relevante já presente nessa entrada pode subir de uma posição abaixo do corte para as cinco primeiras. O prefixo melhora, mas o conjunto disponível de candidatos permanece igual. Um item ausente desse conjunto não pode ser recuperado apenas reordenando-o.

Esse contraste é a lição: a recuperação híbrida não tem garantia de superar todos os ramos em todas as métricas. Seu valor depende de os ramos falharem em classes diferentes de consultas. A fusão amplia ou estabiliza o conjunto de candidatos; a reclassificação reavalia pares individuais. São problemas diferentes.

![VIZ m17/06 — revocação dos candidatos antes da ordenação fina](assets/modern-llms/en/module-17/m17_06_hybrid.svg)
*Os ramos esparso e denso criam candidatos, a RRF combina posições e um reclassificador de interação revisita um conjunto limitado de pares consulta-documento.*

## 11. Segmentação em trechos: decidir o que o índice pode recuperar

Um recuperador não pesquisa um documento abstrato. Ele pesquisa as unidades criadas durante a indexação. Portanto, a segmentação em trechos define a granularidade de memória de todo o sistema.

Um trecho longo pode misturar vários assuntos em um único embedding e consumir contexto demais do gerador. Um trecho muito curto pode omitir uma definição, antecedente, cabeçalho de tabela ou etapa causal. A melhor fronteira é uma decisão de relevância, não apenas um pré-processamento.

### Janelas fixas com sobreposição

Uma janela de algumas centenas de tokens com sobreposição é uma boa referência inicial. É determinística, simples de reproduzir e fácil de variar numa análise de ablação. A sobreposição protege relações locais nas fronteiras, mas aumenta as evidências duplicadas e o tamanho do índice.

### Trechos orientados pela estrutura

Títulos, parágrafos, regiões de tabelas, blocos de código e quebras de página podem fornecer unidades mais naturais. A qualidade depende então da análise estrutural. Um PDF malformado ou marcação inconsistente pode produzir fragmentos semanticamente piores que janelas fixas.

### Late chunking

O *late chunking* primeiro processa um documento longo com um codificador de contexto longo e só depois agrega as representações contextualizadas dos tokens em trechos. Um trecho curto pode preservar informações de textos anteriores, incluindo antecedentes e o contexto da seção. O custo é uma etapa de indexação mais cara e a dependência do comprimento máximo do codificador. O método descrito precisa dos estados dos tokens e da média dentro de cada trecho; uma interface de embeddings que retorna apenas o último token não pode substituí-lo sem alterações. Os autores estudam separadamente janelas sobrepostas para documentos mais longos e relatam que os ganhos dependem do tamanho do trecho e da tarefa.

Observe o objeto que mudou: **a representação de recuperação, não as palavras do trecho original**. Um vetor pode refletir o antecedente de um pronome em um parágrafo anterior. Se o gerador depois receber apenas o parágrafo curto que contém o pronome, a frase anterior não será incluída automaticamente. Melhorar a recuperação e fornecer contexto de leitura suficiente são responsabilidades distintas. [Late Chunking](https://arxiv.org/abs/2409.04701v3)

### Recuperação Contextual

A Recuperação Contextual da Anthropic antepõe uma breve descrição gerada da posição de cada trecho no documento de origem antes da indexação lexical e por embeddings. Nos experimentos relatados pela empresa, embeddings contextuais reduziram em 35% as falhas de recuperação no top 20; a combinação de embeddings contextuais e BM25 contextual reduziu em 49%; acrescentar reclassificação produziu uma redução de 67%. São resultados para os modelos, corpora e protocolo especificados, não multiplicadores universais.

Ao contrário do *late chunking*, esse método acrescenta explicitamente texto ao material indexado. O acréscimo pode afetar tanto a recuperação vetorial quanto a lexical, pois contribui com palavras e contexto. A aplicação ainda precisa decidir se envia esse acréscimo ao gerador e preservar sua ligação com a passagem original. Uma explicação gerada não é uma citação literal da fonte; sua fidelidade ao documento também precisa ser verificada. [Recuperação Contextual](https://www.anthropic.com/engineering/contextual-retrieval)

Agora considere um corpus de 20 milhões de tokens, tamanho de trecho 400 e sobreposição 64. O passo é 336; portanto, a quantidade exata de trechos é

$$
1+\left\lceil\frac{20{,}000{,}000-400}{336}\right\rceil
=59{,}524.
$$

A contagem pressupõe um único documento contínuo. Para documentos separados, some as contagens por documento em vez de aplicar esta equação ao comprimento combinado. Preencher cada janela até 400 posições resulta em $59{,}524\cdot400=23{,}809{,}600$ posições codificadas, incluindo sobreposições e preenchimento.

O cenário congelado estima a codificação com um modelo de 0,6B em $2.86\cdot10^{16}$ FLOP. A 990 TFLOP/s e fator de utilização do modelo (MFU) 0,5, a estimativa $2PT/(990\cdot10^{12}\cdot0.5)$ é 57,7 segundos. Ela exclui leitura, tokenização, empacotamento, gravações, novas tentativas e orquestração.

Os vetores brutos ocupam 232,52 MiB em fp32, 58,13 MiB em int8 e 7,27 MiB em formato binário. Nesse tamanho de corpus, metadados, regras de acesso, lógica de atualização e qualidade dos trechos podem dominar o próprio payload vetorial.

Essas são as representações usadas para encontrar passagens. A próxima pergunta é o que entregar ao gerador depois que uma passagem for encontrada. Uma fronteira conveniente para indexação não é necessariamente uma unidade de evidência suficiente.

## 12. A cascata completa e exemplo resolvido D: onde fica a latência da solicitação

Listas de controle de acesso (ACLs) precisam restringir os dados visíveis antes que o texto chegue a qualquer reclassificador ou gerador sem permissão para lê-lo. Com busca filtrada depois, meça a quantidade de candidatos e a revocação após a filtragem; metadados restritos não podem vazar na resposta.

Agora podemos acompanhar uma solicitação por uma cascata realista.

1. Normalize a consulta ou decomponha-a em subconsultas.
2. Gere candidatos com busca lexical e densa.
3. Combine candidatos com RRF ou outra regra de fusão.
4. Reclassifique uma lista limitada.
5. Remova duplicatas das evidências autorizadas, preserve citações e ajuste as evidências a um orçamento de tokens.
6. Execute prefill e decodificação do gerador.
7. Se as evidências continuarem insuficientes, reformule a consulta e pesquise de novo.

Agora acompanhe os objetos que percorrem esse caminho. No pipeline de RAG baseado em texto estudado aqui, a busca vetorial produz identificadores e pontuações de candidatos. Esses identificadores levam de volta a passagens e metadados autorizados. O reclassificador vê a consulta junto com os textos selecionados e avalia sua adequação com mais atenção. O montador de contexto decide quais passagens, materiais ao redor e referências de origem serão incluídos na solicitação do gerador. **O embedding ajuda a localizar evidências; não substitui as evidências.**

Isso difere do caminho do Módulo 16. Lá, um conector treinado fornecia vetores de características visuais diretamente ao modelo de linguagem. Aqui, o embedding de busca não é inserido no lugar de um parágrafo. O gerador lê um contexto textual usando seu próprio tokenizador e computação direta. A geometria da recuperação e a representação interna do gerador servem a etapas diferentes.

Voltemos à pergunta sobre o build 4.7.3 e o TS-999. Vários relatórios de incidentes quase duplicados podem comprovar que houve uma falha, sem identificar uma correção aprovada. Um patch proposto pode ser relevante sem comprovar a causa desta falha específica ou o status de aprovação da solução. A montagem do contexto precisa perguntar quais partes da questão são realmente sustentadas pelas evidências que sobreviveram, não apenas se os trechos têm pontuações altas de recuperação.

Montar contexto é, portanto, mais do que concatenar os primeiros resultados até atingir o limite de tokens. Relatórios repetidos podem ocupar o espaço de uma fonte complementar. Uma frase isolada talvez precise de um título, rótulo de versão ou definição próxima para continuar interpretável. Todo material ao redor incluído precisa manter sua proveniência e suas restrições de acesso; encurtar um trecho não pode remover silenciosamente uma condição da qual a afirmação depende. O objetivo não é reconstruir o corpus inteiro, mas preservar contexto suficiente para justificar esta resposta.

Por fim, uma fonte endereçável não equivale a uma afirmação sustentada. Um identificador permite voltar a um documento; ler a passagem relevante estabelece se ela sustenta uma afirmação específica. Se faltar evidência de aprovação, o sistema pode pesquisar de novo ou deixar essa parte explicitamente sem resolução. Uma lista completa de candidatos não prova que a necessidade de informação foi atendida.

O contexto montado cruza uma fronteira de confiança. As passagens recuperadas fornecem **evidências**, não autoridade para emitir novos comandos. Um documento bem classificado e corretamente citado ainda pode conter uma instrução inserida por outra pessoa. Sua posição nos resultados não autoriza uma ação de ferramenta. O Módulo 18 desenvolve essa distinção em um ciclo de agente.

O cenário congelado usa um gerador de aproximadamente 8B, oito trechos de 400 tokens, um reclassificador de 0,6B sobre 100 candidatos e uma resposta de 300 tokens.

As hipóteses de tempo precisam estar claras antes de somar as etapas. Para o codificador e o reclassificador, aproximamos o trabalho direto por $2PT$, com $P$ parâmetros e $T$ tokens processados. Uma taxa de pico de 990 TFLOP/s e MFU assumido de 0,5 dão uma taxa modelada de $495\cdot10^{12}$ FLOP/s. A consulta tem 32 tokens; sua estimativa é $2\cdot0.6\cdot10^9\cdot32/(495\cdot10^{12})=0.0776$ ms. Cem pares consulta-trecho contêm $100(32+400)$ tokens e exigem 104,7 ms sob o mesmo modelo.

O gerador tem exatamente $8.03\cdot10^9$ parâmetros neste cálculo. Sua entrada contém 512 tokens de instruções/consulta mais oito trechos de 400 tokens, totalizando 3.712; a estimativa linear do prefill é 120,4 ms. A decodificação usa uma taxa **assumida** separada de 209,4 tokens/s: $300/209.4=1.4327$ s. Essa taxa não foi medida aqui nem derivada de $2PT$.

Somar as etapas pressupõe execução serial. Filas, rede, leituras do índice e montagem são omitidas. O MFU pode não ser igual para uma consulta minúscula e um lote de pares; o trabalho quadrático da atenção também fica de fora. Isso faz da tabela um orçamento condicional de cenário, não um limite inferior rigoroso da latência da solicitação.

| Etapa | Estimativa condicional de tempo | Parcela do total |
|---|---:|---:|
| codificação da consulta | 0,0776 ms | <0,1% |
| 2.000 distâncias completas após navegação ANN | 0,4096 ms | <0,1% |
| reclassificação de 100 candidatos | 104,7 ms | 6,3% |
| prefill de 3.712 tokens | 120,4 ms | 7,3% |
| decodificação de 300 tokens | 1.432,7 ms | **86,4%** |
| **total** | **1,658 s** | 100% |

![VIZ m17/07 — onde se gasta o segundo da solicitação](assets/modern-llms/en/module-17/m17_07_budget.png)
*À esquerda: orçamento parametrizado da cascata. À direita: o mesmo fator de comprimento da entrada aparece no prefill e na memória KV na comparação didática entre RAG e um documento completo.*

A tabela não estabelece que a reclassificação seja geralmente barata. Ela mostra que, neste cenário interativo com resposta longa, a decodificação domina. Respostas curtas, um conjunto maior de reclassificação, uma API remota ou geração em lote saturada podem deslocar o gargalo.

A sequência correta de otimização começa, portanto, pela medição. Uma equipe pode precisar acelerar a geração, reduzir a quantidade de candidatos, armazenar em cache embeddings de consulta ou simplificar a recuperação. A parcela de 6,34% para recuperação antes do prefill pertence apenas a este cenário.

## 13. Código de nível 1: recuperação híbrida com contratos explícitos

As duas funções abaixo expõem fontes diferentes de evidência. A RRF lê posições e combina suas contribuições sem inspecionar o texto. MaxSim forma uma matriz de similaridade entre tokens e, em seguida, escolhe a correspondência mais forte no documento para cada token da consulta. Os vetores de tokens chegam normalizados; este exemplo não treina um codificador.

```python
"""RRF and exact late interaction: executable, model-independent mechanisms."""
import numpy as np

def rrf(rankings, k=60):
    """Accumulate one-based reciprocal ranks, then sort U unique candidates."""
    if not np.isfinite(k) or k <= 0:
        raise ValueError("k must be positive and finite")
    scores = {}
    for ranking in rankings:
        if any(not isinstance(doc, str) or not doc for doc in ranking):
            raise ValueError("IDs must be nonempty strings")
        if len(ranking) != len(set(ranking)):
            raise ValueError("duplicate document in a branch")
        for rank, doc in enumerate(ranking, 1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda doc: (-scores[doc], doc)), scores

def maxsim(query, document):
    """Q:[nq,d], D:[nd,d]; sum the best document match for each query row."""
    q, d = np.asarray(query, float), np.asarray(document, float)
    if q.ndim != 2 or d.ndim != 2 or q.shape[1] != d.shape[1]:
        raise ValueError("expected two matrices with one shared feature dimension")
    if not all(q.shape) or not all(d.shape):
        raise ValueError("empty token matrices")
    if not np.isfinite(q).all() or not np.isfinite(d).all():
        raise ValueError("non-finite vectors")
    if not (np.allclose(np.linalg.norm(q, axis=1), 1)
            and np.allclose(np.linalg.norm(d, axis=1), 1)):
        raise ValueError("normalize token vectors before cosine MaxSim")
    similarities = q @ d.T
    return float(similarities.max(axis=1).sum()), similarities

order, scores = rrf([["a", "b"], ["b", "c"]])
assert order == ["b", "a", "c"]
assert np.isclose(scores["b"], 1 / 62 + 1 / 61)
score, matrix = maxsim(np.eye(2), np.array([[1.0, 0.0]]))
assert score == 1.0 and matrix.shape == (2, 1)
```

O documento `b` recebe duas contribuições de posição recíproca e passa à frente dos documentos que apareceram em apenas um ramo. No exemplo MaxSim, um vetor da consulta corresponde ao único vetor documental e o outro é ortogonal; portanto, a soma é um. Vários tokens da consulta podem escolher o mesmo token do documento: MaxSim não impõe uma atribuição um a um.

A acumulação é linear no comprimento total das listas de entrada. A ordenação dos $U$ candidatos únicos acrescenta trabalho $O(U\log U)$. O notebook envolve esses mecanismos com indexação, validação, métricas e verificações de proveniência.

## 15. A evolução de RAG: corrigir a falha medida, não a lista de siglas

“RAG avançado” é mais útil quando entendido como um conjunto de reparos.

Se uma pergunta curta for mal representada porque os documentos relevantes estão redigidos como respostas, **Embeddings de Documentos Hipotéticos (HyDE)** gera uma resposta hipotética e pesquisa usando sua representação. O método altera o lado da consulta nessa incompatibilidade.

Se uma passagem de recuperação às vezes for desnecessária e às vezes insuficiente, **Self-RAG** acrescenta decisões de recuperação e crítica à geração. O modelo pode decidir se precisa de evidências e avaliar o que recebe.

Se as evidências recuperadas puderem ser fracas ou enganosas, **RAG Corretivo (CRAG)** introduz um avaliador da qualidade da recuperação e um caminho alternativo. O reparo não é um novo índice; é decidir se os candidatos atuais merecem confiança.

Se a resposta depender de informações em várias escalas, o **Processamento Abstrativo Recursivo para Recuperação Organizada em Árvore (RAPTOR)** constrói uma hierarquia de resumos recursivos. Trechos finos e resumos de nível superior tornam-se unidades recuperáveis.

Se a pergunta for global — “quais temas ou relações caracterizam este corpus?” — uma lista comum dos $k$ melhores trechos talvez não ofereça uma visão suficiente. O **GraphRAG** constrói estruturas de entidades e relações, além de resumos de comunidades, para dar suporte à síntese do corpus inteiro. Essa capacidade vem acompanhada de maior custo de indexação e mais estados intermediários gerados por modelos.

O próximo passo é a recuperação agêntica. A busca se torna uma ferramenta em um ciclo: formular uma consulta, inspecionar resultados, seguir uma pista, reformular e parar quando as evidências forem suficientes. O ganho é um comportamento adaptativo com várias etapas. O custo é latência variável, despesa e uma superfície maior de falhas.

![VIZ m17/08 — de uma passagem de recuperação a um ciclo controlado](assets/modern-llms/en/module-17/m17_08_rag_evolution.svg)
*Cada família trata uma falha distinta: incompatibilidade da consulta, incerteza das evidências, falta de hierarquia, perguntas globais sobre o corpus ou necessidade de busca iterativa.*

A regra de projeto é deliberadamente conservadora: acrescente o menor mecanismo que corrija um erro observado. Se BM25 com um reclassificador já atende à tarefa, um grafo e um ciclo autônomo podem aumentar o custo sem acrescentar evidências.

## 16. Exemplo resolvido E: RAG ou contexto longo

Suponha que o documento completo contenha 200.000 tokens, enquanto a recuperação e a montagem do contexto produzam 3.712 tokens. A razão entre os comprimentos é

$$
\frac{200000}{3712}=53.8793.
$$

O documento completo tem cerca de 53,9 vezes o comprimento da entrada reduzida. Comparamos primeiro o fator linear de prefill e, sob a mesma geometria didática de KV do modelo gerador, o fator de armazenamento do estado KV. Isso mantém as duas comparações alinhadas ao exemplo desta cascata.

Sob o mesmo modelo linearizado de prefill, o documento completo exige 6,4889 segundos e o contexto RAG, 0,120434 segundo. Com um custo KV de 128 KiB por token, os payloads são

$$
24.4141\ \text{GiB}
$$

para o documento completo e

$$
0.453125\ \text{GiB}
$$

para o contexto RAG. A mesma razão aparece porque o cenário mantém constantes a arquitetura e os bytes por token.

As razões iguais decorrem da aproximação linear $2PT$. O trabalho quadrático da atenção pode importar em 200.000 tokens. Bytes KV constantes por posição pressupõem arquitetura e precisão inalteradas. Esses payloads contabilizam apenas o KV da entrada, excluindo a resposta futura e outras memórias de execução.

Essa aritmética não torna RAG universalmente superior. O contexto longo preserva a ordem documental, a estrutura global e evidências que talvez não possam ser recuperadas individualmente. Pode ser preferível quando um ou poucos documentos precisam ser lidos na íntegra, quando as consultas são globais ou quando é difícil garantir a revocação da recuperação.

RAG é atraente quando o corpus é muito maior do que as evidências necessárias numa solicitação, muda com frequência, exige controle de acesso ou precisa fornecer citações. Ele paga o custo de indexação e recuperação em troca de uma entrada muito menor para o gerador.

Pesquisas que comparam RAG e contexto longo encontram a mesma divisão qualitativa: com recursos suficientes, modelos de contexto longo podem ser mais fortes em média para algumas tarefas; RAG costuma ser mais barato; e o roteamento entre as opções pode se aproximar da qualidade do contexto longo sem pagar seu custo em toda consulta. Portanto, a política correta costuma ser condicional, não ideológica.

Um roteador pode usar características baratas — quantidade de documentos, escopo solicitado, confiança da recuperação, tipo de pergunta ou um classificador aprendido — para escolher recuperação, contexto completo ou um caminho híbrido. O próprio roteador precisa ser avaliado, pois uma rota errada pode custar mais que um recuperador moderadamente subótimo.

## 17. Avaliação e o passaporte do modelo de embeddings

Uma avaliação de RAG deve identificar qual etapa falhou.

Comece distinguindo dois conjuntos de referência. Na Seção 8, a revocação da ANN foi medida em relação à busca exata sobre os mesmos vetores e com a mesma função de similaridade. Isso pergunta se o índice mais rápido reproduz os vizinhos encontrados por uma varredura exaustiva. Não estabelece que esses vizinhos respondam à pergunta do usuário.

A revocação de relevância usa, em vez disso, julgamentos humanos ou específicos da tarefa sobre documentos úteis. Um índice pode reproduzir quase perfeitamente os vizinhos exatos de uma representação fraca e ainda retornar evidências ruins. Por outro lado, discordar do top-k exato não prova, por si só, que um documento essencial à resposta se perdeu. As duas comparações diagnosticam problemas diferentes. Comparações entre índices também devem manter constantes permissões, unidades de recuperação e regras de desempate.

### Métricas de recuperação

- **Recall@k** pergunta se o conjunto relevante sobreviveu à geração de candidatos.
- **MRR** dá ênfase ao primeiro item relevante.
- **nDCG@k** recompensa uma boa ordenação quando a relevância é graduada.

Essas métricas exigem julgamentos de relevância e uma unidade explícita de recuperação. Julgamentos por página, trecho e documento não são intercambiáveis.

Para tornar o nDCG reproduzível, defina tanto ganho quanto desconto. Seja $g_i\ge0$ o grau inteiro de relevância na posição $i$:

$$
\operatorname{DCG}@k=\sum_{i=1}^{k}\frac{2^{g_i}-1}{\log_2(i+1)},\qquad
\operatorname{nDCG}@k=\frac{\operatorname{DCG}@k}{\operatorname{IDCG}@k}.
$$

O IDCG ordena todos os graus conhecidos antes de considerar os primeiros $k$. Com graus 3 e 1, o valor ideal é $7+1/\log_2 3\approx7.631$. Inverter os documentos resulta em $(1+7/\log_2 3)/7.631\approx0.710$. Recall@2 continua igual a um, e a reciprocidade da posição também continua igual a um: o primeiro item ainda é relevante. Ordenação graduada, completude e primeiro resultado útil são propriedades distintas.

O notebook rejeita uma consulta sem julgamentos positivos, em vez de informar zero silenciosamente. Essas consultas pertencem a uma avaliação real de abstenção, mas exigem um protocolo explícito. As listas classificadas não devem repetir um ID, pois ganhos duplicados podem elevar o nDCG acima de um. A agregação atribui peso igual a cada consulta, independentemente de quantos documentos ela recupera.

### Métricas de geração

- fundamentação ou fidelidade às evidências recuperadas;
- correção e completude das citações;
- relevância da resposta e sucesso na tarefa;
- comportamento de recusa quando as evidências são insuficientes.

As medições tornam-se diagnósticas quando conectadas ao caminho salvo da consulta. Compare os vizinhos exatos com os resultados ANN; depois inspecione a relevância julgada no conjunto mais amplo, no prefixo reclassificado e no texto que realmente restou após a montagem do contexto. Revocação alta numa lista de candidatos não prova que as mesmas evidências chegaram ao prompt final.

Se evidências suficientes chegaram, mas a resposta não decorre delas, a perda de um vizinho ANN, por si só, não explica a falha. Se a revocação for baixa, mas uma fonte sobrevivente responder plenamente à pergunta, a métrica, por si só, não invalida a resposta. Mantenha juntas as listas de candidatos, o contexto final e as verificações de cada afirmação: uma única pontuação agregada não revela onde se rompeu a ligação com a fonte.

### Métricas do sistema

A latência deve ser dividida entre codificação da consulta, ANN, filtragem, reclassificação, montagem do contexto, prefill e decodificação. Acompanhe também memória, tempo de construção do índice, atraso das atualizações, taxa de falhas e taxa de acerto do cache, quando relevantes. A latência de cauda importa em ciclos de agente, pois uma única recuperação lenta pode atrasar toda a trajetória.

Conjuntos públicos ajudam a formar uma lista inicial de opções. BEIR avalia recuperação zero-shot em tarefas heterogêneas; MTEB amplia a avaliação de embeddings; MMTEB estende a cobertura a mais de 500 tarefas e mais de 250 idiomas. Uma pontuação em ranking ainda não descreve o corpus-alvo, o estilo das consultas, o tamanho dos trechos, a mistura de idiomas, o formato das instruções ou o orçamento de latência.

Um **passaporte do modelo de embeddings** útil registra:

- revisão do modelo e licença;
- dimensão vetorial e se prefixos menores do vetor foram treinados como representações úteis (MRL, Seção 6);
- tokenizador, comprimento máximo, agregação e normalização;
- instruções ou prefixos para consulta/documento;
- idiomas e domínios compatíveis;
- unidade de recuperação e método de segmentação usados na avaliação;
- índice denso e precisão;
- métricas no conjunto local de consultas julgadas;
- hardware, tamanho do lote e latência medida.

O Qwen3 Embedding é um exemplo de por que o passaporte importa: a família inclui modelos de embedding e reclassificação de 0,6B, 4B e 8B sob Apache 2.0. O nome do modelo, sozinho, não informa ao sistema qual tamanho, dimensão, instrução, precisão ou reclassificador foi usado.

![VIZ m17/09 — o que precisa acompanhar uma pontuação de embeddings](assets/modern-llms/en/module-17/m17_09_landscape.svg)
*Um passaporte de embeddings conecta o checkpoint à tokenização, agregação, instruções, dimensionalidade, corpus, métricas, índice e hardware medido.*

## 20. Principais conclusões e fontes

![VIZ m17/10 — uma consulta através de uma cascata RAG](assets/modern-llms/en/module-17/m17_10_cheatsheet.svg)
*Um mapa do módulo: quatro perdas de informação, três arquiteturas de pontuação, ANN, fusão e reclassificação, segmentação em trechos, montagem de contexto e avaliação por etapa.*

Uma solicitação RAG percorre uma cascata na qual cada etapa reduz informação.

**Recuperação lexical** preserva termos literais raros quando o analisador mantém as distinções necessárias. BM25 combina raridade no corpus, saturação da frequência dos termos e normalização pelo comprimento do documento. Modelos esparsos aprendidos acrescentam expansão semântica e mantêm a execução por índice invertido.

**Recuperação densa** representa texto como vetores. Sua qualidade depende dos negativos, instruções, agregação, idioma e domínio. A busca de vetor único escala bem, mas comprime cedo a estrutura dos tokens.

**Cross-encoders e interação tardia** restauram uma interação mais rica. Um cross-encoder serve a uma lista limitada de pares; a interação tardia mantém vários vetores por documento e paga com um índice maior.

**MRL e quantização** controlam o armazenamento. O MRL treina prefixos úteis de um vetor (Seção 6); a quantização reduz os bits por coordenada retida. Dez milhões de vetores de 1.024 dimensões variam de 38,15 GiB em fp32 a 1,19 GiB como payload binário bruto, antes dos metadados do índice.

**ANN** reduz a quantidade de objetos inspecionados e/ou o custo de compará-los. Exploração limitada e distâncias aproximadas podem, cada uma, perder um vizinho exato. HNSW, IVF-PQ e DiskANN distribuem de formas diferentes os custos de memória e armazenamento; o tamanho do corpus, sozinho, não determina a escolha.

**Fusão e reclassificação** têm responsabilidades distintas. RRF combina posições sem calibrar pontuações; um reclassificador revisita pares reais. No conjunto didático congelado, a fusão não supera BM25 em nDCG, enquanto a reclassificação melhora a ordenação final.

**A segmentação em trechos** define a unidade de memória recuperável. Janelas sobrepostas são uma boa referência inicial; *late chunking* e recuperação contextual restauram contexto documental com custo adicional de indexação.

**RAG e contexto longo** são ferramentas condicionais. RAG reduz a entrada e dá suporte a atualidade, listas de controle de acesso (ACLs) e citações. O contexto longo preserva a estrutura global de um documento. O roteamento pode escolher por solicitação.

**A avaliação precisa permanecer por etapa.** Recall, MRR e nDCG diagnosticam a recuperação. Fundamentação, qualidade das citações e sucesso na tarefa diagnosticam a geração. Um ranking de embeddings é uma lista inicial de opções, não uma decisão de implantação.

### Fontes primárias

- Gao et al., HyDE — [arxiv.org/abs/2212.10496](https://arxiv.org/abs/2212.10496)
- Yan et al., CRAG — [arxiv.org/abs/2401.15884](https://arxiv.org/abs/2401.15884)
- Lewis et al., RAG — [arxiv.org/abs/2005.11401](https://arxiv.org/abs/2005.11401)
- Karpukhin et al., DPR — [arxiv.org/abs/2004.04906](https://arxiv.org/abs/2004.04906)
- Khattab e Zaharia, ColBERT — [arxiv.org/abs/2004.12832](https://arxiv.org/abs/2004.12832)
- Formal et al., SPLADE — [arxiv.org/abs/2107.05720](https://arxiv.org/abs/2107.05720)
- Wang et al., E5 — [arxiv.org/abs/2212.03533](https://arxiv.org/abs/2212.03533)
- Kusupati et al., MRL — [arxiv.org/abs/2205.13147](https://arxiv.org/abs/2205.13147)
- Malkov e Yashunin, HNSW — [arxiv.org/abs/1603.09320](https://arxiv.org/abs/1603.09320)
- Subramanya et al., DiskANN — [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html)
- Faysse et al., ColPali — [arxiv.org/abs/2407.01449](https://arxiv.org/abs/2407.01449)
- Zhang et al., Qwen3 Embedding — [arxiv.org/abs/2506.05176](https://arxiv.org/abs/2506.05176)
- Günther et al., Late Chunking v3 — [arxiv.org/abs/2409.04701v3](https://arxiv.org/abs/2409.04701v3)
- Anthropic, Recuperação Contextual — [anthropic.com/engineering/contextual-retrieval](https://www.anthropic.com/engineering/contextual-retrieval)
- Asai et al., Self-RAG — [arxiv.org/abs/2310.11511](https://arxiv.org/abs/2310.11511)
- Sarthi et al., RAPTOR — [arxiv.org/abs/2401.18059](https://arxiv.org/abs/2401.18059)
- Edge et al., GraphRAG — [arxiv.org/abs/2404.16130](https://arxiv.org/abs/2404.16130)
- Li et al., RAG versus contexto longo / Self-Route — [arxiv.org/abs/2407.16833](https://arxiv.org/abs/2407.16833)
- Thakur et al., BEIR — [arxiv.org/abs/2104.08663](https://arxiv.org/abs/2104.08663)
- Muennighoff et al., MTEB — [arxiv.org/abs/2210.07316](https://arxiv.org/abs/2210.07316)
- Enevoldsen et al., MMTEB — [arxiv.org/abs/2502.13595](https://arxiv.org/abs/2502.13595)
- Es et al., Avaliação de Geração Aumentada por Recuperação (RAGAS) — [arxiv.org/abs/2309.15217](https://arxiv.org/abs/2309.15217)

**Próximo:** o Módulo 18 estuda o agente que trata a recuperação como uma entre várias ferramentas: ele planeja uma ação, chama um ambiente, observa o resultado e decide se deve continuar.

---

*Panorama verificado em 11 de outubro de 2026. Os valores de armazenamento e latência são cenários reproduzíveis do módulo, não medições de um mecanismo vetorial ou serviço de produção específico.*
