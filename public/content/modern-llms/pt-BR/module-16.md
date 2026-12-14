# Módulo 16. LLMs multimodais: visão, áudio e vídeo

*Curso “LLMs Modernos” · Aula do módulo 16 · edição de 25 de outubro de 2026*

> **Sobre este módulo.** Imagine uma pessoa que anexa uma captura de tela, a explica por mensagem de voz e pede ao sistema que localize o mesmo acontecimento em um vídeo. Para ela, é uma só tarefa. Para o modelo, são três sinais físicos com geometrias, escalas temporais e requisitos de saída diferentes. Cada sinal gera quatro obrigações de projeto: construir uma representação, comprimi-la para caber em um orçamento acessível, preservar a estrutura importante e decidir qual componente produzirá a resposta.
>
> Primeiro acompanharemos uma imagem até uma resposta textual. Depois acrescentaremos vídeo e fala em fluxo contínuo. Ao longo desse percurso, surgem os componentes necessários: extração de características, conexão com um modelo de linguagem e reconstrução de um sinal de saída. Isso nos permitirá comparar arquiteturas pelo trabalho realizado por cada componente.
>
> Os exemplos resolvidos relacionam geometria ao custo do sistema: 576, 2.880 e 1.296 posições visuais; 72, 360 e 162 MiB de KV de imagem sob uma geometria GQA declarada; InfoNCE simétrico em um lote com quatro pares; um cenário de treinamento equivalente a um LLaVA denso; e um vídeo de duas horas que se transforma em milhões de tokens com amostragem ingênua de quadros. Cada cálculo responde a uma pergunta de sistema: quanto a arquitetura gasta para processar uma modalidade e qual gargalo aparece em seguida?
>
> **Pré-requisitos.** O Módulo 4 apresenta esquemas posicionais multidimensionais, o Módulo 5 aborda a geometria GQA e do cache KV, o Módulo 9 usa a aproximação de treinamento $C\approx6ND$, o Módulo 10 distingue prefill de decode e o Módulo 15 estuda o custo de contexto adicional na inferência. As ideias necessárias são reapresentadas aqui, portanto o capítulo é autossuficiente.

### Percursos de leitura

**Primeira leitura.** Acompanhe o sistema nas Seções 1–4, calcule o custo de uma imagem nas Seções 6–7 e depois relacione resolução, vídeo e fala nas Seções 9–12. Termine com as Seções 15–17 e 20. Os nomes de modelos na visão histórica são referências. Seus mecanismos serão apresentados adiante. Neste momento, um codificador contrastivo significa um codificador treinado para aproximar em vetores imagens e legendas correspondentes.

**Segunda leitura.** Trabalhe a função de perda na Seção 5, o treinamento do conector na Seção 8 e o código da Seção 13 junto com o [notebook da Seção 14](/courses/modern-llms/module-16/notebooks/). Use os [exercícios da Seção 19](/courses/modern-llms/module-16/exercises/) para verificar se consegue explicar cada resultado a partir das hipóteses, inclusive o experimento completo de pixels à resposta.

**Consulta.** As Seções 6–8 e 11 reúnem os exemplos numéricos, a Seção 16 registra evidências datadas das fontes e a Seção 17 descreve um procedimento para interpretar configurações. O orçamento didático de vídeo usa exatamente 256.000 posições. O rótulo “256K” de um fornecedor pode se referir a outro limite exato.

---

## 1. Motivação: cada modalidade cria um novo orçamento

Um prompt de texto já chega na moeda nativa do modelo: tokens. Pixels, formas de onda e quadros de vídeo, não. Primeiro precisam ser convertidos em sequências ou estados de memória que um sistema centrado em linguagem consiga consumir.

Essa conversão não é uma etapa neutra de pré-processamento. Ela decide quais evidências sobrevivem, quantas posições são criadas, se as relações espaciais e temporais permanecem visíveis e qual decodificador poderá produzir uma resposta depois.

Um modelo que conecta visão e linguagem é um **modelo visão-linguagem (VLM)**. Sistemas multimodais também podem aceitar áudio e vídeo.

A palavra *multimodal* abrange pelo menos três capacidades:

1. **Percepção:** aceitar imagens, vídeo ou áudio como contexto.
2. **Raciocínio entre modalidades:** combinar evidências das diferentes entradas.
3. **Geração:** produzir fala, imagens ou outro fluxo de mídia, em vez de apenas texto.

Um modelo pode ser forte em uma capacidade e fraco em outra. Um assistente de imagem para texto pode ler gráficos sem gerar imagens. Um modelo unificado de imagens pode sintetizar figuras convincentes e ainda ter dificuldade com textos minúsculos. Um sistema de fala ao vivo pode oferecer um único endpoint conversacional enquanto depende de componentes internos separados para compreensão e produção de áudio.

Ao longo do capítulo, acompanharemos quatro obrigações de projeto:

- **Representação:** que objeto substitui o sinal físico bruto?
- **Orçamento:** de quantas posições, bytes e operações esse objeto precisa?
- **Estrutura:** como o espaço e o tempo são codificados depois da compressão?
- **Saída:** qual componente gera texto, pixels ou áudio em fluxo contínuo?

As obrigações interagem imediatamente. Se uma imagem virar 576 posições do decodificador, ela aumenta o prefill e pode acrescentar 576 entradas a cada cache KV de autoatenção. Com um quadro por segundo, representar um vídeo de duas horas com 576 posições por quadro ultrapassa quatro milhões de posições antes mesmo de adicionar o texto do usuário.

Isso nos leva à pergunta central do capítulo:

> **Como uma arquitetura transforma evidências físicas em um objeto computacional, e qual nova restrição essa escolha cria?**

Um rótulo de capacidade como “compatível com visão” não responde à pergunta. Precisamos conhecer o processador, o codificador, a topologia de fusão, o arranjo do estado e o caminho de saída.

## 2. Quatro famílias, quatro lugares para traçar o limite

![VIZ m16/01 — quatro famílias multimodais persistentes](assets/modern-llms/en/module-16/m16_01_timeline.svg)
*Quatro linhas arquiteturais: alinhamento CLIP/SigLIP, VLMs com conectores, compreensão e geração unificadas e sistemas omni com áudio em fluxo contínuo. As linhas coexistem em vez de se substituírem.*

O campo não forma uma escada simples que vai de “sistema modular antigo” a “modelo nativo novo”. Cada família deslocou um limite diferente.

O primeiro limite era semântico. **CLIP** alinhou codificadores de imagem e texto para que itens pareados ocupassem regiões próximas em um mesmo espaço de embeddings. **SigLIP** alterou o objetivo e preservou o projeto de duas torres. Esses codificadores tornaram práticos a recuperação e a transferência de aprendizado zero-shot, mas não respondiam aos usuários em linguagem natural.

Os sistemas baseados em conectores deslocaram o limite seguinte. Em vez de reconstruir a competência linguística, **Flamingo, BLIP-2 e LLaVA** conectaram características visuais a um LLM existente. O projeto era atraente porque a rede-base de linguagem podia permanecer praticamente intacta. A nova pergunta era quantitativa: quantas posições visuais chegam ao decodificador e onde ficam armazenadas?

Os sistemas unificados de compreensão e geração deslocaram o limite mais uma vez. **Chameleon** colocou tokens discretos de texto e imagem em um único fluxo autorregressivo. **Janus** manteve um Transformer, mas separou as representações visuais usadas para compreensão e geração. **InternVL-U** deixou um modelo de linguagem multimodal fornecer raciocínio e condicionamento, enquanto um cabeçalho MMDiT cuidava da geração e edição de imagens. Esses sistemas compartilham uma interface externa, mas diferem sobre o que deve ser comum internamente.

Os sistemas omni introduzem um limite temporal. **Qwen2.5-Omni** e **Qwen3.5-Omni** coordenam texto, imagens, áudio e vídeo enquanto produzem texto e fala em fluxo contínuo. A arquitetura Thinker–Talker tem vários componentes de forma explícita. Uma parte integra evidências e linguagem; outra converte o estado oculto em um fluxo de tokens de áudio.

A coexistência é o ponto central. Um codificador contrastivo continua sendo a escolha certa para recuperação. Um conector permite reutilizar um modelo de linguagem robusto com orçamento de treinamento muito menor que o necessário para treinar todos os componentes do zero. Isso não o torna sempre a opção de implantação mais barata. Um gerador unificado é útil quando texto e pixels precisam compartilhar contexto. Um sistema omni é projetado em torno de relógios de fluxo contínuo. Em vez de perguntar qual família é “a mais avançada”, pergunte **quais limites de representação, memória e saída o projeto escolhe compartilhar**.


## 3. Três ideias antigas que servem de modelo mental

É mais fácil entender os VLMs quando os relacionamos a três tradições de engenharia anteriores.

### O aprendizado métrico organiza a semântica

Sistemas siameses e codificadores duplos aprendem uma geometria em que objetos relacionados ficam próximos e objetos diferentes ficam distantes. O CLIP aplica essa ideia a pares de imagem e legenda. Os vetores visuais resultantes não são “palavras”, mas já se organizam segundo conceitos que a linguagem pode nomear.

Isso explica por que um conector pequeno pode ser eficaz em alguns casos. Ele não começa com pixels brutos, e sim com representações que já distinguem conteúdo visual significativo. Isso não exige que cada eixo de coordenadas corresponda a um conceito nomeado.

### Vision Transformers convertem área em comprimento de sequência

O ViT divide uma imagem em blocos, projeta cada bloco e envia a sequência resultante a um Transformer. Para uma imagem de altura $H$, largura $W$ e blocos quadrados de lado $p$,

$$
N_{\text{patch}}=\frac{H}{p}\frac{W}{p},
$$

desde que as duas dimensões sejam divisíveis exatamente por $p$. A equação revela um fato básico sobre sistemas: dobrar as duas dimensões espaciais aproximadamente quadruplica o número de posições de blocos. A contagem de tokens visuais depende da área, não apenas da complexidade semântica.

### Pipelines de processamento de sinais separam taxas e responsabilidades

Há muito tempo, sistemas de fala separam codificação acústica, modelagem de linguagem e decodificação de formas de onda. Um modelo multimodal atual muitas vezes mantém essa separação treinável de ponta a ponta. Codificadores específicos por modalidade comprimem os sinais brutos, um módulo centrado em linguagem raciocina sobre eles e decodificadores especializados reconstroem fala ou imagens.

Portanto, treinamento de ponta a ponta não implica uma rede homogênea nem uma única taxa de tokens. Módulos treinados em conjunto ainda podem usar funções de perda, resoluções temporais e arranjos de estado diferentes. Essa observação reaparecerá ao longo do capítulo. A especialização muitas vezes impede que compreensão semântica, fidelidade dos pixels e latência de fluxo contínuo sejam forçadas a uma representação única.

## 4. O primeiro projeto: codificador, conector e decodificador de linguagem

Comecemos com uma pergunta sobre uma única imagem. O sistema precisa extrair evidências visuais, convertê-las para um formato que o modelo de linguagem consiga usar e gerar uma resposta. A arquitetura VLM mais fácil de interpretar distribui essas tarefas entre três componentes.

1. Um **codificador visual** converte pixels em uma sequência de características.
2. Um **conector** adapta a largura, a quantidade ou o padrão de acesso das características ao LLM. Um perceptron multicamadas (MLP) encadeia transformações lineares e funções não lineares. Módulos com consultas aprendidas, como Q-Former e Perceiver Resampler, também podem encurtar a sequência de características.
3. Um **decodificador de linguagem** combina as evidências visuais com o prompt e gera texto.

![VIZ m16/02 — onde visão encontra linguagem](assets/modern-llms/en/module-16/m16_02_recipe.svg)
*Um VLM modular: o processamento e a codificação da imagem produzem características visuais; um conector altera a largura ou a quantidade; o decodificador de linguagem consome o resultado no fluxo de tokens ou por meio de atenção cruzada.*

A localização do conector determina onde aparece o custo visual.

Nos Módulos 2 e 3, “token” designava um ID discreto que seleciona uma linha de uma tabela de embeddings. Um token visual muitas vezes é um vetor contínuo de características que ocupa uma posição na sequência. O projetor pode fornecer esse vetor diretamente, sem atribuir a ele um ID do vocabulário textual. Ambos ocupam posições, mas suas representações são obtidas de formas diferentes. A Seção 10 apresentará codecs visuais que de fato produzem índices discretos.

Fazer as larguras dos vetores coincidirem permite conectar os tensores, mas não torna a informação utilizável. Um codificador visual e um LLM treinados independentemente não precisam organizar as representações de formas compatíveis. O conector precisa aprender a fornecer evidências que esse decodificador específico consiga usar, não apenas produzir um vetor com a forma correta. Por enquanto, vamos separar esse problema de aprendizado da escolha arquitetural sobre onde conectar os componentes. Na Seção 8, acompanharemos o sinal de treinamento através dessa conexão.

**Inserção no fluxo do decodificador.** Os vetores visuais projetados viram posições comuns ao lado dos embeddings de texto. O projeto é simples e usa o mecanismo de autoatenção existente do decodificador, mas cada posição visual aumenta o comprimento da sequência e pode criar estado K/V em todas as camadas. A Seção 7 examina esse contrato.

**Memória visual externa.** A atenção cruzada no estilo Flamingo mantém as características visuais fora do fluxo textual. A pilha de linguagem consulta essa memória periodicamente. Isso reduz a pressão sobre o comprimento da sequência, mas o modelo passa a carregar um segundo caminho de atenção e uma memória visual separada.

**Compressão antes do LLM.** Um Q-Former ou resampler converte muitas características dos blocos em um conjunto menor de consultas aprendidas. O conector usa computação para reduzir a quantidade de posições caras do decodificador.

O projeto modular também altera as opções de implantação. O codificador visual pode ser trocado, colocado em outro dispositivo ou armazenado em cache quando várias perguntas se referem ao mesmo documento. Antes de aproveitar essas possibilidades, precisamos entender o que o codificador aprendeu e quantas posições seu processador cria. As Seções 5–7 tornam explícitas as duas quantidades.

## 5. CLIP, SigLIP e exemplo resolvido C: interpretando numericamente o InfoNCE

Um conector pequeno parte de uma posição útil quando seu codificador visual já representa conteúdo significativo, em vez de valores brutos de pixels. O CLIP oferece uma maneira de aprender essas representações. Para entender o que ele oferece e o que não oferece, vamos começar pela tarefa antes de falar da função de perda.

Cada imagem de treinamento vem acompanhada de uma legenda conhecida. A imagem deve identificar sua legenda entre todas as legendas do lote. A legenda deve identificar sua imagem entre todas as imagens. São dois problemas de classificação cujas alternativas são fornecidas pelo próprio lote. Nenhum deles pede ao modelo para gerar uma legenda. O objetivo imediato é distinguir um par correspondente das demais combinações.

Seja $I$ a matriz dos embeddings normalizados de imagem, $T$ a matriz dos embeddings normalizados de texto e

$$
s_{ij}=I_i^\top T_j.
$$

Para recuperar texto a partir de uma imagem, dividimos uma linha da matriz de similaridade pela temperatura $\tau$ e a normalizamos com softmax. A perda simétrica do CLIP calcula a média das entropias cruzadas nas direções imagem-texto e texto-imagem.

Escrevemos o lote como $I,T\in\mathbb R^{N\times d}$, com $N$ exemplos pareados, largura de embedding $d$ e norma euclidiana unitária para cada linha. Índices iguais identificam o par supervisionado. Com temperatura $\tau>0$, o objetivo completo é

$$
L_{\mathrm{CLIP}}=-\frac{1}{2N}\sum_{i=1}^{N}
\left[\log\frac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ij}/\tau)}
+\log\frac{\exp(s_{ii}/\tau)}{\sum_j\exp(s_{ji}/\tau)}\right].
$$

O primeiro denominador percorre as legendas e o segundo percorre as imagens. Os dois problemas de recuperação usam o mesmo lote, mas suas perdas não precisam ser iguais. Em geral, a matriz de similaridade não é simétrica. A temperatura escala a competição sem alterar os vetores de embeddings.

Considere quatro pares correspondentes com similaridade 0,8 na diagonal e 0,2 fora dela. Com $\tau=0.1$, o logit positivo é 8 e cada logit negativo é 2. A probabilidade do par correspondente é

$$
p_+=\frac{e^8}{e^8+3e^2}=0.992619,
$$

e a perda é

$$
-\log p_+=0.007409.
$$

Com $\tau=0.5$, a probabilidade cai para 0.525325 e a perda sobe para 0.643738. A temperatura não alterou as similaridades subjacentes. Ela mudou o quanto competem entre si.

Se todas as similaridades forem iguais, o softmax será uniforme e a perda será $\log N$. Para $N=4$, a referência de pareamento aleatório é 1.386294. É uma referência, não um limite inferior matemático. Uma matriz ordenada ativamente de forma incorreta pode resultar em perda maior.

![VIZ m16/03 — a temperatura altera a competição](assets/modern-llms/en/module-16/m16_03_clip.svg)
*Matriz de similaridade 4×4 em duas temperaturas, junto com a distinção entre CLIP e SigLIP. Os números são do lote didático, não de uma curva publicada de treinamento.*

Em um lote CLIP grande, cada item compete com $N-1$ negativos na direção correspondente. Mais negativos ajudam até certo ponto, e o denominador do softmax global complica o treinamento distribuído.

O **SigLIP** substitui a normalização global por linha por perdas sigmoides independentes nos pares. Um termo de perda deixa de exigir um denominador de softmax global, o que simplifica a implementação e permite estratégias variadas para amostrar pares positivos e negativos. Os exemplos incluídos no lote ainda afetam a geometria aprendida.

O SigLIP atribui a cada par um rótulo $y_{ij}\in\{-1,+1\}$ e um logit $z_{ij}=t\,s_{ij}+b$, com escala positiva $t$ e viés $b$. A perda do par é $\log(1+\exp(-y_{ij}z_{ij}))$, calculada como `softplus(-y*z)`. O objetivo original para o lote soma os termos dos pares e divide por $N$. Calcular a média sobre todos os $N^2$ pares altera a escala. A perda logística por par elimina o denominador de softmax compartilhado, mas não toda dependência da escala do lote ou da amostragem de negativos.

O experimento com temperatura também tem uma condição que vale testar. O par correspondente já precisa estar em primeiro lugar. Se a legenda errada tiver a maior pontuação, reduzir a temperatura torna o erro mais confiante e aumenta a perda. Legendas semanticamente equivalentes podem virar falsos negativos. Portanto, a qualidade da supervisão continua fazendo parte do mecanismo.

Há dois limites que devemos ter em mente. Primeiro, o CLIP alinha sua torre visual à própria torre textual. Esse codificador de texto não é automaticamente o LLM que queremos conectar. Uma geometria útil de imagem e legenda não demonstra compatibilidade com as representações internas de um decodificador de linguagem arbitrário. A nova conexão ainda precisa ser aprendida.

Segundo, cada linha de $I$ acima representa uma imagem inteira para a correspondência contrastiva. O Transformer visual também contém uma sequência de características espaciais. Um conector no estilo LLaVA pode usar essas características de uma camada escolhida do codificador, em vez de repetir o único vetor agrupado da imagem. A autoatenção permite que uma característica espacial incorpore seu entorno. Ela não é um bloco isolado com o rótulo de uma palavra anexado. Um vetor de imagem na perda contrastiva e centenas de posições visuais no modelo de linguagem são usos diferentes do codificador, não contagens inconsistentes. [Arquitetura LLaVA](https://arxiv.org/abs/2304.08485)

O aprendizado contrastivo ajuda a explicar por que as representações carregam semântica útil. A saída do codificador escolhido e o processador determinam quantas representações continuam pelo pipeline. Agora podemos converter a resolução da imagem em uma contagem explícita de posições.

## 6. Exemplo resolvido A: três maneiras de gastar tokens visuais

A primeira conta da imagem vem do processador, antes de qualquer computação nas camadas de linguagem. O tamanho dos blocos, o recorte em mosaicos e a mesclagem determinam quantas posições o restante do sistema terá de carregar.

Para uma imagem de 336×336 com blocos de 14×14,

$$
24\times24=576
$$

posições são produzidas. Isso conta os blocos espaciais do CLIP ViT-L/14@336 usado pelo LLaVA-1.5. A posição CLS adicional do codificador, que agrega informações da imagem, não está incluída nessas 576 posições.

O caso de 2.880 tokens do módulo difere deliberadamente de uma única grade 672×672. Ele representa quatro recortes locais de 336×336 e uma miniatura global:

$$
5\times576=2880.
$$

O recorte em mosaicos preserva detalhes locais ao custo de processar várias vistas da imagem.

Para uma entrada de 1008×1008 semelhante à do Qwen2-VL, blocos de 14 pixels criam

$$
72\times72=5184
$$

características espaciais. Um mesclador espacial 2×2 combina quatro vizinhos em um token voltado ao decodificador:

$$
5184/4=1296.
$$

Essa estratégia mantém o processamento em alta resolução nas etapas iniciais e comprime a sequência antes das custosas camadas de linguagem.

![VIZ m16/04 — resolução não basta para prever a contagem de tokens](assets/modern-llms/en/module-16/m16_04_patch_kv.png)
*Três contratos de processamento visual explicitamente diferentes e seus custos de KV sob uma mesma geometria GQA didática.*

Os exemplos mostram por que a resolução bruta da entrada não basta para descrever o processamento. Um processador pode preservar a proporção da imagem, arredondar para uma grade válida, impor limites de pixels, acrescentar mosaicos sobrepostos, incluir uma miniatura, usar blocos temporais ou inserir tokens separadores.

Por isso, a aritmética dos blocos é uma primeira verificação de plausibilidade. A contagem definitiva vem do processador e da configuração reais do modelo. Depois de conhecermos essa contagem, podemos perguntar onde ficam as posições e quanto estado elas criam.

## 7. Exemplo resolvido B: quando imagens criam KV comum do decodificador

Considere um decodificador de linguagem com 32 camadas, 8 cabeças KV, dimensão de cabeça 128 e chaves e valores bf16. Uma posição armazenada em cache custa

$$
b_{KV}=2\cdot32\cdot8\cdot128\cdot2
=131072\ \text{bytes}
=128\ \text{KiB}.
$$

Se as características visuais projetadas entrarem na autoatenção comum do decodificador, as posições da imagem seguem a mesma contabilidade do texto.

| Representação | Posições visuais | KV por imagem |
|---|---:|---:|
| LLaVA-336 | 576 | 72 MiB |
| quatro recortes locais e uma miniatura | 2.880 | 360 MiB |
| 1008 px com mesclador 2×2 | 1.296 | 162 MiB |

A tabela relaciona o projeto do processador ao custo de serviço. A entrada em mosaicos carrega cinco vezes o KV do caso 336. O caso mesclado expõe o codificador a uma entrada de resolução maior e usa menos da metade do KV do decodificador do cenário em mosaicos. Saber se detalhes úteis sobrevivem à compressão aprendida é uma questão empírica.

Suponha que 15 GiB de um dispositivo de 80 GiB sejam ocupados pelos pesos e que, de forma irrealista, todos os bytes restantes possam ser usados pelo KV das imagens. Os limites superiores resultantes são 924, 184 e 410 imagens.

Esses valores são deliberadamente otimistas. O serviço real também precisa de memória para contexto de texto, tokens de saída, ativações, reserva do alocador, espaços de trabalho temporários e o codificador visual.

Mais importante, a fórmula depende da arquitetura. Ela se aplica quando as posições visuais passam pela autoatenção do decodificador e seus K/V são mantidos no formato indicado. A reamostragem pode reduzir o número de posições sem mudar a fórmula de KV por posição. O próprio reamostrador acrescenta trabalho separado. A poda também pode alterar quais posições permanecem. Outro arranjo de estado, como atenção cruzada ou memória recorrente, exige uma contabilidade própria.

Portanto, o conector determina mais do que a compatibilidade. Ele decide **onde se paga o custo da memória visual**.

## 8. Conectores controlam onde a computação acontece

As Seções 6 e 7 mostraram o custo de preservar detalhes visuais. Mais blocos podem se transformar em mais posições do decodificador e mais estado KV. O conector determina se esse custo permanece na sequência do LLM, é comprimido primeiro ou passa para um caminho de memória separado.

![VIZ m16/05 — três contratos de conectores](assets/modern-llms/en/module-16/m16_05_adapters.svg)
*Projeção por MLP, Q-Former/reamostragem e atenção cruzada com portas alteram recursos diferentes: largura, número de posições ou localização do estado visual.*

### Projeção por MLP: adaptar a largura e manter as posições

O LLaVA-1.5 usa uma MLP de duas camadas entre as características do CLIP e a largura do LLM. Para uma arquitetura 1024→4096→4096 com vieses,

$$
1024\cdot4096+4096
+4096\cdot4096+4096
=20\,979\,712
$$

parâmetros do projetor são treináveis. A MLP altera o espaço das características, não o comprimento da sequência. Em geral, os 576 blocos da imagem continuam sendo 576 posições visuais no decodificador.

Manter a quantidade de posições não garante preservar todas as informações. A MLP é uma transformação aprendida e não necessariamente invertível. O número completo de posições é transferido para a pilha de linguagem.

A mesma MLP atua em cada posição espacial. Ela não procura a palavra mais próxima nem atribui um rótulo verbal obrigatório a cada bloco. Sua saída continua sendo um vetor contínuo para as camadas de atenção do decodificador. As larguras das camadas do projetor determinam sua quantidade de parâmetros. A imagem determina quantas posições passam por esses parâmetros.

### Q-Former ou resampler: pagar pela compressão antes do decodificador

O BLIP-2 usa consultas aprendidas que aplicam atenção cruzada a um conjunto maior de características visuais. A quantidade de consultas de saída torna-se um gargalo de informação explícito. Uma imagem em alta resolução ainda pode produzir uma sequência curta para o decodificador.

Aqui, uma consulta é um vetor aprendido, não uma pergunta em linguagem natural feita pelo usuário. A atenção cruzada compara esse vetor com chaves derivadas das características visuais e incorpora uma combinação ponderada dos valores correspondentes. A arquitetura fixa quantas consultas iniciam o processo, mas as representações resultantes dependem da imagem. Portanto, um comprimento de saída fixo não significa conteúdo de saída fixo.

Também não se trata simplesmente de uma regra que mantém alguns blocos e descarta os demais. Uma posição de saída pode combinar evidências de muitas posições de entrada. Ela não precisa representar exatamente um objeto ou uma região predefinida. O treinamento determina quais combinações ajudam na tarefa posterior. [Q-Former do BLIP-2](https://arxiv.org/abs/2301.12597)

A economia no decodificador tem dois custos: computação extra no conector e o risco de um conjunto pequeno de consultas omitir um detalhe fino necessário à tarefa. A quantidade de consultas é, portanto, um parâmetro de sistema e uma hipótese sobre a complexidade das evidências.

### Atenção cruzada com portas: manter o estado visual ao lado do fluxo de texto

Flamingo mantém as características visuais em uma memória separada e insere atenção cruzada com portas na pilha de linguagem. Isso evita tratar cada característica da imagem como uma posição de texto comum, mas introduz um segundo caminho de estado e modifica a arquitetura do decodificador.

Agora podemos contar os parâmetros dos conectores e localizar seus custos. Resta uma pergunta: **o que faz o conector transmitir informação que ajuda a resposta?** Vamos acompanhar uma demonstração de treinamento pela rota da MLP. Este é o caso no estilo LLaVA, não uma receita comum de treinamento para as três arquiteturas acima.

A demonstração fornece uma imagem, uma solicitação textual e uma resposta de referência. O codificador produz características visuais, o projetor as transforma e o LLM consome as posições projetadas junto com a solicitação. O treinamento usa a tarefa autorregressiva do Módulo 13. A previsão em cada posição da resposta é condicionada pelos tokens de referência anteriores, não pelo próprio token-alvo, e é comparada com esse alvo conhecido.

Seja $X$ a imagem, $q$ a solicitação e $y$ a resposta. Denotemos o codificador visual por $E_\psi$, o projetor por $P_\phi$ e os parâmetros do LLM por $\theta$. Para uma resposta com $T_y$ tokens-alvo, o percurso é

$$
\begin{aligned}
V&=E_\psi(X),\qquad Z=P_\phi(V),\\
\mathcal L(\phi;\theta,\psi)
&=-\sum_{t=1}^{T_y}\log p_\theta(y_t\mid Z,q,y_{<t}).
\end{aligned}
$$

$V$ é a sequência de características do codificador e $Z$ é a representação fornecida ao modelo de linguagem. Marcadores do sistema e a ordem de serialização foram omitidos apenas para manter a notação legível. A implementação ainda segue o contrato de template do Módulo 13. A expressão soma as perdas nos alvos da resposta. Calcular a média por token ou por exemplo é uma escolha explícita. As posições da imagem e a solicitação fornecem o condicionamento. Elas não precisam de IDs-alvo no vocabulário textual.

Durante o alinhamento apenas do projetor, $\theta$ e $\psi$ permanecem fixos enquanto o otimizador atualiza $\phi$. A perda da resposta continua retropropagando pelos cálculos do LLM até sua entrada visual $Z$ e, daí, para o projetor. O decodificador continua sendo a mesma função. O projetor aprende a fornecer uma entrada mais útil para essa função. Congelar um peso impede sua atualização, mas não a derivação em relação à entrada que passa por ele. É a mesma distinção importante quando gradientes atravessam camadas congeladas para alcançar um adaptador LoRA.

Não há um embedding-alvo fornecido para cada bloco da imagem. O alvo é a resposta, e o conector aprende pelo efeito de sua saída na previsão dessa resposta. Nesta receita, **alinhamento de características** não é outro nome para o objetivo contrastivo do CLIP. É compatibilidade aprendida por previsão condicional de texto. Uma perda decrescente, por si só, não demonstra que o sistema esteja usando evidências visuais em vez de atalhos textuais. Para isso, é preciso avaliar casos em que a imagem faça diferença. [Treinamento do LLaVA](https://arxiv.org/abs/2304.08485)

As duas etapas de treinamento têm objetivos distintos. Primeiro, pares de imagem e descrição estabelecem uma conexão utilizável entre componentes congelados. Depois, instruções multimodais ensinam o sistema a usar essa conexão para responder a solicitações, e não apenas descrever imagens. Na receita no estilo LLaVA, a última etapa atualiza o projetor e o modelo de linguagem, mantendo congelado o codificador visual. Outros sistemas podem escolher componentes diferentes para treinar. [LLaVA-1.5](https://arxiv.org/abs/2310.03744)

Com essas funções claras, podemos estimar o custo das duas etapas no cenário didático do módulo:

- 558 mil pares de alinhamento, com 600 tokens presumidos cada;
- 665 mil exemplos de instruções multimodais, com 1.000 tokens presumidos cada.

Em $C\approx6ND$, $N$ é a quantidade de parâmetros do modelo de linguagem, $D$ é o número de posições processadas e $C$ é uma estimativa de operações. A utilização de FLOPs do modelo (MFU) fornece a fração útil presumida da vazão de pico. Neste caso, $0.4\cdot990=396$ TFLOP/s. O trabalho do codificador e as operações quadráticas de atenção não são incluídos separadamente.

Sob uma convenção de contabilidade comum, aplicamos $6ND$ a um modelo de 7B nas duas fases e dividimos por 990 TFLOP/s com MFU de 0,4. As estimativas arredondam para 9,864 e 19,592 horas. Somando antes de arredondar, obtemos um total equivalente a 29,455 horas em H100.

Esse número é um **cenário didático equivalente a um modelo denso**, não o tempo de parede medido do LLaVA. O caminho do gradiente acima explica por que o alinhamento não equivale ao ajuste fino completo. Ele evita gradientes dos pesos e estado do otimizador para o LLM congelado, mas ainda exige computação de retropropagação pelas ativações de entrada. Envolver o LLM inteiro em `no_grad()` interromperia a conexão do projetor com a perda. Contar apenas os 21 milhões de parâmetros do projetor também subestima o trabalho. O treinamento real, por sua vez, inclui carregamento de dados, comunicação e utilização imperfeita.

O cálculo responde a uma pergunta arquitetural mais restrita: por que conectar componentes já treinados pode custar ordens de grandeza menos que fazer pré-treinamento multimodal do zero?

## 9. A resolução dinâmica faz a computação depender da geometria da imagem

Redimensionar tudo para um quadrado fixo funciona bem quando o objeto relevante é grande. Isso destrói informações quando a evidência está em letras minúsculas numa captura de tela ou num diagrama técnico denso. Uma resolução maior pode preservar mais detalhes, mas também consome mais recursos em entradas que não se beneficiam disso.

A **resolução dinâmica ingênua** do Qwen2-VL faz o processador responder às dimensões reais da imagem dentro de uma faixa limitada. As imagens mantêm aproximadamente sua proporção, sujeita ao arredondamento da grade, e se transformam em sequências de comprimentos diferentes. A regra usa geometria e limites de pixels, sem julgar semanticamente que uma imagem seja mais simples que outra. A mesclagem espacial então reduz o número de posições antes do decodificador de linguagem.

Comprimentos variáveis resolvem um problema e expõem outro. As posições precisam manter seu significado quando texto, regiões da imagem e quadros de vídeo são intercalados. O **M-RoPE (embedding rotativo posicional multimodal)** atribui coordenadas temporais, verticais e horizontais, em vez de tratar toda a sequência como uma linha indiferenciada. O texto avança de forma coerente entre os eixos, uma imagem ocupa uma grade bidimensional e o vídeo acrescenta o tempo.

O Qwen2.5-VL reforçou o aterramento temporal explícito. O Qwen3-VL combina M-RoPE intercalado aprimorado, injeção DeepStack de características ViT em vários níveis e marcas de tempo alinhadas ao texto em um contexto intercalado nativo de 256K. A sequência arquitetural é causal: o processamento dependente da geometria altera o comprimento da sequência; a intercalação mistura fontes de evidência; a codificação posicional precisa preservar seus endereços.

O InternVL segue outro caminho para captar detalhes. Ele divide imagens grandes em mosaicos e frequentemente acrescenta uma miniatura global. A miniatura preserva o contexto da cena, enquanto os mosaicos locais recuperam estruturas finas. A variante InternVL3.5-Flash acrescenta ViR: um roteador aprendido seleciona 256 ou 64 posições do decodificador entre as 1.024 posições do codificador de cada mosaico. Essa compressão depende do conteúdo. A implantação desacoplada dos componentes visuais e linguísticos é uma técnica de sistema separada usada pela família.

As duas abordagens fazem a computação depender da entrada, e não apenas da quantidade de imagens. O planejamento de capacidade precisa considerar distribuições da área após o processador, da quantidade de mosaicos, do comprimento da sequência visual e da eficiência de empacotamento.

Isso também prepara a próxima pergunta. Um codificador semântico pode descartar detalhes irrelevantes quando a saída é texto. Um modelo que precisa gerar ou editar imagens talvez precise justamente dos detalhes descartados. A modelagem “unificada” começa onde esses objetivos entram em conflito.

## 10. A saída unificada revela o conflito entre semântica e fidelidade

![VIZ m16/06 — três sentidos de unificação](assets/modern-llms/en/module-16/m16_06_era3a.svg)
*Chameleon, Janus e InternVL-U compartilham elementos diferentes: tokens discretos, uma rede-base Transformer ou um contexto de raciocínio centrado em linguagem conectado a um cabeçalho de geração de imagens.*

A compreensão de imagens se beneficia da invariância. Para responder “o que há na cena?”, a representação deve ignorar muitas mudanças no nível dos pixels. A geração e a edição de imagens se beneficiam da propriedade oposta: textura, composição e detalhes de alta frequência precisam continuar recuperáveis.

Por isso, o termo **unificado** precisa de uma qualificação. Os tokens são unificados? O Transformer é compartilhado? O treinamento é conjunto? Ou apenas a interface do produto é unificada?

O que conta como detalhe irrelevante depende da pergunta. O texto minúsculo da Seção 9 pode ser o ponto central de uma tarefa de compreensão, e mover um símbolo pode alterar o significado de uma tabela. O conflito não significa que a compreensão sempre tolere uma imagem grosseira. Uma representação para compreensão precisa preservar as distinções relevantes à solicitação. Uma representação generativa também precisa permitir a reconstrução dos detalhes da própria saída. As exigências se sobrepõem, mas não são idênticas.

### Chameleon: um fluxo discreto

O Chameleon tokeniza imagens com um codec visual e treina um Transformer sobre sequências mistas de tokens de texto e imagem. É o projeto de fusão inicial mais literal. O modelo de pesquisa pode continuar em qualquer uma das modalidades. Os checkpoints Chameleon disponibilizados pela Meta expõem saída textual. A capacidade de geração de imagens descrita no artigo não está presente nesses checkpoints publicados.

A simplicidade concentra o conflito no codec. Uma compressão forte ajuda a reduzir o comprimento da sequência e favorece a abstração semântica. A geração de alta fidelidade precisa de códigos visuais detalhados. Uma representação deve atender às duas necessidades.

### Janus: compartilhar a modelagem de sequências e separar os codificadores visuais

O Janus usa caminhos visuais separados para compreensão e geração, mantendo um Transformer compartilhado. O codificador de compreensão pode enfatizar invariância semântica. O caminho generativo pode preservar a informação necessária ao decodificador de imagens.

A unificação subiu um nível, da representação da imagem para a rede-base de raciocínio e o contexto compartilhado.

### InternVL-U: raciocinar em conjunto e renderizar com um cabeçalho especializado

O InternVL-U deixa um LLM multimodal cuidar da compreensão e do raciocínio e depois condiciona um cabeçalho MMDiT (*Multimodal Diffusion Transformer*) para geração e edição de imagens. O sistema é unificado na interpretação da tarefa e no contexto, não no mecanismo de geração de pixels.

Os exemplos levam a um princípio duradouro:

> **Um contrato unificado para o usuário não exige uma única representação interna.**

Quanto mais as modalidades diferem em abstração semântica, precisão e taxa de saída, mais úteis podem ser os caminhos especializados. O vídeo acrescenta outra dimensão a esse conflito. Antes de preservar detalhes, o sistema precisa decidir quais momentos merecem ser representados.

## 11. Exemplo resolvido E: vídeo é um problema de seleção de informações

Uma imagem tem um custo espacial. O vídeo o multiplica pela duração. Tratar cada quadro como outra imagem rapidamente transforma o comprimento do contexto na principal restrição.

Um vídeo de duas horas amostrado a um quadro por segundo contém 7.200 quadros. Com 576 posições por quadro, a representação ingênua exige

$$
7{,}200\cdot576=4{,}147{,}200
$$

tokens visuais, mais de dezesseis vezes um contexto de 256K antes mesmo de incluir o texto.

Reservemos 4.000 posições para o prompt e a resposta. Restam 252.000 tokens para o conteúdo visual.

Sem mesclagem,

$$
\left\lfloor\frac{252000}{576}\right\rfloor=437
$$

quadros cabem, ou um quadro a cada 16,48 segundos.

Com 144 tokens por quadro após um mesclador 2×2,

$$
\left\lfloor\frac{252000}{144}\right\rfloor=1750
$$

quadros cabem, ou um a cada 4,11 segundos.

Aqui, K significa 1.000. Os intervalos de 16,48 e 4,11 segundos citados correspondem ao inverso das densidades de amostragem, $7200/n$. O notebook inclui as duas extremidades da sequência de 7.200 quadros. Assim, o espaçamento médio entre os registros de tempo retidos é $7199/(n-1)$, isto é, 16,5115 e 4,1161 segundos. O arredondamento dos índices gera intervalos vizinhos desiguais. Densidade e espaçamento entre registros de tempo não devem ser apresentados como a mesma quantidade.

![VIZ m16/07 — o comprimento do contexto obriga a selecionar](assets/modern-llms/en/module-16/m16_07_video.png)
*O cenário mostra por que sistemas de vídeo precisam de compressão temporal. Não reproduz um processador específico.*

Com 128 KiB por posição do decodificador, apenas o orçamento visual de 252K cria 30,7617 GiB de KV. O contexto completo de 256K cria 31,25 GiB na geometria GQA de 8B do módulo.

Quadros inteiros não necessariamente ocupam toda a alocação. Com 437 quadros, a ocupação visual real é $437\cdot576=251{,}712$ posições, ou 30,7266 GiB. Somando a reserva completa de texto, são 255.712 posições e 31,2148 GiB. Restam 288 posições não usadas pelos quadros. Com 144 posições por quadro, os 1.750 quadros ocupam exatamente a alocação visual. Reservar capacidade para tokens de saída futuros não significa que seu KV já tenha sido materializado.

A pergunta real não é apenas se o contexto é grande o bastante. É quais eventos merecem ser representados. A amostragem esparsa uniforme pode deixar passar um evento breve, mas importante. A amostragem densa o preserva enquanto desloca outras evidências. Sistemas práticos combinam, portanto, taxa de quadros variável, blocos temporais, remoção de quadros quase duplicados, seleção de eventos importantes, atenção temporal local, resumos hierárquicos ou memória externa.

Essas técnicas alteram termos diferentes do custo. A seleção de quadros determina quais momentos serão representados. A compressão espacial ou temporal reduz a quantidade de posições que descreve as evidências retidas. A atenção local limita as interações entre posições, mas, por si só, não as remove. As consequências para o KV dependem da implementação. Resumos e memória externa mudam como e onde o histórico é mantido. Uma alegação de economia precisa, portanto, especificar o objeto: menos posições de entrada, menos interações ou menos estado persistente.

O número de uma janela de contexto não informa o que sobreviveu à política de seleção. O relatório do Qwen3.5-Omni, por exemplo, declara mais de dez horas de áudio, mas 400 segundos de vídeo em 720p a um quadro por segundo. Mesmo dentro de um sistema, as modalidades têm taxas efetivas de tokens diferentes.

O vídeo introduz, portanto, uma **obrigação de selecionar evidências**. Para imagens, perguntamos quanto detalhe preservar. Para vídeo, primeiro perguntamos quais momentos devem receber tokens. A fala em fluxo contínuo acrescenta outro relógio: o sinal continua chegando enquanto o áudio de saída avança no próprio ritmo.

## 12. Thinker–Talker: coordenando dois relógios

![VIZ m16/08 — uma conversa, vários relógios](assets/modern-llms/en/module-16/m16_08_thinker_talker.svg)
*O Thinker integra evidências multimodais e gera estado no nível da linguagem. O Talker emite tokens de codec em fluxo contínuo. TMRoPE localiza eventos de entrada e ARIA coordena as taxas de saída.*

O vídeo introduziu o tempo no lado da entrada. A fala ao vivo cria um segundo problema temporal. Tokens de texto, tokens de codec de áudio e pacotes de forma de onda são produzidos em taxas diferentes e variáveis. Um sistema omni precisa saber tanto **quando a evidência ocorreu** quanto **como coordenar suas saídas**.

Antes de acompanhar os dois módulos, vamos distinguir os objetos que eles trocam. Uma **forma de onda** é uma sequência de amostras de amplitude. Um **quadro acústico** é uma janela temporal curta da qual podem ser calculadas características espectrais. Seu vetor de características é contínuo, não um ID do vocabulário. Um codificador pode combinar vários quadros antes de enviar uma sequência de taxa menor ao módulo de linguagem.

Um **codec neural de áudio** oferece um caminho de volta ao som. Seu codificador produz vetores. Um quantizador vetorial substitui esses vetores por índices em um **codebook**, uma tabela aprendida de vetores representativos. Esses índices são códigos discretos de áudio. O decodificador usa os vetores selecionados para reconstruir uma forma de onda aproximada. As entradas do codebook não precisam corresponder a palavras nem fonemas, e um quadro temporal pode conter vários códigos. A Seção 15 conta separadamente posições de características e códigos de codec.

O Qwen2.5-Omni mostra claramente essa divisão de trabalho.

Acompanhe o caminho até o primeiro trecho reproduzível em vez de imaginar que a resposta inteira aparece de uma vez. Primeiro, o sistema precisa de evidências de entrada suficientes para começar a responder. O componente de linguagem desenvolve o conteúdo, o componente de fala cria uma representação acústica e a reconstrução da forma de onda a converte em amostras prontas para reprodução. Partes posteriores da resposta podem continuar em elaboração. O processamento em fluxo sobrepõe o trabalho em trechos sucessivos, sem eliminar as dependências entre componentes.

O **Thinker** consome texto, imagens, vídeo e áudio e produz tokens de texto e representações ocultas. Seus codificadores visuais e de áudio podem processar blocos para entrada em fluxo. O **TMRoPE (RoPE Multimodal Alinhado ao Tempo)** trata do relógio da entrada, atribuindo coordenadas temporais compatíveis a áudio e vídeo enquanto preserva as coordenadas espaciais visuais.

A ordem de processamento e o instante do evento são coordenadas diferentes. Um fragmento de vídeo e o som que o acompanha podem produzir quantidades diferentes de representações e entrar na computação em blocos separados. Marcas de tempo compatíveis permitem relacioná-los ao mesmo momento da gravação. Elas não determinam quantos códigos acústicos são necessários para pronunciar a próxima palavra. Isso pertence ao caminho de saída.

O **Talker** cuida da saída. Ele consome representações do Thinker e produz tokens discretos de codec de áudio de forma autorregressiva. Um Transformer de difusão (DiT) em janela deslizante reconstrói trechos da forma de onda sem esperar a resposta inteira, reduzindo o tempo até o primeiro áudio.

Um token de saída do Talker ainda não é som reproduzível. É um código, não uma sequência de amplitudes. Para gerar o primeiro pacote, a reconstrução da forma de onda precisa de códigos suficientes para aquele trecho e do contexto local exigido pelo método. Uma janela limitada permite concluir esse trabalho antes que todos os códigos posteriores existam. A reprodução pode começar enquanto o sistema gera a continuação. Por isso, o Talker e o renderizador da forma de onda têm responsabilidades computacionais distintas. [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215)

A conexão com o Thinker não se resume a “esperar um texto completo e depois lê-lo em voz alta”. Representações ocultas permitem iniciar a produção de fala à medida que o conteúdo fica disponível. Ainda assim, a saída inicial deve permanecer fundamentada nesse conteúdo disponível. O tempo até o primeiro som depende, portanto, das dependências do pipeline inteiro, não apenas da velocidade com que o Talker prevê códigos.

O Qwen3.5-Omni mantém a divisão Thinker–Talker, amplia ambos os componentes com MoE de atenção híbrida e acrescenta **ARIA (Alinhamento de Intercalação de Taxa Adaptativa)**. ARIA não é outro nome para codificação de posições temporais. Ela coordena fluxos de texto e fala cujos tokenizadores avançam em taxas diferentes e variáveis. TMRoPE localiza eventos de entrada; ARIA sincroniza a produção da saída.

A necessidade de alinhamento decorre do que as unidades representam. A tokenização de texto divide formas escritas. Códigos de áudio descrevem o som ao longo do tempo. Um token de texto pode representar parte de uma palavra, enquanto a duração da fala também depende do conteúdo, do ritmo e das pausas. Não há uma regra geral que atribua uma quantidade fixa de códigos de fala a cada token textual. O caminho de saída precisa relacionar o avanço do texto à sua realização acústica sem obrigar os dois fluxos a avançar na mesma taxa. ARIA trata dessa relação dentro da resposta, não da marca de tempo de um evento de entrada. [Geração de fala no Qwen3.5-Omni](https://arxiv.org/abs/2604.15804)

Acompanhe o caminho da forma de onda até o limite entre versões. O Qwen2.5-Omni usa reconstrução por difusão em janela deslizante. O Qwen3.5-Omni usa quantização vetorial residual (RVQ): codebooks sucessivos aproximam o que os anteriores deixaram sem explicar. Um módulo de predição de múltiplos tokens (MTP) prevê os códigos residuais, e uma rede convolucional causal Code2Wav reconstrói a forma de onda. O sistema também complementa a codificação posicional temporal com cadeias explícitas de marcas de tempo. Compartilhar o nome Thinker–Talker não torna essas implementações idênticas.

A arquitetura é de ponta a ponta sem ser monolítica. Treinamento conjunto e uma interface conversacional única coexistem com módulos especializados e relógios separados.

Esse projeto determina o que precisa ser medido. Interação por voz exige mais de um número de latência:

- qualidade semântica da resposta;
- tempo até o primeiro pacote de áudio;
- fator de tempo real $RTF=t_{\mathrm{compute}}/t_{\mathrm{audio}}$. Abaixo de um, a geração é mais rápida que a reprodução;
- estabilidade do fluxo e prosódia;
- latência de interrupção e recuperação;
- sincronização de áudio e vídeo;
- semelhança de voz, quando há clonagem disponível.

A Seção 13 e o [laboratório da Seção 14](/courses/modern-llms/module-16/notebooks/) agora fixam a mecânica mínima — geometria dos blocos, custo KV e capacidade de quadros — antes de voltarmos ao áudio como modalidade temporal geral e compararmos as arquiteturas públicas.

## 13. Código de nível 1: geometria antes dos frameworks

As funções abaixo tornam explícitas três hipóteses: divisibilidade das dimensões da imagem, geometria KV do decodificador e capacidade inteira de quadros.

```python
"""Exact visual geometry and decoder-KV accounting; no implicit resize."""
from dataclasses import dataclass
from numbers import Integral

def positive_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError("expected a positive integer")
    return int(value)

@dataclass(frozen=True)
class PatchLayout:
    grid_h: int
    grid_w: int
    merge: int
    visual_tokens: int

def patch_layout(height, width, *, patch=14, merge=1):
    height, width, patch, merge = map(positive_count, (height, width, patch, merge))
    if height % patch or width % patch:
        raise ValueError("image dimensions must be divisible by patch")
    gh, gw = height // patch, width // patch
    if gh % merge or gw % merge:
        raise ValueError("patch grid must be divisible by merge on both axes")
    return PatchLayout(gh, gw, merge, (gh // merge) * (gw // merge))

def kv_mib(tokens, *, layers=32, kv_heads=8, head_dim=128, bytes_per_value=2):
    tokens, layers, kv_heads, head_dim, bytes_per_value = map(
        positive_count, (tokens, layers, kv_heads, head_dim, bytes_per_value))
    return tokens * 2 * layers * kv_heads * head_dim * bytes_per_value / 2**20

def video_frames_fit(context=256_000, text_reserve=4_000, tokens_per_frame=576):
    context, tokens_per_frame = map(positive_count, (context, tokens_per_frame))
    if (isinstance(text_reserve, bool) or not isinstance(text_reserve, Integral)
            or not 0 <= text_reserve < context):
        raise ValueError("text_reserve must be an integer in [0, context)")
    return (context - int(text_reserve)) // tokens_per_frame
```

Os valores apresentados na aula decorrem diretamente destas verificações:

```python
assert patch_layout(336, 336).visual_tokens == 576
assert 5 * patch_layout(336, 336).visual_tokens == 2880
assert patch_layout(1008, 1008, merge=2).visual_tokens == 1296
assert kv_mib(2880) == 360.0
assert video_frames_fit() == 437
```

Um processador real pode redimensionar ou preencher explicitamente uma imagem. As regiões preenchidas precisam entrar na contabilidade, mas nem todo processador expõe uma máscara de pixels separada. Siga o contrato da interface efetivamente usada. Truncamento inteiro silencioso não é uma política de pré-processamento.

## 15. Áudio é um fluxo contínuo de evidências

O áudio torna o problema de representação mais exigente do que uma imagem delimitada. Um minuto de fala cria uma sequência densa de quadros acústicos, mesmo quando a transcrição contém poucas palavras. O sistema precisa decidir quais propriedades da forma de onda sobrevivem à compressão e qual decodificador reconstruirá a resposta.

### Front-end e codificador: definir as evidências

Uma forma de onda se transforma em características espectrais, representações aprendidas ou tokens discretos de codec. Um codificador de reconhecimento automático de fala (ASR), como o Whisper, prioriza o conteúdo linguístico. Um sistema omni também pode precisar de prosódia, sons do ambiente, música, atributos do falante e alinhamento com o vídeo.

O codificador determina, portanto, se o modelo de linguagem recebe apenas “o que foi dito” ou uma descrição mais rica de como e quando foi dito.

### Compressão temporal: reservar posições por segundo

Quadros acústicos brutos são densos demais para a atenção direta de um LLM. Convoluções com passo, pooling ou um codec neural reduzem a taxa. A troca é semelhante à mesclagem espacial na visão: menos posições reduzem o custo, mas podem descartar detalhes fonéticos, emoção ou precisão temporal.

### Exemplo resolvido F: segundos, quadros, posições e códigos

Comecemos com seis segundos de áudio mono amostrado a $f_s=16000$ amostras/s. A forma de onda contém $L=96000$ amostras de amplitude, não 96.000 tokens de linguagem. Nosso front-end didático inicia uma janela de 400 amostras a cada $h=160$ amostras: uma janela de 25 ms e um salto de 10 ms. O início de cada janela permanece dentro do sinal; janelas incompletas recebem preenchimento à direita. Essa convenção produz

$$
F=\left\lceil\frac{L}{h}\right\rceil=600.
$$

As janelas se sobrepõem, portanto multiplicar sua quantidade pela largura não recupera o comprimento original do sinal. Uma transformada de Fourier de entrada real fornece 201 componentes de frequência por janela. Manter suas magnitudes produz uma matriz de características $600\times201$. Este pequeno front-end espectral pode ser inspecionado; não é uma réplica do codificador do Whisper ou do Qwen.

O número 201 vem da simetria espectral, não de outra etapa de compressão aprendida. Para um sinal real, os componentes de frequências positivas e negativas formam pares complexos conjugados. Com uma janela de comprimento par, a metade não redundante inclui tanto a frequência zero quanto a frequência de Nyquist, totalizando $400/2+1=201$ componentes. Manter apenas as magnitudes é uma escolha separada do front-end: ela descarta a informação de fase do espectro complexo. [Transformada para entradas reais do NumPy](https://numpy.org/doc/stable/reference/generated/numpy.fft.rfft.html)

Calcule a média de grupos sucessivos de quatro vetores de quadros. O resultado tem $\lceil600/4\rceil=150$ posições, cada uma com largura 201. Para outro comprimento de entrada, calcula-se a média do último grupo curto apenas sobre os quadros existentes. A quantidade de posições e a largura das características são eixos distintos. Se essas posições forem projetadas para o decodificador da Seção 7, seus KV custam $150\cdot128/1024=18.75$ MiB, sem contar o trabalho do front-end e do projetor.

Agora considere um **cenário separado de codec**: 75 quadros/s e oito codebooks com 1.024 entradas cada. Seis segundos exigem 450 quadros temporais e $450\cdot8=3600$ índices. Dez bits por índice resultam em um payload de largura fixa de 36.000 bits, ou $75\cdot8\cdot10=6000$ bits/s. Cabeçalhos, informação auxiliar e codificação entrópica ficam fora deste cálculo; ele não prevê o tamanho de um arquivo.

Os 3.600 índices não determinam de forma única o KV do decodificador. Um sistema poderia achatá-los em 3.600 posições sequenciais, combinar os oito códigos de cada quadro em uma representação ou usar um preditor separado para alguns codebooks. A implementação do EnCodec separa explicitamente os eixos de lote, codebook e tempo como `[B,K,T]`. Esse contrato ilustra a distinção sem prescrever a topologia de um modelo omni arbitrário. [Codificação e decodificação do EnCodec](https://github.com/facebookresearch/encodec/blob/main/encodec/model.py)

![VIZ m16/11 — duas representações de seis segundos de som](assets/modern-llms/en/module-16/m16_11_audio_units.svg)
*O front-end espectral didático e um cenário separado com vários codebooks. Quadros temporais, códigos discretos e posições do decodificador são quantidades distintas.*

**Segunda leitura: quantização vetorial residual.** A RVQ codifica o que os codebooks anteriores deixaram sem explicar. Para o vetor de entrada $z$, o primeiro livro seleciona $e_1$; o segundo aproxima $z-e_1$, produzindo a reconstrução $e_1+e_2$. Com $z=(1.6,-0.6)$, $e_1=(1,0)$ e $e_2=(0.5,-0.5)$, o erro quadrático cai de $0.72$ após o primeiro livro para $0.02$ após o segundo. Esses livros são definidos manualmente e cada um inclui zero, portanto a entrada residual mais próxima não pode ser pior do que não aplicar correção alguma. Um conjunto arbitrário de livros não garante essa propriedade. O mesmo mecanismo de codificação residual aparece na [implementação do EnCodec](https://github.com/facebookresearch/encodec/blob/main/encodec/quantization/core_vq.py).

O tamanho da representação também é diferente da velocidade de saída. Suponha que um decodificador de fala crie seis segundos de áudio em 2,4 segundos: $RTF=2.4/6=0.4$. Seu primeiro pacote poderia chegar após 0,18 segundo, uma medida de latência separada. Esses tempos são ilustrativos, não medições feitas pelo nosso exemplo espectral. Um $RTF<1$ médio não elimina pausas durante a reprodução; a avaliação em fluxo precisa inspecionar quando cada bloco fica pronto.

### Raciocínio semântico: conectar o fluxo à tarefa

Um módulo centrado em linguagem interpreta as evidências, responde a uma pergunta ou planeja uma ação. Coordenadas temporais conectam áudio a vídeo e texto. Quando a fala se sobrepõe a um evento na tela, a simples ordem dos tokens não basta; eventos simultâneos precisam de referências temporais compatíveis.

### Geração de fala: devolver um fluxo, não uma frase

O estado no nível da linguagem é convertido em tokens de codec e, depois, em forma de onda. Um sistema ao vivo precisa começar a falar antes que a resposta inteira esteja pronta e parar ou se recuperar quando o usuário o interrompe. O decodificador determina, portanto, não só a qualidade da voz, mas também o atraso de transmissão e o comportamento full-duplex.

Qwen2.5-Omni e Qwen3.5-Omni documentam um desses caminhos; o Step-Audio 2 apresenta outro relatório público sobre sistemas de áudio. Seus números de latência só são comparáveis quando idioma, hardware, buffering e contratos de saída são equivalentes.

O áudio reconduz o capítulo ao modelo conceitual de abertura. Um passaporte de modelo útil precisa informar a taxa de representação, a compressão, a geometria temporal, o caminho de memória e o decodificador de saída — e não apenas exibir um selo “compatível com áudio”.

## 16. Como ler o panorama público pelos eixos de projeto

![VIZ m16/09 — panorama multimodal baseado em fontes](assets/modern-llms/en/module-16/m16_09_landscape.svg)
*O retrato compara arquiteturas e entradas/saídas documentadas, sem tentar reconstruir detalhes proprietários a partir do comportamento do produto.*

A tabela a seguir não é um ranking. Ela reúne respostas documentadas às quatro obrigações apresentadas na Seção 1.

| Sistema | Entrada | Saída | Ênfase arquitetural | Evidência pública |
|---|---|---|---|---|
| Qwen3-VL | texto, imagens, vídeo | texto | resolução dinâmica, M-RoPE intercalado, DeepStack, contexto de 256K | relatório, código e família de modelos lançada |
| InternVL3.5 / Flash | texto, imagens, vídeo | texto | ViR no Flash, implantação desacoplada de visão e LLM, Cascade RL | relatório, código e pesos |
| Qwen3.5-Omni | texto, imagens, áudio, vídeo | texto e fala em fluxo | Thinker–Talker, TMRoPE, ARIA, MoE com atenção híbrida, contexto de 256K | relatório e API documentada; isso não afirma que os pesos sejam abertos |
| InternVL-U | texto e imagens | texto, geração e edição de imagens | LLM multimodal mais uma cabeça de geração MMDiT | relatório do sistema de 4B |
| Chameleon | texto e imagens | artigo: texto/imagens; pesos lançados: texto | fusão inicial por tokens discretos | artigo e artefatos da família |
| Janus | texto e imagens | texto e imagens | caminhos visuais separados, Transformer compartilhado | artigo, código e família de modelos |

Esta seleção, orientada por mecanismos, foi verificada em 11 de outubro de 2026; não é um ranking exaustivo de lançamentos. A configuração também importa dentro de uma família: o Qwen3-VL usa blocos de 16 pixels, enquanto nosso exemplo de 1008×1008 com blocos de 14 pixels usa uma geometria semelhante à do Qwen2-VL. A etapa de treinamento “256K” do relatório do Qwen3.5-Omni especifica 262.144 posições. O cálculo didático com 256.000 posições é um cenário separado.

O primeiro eixo é o **controle do orçamento de entrada**. O Qwen3-VL combina processamento dinâmico, M-RoPE intercalado, DeepStack e contexto de 256K. O InternVL3.5-Flash usa ViR e posicionamento desacoplado do codificador visual e do LLM. Ambos produzem texto, mas um enfatiza uma sequência intercalada comum, enquanto o outro explicita uma fronteira mais forte de roteamento e implantação.

O segundo eixo é o **contrato de saída**. O Qwen3.5-Omni precisa produzir fala em fluxo; por isso, Thinker–Talker, TMRoPE e ARIA fazem parte de seu passaporte arquitetural. O relatório apresenta limites diferentes para sinais diferentes — mais de dez horas de áudio e 400 segundos de vídeo 720p a um quadro por segundo. Esses limites decorrem de um processador e de uma arquitetura concretos, não apenas do número de contexto 256K.

O terceiro eixo é o **local da especialização**. O Chameleon compartilha tokens discretos, o Janus compartilha o Transformer enquanto separa os caminhos visuais, e o InternVL-U compartilha o raciocínio centrado em linguagem enquanto delega a renderização de imagens a uma cabeça MMDiT. Capacidades externas parecidas podem surgir de fronteiras internas diferentes.

Esse é o argumento do capítulo em poucas palavras. Sistemas multimodais diferem em onde comprimem evidências, onde preservam estrutura e onde especializam a saída. Para uma API proprietária, o registro justificável se limita a entradas, saídas, limites, preços e data documentados. O comportamento da interface, por si só, não revela se o serviço contém um único modelo de ponta a ponta ou uma cascata coordenada.

## 17. Acompanhe uma solicitação por um passaporte multimodal

Um passaporte útil começa com uma solicitação real que contenha mídia, e não com o nome de um modelo. Acompanhe as evidências por cinco etapas.

### 1. Identifique o fluxo de processamento de entrada

Registre como a mídia bruta se transforma em posições:

- `patch_size`, `temporal_patch_size` e `spatial_merge_size`;
- limites de pixels e regras de arredondamento;
- política de recortes e miniaturas;
- amostragem de quadros de vídeo;
- taxa de amostragem de áudio, passo do codificador e posições por segundo.

Esses campos convertem pixels e segundos em um orçamento de tokens. O comprimento máximo de contexto, sem eles, diz pouco sobre a capacidade multimídia utilizável.

### 2. Rastreie o caminho de fusão

Determine se os vetores visuais entram na autoatenção do decodificador, são reduzidos por um reamostrador ou permanecem em memória externa acessada por atenção cruzada. Registre se visão e linguagem foram treinadas em conjunto, se compreensão e geração usam caminhos separados e se as modalidades de saída têm decodificadores dedicados.

Esta etapa determina se o cálculo comum de KV do decodificador se aplica.

### 3. Rastreie o caminho de saída

Suporte a uma entrada não implica geração dessa modalidade. Identifique qual módulo emite texto, latentes de imagem, tokens de codec de áudio ou blocos de forma de onda, e em que taxa.

### 4. Meça o sistema com a solicitação real

Colete:

- posições visuais ou de áudio após o pré-processamento;
- latência do codificador;
- tempo de prefill da linguagem;
- KV e pico de memória;
- tempo até o primeiro token de texto (TTFT), latência entre tokens (ITL) ou latência até o primeiro áudio;
- reutilização quando várias perguntas se referem ao mesmo objeto de mídia.

O resultado mostra não só se a solicitação cabe, mas também qual componente é o gargalo.

### 5. Registre o status dos artefatos

Diferencie artigo, código-fonte, pesos abertos, API hospedada e demonstração de produto. Cada um permite um nível diferente de inspeção e reprodução. Um teste comportamental pode verificar uma capacidade exposta, mas não a topologia interna: uma API pode encaminhar solicitações entre modelos especializados, ou um produto pode desativar uma cabeça de geração existente no sistema subjacente.

O passaporte completo responde à pergunta de abertura do capítulo. Ele mostra como evidências físicas se tornaram uma representação do modelo, quanto isso custou, que estrutura sobreviveu e qual componente produziu a saída.

## 20. Principais conclusões e fontes

![VIZ m16/10 — testando um fluxo treinável](assets/modern-llms/en/module-16/m16_10_cheatsheet.svg)
*Um fluxo treinável completo de pixels à resposta. As configurações de 16 e 4 posições alcançam 16/16 e 6/16 em dados de brilho retidos para teste. Os controles com imagens em branco alcançam 4/16 e 6/16. Esses são resultados de um modelo didático, não um benchmark de grandes VLMs.*

O capítulo começou com uma solicitação rica em mídia e quatro obrigações de projeto. Agora, a maioria das diferenças arquiteturais pode ser entendida como diferentes maneiras de posicionar essas obrigações.

**Representação.** CLIP e SigLIP criam alinhamento semântico. O ViT converte a área da imagem em posições de blocos. Codificadores e codecs de áudio fazem o mesmo com um sinal temporal. A representação determina quais evidências chegam ao raciocínio no nível da linguagem.

**Orçamento.** Os exemplos declarados produzem 576, 2.880 e 1.296 posições visuais. Sob o contrato de autoatenção GQA com 32 camadas, geram 72, 360 e 162 MiB de estado KV. Uma topologia de fusão diferente exige outro modelo de contabilização.

**Compressão e conexão.** Uma MLP altera a largura, mas mantém as posições. Um Q-Former ou reamostrador reduz a quantidade de posições por meio de um gargalo de informação. A atenção cruzada mantém o estado visual fora do fluxo de texto. Um conector desloca o custo entre componentes; não o elimina.

**Estrutura.** A resolução dinâmica faz a computação depender da entrada. Esquemas no estilo M-RoPE preservam altura, largura e tempo. O vídeo transforma o comprimento de contexto em seleção de evidências: 7.200 quadros com 576 tokens cada produzem 4,15 milhões de posições antes do texto.

**Saída.** Chameleon, Janus e InternVL-U mostram que uma interface de usuário única não exige uma única representação visual. Thinker–Talker mostra o mesmo para a fala: integração de evidências e geração de áudio podem compartilhar treinamento e contexto, mas operar com relógios diferentes.

**Conclusão de engenharia.** Um rótulo “compatível com visão/áudio/vídeo” não é uma especificação do sistema. Precisamos conhecer o processador, a geometria dos tokens, o caminho de fusão, a organização do estado, o decodificador de saída, as medições e o status dos artefatos.

### Fontes primárias

- ViT — [An Image is Worth 16×16 Words](https://arxiv.org/abs/2010.11929)
- CLIP — [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020)
- SigLIP — [Sigmoid Loss for Language Image Pre-Training](https://arxiv.org/abs/2303.15343)
- Flamingo — [a Visual Language Model for Few-Shot Learning](https://arxiv.org/abs/2204.14198)
- BLIP-2 — [Bootstrapping Language-Image Pre-training](https://arxiv.org/abs/2301.12597)
- LLaVA — [Visual Instruction Tuning](https://arxiv.org/abs/2304.08485)
- LLaVA-1.5 — [Improved Baselines with Visual Instruction Tuning](https://arxiv.org/abs/2310.03744)
- Qwen2-VL — [Dynamic Resolution and M-RoPE](https://arxiv.org/abs/2409.12191)
- Qwen2.5-VL — [relatório técnico](https://arxiv.org/abs/2502.13923)
- Qwen3-VL — [relatório técnico](https://arxiv.org/abs/2511.21631)
- InternVL3.5 — [relatório técnico](https://arxiv.org/abs/2508.18265)
- Chameleon — [Mixed-Modal Early-Fusion Foundation Models](https://arxiv.org/abs/2405.09818)
- Janus — [Decoupling Visual Encoding for Understanding and Generation](https://arxiv.org/abs/2410.13848)
- InternVL-U — [Understanding, Reasoning, Generation and Editing](https://arxiv.org/abs/2603.09877)
- Qwen2.5-Omni — [relatório técnico](https://arxiv.org/abs/2503.20215)
- Qwen3.5-Omni — [relatório técnico](https://arxiv.org/abs/2604.15804)
- Chameleon — [documentação da interface lançada](https://huggingface.co/docs/transformers/en/model_doc/chameleon)
- Qwen3-VL — [código do desenvolvedor e instruções do processador](https://github.com/QwenLM/Qwen3-VL)
- SigLIP — [implementação de referência da função de perda](https://github.com/google-research/big_vision/blob/main/big_vision/trainers/proj/image_text/siglip.py)
- Step-Audio 2 — [relatório técnico](https://arxiv.org/abs/2507.16632)

**Próximo:** o Módulo 17 aborda embeddings, recuperação e RAG. A geometria contrastiva da Seção 5 se torna um mecanismo para pesquisar dados externos.

---

*Panorama verificado em 11 de outubro de 2026. As contagens de blocos, o estado KV, o InfoNCE, o treinamento equivalente denso e o orçamento de vídeo são cenários reproduzíveis do módulo; um processador real pode acrescentar redimensionamento, preenchimento, blocos temporais e tokens separadores.*
