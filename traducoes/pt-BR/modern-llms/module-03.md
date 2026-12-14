# Módulo 3. O Transformer básico

*Modern LLMs · Aula do Módulo 3*

O Módulo 2 levou o texto até a entrada da rede neural: um tokenizador atribuiu identificadores a partes da sequência de caracteres, e uma consulta de embeddings selecionou as linhas correspondentes de uma tabela aprendida. Nesse ponto, um mesmo token recebe o mesmo vetor inicial onde quer que ocorra. Prever uma continuação, porém, exige mais do que reconhecer o token. Exige conhecer o que está ao seu redor.

Este capítulo acompanha o cálculo que torna essa dependência possível. Um Transformer constrói **representações contextuais**: posições trocam informações, transformam as características que reuniram e passam o resultado às camadas seguintes. Na outra extremidade está a projeção para o vocabulário que conhecemos no Módulo 2. Nossa tarefa é compreender o cálculo que conecta essas duas extremidades do modelo.

Os pré-requisitos são multiplicação de matrizes, compreensão de dimensões e os embeddings apresentados no Módulo 2. A seção 2 apresenta um tensor simplesmente como um array multidimensional; os demais conceitos aparecem conforme o cálculo exige. Primeiro estudaremos as operações e montaremos o Transformer codificador–decodificador original; depois examinaremos o código de um pequeno bloco causal, núcleo de um modelo de linguagem composto apenas por decodificador.

**Escolha um caminho de leitura**

**Na primeira leitura**, siga as seções 1 a 12 em ordem. Na seção 2, concentre-se no tensor de entrada: o índice completo de dimensões é expansível e pode esperar até que a atenção seja familiar. Na seção 4.3, concentre-se primeiro no que o escalonamento realiza; na seção 4.5, reserve tempo para acompanhar as pequenas matrizes. Compare treinamento e geração nas seções 11 e 12 e complete a explicação com as seções 16 e 22.

**Para reproduzir o cálculo**, retorne ao índice de dimensões, ao argumento da seção 4.3 e ao código das seções 13 a 15. Os [exercícios](/courses/modern-llms/module-03/exercises/) e [notebooks](/courses/modern-llms/module-03/notebooks/) separados do módulo permitem percorrer o mesmo caminho por conta própria.

**Para consulta posterior**, as dimensões estão reunidas nas seções 2 e 15, as máscaras na seção 5, a ordem da normalização na seção 8 e as confusões comuns na seção 17. Os [testes](/courses/modern-llms/module-03/tests/) separados permitem verificar sua compreensão.

![VIZ m3/01 — três caminhos pelos fundamentos do Transformer](assets/modern-llms/en/module-03/m3_01_learning_route.svg)
*Comece acompanhando as informações, depois reproduza o cálculo e mantenha os contratos de dimensões e máscaras por perto para consulta.*

## 1. Por que o Transformer foi necessário

Suponha que o modelo já tenha seus vetores de entrada. Cada um descreve o conteúdo em uma posição, mas isso sozinho não basta para traduzir uma frase, resumir um documento ou prever o que vem a seguir. Em cada posição, o modelo precisa reunir dois tipos de informação:

1. o conteúdo local do token atual;
2. informações de outras posições, sendo que as posições úteis dependem do contexto.

Em “o banco aumentou a taxa”, o significado de “taxa” é delimitado por “banco”. Em código, um delimitador de fechamento pode depender de uma construção aberta muitas linhas antes. Durante a tradução, cada token de destino precisa usar tanto o prefixo de destino já gerado quanto a sequência completa de origem.

Uma forma de transportar contexto é atualizar um estado sequencialmente. Uma rede recorrente calcula o estado $t$ a partir do estado $t-1$, de modo que cada etapa precisa esperar a anterior. Um Transformer organiza a troca de outra maneira. Por meio da **atenção**, cada posição constrói uma mistura ponderada de vetores das posições às quais tem acesso. Quando a posição solicitante e suas fontes pertencem à mesma sequência, a operação é chamada de **autoatenção**.

Uma **rede de propagação direta (FFN)** transforma, então, as características em cada posição. Dois trabalhos distintos começam a tomar forma: reunir informações do contexto e processar a representação resultante. As camadas ainda dependem das camadas anteriores, mas as posições dentro de uma camada podem ser calculadas em conjunto. Mais adiante veremos por que isso é compatível com a geração de um token por vez.

Poder ler outras posições não significa que todas estejam disponíveis. Na previsão do próximo token, o futuro é desconhecido; uma **máscara causal** impõe essa restrição proibindo o acesso a posições posteriores. Um **sinal posicional** tem outra finalidade: representa onde um token ocorre. As seções 3 e 5 mostram como localização e permissão de leitura funcionam juntas.

As mesmas operações podem ser conectadas de maneiras diferentes. O [artigo original do Transformer (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762) trata de tradução com dois fluxos: o texto de origem e a tradução em produção. Seu **codificador** transforma a origem em vetores contextuais, chamados coletivamente de memória do codificador. Seu **decodificador** constrói a tradução lendo tanto o prefixo de destino disponível quanto essa memória. A atenção que lê de outro fluxo é chamada de **atenção cruzada**.

Um modelo de linguagem **composto apenas por decodificador** não tem um codificador separado: prompt e continuação ocupam uma única sequência. Por enquanto, mantenha os dois projetos distintos em vez de tentar memorizar cada componente. Primeiro aprenderemos as operações compartilhadas, montaremos o modelo de tradução e depois retornaremos à modelagem causal de linguagem. O diagrama abaixo apresenta o conjunto cujas partes se tornarão gradualmente familiares.

![VIZ m3/02 — o Transformer codificador–decodificador completo](assets/modern-llms/en/module-03/m3_02_transformer_overview.svg)
*O ramo de origem produz vetores contextuais. O decodificador os utiliza por atenção cruzada enquanto constrói a tradução. As seções 8 a 10 detalham as subcamadas e os caminhos residuais dentro de cada ramo.*

### 1.1. Escopo desta aula

O objetivo imediato é compreender o cálculo básico. Os links a seguir são um mapa de tópicos posteriores, não uma lista de pré-requisitos:

- O [Módulo 4](module-04.md) desenvolve métodos posicionais modernos;
- o [Módulo 5](module-05.md) avança de MHA para GQA, MLA e FlashAttention;
- o [Módulo 6](module-06.md) estuda o bloco residual moderno;
- o [Módulo 10](module-10.md) transforma a passagem direta autorregressiva em atendimento eficiente de solicitações.

Este capítulo é independente. Esses links aprofundam o assunto, mas não são pré-requisitos para concluir a aula.

## 2. Notação e dimensões dos tensores

Antes de transformar os vetores, estabeleça como ler o array que os contém. Uma representação de token contém $d_{model}$ coordenadas; uma sequência contém $T$ posições. Um **lote** (*batch*) agrupa $B$ exemplos a serem processados juntos. Seus vetores ocupam um tensor — um array multidimensional — de dimensões $B\times T\times d_{model}$. Cada eixo responde a uma pergunta diferente: qual exemplo, qual posição e qual coordenada de sua representação?

Por enquanto, mantenha em vista $X\in\mathbb R^{B\times T\times d_{model}}$ e o significado de seus três eixos. Outras dimensões aparecerão com as operações que as exigem: consultas, chaves e valores na seção 4 e cabeças na seção 6. A referência abaixo reúne essas dimensões para uso posterior. Em uma primeira leitura, basta seguir para o fluxo residual.

**Índice completo de dimensões — segunda leitura e consulta**

| Símbolo | Significado |
|---|---|
| $B$ | tamanho do lote |
| $T$ | comprimento da sequência |
| $T_q$, $T_k$ | número de consultas e chaves; normalmente iguais na autoatenção |
| $d_{model}$ | número de características no fluxo principal de representações |
| $h$ | número de cabeças de atenção |
| $d_k$, $d_v$ | largura de chave/consulta e largura de valor por cabeça |
| $d_{ff}$ | largura oculta da FFN |
| $\lvert \mathcal V \rvert$ | tamanho do vocabulário |

Após a consulta de embeddings:

$$
X \in \mathbb{R}^{B \times T \times d_{model}}.
$$

Para atenção com múltiplas cabeças, é conveniente explicitar o eixo das cabeças:

$$
Q \in \mathbb{R}^{B \times h \times T_q \times d_k}, \qquad
K \in \mathbb{R}^{B \times h \times T_k \times d_k}, \qquad
V \in \mathbb{R}^{B \times h \times T_k \times d_v}.
$$

Os pesos de atenção têm dimensões:

$$
A \in \mathbb{R}^{B \times h \times T_q \times T_k}.
$$

Denotaremos por $Z$ a mistura de valores produzida por cada cabeça:

$$
Z=AV \in \mathbb{R}^{B \times h \times T_q \times d_v}.
$$

O último eixo de $A$ é o **eixo das chaves**. A softmax é aplicada nele: para um elemento fixo do lote, uma cabeça e uma consulta, os pesos das chaves devem somar um. Já o último eixo de $Z$ tem largura de valor $d_v$.

Essa é a primeira propriedade que deve ser preservada. A segunda é que as cabeças concatenadas e a projeção de saída $W_O$ precisam retornar à largura $d_{model}$; caso contrário, o resultado não poderá ser somado ao fluxo residual.

### 2.1. O fluxo residual como caminho principal

À medida que uma representação passa pelas camadas, seu conteúdo muda enquanto o tensor principal mantém as dimensões $B\times T\times d_{model}$. Esse caminho principal é o **fluxo residual**. Uma subcamada — atenção ou uma FFN — não precisa recriar toda a representação. Ela calcula uma atualização de mesmas dimensões, e uma **conexão residual** soma essa atualização à entrada:

$$
x \leftarrow x + \operatorname{Sublayer}(x).
$$

Essa expressão mostra apenas a soma; a seção 8 posicionará a normalização ao seu redor. A soma exige dimensões compatíveis para a entrada e a atualização. Portanto, uma mudança inesperada na última dimensão desse bloco geralmente indica um erro de dimensões ou a falta de uma projeção de saída, e não uma propriedade especial do Transformer.

## 3. Etapa 1: tokens, embeddings e posições

Neste modelo didático, os IDs formam o intervalo denso $0,\ldots,|\mathcal V|-1$, e a tabela tem exatamente $|\mathcal V|$ linhas. Artefatos reais podem distinguir IDs definidos, intervalo de IDs e linhas alocadas, como explica o Módulo 2.

Voltemos agora ao início da passagem direta. Como o Módulo 2 estabeleceu, uma rede neural não recebe diretamente uma sequência de caracteres: primeiro, um tokenizador mapeia o texto para identificadores inteiros:

$$
(t_1,t_2,\ldots,t_T), \qquad t_i \in \{0,\ldots,|\mathcal V|-1\}.
$$

Uma matriz de embeddings

$$
E \in \mathbb{R}^{|\mathcal V| \times d_{model}}
$$

atua como uma tabela de consulta aprendida. A linha $E_{t_i}$ é o vetor do token na posição $i$. A consulta em lote produz um tensor de dimensões $B \times T \times d_{model}$.

A arquitetura original escalonava os embeddings dos tokens por $\sqrt{d_{model}}$ e somava uma codificação posicional:

$$
x_{pos}=\sqrt{d_{model}}\,E[t_{pos}] + PE(pos).
$$

O fator de escala não é uma lei universal de todo LLM; ele pertence à receita de 2017. A ideia importante é a soma: conteúdo do token e posição entram no mesmo espaço residual.

### 3.1. Por que a ordem desaparece sem posições

Considere a autoatenção sem máscara e sem informação posicional. Permutar os vetores de entrada permuta os vetores de saída da mesma maneira. O mecanismo vê um conjunto de vetores e relações entre eles, mas não sabe qual vetor veio primeiro.

Por exemplo, o vetor associado a “cachorro” não muda quando “cachorro morde pessoa” se torna “pessoa morde cachorro” sob essas hipóteses; sua linha de saída apenas se desloca. Essa propriedade é a **equivariância por permutação**, não uma invariância completa da saída. Uma máscara causal rompe essa simetria, portanto o argumento se aplica especificamente à atenção sem máscara e sem informação posicional.

### 3.2. Codificação senoidal no artigo original

As dimensões pares e ímpares usam pares seno/cosseno em frequências diferentes:

$$
PE(pos,2i)=\sin\left(\frac{pos}{10000^{2i/d_{model}}}\right),
$$

$$
PE(pos,2i+1)=\cos\left(\frac{pos}{10000^{2i/d_{model}}}\right).
$$

Aqui, $pos$ começa em zero, e $i$ indexa pares de coordenadas de $0$ a $d_{model}/2-1$ para uma largura par. Um $i$ pequeno produz oscilações mais rápidas; um $i$ grande produz oscilações mais lentas. Isso fornece várias escalas de variação. Conseguir calcular um código posicional além dos comprimentos de treinamento não garante, por si só, comportamento útil do modelo nesses comprimentos.

![VIZ m3/03 — codificação posicional senoidal](assets/modern-llms/en/module-03/m3_03_positional_encoding.png)
*Quatro dimensões de uma codificação. O par de alta frequência muda rapidamente de uma posição para outra, enquanto o par de baixa frequência fornece um fundo de variação lenta.*

Essa fórmula fixa é um ponto de partida conveniente. O Módulo 4 a compara com tabelas aprendidas, vieses relativos e rotações RoPE. Por enquanto, o resultado central é que um vetor de token carrega informações tanto sobre o conteúdo quanto sobre a posição.

### 3.3. Uma rápida verificação de dimensões

Sejam $B=2$, $T=5$ e $d_{model}=8$:

- `token_ids`: `[2, 5]`;
- `embedding(token_ids)`: `[2, 5, 8]`;
- `position_encoding[:5]`: `[5, 8]`;
- após broadcasting e soma: `[2, 5, 8]`.

A tabela posicional não precisa de um eixo de lote. A mesma coordenada $pos$ é usada para cada item do lote.

## 4. Etapa 2: atenção por produto escalar escalonado

Cada posição agora tem um vetor, mas as informações de outras posições ainda precisam de uma maneira de entrar nele. Simplesmente tirar a média de todos os vetores disponíveis daria a cada posição a mesma regra para reunir contexto. A atenção, em vez disso, separa duas perguntas: **com quais fontes esta posição deve buscar correspondência** e **o que essas fontes devem contribuir**?

Uma **consulta** (*query*) representa o lado solicitante da comparação. Cada fonte disponível fornece uma **chave** (*key*), que é comparada com a consulta para obter uma pontuação de compatibilidade. A fonte também fornece um **valor** (*value*): o vetor que entrará na mistura resultante. As chaves ajudam a determinar os pesos; os valores determinam o que é misturado. A linguagem de solicitações e buscas orienta a compreensão do cálculo, mas não afirma que esses vetores implementem regras de recuperação escritas à mão. Suas projeções são aprendidas.

Um desses cálculos é uma **cabeça de atenção**. As matrizes $Q$, $K$ e $V$ reúnem consultas, chaves e valores como linhas. Consultas e chaves têm largura $d_k$ por cabeça; valores têm largura $d_v$. Há $T_q$ consultas e $T_k$ chaves e valores. Chaves e valores existem em quantidades iguais porque cada fonte fornece um de cada.

O cálculo para uma cabeça é:

$$
\operatorname{Attention}(Q,K,V)
=
\operatorname{softmax}\!\left(
\frac{QK^\top}{\sqrt{d_k}}
\right)V.
$$

A **softmax** converte pontuações em pesos não negativos que somam um. Aqui, ela opera separadamente para cada linha de consulta, ao longo das chaves disponíveis. A transposta $K^\top$ troca os dois últimos eixos para que o produto matricial compare cada consulta com cada chave. Acrescentaremos o mascaramento depois de compreender essa mistura.

É útil decompor a equação em três etapas:

$$
S=\frac{QK^\top}{\sqrt{d_k}},
\qquad
A=\operatorname{softmax}_{\mathrm{row}}(S),
\qquad
Z=AV.
$$

$S$ contém as pontuações de compatibilidade escalonadas, $A$ contém os pesos da mistura e $Z$ contém os vetores resultantes. O símbolo $W_O$ na seção 6 designará, por sua vez, a matriz de projeção de saída.

A identidade matricial $Z=AV$ significa, linha por linha:

$$
z_i=\sum_{j=1}^{T_k} a_{ij}v_j.
$$

Cada posição de consulta recebe uma soma ponderada de vetores de valor. A seção 5 mantém o mesmo cálculo, mas substitui $S$ por pontuações mascaradas $\widetilde S$ antes da softmax.

![VIZ m3/04 — os papéis de consulta, chave e valor](assets/modern-llms/en/module-03/m3_04_qkv_roles.svg)
*$Q$, $K$ e $V$ não são três tipos de tokens. São três papéis aprendidos atribuídos a representações. Uma analogia com consulta a uma tabela ajuda, desde que lembremos que consulta, índice e conteúdo transmitido se adaptam em conjunto durante o treinamento.*

### 4.1. De onde vêm $Q$, $K$ e $V$

Na autoatenção, os três tensores são projeções lineares da mesma entrada $X$:

$$
Q=XW_Q, \qquad K=XW_K, \qquad V=XW_V.
$$

Para uma cabeça, podemos escrever:

$$
W_Q,W_K \in \mathbb{R}^{d_{model}\times d_k}, \qquad
W_V \in \mathbb{R}^{d_{model}\times d_v}.
$$

Uma projeção linear é uma multiplicação por uma matriz aprendida. Ela permite que a mesma representação sirva a finalidades diferentes: comparar uma solicitação, disponibilizar uma fonte para comparação e fornecer a informação a transmitir. Uma posição pode solicitar informações a outras e também atuar como fonte para elas. Precisamos de três transformações de sua representação, não de três tipos diferentes de token.

As matrizes de projeção são parâmetros do modelo aprendidos durante o treinamento. As próprias consultas, chaves e valores são calculados a partir da entrada atual. Portanto, as regras de transformação persistem entre solicitações, enquanto o padrão específico de interações muda conforme o texto.

Na atenção cruzada, as fontes diferem:

$$
Q=X_{decoder}W_Q, \qquad K=X_{encoder}W_K, \qquad V=X_{encoder}W_V.
$$

A atenção cruzada muda a origem dos vetores, mantendo a mesma operação de pontuação e mistura.

### 4.2. Por que usar um produto escalar

Antes do escalonamento, o produto escalar da consulta $q_i$ com a chave $k_j$ é:

$$
u_{ij}=\sum_{r=1}^{d_k}q_{ir}k_{jr}, \qquad s_{ij}=u_{ij}/\sqrt{d_k}.
$$

As pontuações $s_{ij}$ antes da softmax são **logits de atenção**. Ainda não são probabilidades: a normalização transforma cada linha em pesos sobre as chaves. Mais adiante, usaremos o mesmo termo para as pontuações de saída do modelo sobre itens do vocabulário.

Uma pontuação maior recebe um peso maior, mantidas as demais condições. O sinal, por si só, não estabelece relevância: a softmax compara as pontuações dentro de uma linha. Para vetores não nulos, a **similaridade de cosseno** é $q^\top k/(\|q\|\|k\|)$, que elimina seus comprimentos pela normalização. A pontuação por produto escalar usada aqui mantém informações tanto de magnitude quanto de direção.

### 4.3. Por que dividir por $\sqrt{d_k}$

Ainda há uma questão de escala. Um produto escalar soma contribuições de todas as coordenadas, portanto aumentar a largura pode aumentar a dispersão da soma. Para ver por que a divisão ajuda, considere um caso simples: as coordenadas $q_r$ e $k_r$ são independentes, têm média zero e variância unitária. Então:

$$
q^\top k=\sum_{r=1}^{d_k}q_rk_r,
$$

e, sob essas hipóteses simplificadoras:

$$
\operatorname{Var}(q^\top k)=d_k.
$$

O desvio-padrão cresce como $\sqrt{d_k}$. Sem escalonamento, chaves mais largas podem produzir logits grandes, saturar a softmax, tornar a distribuição quase one-hot e deixar gradientes pequenos para as posições que não venceram.

Após a divisão:

$$
\operatorname{Var}\left(\frac{q^\top k}{\sqrt{d_k}}\right)=1.
$$

Isso não é um teorema sobre uma rede treinada: as coordenadas aprendidas não são independentes nem têm variância unitária garantida. Ainda assim, é uma explicação exata da escala natural e de um fenômeno que o notebook reproduz com vetores aleatórios.

### 4.4. Softmax e o eixo correto

Para a consulta $i$ na atenção sem máscara:

$$
a_{ij}=\frac{\exp(s_{ij})}{\sum_{m=1}^{T_k}\exp(s_{im})}.
$$

Portanto:

$$
a_{ij}\geq 0, \qquad \sum_{j=1}^{T_k} a_{ij}=1.
$$

Em código, isso é `softmax(scores, dim=-1)` quando o último eixo é $T_k$. Uma escolha errada, como `dim=-2`, pode não gerar exceção. Ela normalizará as consultas em vez das chaves. Uma asserção sobre a soma das linhas é, portanto, um teste unitário essencial. A atenção mascarada aplica a mesma normalização a $\widetilde S$ da seção 5.

### 4.5. Atenção à mão: um exemplo numérico completo

Use uma cabeça, três posições e $d_k=d_v=2$:

$$
Q=K=
\begin{bmatrix}
1&0\\
0&1\\
1&1
\end{bmatrix},
\qquad
V=
\begin{bmatrix}
1&0\\
0&2\\
3&1
\end{bmatrix}.
$$

As pontuações escalonadas são:

$$
\frac{QK^\top}{\sqrt 2}
=
\begin{bmatrix}
0.707&0&0.707\\
0&0.707&0.707\\
0.707&0.707&1.414
\end{bmatrix}.
$$

Aplique a **restrição causal**: a linha 1 pode ler a chave 1, a linha 2 pode ler as chaves 1–2 e a linha 3 pode ler as três. Substitua as pontuações das chaves futuras por $-\infty$ **antes** da softmax, tornando suas exponenciais iguais a zero, e normalize sobre as chaves restantes. Isso fornece:

$$
A\approx
\begin{bmatrix}
1&0&0\\
0.330&0.670&0\\
0.248&0.248&0.503
\end{bmatrix}.
$$

Seja $Z$ a saída da cabeça. Em forma matricial, $Z=AV$, enquanto cada linha de consulta é:

$$
z_i=\sum_{j=1}^{T_k}a_{ij}v_j.
$$

Para este exemplo:

$$
Z=AV\approx
\begin{bmatrix}
1.000&0.000\\
0.330&1.340\\
1.759&1.000
\end{bmatrix}.
$$

A terceira linha é especialmente útil de interpretar em palavras:

$$
z_3\approx0.248255v_1+0.248255v_2+0.503490v_3\approx[1.758725,1.000000].
$$

![VIZ m3/05 — percurso numérico da atenção causal](assets/modern-llms/en/module-03/m3_05_attention_trace.svg)
*O caminho completo por uma cabeça: matriz de compatibilidade, proibição de tokens futuros, softmax ao longo das chaves e mistura de valores. O notebook do módulo reproduz todos os números.*

Esse exemplo também revela uma distinção crucial: um **peso de atenção é um coeficiente de encaminhamento, não uma explicação completa da decisão do modelo**. Um peso alto indica quanto de um valor transformado entrou nessa mistura local. O resultado ainda percorre caminhos residuais, outras cabeças, FFNs e camadas posteriores.

## 5. Máscaras: quem pode ver quem

O exemplo numérico já proibiu o acesso a posições futuras. Agora podemos separar essa regra de acesso da operação que a impõe. Primeiro decidimos quais conexões são permitidas; depois garantimos que fontes proibidas não contribuam para a mistura.

Isso dá à palavra *máscara* dois significados relacionados: uma matriz booleana de visibilidade e um viés numérico aplicado aos logits. Comecemos pela descrição mais direta, uma matriz booleana:

$$
C_{ij}\in\{0,1\},
$$

em que $C_{ij}=1$ significa que a consulta $i$ pode ler a chave $j$. Definimos as pontuações mascaradas diretamente:

$$
\widetilde s_{ij}=
\begin{cases}
s_{ij}, & C_{ij}=1,\\
-\infty, & C_{ij}=0.
\end{cases}
$$

Então:

$$
A=\operatorname{softmax}_{\mathrm{row}}(\widetilde S),
\qquad
Z=AV.
$$

Como $\exp(-\infty)=0$, as conexões proibidas recebem peso zero. Essa é exatamente a descrição em prosa do artigo: as entradas inválidas **na entrada da softmax** são definidas como $-\infty$.

As implementações frequentemente expressam a mesma operação como:

$$
\widetilde S=S+M,
\qquad
M_{ij}=
\begin{cases}
0, & C_{ij}=1,\\
-\infty, & C_{ij}=0.
\end{cases}
$$

$M$ é um viés numérico construído a partir de $C$, não um parâmetro aprendido. Conexões permitidas recebem 0 e conexões proibidas recebem $-\infty$. Um número negativo finito apenas aproxima essa proibição e não resolve uma linha sem chaves permitidas (seção 5.6).

![VIZ m3/06 — máscaras de preenchimento, causais e de atenção cruzada](assets/modern-llms/en/module-03/m3_06_attention_masks.png)
*As restrições de chaves de preenchimento e causais podem ser combinadas. O quarto painel mostra atenção cruzada retangular. Esses gráficos mascaram chaves; linhas de consulta correspondentes ao preenchimento não são suprimidas independentemente.*

### 5.1. Máscara de preenchimento

Sequências em um lote têm comprimentos diferentes, mas tensores são retangulares. Exemplos mais curtos são preenchidos com `PAD`. Essas posições não contêm conteúdo e não devem ser usadas como chaves. As linhas de consulta correspondentes ao preenchimento normalmente também são excluídas da perda.

### 5.2. Máscara causal

Um modelo de linguagem composto apenas por decodificador prevê o token $t+1$ na posição $t$ e não deve usar contexto futuro. São permitidas as chaves $j\leq i$:

$$
C_{ij}=1 \text{ when } j\leq i, \qquad C_{ij}=0 \text{ when } j> i.
$$

Esse é um padrão triangular inferior. Ele torna válido o treinamento paralelo: todas as posições são calculadas em uma passagem direta, mas cada posição recebe apenas seu prefixo admissível.

### 5.3. Autoatenção do codificador

Um codificador clássico não tem motivo para ocultar o contexto à direita. Cada representação de origem pode ler a sequência completa de origem. Apenas o preenchimento precisa ser mascarado.

### 5.4. Máscara de atenção cruzada

As quantidades de consultas de destino e chaves de origem podem ser diferentes. As consultas do decodificador leem a memória do codificador; chaves de origem correspondentes a preenchimento são ocultadas. Um triângulo causal sobre o eixo da origem normalmente é desnecessário porque a origem completa já está disponível.

### 5.5. Uma armadilha comum das máscaras booleanas

Mesmo o PyTorch usa duas convenções: o valor booleano `True` permite uma conexão em [`functional.scaled_dot_product_attention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), mas a proíbe em [`MultiheadAttention.attn_mask`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html). Nosso argumento se chama `allowed`, portanto `True` sempre permite uma conexão. Um teste verifica que conexões proibidas recebem peso zero.

### 5.6. Uma linha inteiramente mascarada

Se uma consulta não puder ler **nenhuma** chave, a linha não define uma distribuição de probabilidade. Uma chamada ingênua como:

```python
import torch

torch.softmax(torch.tensor([-float("inf"), -float("inf")]), dim=0)
# tensor([nan, nan])
```

produz `NaN`: subtrair o máximo da linha cria a expressão indeterminada $-\infty-(-\infty)$. Uma implementação didática segura deve, portanto, apresentar uma política explícita:

- `error` — padrão: parar e revelar um erro de mascaramento;
- `zero` — retornar pesos zero e saída zero para essa linha quando isso for intencional, por exemplo para uma consulta de preenchimento excluída da perda.

Na política `zero`, a soma dos pesos da linha é zero, não um. Isso não é uma distribuição de probabilidade comum; é o contrato “esta consulta não produz saída de atenção”. Substituir silenciosamente por uma distribuição uniforme ou permitir a propagação de `NaN` é incorreto.

## 6. Atenção com múltiplas cabeças

Até agora, cada posição recebeu uma mistura de valores. Pode ser útil comparar essa posição com seu contexto de várias maneiras ao mesmo tempo. A atenção com múltiplas cabeças fornece essa capacidade: cada cabeça constrói suas próprias projeções e calcula uma mistura, e os resultados são então reunidos.

Esses são cálculos paralelos dentro de uma subcamada, não camadas sucessivas. Para distinguir as representações de origem dos vetores projetados, escrevemos $X_q,X_k,X_v$ para as entradas e $Q_i,K_i,V_i$ para os vetores projetados da cabeça $i$:

$$
Q_i=X_qW_Q^{(i)},\quad K_i=X_kW_K^{(i)},\quad V_i=X_vW_V^{(i)},
\qquad Z_i=\operatorname{Attention}(Q_i,K_i,V_i),
$$

$$
\operatorname{MHA}(X_q,X_k,X_v)=
\operatorname{Concat}(Z_1,\ldots,Z_h)W_O.
$$

A autoatenção usa $X_q=X_k=X_v=X$; a atenção cruzada obtém $X_q$ do decodificador e $X_k=X_v$ do codificador. Cada cabeça vê o vetor completo de entrada antes de projetá-lo em um espaço mais estreito.

Seja $h$ o número de cabeças. Uma configuração comum usa:

$$
d_k=d_v=d_{model}/h.
$$

A concatenação então restaura a largura $d_{model}$.

![VIZ m3/07 — atenção com múltiplas cabeças](assets/modern-llms/en/module-03/m3_07_multihead.svg)
*As três projeções de entrada frequentemente são calculadas por uma única camada linear agrupada e depois reorganizadas por cabeça. Os resultados independentes de atenção são concatenados e passam por $W_O$.*

### 6.1. Por que várias cabeças podem ajudar

Cada cabeça tem projeções $W_Q$, $W_K$ e $W_V$ diferentes. Uma cabeça pode se tornar sensível à sintaxe local, outra a correspondências de longo alcance e outra a separadores ou estrutura. Essa é uma capacidade, não uma garantia de especialização clara e interpretável por pessoas. Cabeças podem ser redundantes, distribuir uma função entre si ou mudar de papel entre camadas e exemplos.

### 6.2. Contagem de parâmetros da MHA básica

Desconsiderando vieses e supondo que a largura total das cabeças seja igual a $d_{model}$:

- $W_Q$, $W_K$ e $W_V$ contêm, cada uma, $d_{model}^2$ pesos;
- $W_O$ acrescenta outros $d_{model}^2$.

Sob essas hipóteses, o total exato é:

$$
4d_{model}^2.
$$

Para $d_{model}=512$, isso corresponde a $1\,048\,576$ pesos. Com largura total fixa, mudar o número de cabeças altera a divisão, mas não essa contagem principal de parâmetros.

### 6.3. O que os módulos posteriores mudam

**Antecipando o Módulo 5.** MQA e GQA compartilham chaves e valores entre várias cabeças de consulta; MLA usa uma representação comprimida. Essas variantes podem esperar. Primeiro, a MHA padrão nos fornece um cálculo completo com projeções separadas para cada cabeça.

## 7. A FFN: processamento não linear em cada posição

A atenção permitiu que uma posição reunisse informações de seu contexto. Reunir não é, porém, todo o trabalho de uma camada: as características resultantes também precisam ser transformadas e combinadas. Esse é o papel da **FFN aplicada por posição**.

Ao contrário da atenção, a FFN não lê diretamente outras posições. Isso não nos devolve a um token isolado: sua representação de entrada já foi alterada pela troca de contexto. A distinção diz respeito à operação atual — se ela mistura posições ou transforma as coordenadas dentro de cada uma.

A FFN básica usa dois mapeamentos lineares com uma não linearidade entre eles. Mantendo a convenção de vetores-linha do capítulo:

$$
\operatorname{FFN}(x)=\sigma(xW_1+b_1)W_2+b_2.
$$

Seja $d_{ff}$ a largura oculta da FFN. No artigo original:

$$
W_1\in\mathbb R^{d_{model}\times d_{ff}}, \qquad
W_2\in\mathbb R^{d_{ff}\times d_{model}},
$$

$\sigma$ é a ReLU, que limita coordenadas negativas a zero: $\operatorname{ReLU}(u)=\max(0,u)$. Sem uma não linearidade, os dois mapeamentos lineares poderiam ser reduzidos a um só. A configuração base usa $d_{model}=512$ e $d_{ff}=2048$.

### 7.1. O que significa aplicar por posição

Para $X$ de dimensões $B\times T\times d_{model}$, cada camada linear atua no último eixo. Cada token usa o mesmo perceptron multicamadas (MLP); nenhuma posição é misturada a outra nessa etapa. Não é necessário um laço explícito sobre $T$ porque `nn.Linear` já opera na última dimensão.

### 7.2. Por que a FFN é grande

Desconsiderando vieses, a quantidade de pesos é:

$$
2d_{model}d_{ff}.
$$

Para $512\rightarrow2048\rightarrow512$, isso corresponde a $2\,097\,152$ parâmetros — o dobro das quatro projeções da MHA na mesma camada. Em uma camada simples do codificador, a FFN possui aproximadamente dois terços dos pesos de projeção da atenção e da FFN. A atenção decide **de onde vêm as informações**; a FFN decide **como a representação resultante é transformada de modo não linear**.

O Módulo 6 apresenta o **gating**, no qual um sinal calculado controla quanto de outro pode passar; SwiGLU é um exemplo. Neste capítulo, mantenha clara a divisão de trabalho: a atenção mistura posições, enquanto a FFN transforma características em cada posição.

## 8. Conexões residuais e LayerNorm

Agora estudamos as duas principais transformações da camada: a atenção troca informações entre posições e a FFN processa características. Repetir essas transformações em uma rede profunda também exige uma regra para combinar o resultado de cada subcamada com a representação já presente.

Dois mecanismos têm trabalhos diferentes aqui. Uma **conexão residual** soma a atualização calculada à entrada, mantendo um caminho adicional para sinais e gradientes — as derivadas da perda usadas para atualizar pesos durante o treinamento. A **normalização** transforma as coordenadas de um vetor com referência à sua escala. Os dois mecanismos frequentemente aparecem lado a lado em um diagrama, mas não são uma única operação: mudar sua ordem altera o cálculo. Primeiro examinaremos a própria normalização e depois as duas maneiras de posicioná-la ao redor de um ramo residual.

### 8.1. LayerNorm sobre o último eixo

Para um vetor de posição $x\in\mathbb{R}^{d_{model}}$:

$$
\mu=\frac{1}{d_{model}}\sum_{r=1}^{d_{model}}x_r,
$$

$$
\sigma^2=\frac{1}{d_{model}}\sum_{r=1}^{d_{model}}(x_r-\mu)^2,
$$

$$
\operatorname{LN}(x)=
\gamma\odot\frac{x-\mu}{\sqrt{\sigma^2+\varepsilon}}+\beta.
$$

$\gamma$ e $\beta$ são vetores aprendidos de escala e deslocamento; $\odot$ significa multiplicação elemento a elemento. Um pequeno $\varepsilon$ positivo evita divisão por zero quando a variância desaparece. As estatísticas são calculadas sobre as características de uma posição, separadamente dos demais tokens e itens do lote.

Para $x=[1,2,3,4]$, $\gamma=1$, $\beta=0$ e $\varepsilon$ desprezível:

$$
\mu=2.5, \qquad \sigma^2=1.25,
$$

$$
\operatorname{LN}(x)\approx[-1.342,-0.447,0.447,1.342].
$$

### 8.2. Pós-normalização na arquitetura original

`Attention Is All You Need` usa:

$$
y=\operatorname{LN}(x+\operatorname{Sublayer}(x)).
$$

A subcamada primeiro calcula uma atualização. Essa atualização é somada à entrada, e a LayerNorm atua sobre a soma resultante. Portanto, a normalização processa o resultado combinado dos dois ramos. Essa é a ordem identificada como `Add & Norm` no diagrama do artigo.

### 8.3. Pré-normalização em LLMs modernos

Muitas arquiteturas posteriores compostas apenas por decodificador normalizam antes da subcamada:

$$
y=x+\operatorname{Sublayer}(\operatorname{Norm}(x)).
$$

Agora a entrada $x$ chega diretamente à soma. A normalização fica dentro do ramo de atualização: a subcamada lê uma representação normalizada, mas seu resultado é somado à entrada original. Mover a normalização, portanto, altera os caminhos de sinais e gradientes, não apenas a disposição de rótulos em um diagrama. O código da seção 14 usará essa ordem. O Módulo 6 estuda blocos modernos com mais detalhes e compara LayerNorm com RMSNorm, que normaliza usando a média dos quadrados das coordenadas.

![VIZ m3/08 — pós-normalização e pré-normalização](assets/modern-llms/en/module-03/m3_08_block_order.svg)
*Cada estrutura envolve uma subcamada F, seja atenção ou FFN. A normalização fica após a soma residual à esquerda e dentro do ramo de atualização à direita.*

### 8.4. Dropout na receita original

O **dropout** zera aleatoriamente alguns valores durante o treinamento e reescala os valores mantidos; a geração comum o desativa. O Transformer original o aplica às saídas das subcamadas antes da soma residual e à soma dos embeddings de tokens e posições. Nós o omitimos das equações acima para manter os caminhos visíveis.

## 9. A camada e a pilha do codificador

Agora podemos montar os componentes. Primeiro, voltemos à tarefa original do Transformer: tradução. O texto de origem está disponível por completo, portanto seu codificador pode permitir que cada posição leia todas as posições com conteúdo nesse texto.

Uma camada do codificador realiza duas operações:

1. autoatenção bidirecional;
2. uma FFN aplicada por posição.

Cada uma tem sua própria conexão residual e LayerNorm. Na notação de pós-normalização:

$$
h' = \operatorname{LN}\left(h+\operatorname{MHA}(h,h,h)\right),
$$

$$
h^{next}=\operatorname{LN}\left(h'+\operatorname{FFN}(h')\right).
$$

A pilha repete a estrutura da camada $N$ vezes, com parâmetros aprendidos separados em cada camada. A configuração base do artigo usa $N=6$. A saída final é a memória do codificador:

$$
H_{enc}\in\mathbb{R}^{B\times T_{src}\times d_{model}}.
$$

Cada vetor de origem agora é contextual: pode incorporar qualquer posição de origem não mascarada. Aqui, “memória” significa o tensor calculado para essa entrada específica, não um armazenamento separado de conhecimento de longo prazo. O decodificador a consultará enquanto constrói a tradução.

### 9.1. Quando um codificador é útil

Um codificador é útil quando todos os tokens de entrada estão disponíveis, como na classificação ou em embeddings de documentos para busca. A atenção bidirecional permite que uma posição leia tanto o contexto à esquerda quanto à direita. Em um modelo causal composto apenas por decodificador, mesmo as posições do prompt só podem ler seus próprios prefixos; a última posição do prompt pode incorporar o prompt inteiro.

## 10. A camada do decodificador e a atenção cruzada

O decodificador enfrenta uma situação diferente. O texto de origem já está representado pela memória do codificador, enquanto a tradução só está disponível como prefixo. Ele precisa usar a origem completa sem olhar adiante na tradução. Esses dois requisitos explicam por que a camada original do decodificador tem duas subcamadas de atenção em vez de uma. Suas três subcamadas são:

1. autoatenção mascarada sobre o prefixo de destino;
2. atenção cruzada à memória do codificador;
3. uma FFN.

Em notação compacta de pós-normalização:

$$
z_1=\operatorname{LN}\left(z+\operatorname{MaskedMHA}(z,z,z)\right),
$$

$$
z_2=\operatorname{LN}\left(z_1+\operatorname{MHA}(z_1,H_{enc},H_{enc})\right),
$$

$$
z^{next}=\operatorname{LN}\left(z_2+\operatorname{FFN}(z_2)\right).
$$

A segunda linha obtém consultas do decodificador e chaves/valores do codificador. Assim, o decodificador pode selecionar informações relevantes da origem para cada etapa do destino.

### 10.1. Por que o alvo é deslocado

Suponha que a sequência correta de destino seja:

```text
I love models <EOS>
```

A entrada do decodificador é:

```text
<BOS> I love models
```

enquanto os alvos da perda são:

```text
I love models <EOS>
```

Trate cada palavra como um token de exemplo aqui; um tokenizador real pode dividi-la ainda mais. `<BOS>` marca o início e `<EOS>`, o fim. A entrada é deslocada em um token: a posição `<BOS>` prevê “I”, a posição “I” prevê “love” e assim por diante. A diagonal é permitida porque o token de entrada em uma posição já faz parte do prefixo conhecido.

### 10.2. Projeção linear e softmax

No Módulo 2, a projeção de saída vinha depois de um cálculo contextual que ainda era uma caixa-preta. Essa lacuna agora está preenchida: camadas de atenção e FFN produziram representações a partir das quais uma continuação pode ser prevista. Cada vetor de posição final $h_t$, ou **estado oculto**, é multiplicado por $W_{vocab}\in\mathbb R^{d_{model}\times|\mathcal V|}$. Isso produz uma pontuação não normalizada, chamada **logit**, para cada item do vocabulário:

$$
\ell_t=h_tW_{vocab}+b, \qquad
\ell_t\in\mathbb{R}^{|\mathcal V|}.
$$

As probabilidades são:

$$
p(y_t=v\mid y_{< t},x)=\operatorname{softmax}(\ell_t)_v.
$$

Alguns modelos compartilham a matriz de saída com a matriz de embeddings de entrada. O compartilhamento de pesos economiza parâmetros e conecta os espaços de leitura e escrita de tokens, mas não é exigido pela arquitetura Transformer.

## 11. Treinamento: teacher forcing e entropia cruzada

A passagem direta já fornece probabilidades. O treinamento exige compará-las com a continuação correta. Como essa continuação está disponível em um exemplo de treinamento, não precisamos gerá-la primeiro usando as próprias previsões do modelo. Em vez disso, fornecemos a sequência correta deslocada em uma posição. Isso é chamado de **teacher forcing**.

O deslocamento e a máscara causal funcionam juntos: cada posição avaliada recebe o prefixo correto, mas não o token que deve prever. A penalidade dessa previsão é a **log-verossimilhança negativa (NLL)** do token correto. Somando sobre a sequência, temos:

$$
\mathcal L
=-\sum_{t=1}^{T}
\log p_\theta(y_t\mid y_{< t},x).
$$

$\theta$ denota os parâmetros aprendidos, $y_t$ o token-alvo, $y_{<t}$ seu prefixo e $x$ o texto de origem na tradução. A modelagem apenas com decodificador omite a origem separada $x$. Usamos logaritmos naturais, então a NLL é medida em nats. Para uma distribuição-alvo concentrada em um único token correto, essa perda também é a **entropia cruzada** entre o alvo e a distribuição do modelo.

### 11.1. Por que o treinamento é paralelo

Embora a fatoração de probabilidade seja autorregressiva, todos os tokens-alvo corretos já estão disponíveis em um exemplo de treinamento. O alvo completo deslocado é fornecido como um tensor, e a máscara causal preserva a validade. As posições são calculadas em paralelo, enquanto cada uma vê apenas seu prefixo permitido.

A distinção é fundamental:

- a **dependência da distribuição** é autorregressiva;
- o **cálculo direto de treinamento** é paralelo sobre as posições.

### 11.2. Um exemplo numérico de NLL

Suponha que uma posição tenha os logits de vocabulário:

$$
[1.2,\;0.3,\;-0.4,\;2.0].
$$

A softmax fornece:

$$
[0.2608,\;0.1060,\;0.0527,\;0.5805].
$$

Se o token correto tiver índice 3, em uma contagem iniciada em zero, a perda da posição será:

$$
-\log p_3\approx 0.5439 \text{ nats}.
$$

Entropia cruzada, divergência KL e interpretação da NLL como codificação são derivadas no curso complementar: **curso *Information Theory for ML*, Módulo 3**. A interpretação de engenharia aqui é suficiente: a perda penaliza o modelo de acordo com a probabilidade que ele atribuiu ao token correto.

### 11.3. Máscaras de perda não são máscaras de atenção

Seja $m_t=1$ para uma previsão que deve ser avaliada e $m_t=0$ caso contrário. A perda média é:

$$
\overline{\mathcal L}=\frac{\sum_t m_t[-\log p_\theta(y_t\mid y_{<t},x)]}{\sum_t m_t},\qquad \sum_t m_t>0.
$$

Os alvos de preenchimento são excluídos. O treinamento com pares de prompt e resposta também pode avaliar apenas a resposta. Uma **máscara de atenção** controla o acesso à informação; uma **máscara de perda** seleciona previsões para avaliação. Um token excluído da perda ainda pode estar disponível como contexto.

## 12. Geração: a mesma passagem direta em outro ciclo

Durante a geração, as operações do modelo permanecem as mesmas, mas deixa de existir o fornecimento de prefixos corretos conhecidos. Até que o próximo token tenha sido selecionado, ele não pode fazer parte da entrada seguinte. Por isso, um ciclo sequencial é construído em torno da passagem direta:

1. passar o prefixo atual ao modelo;
2. ler os logits na posição final;
3. selecionar o próximo token;
4. acrescentá-lo ao prefixo;
5. repetir até `<EOS>` ou um limite de comprimento.

![VIZ m3/09 — treinamento e inferência autorregressiva](assets/modern-llms/en/module-03/m3_09_training_inference.svg)
*O mesmo cálculo produz uma distribuição do próximo token. O treinamento fornece prefixos conhecidos; a geração estende um prefixo com as próprias escolhas do modelo.*

### 12.1. Seleção gulosa, amostragem e política de decodificação

A passagem direta termina com um logit $z_i$ por ID do vocabulário. Transformar essas pontuações em um token é uma decisão separada. A **decodificação gulosa** escolhe a maior pontuação. A **amostragem** sorteia a partir de uma distribuição de probabilidade, de modo que execuções repetidas podem continuar o mesmo prefixo de maneiras diferentes.

Uma **temperatura** positiva $\tau$ altera essa distribuição:

$$
p_i^{(\tau)}=\frac{\exp(z_i/\tau)}{\sum_j\exp(z_j/\tau)}.
$$

Com $\tau=1$, essa é a softmax comum. Uma temperatura abaixo de um concentra massa nos logits maiores; uma temperatura acima de um a distribui de maneira mais uniforme. Temperatura positiva preserva a ordem, portanto não muda a escolha gulosa. A fórmula não admite divisão por zero. Uma interface que usa `temperature=0` para solicitar decodificação gulosa está selecionando uma regra separada.

Para logits $[3,2,1,0]$, temperatura um fornece aproximadamente $[0.643914,0.236883,0.087144,0.032059]$. Com temperatura dois, as probabilidades se tornam $[0.455054,0.276004,0.167405,0.101536]$. A decodificação gulosa ainda seleciona o ID 0, enquanto a amostragem passa a ter maior chance de escolher um dos outros IDs. Maior diversidade, por si só, não diz se essas alternativas resolvem melhor a tarefa.

Também podemos restringir o conjunto de candidatas $S$. **Top-k** mantém os $k$ IDs mais prováveis. **Top-p**, também chamado de amostragem por núcleo, ordena as candidatas por probabilidade e mantém o menor prefixo cuja massa acumulada atinge $p$. A candidata que ultrapassa o limiar é incluída. Qualquer um dos filtros exige renormalização antes de sortear um token:

$$
\widetilde p_i=\frac{p_i^{(\tau)}\,\mathbf{1}[i\in S]}{\sum_{j\in S}p_j^{(\tau)}}.
$$

Aplique os filtros separadamente com temperatura um. Top-k com $k=2$ mantém os IDs 0 e 1, produzindo $[0.731059,0.268941,0,0]$. Com top-p em $p=0.9$, esses dois IDs contribuem com apenas cerca de 0,880797. Incluir o ID 2 eleva a massa mantida para 0,967941, e a renormalização fornece $[0.665241,0.244728,0.090031,0]$. Top-k fixa uma quantidade; top-p permite que ela se adapte à distribuição atual. Consulte [Holtzman et al., seção 3](https://arxiv.org/abs/1904.09751) para a definição e a motivação original da amostragem por núcleo.

![VIZ m3/12 — alteração da distribuição de seleção de tokens](assets/modern-llms/en/module-03/m3_12_sampling_policy.png)
*Todas as séries partem dos mesmos logits. Os dois filtros são aplicados separadamente com temperatura um; uma barra de altura zero indica um ID excluído.*

O notebook implementa explicitamente exponenciação, ordenação, massa acumulada e renormalização. Ele desempata logits iguais pelo ID. Quando filtros são combinados, sua ordem é temperatura, top-k e depois top-p; o limiar final é medido dentro da distribuição mantida pelo top-k. Registre essa ordem como parte do protocolo de geração. O Módulo 11 preservará uma distribuição-alvo de amostragem, que inclui essas transformações e não apenas a softmax bruta do modelo.

### 12.1.1. Parar o ciclo

Após a seleção, o novo token se junta ao prefixo usado pela próxima passagem direta. Um **token EOS — fim de sequência —** encerra a sequência. Formatos de diálogo podem definir marcadores específicos de fim de turno; o Módulo 13 explica esse contrato. Um limite separado restringe a quantidade de novos tokens. Atingir o limite é um motivo de parada diferente da emissão de um marcador de fim pelo modelo.

Um filtro pode excluir EOS em uma etapa, enquanto a etapa seguinte tem outro vetor de logits. Nem a decodificação gulosa nem a amostragem, por si só, garantem que um marcador de fim chegará a tempo. O notebook verifica o encerramento por EOS e por limite de comprimento em sequências preparadas de pontuações. Essas sequências isolam o controle do ciclo; não avaliam a qualidade da resposta de um modelo treinado.

### 12.2. Por que erros podem se acumular

Os prefixos de treinamento são corretos. Durante a geração, um token ruim produzido cedo se torna parte da entrada seguinte. O modelo pode entrar em regiões de prefixos raras no treinamento. Esse é um dos motivos pelos quais a perda por token e a qualidade da geração longa não são grandezas idênticas.

### 12.3. Por que um cache KV funciona

Em uma pilha causal, a representação de um token antigo depende apenas de seu prefixo existente. Acrescentar um token, portanto, deixa as chaves e os valores antigos inalterados desde que pesos, posições e contexto disponível permaneçam fixos e o dropout esteja desativado. Um **cache KV** armazena essas chaves e valores em cada camada. Um novo token contribui com uma linha de consulta enquanto a sequência armazenada de chaves/valores cresce. Editar o prefixo ou renumerar posições exige reconsiderar a validade do cache.

O Módulo 10 desenvolve a memória do cache KV e o atendimento de solicitações. Como conexão opcional com aprendizado por reforço, o Módulo 6 de *RL for LLM* trata a seleção de tokens como uma ação sob uma política. Essa perspectiva não é necessária para o cálculo apresentado aqui.

## 13. Uma implementação mínima de atenção por produto escalar escalonado

Agora podemos transformar o cálculo escrito em uma implementação. As mesmas etapas devem continuar reconhecíveis no código: comparar consultas com chaves, aplicar a máscara antes da softmax e misturar valores. As verificações de entrada explicitam as hipóteses usadas nas equações.

Execute os blocos das seções 13 e 14 em ordem. As entradas são tensores de ponto flutuante finitos, com eixos não vazios em um único dispositivo, e uma máscara booleana compatível por broadcasting com as dimensões das pontuações. Esta versão calcula em float32 ou float64 e retorna `(output, weights)`. O notebook acrescenta campos de diagnóstico e suporte a preenchimento.


```python
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor

def scaled_dot_product_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    allowed: Tensor | None = None,
    *,
    empty_row: Literal["error", "zero"] = "error",
) -> tuple[Tensor, Tensor]:
    """Educational attention with an explicit fully-masked-row policy.

    q: [..., T_q, d_k]
    k: [..., T_k, d_k]
    v: [..., T_k, d_v]
    allowed: broadcastable bool mask [..., T_q, T_k], True = allowed
    """
    if empty_row not in {"error", "zero"}:
        raise ValueError("empty_row must be 'error' or 'zero'")
    if min(q.ndim, k.ndim, v.ndim) < 2:
        raise ValueError("q, k and v must have at least two dimensions")
    if any(size <= 0 for t in (q, k, v) for size in t.shape):
        raise ValueError("q, k and v must have non-empty axes")
    if not all(t.is_floating_point() and torch.isfinite(t).all() for t in (q, k, v)):
        raise ValueError("q, k and v must be finite floating-point tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k and v must be on one device")
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k must share d_k")
    if k.shape[-2] != v.shape[-2]:
        raise ValueError("k and v must share T_k")

    dtype = torch.float64 if torch.float64 in {q.dtype, k.dtype, v.dtype} else torch.float32
    q, k, v = (t.to(dtype=dtype) for t in (q, k, v))
    batch_shape = torch.broadcast_shapes(q.shape[:-2], k.shape[:-2], v.shape[:-2])
    q, k, v = (t.expand(*batch_shape, *t.shape[-2:]) for t in (q, k, v))
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])

    if not torch.isfinite(scores).all():
        raise FloatingPointError("attention scores overflowed")

    if allowed is None:
        allowed = torch.ones_like(scores, dtype=torch.bool)
    else:
        if allowed.dtype is not torch.bool:
            raise TypeError("allowed must be a bool mask")
        allowed = torch.broadcast_to(allowed.to(scores.device), scores.shape)

    empty = ~allowed.any(dim=-1)
    if empty_row == "error" and empty.any():
        raise ValueError("attention contains a fully masked row")

    masked_scores = scores.masked_fill(~allowed, float("-inf"))
    row_max = torch.where(
        (~empty)[..., None],
        masked_scores.max(dim=-1, keepdim=True).values,
        torch.zeros_like(masked_scores[..., :1]),
    )
    exponentials = torch.where(
        allowed,
        torch.exp(masked_scores - row_max),
        torch.zeros_like(masked_scores),
    )
    denominator = exponentials.sum(dim=-1, keepdim=True)
    denominator = torch.where(denominator > 0, denominator, torch.ones_like(denominator))
    weights = exponentials / denominator
    output = weights @ v
    if not torch.isfinite(output).all():
        raise FloatingPointError("attention output overflowed")
    return output, weights
```

Uma linha inteiramente mascarada não é uma distribuição de probabilidade: `softmax([-inf, …, -inf])` ingênua produz `NaN`. O padrão seguro é, portanto, gerar um erro. Ative a política `zero` apenas explicitamente — por exemplo, para uma consulta de preenchimento cuja saída de atenção deve ser zero.

### 13.1. Uma máscara causal

```python
def causal_allowed(
    t_q: int,
    t_k: int,
    *,
    query_offset: int = 0,
    device=None,
) -> Tensor:
    if any(type(n) is not int for n in (t_q, t_k, query_offset)):
        raise TypeError("lengths and offset must be integers")
    if min(t_q, t_k) <= 0 or query_offset < 0:
        raise ValueError("positive lengths and non-negative offset required")
    q_pos = query_offset + torch.arange(t_q, device=device)[:, None]
    k_pos = torch.arange(t_k, device=device)[None, :]
    return k_pos <= q_pos
```

Para autoatenção comum, $t_q=t_k=T$ e `query_offset=0`. Durante a decodificação com cache, a nova consulta pode ter índice local zero, mas posição global $t$; use `query_offset=t`, caso contrário a máscara permitirá incorretamente apenas a primeira chave.

### 13.2. Um módulo mínimo de múltiplas cabeças

```python
import torch.nn as nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        if any(type(n) is not int or n <= 0 for n in (d_model, n_heads)):
            raise ValueError("d_model and n_heads must be positive integers")
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: Tensor, causal: bool = True) -> Tensor:
        b, t, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)

        def split_heads(z: Tensor) -> Tensor:
            return z.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = map(split_heads, (q, k, v))
        allowed = None
        if causal:
            allowed = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        y, _ = scaled_dot_product_attention(q, k, v, allowed)
        y = y.transpose(1, 2).contiguous().view(b, t, self.d_model)
        return self.out(y.to(dtype=x.dtype))
```

Quando o cálculo explícito estiver claro, compare-o com `torch.nn.functional.scaled_dot_product_attention`. A função seleciona uma implementação disponível conforme o dispositivo, o tipo de dados e a máscara. Chamá-la não garante FlashAttention nem a ausência de matrizes intermediárias completas. O notebook compara saídas e gradientes com `dropout_p=0.0` definido explicitamente.

## 14. Um bloco Transformer mínimo

Voltemos agora da tradução a um único fluxo de texto. Um bloco mínimo **composto apenas por decodificador** não precisa de memória separada do codificador: o contexto disponível já está na mesma sequência. Permanecem a autoatenção causal e uma FFN, enquanto a atenção cruzada está ausente.

Nesta implementação, coloque a normalização antes de cada subcamada — a organização de pré-normalização da seção 8.3. A FFN usa **GELU**, a não linearidade suave $x\Phi(x)$, em que $\Phi$ é a função de distribuição acumulada da normal padrão. Esta é uma variante didática composta apenas por decodificador, não uma reprodução do bloco de 2017: o original usa pós-normalização e ReLU.

O princípio organizador é familiar. Cada subcamada calcula uma atualização, uma conexão residual soma-a ao fluxo principal e a representação mantém sua largura. O código a seguir explicita esses caminhos.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x), causal=True)
        x = x + self.ffn(self.ln2(x))
        return x
```

Leia o grafo em palavras:

1. `ln1(x)` normaliza cada posição;
2. a autoatenção causal mistura apenas o prefixo admissível;
3. sua saída é somada ao `x` original;
4. uma segunda normalização e FFN transformam cada posição;
5. outra conexão residual preserva o caminho e as dimensões.

### 14.1. Invariância causal como teste unitário

Um teste forte de máscara altera um token futuro e verifica se as saídas anteriores não mudam. Para a posição $i$:

$$
h_i(x_1,\ldots,x_i,x_{i+1},\ldots)
=
h_i(x_1,\ldots,x_i,x'_{i+1},\ldots).
$$

Mantenha os pesos fixos e use `eval()` para que o dropout não crie diferenças não relacionadas. Compare saídas em ponto flutuante com `torch.testing.assert_close`. Inclua um controle sem máscara para mostrar que o exemplo escolhido realmente consegue revelar vazamento de informação futura.

## 15. Acompanhamento completo das dimensões de um modelo de exemplo

Sejam:

- $B=2$;
- $T=5$;
- $|\mathcal V|=100$;
- $d_{model}=32$;
- $h=4$;
- $d_k=d_v=8$;
- $d_{ff}=128$.

Uma passagem direta de um modelo composto apenas por decodificador tem as seguintes dimensões:

| Etapa | Dimensões |
|---|---|
| IDs dos tokens | $2\times5$ |
| embedding + posição | $2\times5\times32$ |
| QKV agrupado | $2\times5\times96$ |
| Q/K/V após a separação das cabeças | $2\times4\times5\times8$ |
| pontuações | $2\times4\times5\times5$ |
| saída de atenção por cabeça | $2\times4\times5\times8$ |
| concatenação + $W_O$ | $2\times5\times32$ |
| estado oculto da FFN | $2\times5\times128$ |
| saída do bloco | $2\times5\times32$ |
| logits do vocabulário | $2\times5\times100$ |

Essa tabela é uma ferramenta prática de depuração. A maioria das falhas de uma primeira implementação não está na matemática. Está em `transpose`, `view`, broadcasting da máscara ou no eixo da softmax.

### 15.1. Contagem dos principais pesos de projeção

Voltemos das dimensões do exemplo à configuração base do artigo: $d_{model}=512$, $d_{ff}=2048$. Para uma camada, excluindo vieses, parâmetros de LayerNorm e embeddings:

- autoatenção do codificador: $4d_{model}^2=1\,048\,576$;
- FFN: $2d_{model}d_{ff}=2\,097\,152$;
- camada do codificador: $3\,145\,728$;
- camada do decodificador: duas subcamadas de atenção mais a FFN = $4\,194\,304$.

Essas contagens são exatas sob as exclusões declaradas. Uma camada completa também tem vieses e parâmetros de normalização; um modelo completo acrescenta embeddings, a projeção para o vocabulário e várias camadas. A comparação explica a grande parcela da FFN: suas duas matrizes largas contêm o dobro de pesos das quatro projeções da MHA.

## 16. O original de 2017 e um LLM moderno: o que permaneceu

Acompanhamos as operações compartilhadas em dois projetos concretos: o modelo original de tradução e um pequeno bloco composto apenas por decodificador. Suas diferenças agora podem ser lidas como mudanças em um cálculo que compreendemos, em vez de outra lista de nomes de arquiteturas. É nesse sentido útil que “Transformer” designa uma família, não um projeto fixo: componentes reconhecíveis podem ser conectados e modificados de maneiras diferentes.

![VIZ m3/10 — apenas codificador, apenas decodificador e codificador–decodificador](assets/modern-llms/en/module-03/m3_10_family_map.svg)
*As três famílias usam o mesmo conjunto de construção, mas diferem nas máscaras e no fluxo de informações. LLMs modernos se concentram no ramo apenas com decodificador, enquanto codificadores e atenção cruzada continuam importantes para compreender a origem da arquitetura e muitos sistemas multimodais.*

**Mapa de referência.** Os nomes das substituições abaixo apontam para capítulos posteriores: posições no M4, variantes de atenção no M5, normalizações e FFNs no M6, pré-treinamento no M9 e execução no M10. Eles descrevem escolhas comuns, não requisitos de todo LLM.

| Componente | Transformer original | LLM moderno típico apenas com decodificador |
|---|---|---|
| arquitetura | codificador–decodificador | apenas decodificador |
| atenção | MHA | MHA, GQA, MQA, MLA ou híbrida |
| posição | absoluta senoidal | geralmente RoPE e extensões |
| ordem da normalização | pós-normalização | geralmente pré-normalização |
| normalização | LayerNorm | frequentemente RMSNorm |
| FFN | MLP com ReLU | frequentemente SwiGLU/MLP com gating |
| tarefa | tradução seq2seq | pré-treinamento de próximo token |
| inferência | decodificador autorregressivo | decodificador autorregressivo + cache KV |
| eficiência | cálculo comum de atenção | FlashAttention, kernels fundidos, paginação |

### 16.1. O núcleo estável

Apesar dessas substituições, o caminho reconhecível permanece:

1. tokens discretos se tornam vetores;
2. posições e máscaras definem a estrutura da sequência;
3. a atenção encaminha informações entre posições;
4. a FFN transforma cada posição de modo não linear;
5. conexões residuais e normalização sustentam uma pilha profunda;
6. uma camada de saída do vocabulário define a distribuição do próximo token.

Isso conecta os embeddings do Módulo 2 aos mecanismos posicionais do Módulo 4. O restante do curso pergunta como escalar, estabilizar, treinar, executar e ampliar esse núcleo.

### 16.2. Por que GPT é mais que “um Transformer sem o codificador”

Formalmente, uma pilha composta apenas por decodificador remove o codificador e a atenção cruzada. A descrição positiva mais útil é uma pilha de blocos de autoatenção causal treinada com um objetivo de próximo token. Prompt e continuação ocupam um único fluxo de tokens. O grafo não é apenas truncado; seu regime predominante de treinamento e implantação é diferente.

## 17. Confusões comuns

### 17.1. “A atenção armazena conhecimento”

Os pesos $A$ são calculados novamente a partir da entrada atual. Matrizes aprendidas de projeção, FFN e embeddings persistem entre solicitações. Mantenha esses parâmetros do modelo distintos dos pesos temporários de mistura. O tamanho da FFN, por si só, não estabelece qual fração do conhecimento do modelo ela armazena.

### 17.2. “Um peso de atenção alto prova causalidade”

Um peso é um coeficiente local de mistura de uma cabeça e uma camada. Ele omite caminhos residuais, outras cabeças, valores transformados, FFNs e camadas posteriores. É um sinal de diagnóstico, não uma explicação universal.

### 17.3. “Uma máscara causal torna o cálculo sequencial”

Ela torna a **dependência** causal. A passagem direta de treinamento continua paralela sobre as posições. O ciclo de geração é sequencial porque os tokens futuros ainda não existem.

### 17.4. “A autoatenção é sempre quadrada”

As pontuações têm dimensões $T_q\times T_k$. A autoatenção comum usa $T_q=T_k$, mas a atenção cruzada e a decodificação com cache podem ser retangulares.

### 17.5. “As cabeças dividem as características de entrada antes da projeção”

Cada cabeça projeta a partir de **todas** as $d_{model}$ características de entrada. É o resultado projetado que é dividido em cabeças, convencionalmente com largura $d_{model}/h$. Assim, cabeças diferentes podem usar as mesmas coordenadas de entrada.

### 17.6. “LayerNorm normaliza o lote”

A LayerNorm normaliza características dentro de uma posição de token. A BatchNorm usa estatísticas entre exemplos; é uma operação diferente.

### 17.7. “Mascarar depois da softmax é equivalente”

Simplesmente zerar pesos depois da softmax faz as somas das linhas ficarem menores que um. A renormalização é possível, mas desnecessária e fácil de desestabilizar. A operação canônica modifica os logits antes da softmax.

### 17.8. “Pós-normalização e pré-normalização diferem apenas no desenho”

A posição da normalização altera os caminhos de sinais e gradientes. A equação e o código devem descrever a mesma variante.

### 17.9. “Embeddings de entrada e a camada de saída precisam compartilhar pesos”

O compartilhamento de pesos é comum, não obrigatório. Inspecione a configuração e a implementação do modelo.

### 17.10. “O Transformer básico explica tudo sobre LLMs modernos”

Ele explica o esqueleto computacional. Dados, otimização, leis de escala, pós-treinamento, recuperação, atendimento de solicitações, multimodalidade e avaliação são sistemas separados abordados no curso principal.

## 21. Roteiro de leitura e fontes

Os recursos a seguir cumprem finalidades diferentes, em vez de duplicar uns aos outros.

1. **Fonte primária:** [Vaswani et al., “Attention Is All You Need”](https://arxiv.org/abs/1706.03762). Leia o resumo, a seção 3, a Figura 1, a seção 5 e a tabela de hiperparâmetros antes de tentar reproduzir toda a configuração de treinamento.
2. **Intuição visual:** [Jay Alammar, “The Illustrated Transformer”](https://jalammar.github.io/illustrated-transformer/). Uma boa primeira leitura sobre o fluxo codificador–decodificador e Q/K/V.
3. **Texto junto ao código:** [Harvard NLP, “The Annotated Transformer”](https://nlp.seas.harvard.edu/annotated-transformer/) e seu [repositório](https://github.com/harvardnlp/annotated-transformer). Úteis para relacionar o artigo a uma implementação.
4. **Intuição geométrica:** [3Blue1Brown, “Attention in transformers”](https://www.3blue1brown.com/lessons/attention/) e [“Transformers, the tech behind LLMs”](https://www.3blue1brown.com/lessons/gpt/).
5. **Construção de um modelo apenas com decodificador do zero:** [Andrej Karpathy, “Let's build GPT”](https://www.youtube.com/watch?v=kCc8FmEb1nY) e o roteiro [Zero to Hero](https://karpathy.ai/zero-to-hero.html). Esse é o ramo GPT, não uma reprodução exata de codificador–decodificador.
6. **Um livro didático com exercícios:** [Dive into Deep Learning, capítulo sobre Transformer](https://d2l.ai/chapter_attention-mechanisms-and-transformers/transformer.html).
7. **API moderna do PyTorch:** o [tutorial de atenção por produto escalar escalonado](https://docs.pytorch.org/tutorials/intermediate/scaled_dot_product_attention_tutorial.html) e a [documentação da função](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).
8. **Uma implementação compacta de autoatenção:** [Sebastian Raschka, “Understanding and Coding Self-Attention…”](https://sebastianraschka.com/blog/2023/self-attention-from-scratch.html).

Um caminho útil para quem está começando é: esta aula → Alammar → o notebook → Figura 1 e seção 3 do artigo → Karpathy ou Annotated Transformer. Pessoas experientes podem precisar apenas do artigo, da VIZ 11 e dos testes do notebook.

## 22. Resumo final de consulta e próximo passo

![VIZ m3/11 — o Transformer básico em 60 segundos](assets/modern-llms/en/module-03/m3_11_cheatsheet.svg)
*Quatro painéis para reconstruir de memória: dimensões dos tensores, uma cabeça de atenção, o papel de cada subcamada e verificações de correção.*

No início do capítulo, nossos vetores eram linhas selecionadas de uma tabela de embeddings. Agora podemos acompanhar como uma posição recebe informações do contexto disponível, como as camadas transformam essas informações e como a representação final se torna uma previsão. O caminho completo é:

1. um tokenizador produz IDs; embeddings e posições os transformam em $B\times T\times d_{model}$;
2. $QK^\top/\sqrt{d_k}$ produz logits de conexão, uma máscara remove conexões proibidas e a softmax normaliza ao longo das chaves;
3. $AV$ mistura valores, e as cabeças são reunidas por $W_O$;
4. a FFN transforma cada posição, enquanto conexões residuais e normalização sustentam uma pilha profunda;
5. o codificador lê a origem completa; o decodificador lê apenas seu prefixo de destino e, quando presente, a memória do codificador;
6. o teacher forcing treina todas as posições em paralelo, enquanto a geração as cria sequencialmente;
7. LLMs modernos substituem métodos posicionais, normalizações, FFNs, organizações de cabeças e kernels, mas esse esqueleto computacional permanece reconhecível.

**Próximo:** o [Módulo 4, representações posicionais](module-04.md), examina como o modelo representa a ordem dos tokens e o que acontece quando o contexto cresce além dos comprimentos usados no treinamento.

---

*Fundamentos matemáticos estáveis. Os Módulos 4–6 e 10 desenvolvem variantes modernas desses mecanismos. Teoria de entropia cruzada/KL: Information Theory for ML, Módulo 3. O modelo de tokens visto como política: RL for LLM, Módulo 6.*
