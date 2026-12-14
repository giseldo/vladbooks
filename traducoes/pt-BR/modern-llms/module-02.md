# Módulo 2. Tokenização e embeddings

Do texto à entrada de uma rede neural

O texto parece uma entrada natural para um modelo de linguagem — até perguntarmos quais números realmente entram na rede. Este capítulo acompanha uma sequência escrita até os vetores treináveis, mostrando como a representação influencia o uso do contexto, o aprendizado e o custo computacional.

Leia o capítulo principal em ordem. Os Apêndices A a E desenvolvem alternativas, derivações, código e artefatos reais sem interromper esse percurso. Uma familiaridade básica com vetores e matrizes é suficiente; a notação e as operações são apresentadas à medida que se tornam úteis.

## 1. Quanto espaço o texto ocupa?

O Módulo 1 terminou com uma pergunta que surge quase sempre que um assistente trabalha com documentos: quanto texto realmente caberá no contexto do modelo? A princípio, isso parece uma questão de consultar um limite e medir o documento. Mas o limite geralmente é expresso em tokens, enquanto nós vemos páginas, palavras e caracteres. Não há uma taxa de conversão fixa entre essas medidas.

Imagine que nosso assistente receba uma instrução, uma pergunta da pessoa usuária e dois trechos de um documento. Para nós, essas são partes significativas de uma tarefa. Na entrada de uma rede neural textual, elas começam como algo muito menos familiar: uma sequência de números inteiros. O programa que transforma texto nessa sequência é chamado de **tokenizador**. Sua saída consiste em **identificadores**, ou **IDs**, de unidades em um vocabulário específico.

Um token não precisa ser uma palavra. Pode representar uma palavra comum, parte de uma palavra desconhecida, um espaço associado ao fragmento seguinte, pontuação ou até parte de um caractere de vários bytes. As unidades dependem do algoritmo e do vocabulário aprendido. Assim, dois tokenizadores podem representar a mesma sequência de caracteres com sequências de comprimentos diferentes, preservando exatamente o mesmo texto.

Usaremos um pequeno tokenizador no nível de bytes cujas operações podemos inspecionar. O módulo mantém exemplos em russo porque o experimento correspondente treina seu vocabulário em textos russos e depois o testa em dados alinhados em russo e inglês. Para um tokenizador fixo dos materiais práticos, a saudação `Привет` segue este caminho:

| Representação | Resultado |
|---|---|
| Texto | `Привет` |
| Pontos de código Unicode | 6 designações numéricas para letras |
| Bytes UTF-8 | `D0 9F D1 80 D0 B8 D0 B2 D0 B5 D1 82` — 12 bytes |
| IDs do BBPE didático após 4.096 fusões | `[943, 370, 301]` — 3 tokens |
| Vetores de entrada | Linhas $E_{943}$, $E_{370}$ e $E_{301}$ de uma tabela treinável |

1. **Uma sequência de caracteres e seus bytes**

   Grafia exata representada em UTF-8 válido.

2. **Limites e fusões**

   Regras definem blocos; o treinamento define o vocabulário.

3. **Uma sequência de IDs**

   Endereços estáveis dentro de um artefato específico.

4. **Vetores treináveis**

   Selecionam-se linhas de E: começa o cálculo da rede.

Um caminho, duas tarefas distintas: construir uma sequência e depois aprender a usar seus elementos.

Esses três IDs pertencem a **um vocabulário específico**. Eles não são propriedades da palavra russa, e outro tokenizador não precisa produzi-los. O que importa é a sequência de operações. Primeiro, um programa seleciona unidades discretas e seus identificadores. Depois, a rede neural atribui um vetor — uma coleção de coordenadas numéricas — a cada identificador. Esse vetor é o **embedding** do token.

Revelamos duas perguntas distintas. Como dividir o texto em uma sequência útil? E como representar as unidades resultantes dentro de uma rede neural? O tokenizador responde à primeira. A tabela de embeddings responde à segunda. No fluxo usual de treinamento, o vocabulário é construído e fixado antes do treinamento principal do modelo; os vetores são então aprendidos junto com os demais parâmetros da rede.

O comprimento da sequência tem consequências práticas imediatas. Mantidas as demais condições, mais tokens ocupam mais posições no contexto. Com o mesmo preço por token de entrada, eles também aumentam proporcionalmente a parcela da conta referente à entrada. O tempo de computação é menos simples: depende da arquitetura, da etapa de processamento e do hardware. A mesma regra proporcional não pode ser aplicada diretamente à latência.

Para entender de onde vem o comprimento da sequência, devemos começar antes do vocabulário: pelo que um computador armazena quando digitamos uma letra.

## 2. Uma letra, um ponto de código e um byte

Na tela, o texto parece uma sequência de marcas visíveis. Um programa lida com várias camadas por baixo dessa aparência. O **Unicode** atribui pontos de código: valores numéricos para letras, sinais, marcas combinantes e outros elementos. O **UTF-8** especifica como os valores correspondentes são representados em bytes. Um byte contém oito bits e pode assumir um valor de 0 a 255.

A letra ASCII `A` precisa de um byte. Cada letra em `Привет` precisa de dois. O foguete `🚀` precisa de quatro. Assim, mesmo uma sequência muito curta pode ter quantidades diferentes de pontos de código e de bytes.

| Sequência | Pontos de código | Bytes UTF-8 | Representação hexadecimal |
|---|---:|---:|---|
| `A` | 1 | 1 | `41` |
| `Привет` | 6 | 12 | `D0 9F D1 80 D0 B8 D0 B2 D0 B5 D1 82` |
| `é` | 1 | 2 | `C3 A9` |
| `e\u0301` — uma letra seguida de um acento combinante | 2 | 3 | `65 CC 81` |
| `🚀` | 1 | 4 | `F0 9F 9A 80` |
| `ток` | 3 | 6 | `D1 82 D0 BE D0 BA` |

A entrada `e\u0301` usa a notação de escape do Python. A sequência iniciada por barra invertida representa um acento combinante; ela não corresponde a seis caracteres literais na sequência subjacente. Depois de interpretados, a letra e o acento geralmente são percebidos como uma única unidade visível. O conceito relevante é o de **agrupamento de grafemas** (*grapheme cluster*). Assim, até a palavra cotidiana “caractere” pode se referir a algo diferente de um único ponto de código. [\[1\]](https://www.unicode.org/reports/tr29/)

Por que fazer essas distinções em um curso sobre modelos de linguagem? Porque um tokenizador recebe uma representação digital específica, não a imagem de uma palavra. Duas sequências que parecem iguais podem conter bytes diferentes e receber segmentações diferentes. Nosso tokenizador didático preserva essa diferença em vez de substituir silenciosamente uma representação de grafia pela outra.

Uma transformação que primeiro coloca sequências em uma forma escolhida é chamada de **normalização**. Ela pode ser útil: grafias equivalentes podem deixar de precisar de representações separadas. Mas informações podem se perder. Depois que espaços repetidos são reduzidos a um só ou que uma representação é substituída por outra, um decodificador não consegue deduzir qual versão aparecia no documento original.

A afirmação de que um tokenizador consegue recuperar o texto, portanto, precisa de um contrato. Para nosso BBPE, que não normaliza a entrada nem descarta bytes, o contrato é:

$$
\operatorname{decode}(\operatorname{encode}(s))=s.
$$

Aqui, $s$ é uma sequência de caracteres que pode ser codificada como UTF-8 válido. Em particular, strings Python contendo substitutos Unicode não pareados estão fora desse contrato: a codificação UTF-8 estrita os rejeita. Se um tokenizador aplicar uma normalização $N$, o resultado recuperável poderá ser $N(s)$. Se ele também substituir material não suportado por um token desconhecido, até parte do texto normalizado poderá se perder.

Essas ressalvas não são meramente defensivas. Um espaço extra pode fazer pouca diferença em prosa, enquanto a indentação pode mudar um programa. Citações exatas e identificadores introduzem requisitos semelhantes. Antes de confiar na reversibilidade, precisamos saber qual representação o sistema preserva.

Os bytes nos dão um ponto de partida confiável: uma entrada UTF-8 válida pode ser reconstruída a partir deles. Resta perguntar se cada byte também deve se tornar uma posição computacional separada para o modelo de linguagem.

## 3. Escolher as unidades da linguagem

As palavras parecem uma escolha óbvia. Atribua um identificador a cada palavra e o modelo receberá uma sequência relativamente curta de unidades linguísticas familiares. A dificuldade surge com um nome novo, uma forma flexionada incomum, um erro de digitação ou um composto técnico que o vocabulário nunca encontrou.

Não existe uma lista definitiva de todas as palavras que um sistema pode encontrar. Uma solução tradicional era substituir palavras desconhecidas por um token compartilhado `<UNK>`, que significa *desconhecido*. Palavras novas distintas poderiam, então, tornar-se entradas indistinguíveis. Línguas com flexão rica criam outro problema: o vocabulário cresce rapidamente quando muitas formas relacionadas precisam de entradas separadas.

No outro extremo, poderíamos usar caracteres. Uma palavra desconhecida manteria sua composição em vez de desaparecer em `<UNK>`. No entanto, palavras longas conhecidas consumiriam repetidamente muitas posições, e a rede teria de aprender a reuni-las em padrões úteis. Um alfabeto restrito de caracteres ainda deixaria um problema de cobertura fora desse alfabeto.

Os bytes tornam a cobertura especialmente simples. Existem apenas 256 valores possíveis de byte, e qualquer texto UTF-8 válido pode ser expresso sem um token desconhecido. O custo já é visível em nossa saudação: `Привет` ocupa doze posições, embora uma pessoa veja seis letras e uma palavra.

Um compromisso útil é manter pequenas unidades básicas e, ao mesmo tempo, permitir que combinações frequentes se tornem tokens maiores. Um fragmento conhecido pode então ocupar uma posição; material desconhecido ainda pode ser montado a partir de partes menores. Já não precisamos escolher entre reconhecer uma palavra inteira e perder completamente sua identidade.

O **Byte Pair Encoding**, ou **BPE**, constrói um vocabulário fundindo repetidamente pares de unidades adjacentes. A ideia surgiu na compressão de dados e depois foi aplicada a representações de subpalavras na tradução automática neural. Em nossa versão, as unidades iniciais são bytes; por isso, chamaremos o método de **BPE no nível de bytes**, ou **BBPE**. [\[2\]](https://aclanthology.org/P16-1162/)

O critério do algoritmo é estatístico, não linguístico. Ele não procura explicitamente radicais, sufixos ou limites de morfemas. Procura pares adjacentes frequentes dentro das restrições que recebeu. Alguns tokens resultantes se parecerão com partes significativas de palavras. Outros representarão padrões de espaço em branco. Outros ainda conterão bytes que não podem ser exibidos isoladamente como um caractere válido. Todos são resultados legítimos do mesmo mecanismo.

O BPE não é a única maneira de fazer isso. A segmentação Unigram usa um critério probabilístico; tokenizadores diferentes escolhem regras diferentes de normalização e pré-tokenização; alguns modelos trabalham a partir de bytes sem um vocabulário fixo de subpalavras. O Apêndice A contextualiza essas alternativas. Primeiro, entenderemos um algoritmo bem o suficiente para que as alternativas sejam diferenças de mecanismo, e não apenas nomes.

## 4. Limites escolhidos antes do aprendizado

Antes de contar pares, precisamos decidir onde uma fusão é permitida. Se receber um documento como um fluxo contínuo de bytes, um algoritmo poderia fundir quaisquer bytes adjacentes. Quem projeta um tokenizador pode preferir proibir algumas combinações antecipadamente — por exemplo, junções arbitrárias entre palavras vizinhas.

A **pré-tokenização** divide a entrada em blocos. O BPE opera dentro de cada bloco, e o limite de um bloco se torna um limite que uma fusão não pode atravessar. Essa é uma decisão separada do aprendizado de quais pares são frequentes.

Nossa implementação didática usa uma expressão regular. Para três entradas pequenas, seu comportamento é fácil de inspecionar:

| Entrada | Blocos, apresentados como strings Python |
|---|---|
| `Hello world!` | `['Hello', ' world', '!']` |
| `1234567` | `['123', '456', '7']` |
| `Привет` | `['Привет']` |

O espaço antes de `world` pertence ao segundo bloco. Nenhuma quantidade de evidências sobre um par frequente permitirá que o BPE funda o fim de `Hello` com o começo desse bloco. Da mesma forma, o número já foi dividido em grupos de no máximo três dígitos. Uma fusão posterior pode combinar unidades dentro de um grupo, mas não pode apagar o limite escolhido.

Uma expressão regular é uma maneira compacta de descrever famílias de sequências de caracteres. Não precisamos memorizar toda a sua sintaxe para compreender seu papel aqui. O ponto importante é que a entrada é restringida **antes** de examinar as frequências dos pares. O Apêndice C contém o padrão executável e explica seus ramos.

Esse é um exemplo de **viés indutivo**: uma restrição às soluções que o procedimento de aprendizado pode produzir. Grupos curtos de dígitos tornam a segmentação numérica mais regular, mas não ensinam aritmética por si só. Uma política de limites muda a representação da tarefa; o modelo ainda precisa aprender a resolvê-la.

A pré-tokenização também explica por que dois vocabulários do mesmo tamanho podem se comportar de maneiras diferentes. Eles podem ter sido aprendidos a partir de dados diferentes, mas também podem começar com limites permitidos diferentes. Observar apenas o tamanho do vocabulário deixa de lado uma decisão que molda cada fusão posterior.

Com os limites fixados, cada bloco pode ser convertido em bytes UTF-8. Agora temos tudo de que precisamos para acompanhar o crescimento de um vocabulário.

## 5. Como o BPE constrói um vocabulário

Considere `ababab`. Com uma unidade básica por byte ASCII, a entrada tem seis posições. O par `a, b` aparece três vezes. Se introduzirmos um novo token `ab` e substituirmos essas ocorrências sem sobreposição, a sequência se tornará `ab, ab, ab`: três posições em vez de seis.

Essa é uma etapa do treinamento BPE. A etapa seguinte conta os pares adjacentes na representação **atualizada**. Portanto, fusões anteriores mudam as candidatas e frequências observadas nas etapas posteriores. O vocabulário não é uma lista de substrings frequentes selecionadas independentemente; é o produto de uma sequência de decisões.

Para um corpus, o par selecionado em uma etapa pode ser escrito como:

$$
(a,b)^*=\operatorname*{arg\,max}_{(a,b)}\operatorname{count}(a,b).
$$

A contagem inclui apenas unidades vizinhas dentro dos blocos permitidos. Um par pode consistir em dois bytes originais, um byte e um token criado anteriormente ou dois tokens maiores. Fundir sempre significa concatenar as sequências de bytes subjacentes.

Considere agora o pequeno corpus russo:

```text
низко низко летали ласточки, ласточки летали низко
```

Ele contém 93 bytes UTF-8. Aplicando nossa pré-tokenização e usando o primeiro par encontrado para desempatar frequências, obtemos as seis primeiras fusões a seguir:

| Etapa | Par | Contagem | Novo fragmento de bytes | Posições restantes |
|---|---|---:|---|---:|
| 1 | `D0` + `B8` | 7 | `D0 B8` — a letra `и` | 86 |
| 2 | espaço + `D0` | 6 | `20 D0` — um espaço e o início de uma letra | 80 |
| 3 | `D0` + `BA` | 5 | `D0 BA` — a letra `к` | 75 |
| 4 | `D0` + `BE` | 5 | `D0 BE` — a letra `о` | 70 |
| 5 | token `20 D0` + `BB` | 4 | `20 D0 BB` — o fragmento `' л'` | 66 |
| 6 | token `20 D0 BB` + `D0` | 4 | `20 D0 BB D0` — o início de um fragmento maior | 62 |

A segunda etapa já descarta uma explicação tentadora: o BBPE não sobe necessariamente uma escada de bytes para letras, sílabas e palavras. `20 D0` contém um espaço e apenas o primeiro byte de uma letra cirílica. Não é uma sequência UTF-8 completa por si só, mas é perfeitamente utilizável dentro de um fluxo de bytes maior. O critério de frequência não tem obrigação de respeitar o limite visível da letra.

Após seis etapas, as 93 posições iniciais se tornaram 62. Novos tokens são acrescentados ao vocabulário; os anteriores continuam disponíveis. Um fragmento longo e frequente pode ser usado como uma unidade, enquanto texto desconhecido ainda pode recorrer a unidades menores, até chegar aos bytes individuais.

Contar e substituir também exigem uma distinção cuidadosa. Em `aaa`, o par `a, a` ocorre duas vezes, nas posições 1–2 e 2–3. As duas ocorrências não podem ser substituídas em uma única passagem, pois o elemento central seria usado duas vezes. Nossa implementação conta ambas as adjacências, mas faz as fusões da esquerda para a direita sem sobreposição. Uma etapa produz, portanto, `aa, a`, e não tokens sobrepostos.

O treinamento precisa terminar em algum momento. Normalmente definimos um orçamento de fusões ou um tamanho-alvo de vocabulário, embora um corpus minúsculo possa ficar sem pares elegíveis antes disso. Desde que cada etapa executada introduza um novo ID comum, nosso vocabulário contém $256+N_{\text{merges}}$ unidades comuns. Os tokens especiais de diálogo ainda não entraram na discussão.

O que aprendemos não é uma gramática do russo. É um registro ordenado de decisões sobre quais unidades vizinhas devem ser combinadas. A próxima pergunta é como esse registro é usado em textos ausentes do corpus de treinamento.

## 6. Como um vocabulário aprendido lê texto novo

Seria fácil contar novamente os pares frequentes na nova solicitação e começar a fundi-los. Mas isso treinaria um tokenizador diferente para cada solicitação. Os IDs deixariam de ter significados estáveis, e uma rede neural não poderia mais depender de uma relação fixa entre um identificador e sua representação de entrada.

Durante a **codificação**, a lista de fusões é fixa. Cada regra tem uma **posição de prioridade** (*rank*): seu lugar na ordem estabelecida durante o treinamento. O codificador pré-tokeniza a nova sequência, converte seus blocos em bytes e seleciona repetidamente o par permitido disponível com o menor rank. Ele para quando nenhuma fusão aprendida pode ser aplicada.

O rank responde a “qual regra aprendida tem prioridade?”, não a “qual par é mais frequente nesta solicitação?”. Nosso formato atribui novos IDs consecutivamente a partir de 256, de modo que sua ordem também determina a prioridade das fusões. Outros formatos podem armazenar esses papéis separadamente.

Vale concretizar a distinção. O treinamento examina um corpus para decidir o que acrescentar ao vocabulário. A codificação examina uma entrada para decidir quais regras **existentes** se aplicam. Novas observações durante a codificação não revisam essas regras. Essa separação permite que o tokenizador permaneça alinhado a uma tabela de embeddings fixa.

A decodificação é mais simples. Cada ID comum representa uma sequência de bytes. O **decodificador de tokens** concatena essas sequências em ordem e depois interpreta os bytes combinados como UTF-8. Ele não precisa de frequências do corpus, vetores neurais nem busca por palavras semelhantes.

A ordem — primeiro juntar os bytes, depois interpretar o texto — importa. Um `D0` isolado é uma sequência UTF-8 incompleta. Acrescente `9F` e os dois bytes representarão `П`. Um decodificador de fluxo deve guardar um prefixo de bytes incompleto até que cheguem bytes suficientes. Substituir cada token incompleto por `�` pode ser conveniente para a exibição, mas destrói informações exatas.

Para a saída produzida pelo nosso codificador, a recuperação decorre da própria construção: os bytes originais foram agrupados, não alterados. Uma lista arbitrária de IDs é outra questão. Ela pode conter um identificador não definido ou resultar em UTF-8 inválido quando seus bytes são concatenados. A implementação do Apêndice C rejeita esses casos explicitamente.

Há também uma assimetria mais sutil. `decode(encode(s)) == s` não implica `encode(decode(ids)) == ids` para toda sequência de IDs. Os mesmos bytes podem ser representados por um token composto ou por vários tokens menores. Ambos decodificam para o mesmo texto; uma nova codificação seleciona a segmentação determinada pelos ranks fixos. **Recuperar o texto original não torna única toda representação possível em tokens.**

**Treinamento**

Corpus → contagens de pares → uma nova regra. O vocabulário e a representação do corpus mudam.

**Codificação**

Nova sequência → ranks aprendidos → IDs. O vocabulário permanece fixo.

Agora temos números inteiros que identificam precisamente os fragmentos de entrada. Ainda não temos uma geometria numérica útil para uma rede neural. Esse é o próximo passo.

## 7. Um identificador não é um embedding

O número 943 tem propriedades aritméticas comuns: é maior que 370, e a distância entre eles pode ser calculada. Um tokenizador não promete que essas propriedades nos digam algo sobre o texto correspondente. Um ID é um endereço em um vocabulário. Endereços próximos não precisam se referir a palavras semelhantes, e um identificador grande não implica maior importância ou significado mais elaborado.

Por isso, um modelo textual típico não trata seu ID de token como uma coordenada escalar de significado. Em vez disso, mantém uma **tabela de embeddings**. Se a tabela tem $V$ linhas e cada vetor tem $d$ coordenadas, ela é uma matriz treinável:

$$
E\in\mathbb R^{V\times d}.
$$

Um ID seleciona uma linha. O vetor resultante pode ser somado a outros vetores, multiplicado por matrizes e passado por funções não lineares. Suas coordenadas são parâmetros do modelo, livres para mudar durante o treinamento. Essa operação é chamada de **consulta de embedding** (*embedding lookup*). Trata-se de indexação direta, não de busca por vizinhos mais próximos.

Considere uma tabela com três linhas e duas coordenadas:

$$
E=\begin{pmatrix}1&0\\2&0\\0&1\end{pmatrix},\qquad
[0,2,0]\longmapsto
X=\begin{pmatrix}1&0\\0&1\\1&0\end{pmatrix}.
$$

Os três IDs de entrada produzem três vetores. O primeiro e o terceiro são idênticos porque ambos selecionam a linha 0. O identificador não é multiplicado pelo vetor; em particular, o ID 0 não implica um embedding nulo. Ele simplesmente endereça a primeira linha.

Uma sequência de comprimento $T$ produz $X\in\mathbb R^{T\times d}$. Se $B$ sequências de um comprimento comum, obtido por preenchimento ou outra padronização, forem processadas juntas, o resultado terá dimensões $B\times T\times d$. Essa coleção de exemplos é um **lote** (*batch*). No Módulo 3, a largura $d$ será escrita como $d_{model}$: ela desempenha o mesmo papel que o número de características no fluxo de entrada do modelo.

No momento da consulta, o mesmo ID realmente retorna o mesmo vetor inicial. Mas seus usos não precisam ter o mesmo significado. O texto ao redor pode tratar de uma conta bancária em um caso e da margem de um rio em outro — ambos sentidos da palavra inglesa *bank*. As diferenças contextuais precisam surgir do cálculo sobre a sequência disponível, não de um endereço de vocabulário que muda espontaneamente de significado.

Devemos, portanto, manter dois objetos distintos: o **embedding de entrada** $E_{i_t}$ e o **estado contextual** na posição $t$. O primeiro é recuperado de uma tabela. O segundo é calculado pela rede a partir das representações de entrada. Explicar a transição entre eles é o objetivo do próximo módulo.

Um embedding de token de entrada também é diferente de um **embedding de texto usado para recuperação**. Representar uma frase ou documento envolve outro cálculo, geralmente processamento contextual e agregação, e pode usar um objetivo projetado especificamente para comparar textos. A geometria das linhas de entrada isoladas não substitui esse modelo de recuperação. O Módulo 17 retoma essa distinção.

A tabela também não informa, por si só, onde um token ocorre. Sinais posicionais e restrições sobre quais outras posições podem ser lidas pertencem ao cálculo posterior. Mantê-los separados agora nos permite compreender a consulta sem detalhar prematuramente toda a arquitetura.

## 8. Como a rede volta aos tokens

No Módulo 1, descrevemos um modelo de linguagem como uma função que calcula uma distribuição sobre o próximo token dado um contexto. Agora podemos ver a entrada dessa função: uma sequência de vetores. Ainda não examinamos o processamento interno, mas já podemos compreender a interface na outra extremidade.

Suponha que a rede tenha produzido um estado oculto para a posição final, escrito como uma linha $h\in\mathbb R^{1\times d}$. Uma **projeção de saída**, com matriz $U\in\mathbb R^{d\times V}$, atribui pontuações às continuações possíveis:

$$
z=hU.
$$

O resultado contém $V$ valores, um para cada posição do vocabulário de saída. Esses valores são chamados de **logits**. Eles podem ser positivos ou negativos e não precisam somar um. A função **softmax** os transforma em probabilidades:

$$
p_i=\frac{\exp(z_i-m)}{\sum_{j=0}^{V-1}\exp(z_j-m)},\qquad
m=\max_j z_j.
$$

A exponenciação torna os termos positivos; a divisão por sua soma os normaliza. Subtrair o mesmo máximo de todos os logits mantém inalteradas as relações entre as exponenciais e ajuda a evitar transbordamento numérico. Estamos considerando uma saída simples, sem viés ou transformações adicionais dos logits. Nosso vocabulário de exemplo está inteiramente definido, então também podemos deixar de lado, por enquanto, as políticas para IDs inválidos.

As matrizes de entrada e saída podem ser aprendidas independentemente. Outra opção é usar o **compartilhamento de pesos** (*weight tying*), definindo $U=E^\top$. Um único conjunto de parâmetros serve, então, a duas operações diferentes. [\[3\]](https://arxiv.org/abs/1608.05859)

Para nossa tabela e $h=[1,0]$, os pesos compartilhados fornecem:

$$
z=[1,2,0],\qquad
p\approx[0.2447,\;0.6652,\;0.0900].
$$

Selecionar o ID mais provável produziria 1, embora $h$ seja igual à linha $E_0$. Portanto, a projeção não está identificando a linha consultada anteriormente. A consulta recebe um índice conhecido e recupera um vetor. A projeção de saída usa o estado oculto e direções aprendidas para pontuar possíveis continuações. Não são operações inversas.

Para um exemplo sem compartilhamento, considere:

$$
U=\begin{pmatrix}0&1&-1\\2&0&1\end{pmatrix}.
$$

O mesmo $h=[1,0]$ agora produz $z=[0,1,-1]$. Neste exemplo específico, cada logit foi deslocado pela mesma constante em relação ao caso com pesos compartilhados, então a softmax fornece as mesmas probabilidades. Essa é uma propriedade dos números escolhidos, não uma equivalência geral entre pesos compartilhados e independentes. Outras matrizes ou estados ocultos não precisam se comportar assim.

Uma distribuição de probabilidade ainda não é o token emitido. Uma regra de geração precisa selecionar um ID — por exemplo, escolhendo o máximo ou amostrando de uma distribuição. Depois que o ID é selecionado, a decodificação de tokens o mapeia para bytes e depois para texto. Essa última operação é realizada pelo tokenizador, não pela matriz $U$.

É útil manter separados os dois caminhos de retorno. A rede prevê **qual identificador vem a seguir**. O decodificador de tokens reconstrói **quais bytes esse identificador representa**. É comum chamar ambas as operações de “decodificação”, mas elas realizam trabalhos diferentes. A projeção matemática de saída não desfaz a consulta ao embedding de entrada, e a decodificação de tokens não precisa de uma tabela de embeddings.

**Recuperar uma representação**

ID conhecido → linha de E → vetor de entrada.

**Prever uma continuação**

Estado contextual h → pontuações hU → probabilidades → ID selecionado.

Agora conectamos as duas extremidades do modelo. O texto se torna IDs, os IDs se tornam vetores, o cálculo contextual produz um estado oculto e esse estado fornece pontuações para o próximo ID. O que torna úteis os vetores aprendidos?

## 9. De onde vêm vetores úteis

Escolhemos manualmente as entradas da tabela para tornar a aritmética visível. Um modelo real apresenta uma pergunta mais interessante: por que os números de sua tabela ajudariam a prever linguagem?

No início de um treinamento comum a partir do zero, a tabela é inicializada sem conhecer as relações entre palavras específicas. Sua utilidade emerge do objetivo de treinamento. O modelo lê um contexto, atribui probabilidades às possíveis continuações e sofre uma perda maior quando atribui probabilidade baixa demais à continuação observada. O sinal de aprendizado resultante altera os parâmetros — incluindo os vetores de entrada — para que previsões semelhantes possam melhorar.

As coordenadas dos embeddings, portanto, não chegam com rótulos obrigatórios como “animado” ou “tempo passado”. As informações podem estar distribuídas entre coordenadas, e a representação funciona em conjunto com o restante da rede. Pode valer a pena estudar sua geometria sem esperar que cada eixo arbitrário tenha uma interpretação humana independente.

Uma propriedade essencial do aprendizado de uma tabela de embeddings pode ser vista sem um Transformer. Se um ID aparece duas vezes em uma entrada, ambos os usos se referem **à mesma linha de parâmetros**. Suas contribuições ao gradiente precisam ser somadas. Não são cópias independentes que podem ser atualizadas separadamente.

O Apêndice B demonstra isso com `[0,2,0]`. Damos à tabela um objetivo artificial: aproximar de zero todos os vetores selecionados. Com uma taxa de aprendizado de 0,1, a linha 0 muda de `[1,0]` para `[0.8,0]`, a linha 2 muda de `[0,1]` para `[0,0.9]` e a linha 1 permanece inalterada. A perda do exemplo diminui de 1,5 para 1,045. Alvos iguais a zero não ensinam linguagem; eles nos permitem isolar a acumulação das atualizações.

Em um modelo real, o sinal percorre todas as camadas intermediárias. A matriz de saída também se comporta de maneira diferente de uma tabela de consulta. Com uma softmax completa, toda direção de saída participa da soma de normalização. Assim, parâmetros associados a um token podem receber um gradiente mesmo quando esse token não é a continuação correta para o exemplo. Na orientação adotada para $U$, as direções de saída são suas colunas. Quando os pesos de entrada e saída são compartilhados, ambos os caminhos computacionais contribuem para os mesmos parâmetros.

Isso fornece uma explicação mais precisa sobre tokens raros. Um ID raro recebe poucas observações diretas em seu papel de entrada. Um ID de alvo raro recebe poucos exemplos positivos de previsão. Nenhuma das duas afirmações significa que seus parâmetros nunca sejam atualizados, mas aprender uma representação confiável ainda pode ser difícil. Um vocabulário grande não basta: o modelo precisa de dados com os quais aprender a usar suas entradas.

O tokenizador e o modelo de linguagem também podem ser treinados em etapas diferentes, com misturas de textos diferentes. Um fragmento frequente o bastante para ser selecionado durante a construção do vocabulário não precisa continuar frequente durante o pré-treinamento do LLM. O rank de fusão registra uma decisão do tokenizador; não substitui as estatísticas reais de uso de tokens pelo modelo.

O compromisso agora está mais claro. Tokens maiores podem encurtar a sequência, mas entradas adicionais de vocabulário custam parâmetros e precisam de evidências de treinamento. Podemos quantificar a primeira parte desse custo.

## 10. O preço de um vocabulário maior

A tabela de entrada $E$ contém $Vd$ parâmetros. Uma matriz de saída independente acrescenta outros $Vd$. O compartilhamento de pesos mantém um único conjunto de parâmetros. Em BF16, cada parâmetro ocupa dois bytes; portanto, duas tabelas independentes exigem:

$$
N_{\text{parameters}}=2Vd,\qquad
M_{\text{weights}}=4Vd\ \text{bytes}.
$$

Aqui, $V$ é o número de **linhas alocadas pelo modelo**, não necessariamente o número de tokens definidos. Um intervalo de IDs pode conter lacunas, e um modelo pode alocar linhas extras. O Apêndice E explica como distinguir essas grandezas. Para consulta direta, a tabela deve ser pelo menos grande o bastante para acomodar todo índice válido.

Considere dois exemplos arquiteturais e uma expansão hipotética:

| Cenário | Parâmetros em uma tabela | Parâmetros em duas tabelas independentes | Armazenamento BF16 dos pesos de ambas |
|---|---:|---:|---:|
| gpt-oss-120b: $V=201088$, $d=2880$ | 579.133.440 | 1.158.266.880 | 2,1574 GiB |
| Llama-3.1-8B: $V=128256$, $d=4096$ | 525.336.576 | 1.050.673.152 | 1,9570 GiB |
| Aumentar $V$ de exatamente 100.000 para 262.000 com $d=4096$ | +663.552.000 | +1.327.104.000 | +2,4719 GiB |

Usamos $1\ \mathrm{GiB}=2^{30}$ bytes. As duas primeiras linhas ilustram arquiteturas específicas; não são recomendações de modelos. A última linha é apenas a diferença para uma expansão de vocabulário estipulada, não a configuração do Gemma ou de outra família. As dimensões do gpt-oss referem-se ao mesmo exemplo de modelo aberto usado no Módulo 1. [\[4\]](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json) [\[5\]](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)

As duas matrizes de vocabulário no exemplo do Llama-3.1-8B contêm cerca de 1,05 bilhão de parâmetros. Em comparação com o rótulo arredondado “8B”, isso representa aproximadamente 13%. As representações de entrada e saída não são necessariamente uma camada auxiliar desprezível ao redor da rede. Sua contribuição pode ser substancial, especialmente em modelos menores.

O compartilhamento de pesos reduz o armazenamento de parâmetros, mas não elimina o cálculo de saída. Uma projeção densa que pontua todas as $V$ candidatas ainda realiza trabalho de ordem $Vd$ por estado oculto. O armazenamento dos pesos tampouco representa todo o orçamento de memória de treinamento: gradientes, estados do otimizador, ativações e buffers temporários exigem memória adicional.

Do outro lado do compromisso está o comprimento da sequência. Fragmentos maiores podem reduzir $T$, economizando trabalho e armazenamento de estado posteriormente na rede. Ainda assim, o tamanho do vocabulário por si só não indica a magnitude desse benefício. As entradas e o texto importam. Um vocabulário adequado a uma língua ou domínio não precisa representar outro com a mesma eficiência.

Não existe um único controle em que “maior é melhor”. Estamos equilibrando comprimento da entrada, tamanho das tabelas, cálculo de saída e dados necessários para treinar as entradas. Para discutir esse equilíbrio concretamente, precisamos medir um tokenizador em textos que ele não usou para construir seu vocabulário.

## 11. O que um experimento pode nos ensinar

Os materiais práticos treinam um BBPE em textos russos do **Parallel Universal Dependencies**, ou **PUD**, fixado na versão UD 2.15. Seus segmentos alinhados em russo e inglês nos permitem fazer várias perguntas distintas, em vez de uma pergunta vaga sobre qual língua “tokeniza melhor”. [\[6\]](https://github.com/UniversalDependencies/UD_Russian-PUD/tree/7284f9241af8755cbecdc6f6ce3eaf338f0503c4)

O treinamento usa 833 segmentos russos de 331 documentos de origem. Outros 167 segmentos alinhados de 66 documentos diferentes formam o conjunto de avaliação. Não há sobreposição de documentos entre as duas partes. Podemos primeiro perguntar quão bem o vocabulário representa novos documentos russos e depois examinar o que ele faz com as versões em inglês desses mesmos segmentos de avaliação.

Comecemos por **bytes por token**:

$$
\operatorname{bytes/token}=\frac{N_{\text{bytes}}}{N_{\text{tokens}}}.
$$

Para um texto fixo, um valor maior significa uma sequência mais curta de tokens. Sem fusões, cada byte é um token e a razão é um.

| Fusões | Treinamento RU: bytes/token | Avaliação RU: bytes/token | Avaliação EN: bytes/token |
|---:|---:|---:|---:|
| 0 | 1,000 | 1,000 | 1,000 |
| 64 | 2,236 | 2,244 | 1,009 |
| 256 | 3,231 | 3,213 | 1,011 |
| 1.024 | 4,531 | 4,360 | 1,047 |
| 4.096 | 6,535 | 5,542 | 1,317 |

As primeiras fusões já reúnem muitas combinações comuns de bytes russos. O mesmo vocabulário encurta muito menos a sequência em inglês. Isso não surpreende em um experimento treinado em russo, mas a afirmação deve permanecer no nível das evidências: **este vocabulário se comporta dessa maneira nestes dados**. Isolar o efeito da língua de treinamento exige um experimento simétrico treinado em inglês, não apenas uma direção de comparação.

A diferença entre 6,535 no texto de treinamento e 5,542 no texto russo reservado para avaliação revela outro efeito: as unidades aprendidas se ajustam mais ao material do qual foram selecionadas. Isso não é, por si só, uma medida universal de sobreajuste. As duas partições finitas diferem em documentos, vocabulário e frequências. Compreender o planejamento experimental vem antes de nomear a causa de uma diferença.

Bytes por token também tem uma limitação natural. Textos russos frequentemente usam mais bytes UTF-8 por letra do que textos ingleses. Uma razão de bytes, portanto, não mede diretamente o custo de transmitir conteúdo equivalente. Para essa pergunta, é mais útil codificar separadamente segmentos alinhados e comparar suas contagens de tokens.

Com 4.096 fusões, os 167 segmentos de avaliação codificados individualmente, sem uma quebra de linha acrescentada, produzem **6.079 tokens em russo e 13.789 em inglês**: médias de 36,40 e 82,57 por segmento. Essa é uma comparação mais direta de conteúdo alinhado para um vocabulário. Ainda assim, não é uma propriedade de línguas inteiras: a seleção de assuntos, a direção da tradução e os segmentos escolhidos continuam fazendo parte do resultado.

Observe que o protocolo de entrada também mudou. A tabela anterior codifica arquivos montados com quebras de linha entre segmentos e um LF final. A comparação por segmento codifica cada exemplo separadamente. Subtrair a quantidade de quebras de linha do total de tokens no nível do arquivo não reproduzirá o resultado: um separador pode mudar a pré-tokenização e as fusões perto do fim de um fragmento.

Outra medida comum é a **fertilidade**, a quantidade de tokens por palavra. Ela parece mais próxima da leitura comum, mas primeiro precisamos definir uma palavra. Nos exemplos deste módulo, palavras são sequências de letras ou dígitos identificadas por `\p{L}+|\p{N}+`. Essa é uma convenção de contagem reproduzível, não uma definição linguística universal que se aplique igualmente a prosa, programas e datas.

Para uma medida no nível do corpus, usamos a razão entre os totais:

$$
\operatorname{fertility}=\frac{\sum_i t_i}{\sum_i w_i},
$$

em que $t_i$ e $w_i$ são as contagens de tokens e de palavras, segundo a definição escolhida, para o exemplo $i$. Tirar a média das razões individuais $t_i/w_i$ responde a outra pergunta: dá a um exemplo curto o mesmo peso que a um longo. O Apêndice D ilustra a diferença e registra o protocolo experimental completo.

Isso nos traz de volta ao assistente de documentos. Antes de prometer que um documento caberá — ou estimar o custo de processá-lo —, devemos medi-lo **com o tokenizador e o formato de solicitação pretendidos**. A segunda condição importa porque uma conversa contém mais do que o texto visível do documento.

## 12. Quando o texto se torna uma conversa

Até agora, codificamos sequências de caracteres comuns. Uma interface de assistente distingue instruções, mensagens da pessoa usuária, respostas do modelo e resultados de ferramentas. Quem lê vê essas distinções em caixas e rótulos separados. A entrada do modelo também precisa de uma representação delas.

Um **modelo de formatação de chat** (*chat template*) serializa a estrutura das mensagens na forma que o modelo foi treinado para processar. A sequência pode conter marcadores especiais para limites de mensagem, separadores entre cabeçalhos e corpos, sinais de fim de turno ou transferências de controle para uma ferramenta.

Nem toda palavra dessa estrutura precisa ser um token especial. Um nome de papel ou canal, por exemplo, pode permanecer como texto comum entre delimitadores especiais. Portanto, precisamos do modelo de formatação e do tokenizador efetivos, em vez de presumir que as convenções de uma família se aplicam a outra.

Considere a sequência visível `<|start|>`. Ela pode ser um marcador de controle inserido intencionalmente pela aplicação. Também pode ocorrer em um documento da pessoa usuária que discute o próprio protocolo. O primeiro uso pede um ID especial; o segundo normalmente pede texto literal. A grafia, por si só, não diz à aplicação qual interpretação é apropriada.

A biblioteca `tiktoken` torna essa escolha explícita. Sua chamada comum `encode()` rejeita por padrão sequências registradas como tokens especiais, a menos que sejam permitidas. Quem desenvolve pode permitir marcadores selecionados por meio de `allowed_special` ou optar por codificar suas grafias como texto comum. `encode_ordinary()` também ignora a semântica dos tokens especiais. O Apêndice E apresenta as chamadas exatas. [\[7\]](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py)

Esse é um ponto em que a tokenização encontra a segurança da interface. O programa deve construir a estrutura confiável do protocolo; uma correspondência acidental dentro de um documento não confiável não deve receber silenciosamente o mesmo status. Mas o tratamento correto dos tokens especiais não impede todo ataque de injeção de prompt. Uma tentativa de redirecionar um modelo pode ser escrita inteiramente em linguagem comum. Aqui estamos separando uma camada específica: dados textuais de unidades de controle do protocolo.

O **Harmony**, usado pela família aberta gpt-oss, fornece um artefato concreto para inspeção. Ele combina tokens comuns com IDs de protocolo e reservados. Contá-los revela um detalhe pequeno, mas instrutivo: um ID pode ter dois nomes. Portanto, a quantidade de nomes de tokens especiais nem sempre é igual à quantidade de identificadores distintos que uma matriz deve acomodar. [\[8\]](https://developers.openai.com/cookbook/articles/openai-harmony)

Para uma estimativa prática do comprimento da solicitação, conte a entrada final serializada: instruções, mensagens, descrições de ferramentas e quaisquer outras partes incluídas. A contagem de tokens de um documento isolado ainda é útil, mas ainda não corresponde ao comprimento da entrada completa do modelo.

## 13. O que muda para imagens e som?

Depois dos exemplos de texto, “token” pode começar a parecer um termo sem ambiguidade: um ID para um fragmento em um vocabulário. Modelos multimodais tornam essa definição estreita demais. Eles ainda precisam de unidades de computação, mas essas unidades não precisam ser todas IDs textuais discretos.

Um **Vision Transformer** normalmente divide uma imagem em **patches** retangulares. Cada patch é transformado em um vetor, e uma rede de visão processa a sequência resultante. Não precisa haver uma consulta intermediária de um ID do vocabulário textual. O vetor do patch pode ser uma transformação contínua dos valores dos pixels. [\[9\]](https://arxiv.org/abs/2010.11929)

Uma imagem de 896 × 896 pixels com patches de 14 × 14 tem 64 patches em cada eixo, ou $64\times64=4096$ no total. Essa é a quantidade de patches originais, não necessariamente a quantidade de posições que a imagem ocupa em um modelo de linguagem. Um **conector** entre a rede de visão e o LLM pode mudar a largura das características e, às vezes, reduzir a quantidade de vetores.

Se os vetores visuais resultantes entrarem na sequência de autoatenção do decodificador de linguagem, eles contribuirão para seu orçamento de contexto e para o armazenamento de estado intermediário. Outras arquiteturas trocam informações de maneira diferente. Portanto, patches originais, vetores passados ao LLM e unidades faturáveis de uma API não devem ser tratados como contagens intercambiáveis sem verificar o sistema.

O áudio pode usar uma representação mais próxima do caso textual discreto. Alguns codecs neurais aplicam **quantização vetorial residual**, ou **RVQ**. Um vetor é aproximado por uma entrada de uma tabela finita, chamada **livro de códigos** (*codebook*); o livro seguinte representa o erro residual, e os posteriores o refinam ainda mais. Os índices selecionados podem ser transmitidos, e um decodificador reconstrói a partir deles um sinal de áudio com perda. [\[10\]](https://arxiv.org/abs/2210.13438)

Se cada quadro carrega $K$ índices e a taxa de quadros é $f$, o fluxo contém $fK$ índices por segundo. Uma taxa hipotética de 50 quadros por segundo com oito livros de códigos fornece 400 IDs por segundo antes de qualquer empacotamento adicional. Novamente temos unidades discretas e um decodificador, mas seu significado e sua organização diferem do BBPE textual.

A pergunta comum de engenharia permanece a mesma: **qual representação o modelo realmente recebe e quantas posições computacionais ela ocupa?** O Módulo 16 desenvolve essa questão para visão, áudio e vídeo. Por enquanto, a lição importante é não transferir propriedades entre tipos de entrada apenas porque ambos usam a palavra “token”.

## 14. De uma tabela de vetores ao contexto

Começamos perguntando quanto de um documento caberia. A resposta nos levou a dois lados da interface de entrada do modelo. Um é discreto: uma sequência de caracteres tem uma representação específica em bytes; a pré-tokenização estabelece limites; o BPE aprende e aplica fusões ordenadas. A sequência de IDs preserva o texto, mas seu comprimento depende do vocabulário e dos dados.

O outro lado é treinável. Um ID seleciona uma linha de $E$, transformando uma sequência de endereços em uma matriz de vetores. Os endereços em si não fornecem uma geometria semântica útil. Os valores dos vetores, porém, podem mudar junto com o restante da rede à medida que o modelo aprende sua tarefa de previsão.

A saída não executa simplesmente as operações de entrada em ordem inversa. Um estado oculto se torna logits, a softmax define probabilidades e uma regra de geração escolhe um novo ID. Só então o tokenizador recupera seu conteúdo em bytes. O compartilhamento de pesos permite que uma tabela sirva às duas extremidades da rede sem tornar a previsão uma consulta inversa.

Essas distinções nos dão uma maneira de raciocinar sobre compromissos de engenharia. Tokens maiores podem encurtar uma sequência, mas precisam de entradas no vocabulário e de parâmetros adequadamente treinados. Uma representação que funciona bem em um corpus pode funcionar pior em outro. Uma contagem precisa da entrada exige considerar não apenas o documento, mas também as regras de normalização, a política de tokens especiais, o modelo de formatação das mensagens e a versão do artefato.

Um cálculo central ainda não foi explicado. Em uma tabela, um ID sempre seleciona o mesmo vetor. Uma resposta útil, porém, depende de tokens próximos, informações anteriores e partes do contexto relevantes para a tarefa. Como vetores iniciais idênticos podem adquirir estados diferentes em contextos diferentes?

Esse é o assunto do **Módulo 3: o Transformer básico**. Construiremos o cálculo entre $X$ e $h$: atenção, transformações por posição, conexões residuais e a restrição à leitura de tokens futuros. O Módulo 4 desenvolve as representações posicionais por si mesmas. A tabela $E$ não codifica uma posição sozinha; ao mesmo tempo, uma máscara causal afeta o acesso a informações de ordenação, de modo que a ausência de um vetor posicional explícito não significa que uma rede não tenha qualquer pista sobre a ordem.

Para avançar, você deve ser capaz de acompanhar dois caminhos: de uma sequência de caracteres à matriz de entrada e de um estado oculto finalizado a um token selecionado. Agora temos ambos. O próximo módulo explica o cálculo que os conecta.

Próximo: [Módulo 3. O Transformer básico →](/courses/modern-llms/module-03/)

Como uma representação inicial de token se torna uma representação moldada por seu contexto.

------------------------------------------------------------------------

Da explicação contínua do capítulo aos cálculos detalhados, ao código algorítmico e aos artefatos reais.

## Apêndice A. Segmentações alternativas e a conexão com a teoria da informação

### A.1. Uma interface, várias maneiras de construir um vocabulário

O BPE é um bom primeiro algoritmo porque suas decisões podem ser acompanhadas como substituições locais. Mas a interface “sequência de caracteres → IDs” não determina o uso de BPE. Os tokenizadores diferem tanto na maneira como aprendem um vocabulário quanto na maneira como encontram uma segmentação para texto novo. A história é útil não como uma sucessão de gerações, mas como registro de diferentes problemas enfrentados.

O BPE original de Philip Gage surgiu em 1994 como algoritmo de compressão de dados. Sennrich, Haddow e Birch adaptaram a ideia para palavras raras na tradução automática neural, primeiro em uma pré-publicação de 2015 e depois na ACL 2016. Fragmentos comuns receberam representações próprias, enquanto palavras raras podiam ser montadas a partir de partes conhecidas. Começar com bytes é uma escolha adicional de projeto, não uma propriedade necessária de todo algoritmo chamado BPE. [\[2\]](https://aclanthology.org/P16-1162/)

**SentencePiece** não é o nome de um único algoritmo de segmentação. É um conjunto de ferramentas que oferece, entre outras opções, modelos BPE e **Unigram** treinados diretamente em sequências de caracteres, sem exigir uma segmentação prévia em palavras. Espaços normalmente recebem uma representação explícita, `▁`: são incorporados ao problema em vez de descartados silenciosamente. [\[11\]](https://arxiv.org/abs/1808.06226)

O Unigram atribui probabilidades a unidades do vocabulário e pontua uma segmentação pelo produto das probabilidades de suas unidades. Com um modelo fixo, ele pode selecionar a segmentação válida mais provável. A segmentação estocástica também pode ser usada como forma de regularização ao treinar o modelo de linguagem. O BPE, por sua vez, aplica uma ordem aprendida de fusões. Assim, “BPE é determinístico, Unigram é aleatório” é uma distinção incorreta: o determinismo depende do modo escolhido, enquanto os algoritmos diferem nos critérios de aprendizado do vocabulário e de segmentação.

Também precisamos inspecionar o que ocorre **antes** da segmentação. O SentencePiece usa por padrão a normalização `nmt_nfkc` e pode remover espaços em branco excedentes. Isso pode ser apropriado para uma tarefa e prejudicial para outra. Código, citações exatas e grafias visualmente semelhantes exigem atenção à configuração efetiva. A garantia de reversibilidade do nosso BBPE que preserva bytes não se transfere automaticamente para todo tokenizador. [\[12\]](https://google.github.io/sentencepiece/doc/normalization/)

O projeto no nível de bytes associado ao GPT-2 cobre UTF-8 válido sem um token de palavra desconhecida. As codificações abertas do tiktoken `r50k_base`, `cl100k_base` e `o200k_base` ilustram mudanças no tamanho do vocabulário e nas regras de pré-tokenização. Elas não são pontos em uma escala universal de qualidade de tokenizadores: cada artefato precisa ser considerado junto com seus dados, modelo e tarefa pretendida. [\[7\]](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py)

Também há modelos sem um vocabulário fixo de subpalavras aprendido. MEGABYTE, MambaByte e Byte Latent Transformer exploram diferentes maneiras de organizar o cálculo sobre bytes. O BLT, por exemplo, agrupa bytes em patches dinâmicos; portanto, *tokenizer-free* não deve ser entendido como “sem nenhuma segmentação”. Um vocabulário fixo específico de fragmentos textuais desaparece, mas a representação ainda precisa se adequar à arquitetura computacional. Esses sistemas devem ser comparados por qualidade e custo total, não apenas pelo comprimento de uma sequência intermediária. [\[13\]](https://arxiv.org/abs/2305.07185)

### A.2. Uma sequência mais curta não é necessariamente um arquivo menor

O capítulo principal mediu quantos bytes de origem um token cobre, em média. Isso descreve o comprimento da entrada do modelo. Estimar o tamanho de uma **codificação armazenada** também exige decidir como os próprios IDs serão representados.

Suponha que todos os IDs estejam entre 0 e $R-1$, com $R\ge2$. Uma representação de largura fixa precisa de $\lceil\log_2R\rceil$ bits por ID. Para $T$ tokens que representam $N_{\mathrm{bytes}}$ bytes de origem, o custo da carga útil é:

$$
\mathrm{bits\ per\ input\ byte}
=\frac{T\lceil\log_2R\rceil}{N_{\mathrm{bytes}}}.
$$

Após 4.096 fusões, nosso vocabulário didático tem $R=256+4096=4352$, exigindo 13 bits por ID nesse esquema. Isso é mais que os oito bits de um byte de origem. Uma economia de espaço só aparece quando a redução do número de unidades compensa sua maior largura.

Mesmo esse cálculo cobre apenas a carga útil segundo a regra de empacotamento escolhida. Um arquivo independente também precisa do vocabulário, das fusões e dos metadados. Um array de IDs em memória pode usar `int32` ou `int64`, e não valores de 13 bits densamente empacotados. Por outro lado, a codificação entrópica pode atribuir comprimentos efetivos diferentes a eventos frequentes e raros. Comprimento da entrada, fluxo empacotado, array em memória e arquivo completo são objetos diferentes, com custos diferentes.

Se o intervalo de IDs contém lacunas, $R$ não é a quantidade de tokens definidos. Poderíamos remapear os IDs para um intervalo denso antes do empacotamento, mas esse mapeamento passaria a fazer parte do formato. O Apêndice E examina um artefato real em que a distinção importa.

### A.3. O que a teoria da informação realmente diz

Suponha que uma fonte produza o evento $x$ com probabilidade $p(x)$, enquanto um código probabilístico é projetado para $q(x)$. Desde que $q(x)>0$ sempre que $p(x)>0$, o comprimento esperado ideal do código satisfaz:

$$
\mathbb E_p[-\log_2q(x)]
=H_2(p)+D_{\mathrm{KL},2}(p\Vert q),
$$

$$
D_{\mathrm{KL},2}(p\Vert q)
=\sum_xp(x)\log_2\frac{p(x)}{q(x)}.
$$

A entropia da fonte $H_2(p)$ mede sua própria incerteza; a divergência KL fornece o custo adicional de usar uma distribuição inadequada. A identidade decorre de somar e subtrair $-\log_2p(x)$ dentro do comprimento esperado. Se $q$ atribuir probabilidade zero a um evento que pode ocorrer, o custo ideal se tornará infinito.

Esse é um referencial útil para raciocinar sobre o ajuste de um modelo aos dados. O BPE, porém, não é esse código probabilístico. Uma diferença em `bytes/token` entre corpus não é uma divergência KL e não identifica nem $p$ nem $q$. No experimento treinado em russo e avaliado em inglês, a língua muda, assim como a participação dos documentos no treinamento. A teoria da informação ajuda a formular a pergunta; não autoriza renomear uma grandeza medida como outra. Codificação e entropia relativa são desenvolvidas em detalhe em *Information Theory for ML*.

### A.4. Por que embeddings se relacionam a estatísticas de coocorrência

Vetores de palavras têm uma história importante própria. No **skip-gram com amostragem negativa**, ou **SGNS**, uma tabela representa palavras e outra representa contextos. Uma análise idealizada relaciona a pontuação ótima de um par à **informação mútua pontual**, ou PMI:

$$
\operatorname{PMI}(w,c)=\log\frac{p(w,c)}{p(w)p(c)},
\qquad
 e_w^\top u_c\approx\operatorname{PMI}(w,c)-\log k.
$$

Aqui, $k$ é o número de amostras negativas. A fração fornece diretamente a intuição: com que frequência adicional a palavra e o contexto ocorrem juntos em comparação com o que seria esperado sob independência? Sua associação torna informativa a ocorrência conjunta.

A relação tem pressupostos. Para pontuações de pares otimizadas independentemente, o deslocamento $\log k$ surge quando os contextos negativos seguem a distribuição marginal de contextos. Uma distribuição diferente de amostragem negativa muda a expressão para o ótimo. Vetores compartilhados de dimensão finita também não conseguem atribuir cada pontuação de par independentemente. O resultado é, portanto, uma análise de um objetivo, não uma identidade exata garantida por toda tabela treinada. [\[14\]](https://papers.neurips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html)

O GloVe usa outro objetivo, explícito, para estatísticas de coocorrência. A tabela de embeddings de um Transformer mantém a interface “ID → vetor”, mas seus valores são treinados como parte da tarefa completa de previsão. Ela não precisa fatorar a mesma matriz PMI. A interface compartilhada revela uma continuidade de ideias; as perdas diferentes explicam por que as representações resultantes não devem simplesmente ser igualadas.

## Apêndice B. Embeddings: dimensões, gradientes e um pequeno experimento

### B.1. Consulta como operação linear

Para o ID $i$, defina um **vetor one-hot** $e^{(i)}$: uma linha de comprimento $V$ com um na posição $i$ e zeros nas demais. Então:

$$
e^{(i)}E=E_i.
$$

Empilhar essas linhas para uma sequência de entrada fornece $S\in\mathbb R^{T\times V}$ e $X=SE$. Essa forma matemática conecta a consulta à álgebra linear comum. Isso não significa que uma implementação deva alocar uma matriz $S$ enorme e quase inteiramente composta de zeros. `E[ids]` lê diretamente as linhas selecionadas.

Para nosso exemplo:

$$
E=\begin{pmatrix}1&0\\2&0\\0&1\end{pmatrix},
\qquad
S=\begin{pmatrix}1&0&0\\0&0&1\\1&0&0\end{pmatrix},
\qquad
X=\begin{pmatrix}1&0\\0&1\\1&0\end{pmatrix}.
$$

Temos $V=3$, $d=2$ e $T=3$. Duas linhas iguais de $X$ nos dizem apenas que um ID foi usado duas vezes. Cálculos posteriores podem transformá-las de maneiras diferentes porque elas ocupam posições distintas, com contextos disponíveis diferentes.

### B.2. Uma etapa de treinamento sem nada oculto

Para isolar o aprendizado da tabela, atribua a cada posição selecionada o alvo $Y_t=[0,0]$ e minimize:

$$
L(E)=\frac12\sum_{t=1}^{T}\|E_{i_t}-Y_t\|^2.
$$

Os alvos nulos simplificam a aritmética. Eles não definem um treinamento útil de modelo de linguagem: se todos os vetores se tornassem zero, a entrada deixaria de distinguir tokens. Estamos isolando uma operação: como um parâmetro compartilhado recebe sinais de vários usos.

A derivada de $\frac12(x-y)^2$ em relação a $x$ é $x-y$. Aplique isso coordenada por coordenada a um vetor. Como a linha $E_j$ pode ocorrer em vários termos da perda, seu gradiente soma essas contribuições:

$$
\frac{\partial L}{\partial E_j}
=\sum_{t:\,i_t=j}(E_j-Y_t).
$$

Com `[0,2,0]`, a linha 0 é usada duas vezes e recebe $[1,0]+[1,0]=[2,0]$. A linha 2 recebe $[0,1]$. A linha 1 não participa dessa perda. Assim:

$$
\nabla_EL=\begin{pmatrix}2&0\\0&0\\0&1\end{pmatrix},
\qquad
E_{\mathrm{new}}=E-\eta\nabla_EL.
$$

Para a taxa de aprendizado $\eta=0.1$:

$$
E_{\mathrm{new}}=\begin{pmatrix}0.8&0\\2&0\\0&0.9\end{pmatrix}.
$$

A perda inicial é $\frac12(1+1+1)=1.5$. Após a atualização, é $\frac12(0.8^2+0.9^2+0.8^2)=1.045$. Em vez de apenas chamar a tabela de treinável, especificamos um objetivo, calculamos sua derivada e verificamos a consequência de alterar os parâmetros. Um passo muito maior poderia aumentar a perda: o gradiente fornece informação local, não autorização para avançar uma distância arbitrária.

### B.3. Índices repetidos exigem acumulação deliberada

No NumPy, a acumulação pode ser escrita diretamente:

```python
X = E[ids]
grad = np.zeros_like(E)
np.add.at(grad, ids, X - targets)
E_new = E - 0.1 * grad
```

Cada ocorrência de um ID acrescenta uma contribuição à mesma linha de `grad`. A expressão superficialmente semelhante `grad[ids] += X - targets` usa um resultado temporário de indexação avançada e não fornece a mesma acumulação para índices repetidos. Para o ID 0, isso é essencial: dois usos devem contribuir duas vezes. `np.add.at` tem a semântica necessária aqui. [\[15\]](https://numpy.org/doc/2.4/reference/generated/numpy.ufunc.at.html)

Uma verificação separada usa **diferenças finitas**. Perturbe ligeiramente um parâmetro $E_{ja}$ em cada direção e compare as perdas:

$$
\frac{\partial L}{\partial E_{ja}}
\approx
\frac{L(E+\varepsilon D^{(ja)})-L(E-\varepsilon D^{(ja)})}{2\varepsilon}.
$$

A matriz $D^{(ja)}$ tem um apenas na coordenada testada. Um $\varepsilon$ pequeno aproxima a derivada, enquanto um excessivamente pequeno amplifica problemas de arredondamento. Para uma pequena verificação numérica, um tamanho de passo possível é $10^{-6}$. Verificar parâmetros dessa maneira é custoso demais como método de treinamento de uma grande rede, mas é valioso para validar um pequeno cálculo.

### B.4. O que o objetivo de um modelo de linguagem acrescenta

Um LLM geralmente prevê um ID de próximo token em vez de um vetor-alvo prescrito. Para um alvo $y$, a perda de entropia cruzada de um único exemplo é $\ell=-\log p_y$. Sob uma softmax completa comum:

$$
\frac{\partial\ell}{\partial z_j}=p_j-\mathbf1[j=y].
$$

Um parâmetro de saída pode, portanto, receber um sinal mesmo quando seu token não é a resposta correta: o modelo aprende a reduzir a probabilidade excessiva atribuída às alternativas. Tokens raros têm poucas **observações positivas**, não necessariamente ausência de atualizações em seus parâmetros de saída.

Com pesos independentes, distinga a linha de entrada $E_j$ da coluna de saída $U_{:,j}$. Com $U=E^\top$, elas compartilham parâmetros, e o gradiente completo combina os caminhos de entrada e saída. O experimento quadrático acima não contém uma saída $hU$. Seu gradiente zero para uma linha não usada não pode ser transferido para um modelo de linguagem inteiro. Esse é o limite entre um exemplo didático preciso e uma generalização injustificada.

## Apêndice C. BBPE didático: codificação, decodificação e verificações

### C.1. O que a implementação abrange

O breve exemplo abaixo isola o treinamento BPE: dividir o texto em blocos, contar pares adjacentes e aplicar as fusões escolhidas em sequência. A função `train_bbpe` retorna as regras que um codificador usará posteriormente. Esse fragmento exige apenas a biblioteca `regex`.

Ao contrário do módulo padrão `re` do Python, `regex` compreende as propriedades Unicode `\p{L}` e `\p{N}` usadas no padrão.

A expressão regular é mantida deliberadamente visível como um objeto separado. Suas alternativas tratam de contrações em inglês, sequências de letras com um caractere inicial opcional, grupos de um a três dígitos, pontuação e sequências de espaços em branco. É um **padrão didático semelhante ao cl100k**, não uma afirmação de compatibilidade com um tokenizador de produção. O `o200k_base` real tem alternativas mais elaboradas envolvendo maiúsculas, minúsculas e categorias Unicode.

### C.2. Da regra de treinamento ao Python

`train_bbpe` conta pares e seleciona o mais frequente. Em caso de empate, vence o primeiro par encontrado — uma regra específica de desempate que afeta o treinamento posterior. `encode` deixa de consultar frequências do corpus. Ele seleciona o par disponível com o menor rank aprendido e repete até que nenhuma fusão permitida reste.

As contagens de pares podem incluir adjacências sobrepostas. Em `aaa`, `aa` ocorre em duas posições vizinhas, mas uma passagem de fusão pode substituir apenas uma ocorrência sem sobreposição. O código explicita as duas operações: `zip` conta pares vizinhos, enquanto uma passagem de substituição da esquerda para a direita avança dois elementos após uma correspondência.

O vocabulário inicial contém todos os 256 bytes. Cada fusão executada acrescenta um novo ID, portanto $M$ fusões concluídas produzem $256+M$ IDs nesta implementação, que não tem tokens especiais. Se não restarem pares adjacentes, o treinamento para antes de atingir o orçamento solicitado. Uma sequência vazia de treinamento deixa apenas o alfabeto de bytes.

O treinador ingênuo percorre o corpus a cada etapa, produzindo um limite superior de tempo de $O(MN)$ para $M$ fusões e $N$ bytes iniciais. Treinadores de produção mantêm índices de pares e atualizam as regiões afetadas. O notebook existente do curso também demonstra uma otimização que armazena cada bloco distinto uma vez junto com sua frequência. Essas otimizações devem preservar a semântica pretendida de desempate, além das contagens.


```python
import regex as re
from collections import Counter

PAT = re.compile(
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)

def get_stats(ids):
    counts = Counter()
    for chunk in ids:
        for pair in zip(chunk[:-1], chunk[1:]):
            counts[pair] += 1
    return counts

def merge(ids, pair, new_id):
    out = []
    for chunk in ids:
        new_chunk, i = [], 0
        while i < len(chunk):
            if i < len(chunk) - 1 and (chunk[i], chunk[i + 1]) == pair:
                new_chunk.append(new_id)
                i += 2
            else:
                new_chunk.append(chunk[i])
                i += 1
        out.append(new_chunk)
    return out

def train_bbpe(text, num_merges=1000):
    if type(num_merges) is not int or num_merges < 0:
        raise ValueError("num_merges must be a non-negative integer")
    chunks = re.findall(PAT, text)
    ids = [list(chunk.encode("utf-8")) for chunk in chunks]
    merges = {}
    for i in range(num_merges):
        stats = get_stats(ids)
        if not stats:
            break
        pair = max(stats, key=stats.get)
        ids = merge(ids, pair, 256 + i)
        merges[pair] = 256 + i
    return merges
```

### C.3. O que as verificações de ida e volta estabelecem

O exemplo de seis fusões no capítulo principal fornece as frequências `7, 6, 5, 5, 4, 4` e os comprimentos de sequência `86, 80, 75, 70, 66, 62`. Esses números conectam o acompanhamento manual às operações realizadas por `get_stats` e `merge`.

Para um codificador e um decodificador, a preservação na ida e volta diz respeito a todo o texto original — incluindo uma sequência vazia, cirílico, texto latino, emoji, marcas combinantes e espaços em branco. Um substituto não pareado está fora do nosso contrato de UTF-8 válido. Um ID indefinido ou uma sequência UTF-8 incompleta sob decodificação estrita também deve gerar um erro, em vez de corromper silenciosamente os dados.

Durante a decodificação incremental, o byte `D0` ainda não especifica um caractere completo: o decodificador só pode emitir `П` depois que `9F` chega. Ele precisa manter a sequência incompleta de bytes entre fragmentos. Decodificar cada token independentemente e substituir erros por `�` não resolve o mesmo problema.

## Apêndice D. Reprodução e interpretação de uma comparação de tokenizadores

### D.1. Definir o objeto antes de medi-lo

O experimento com corpus usa **Parallel Universal Dependencies, UD 2.15**. O texto é extraído literalmente dos campos `# text`, sem normalização Unicode; a ordem e o alinhamento dos segmentos são preservados. Os arquivos unem os segmentos com LF e incluem um LF final. A divisão é determinada pelo ID do documento de origem: convertem-se os oito primeiros dígitos hexadecimais do hash SHA-256 de sua representação ASCII em um inteiro; resto zero na divisão por cinco atribui o documento à avaliação, e qualquer outro resto o atribui ao treinamento. As duas línguas usam a mesma partição de documentos. [\[6\]](https://github.com/UniversalDependencies/UD_Russian-PUD/tree/7284f9241af8755cbecdc6f6ce3eaf338f0503c4)

| Arquivo | Segmentos | Documentos | Bytes |
|---|---:|---:|---:|
| Treinamento RU | 833 | 331 | 180.112 |
| Avaliação RU | 167 | 66 | 33.654 |
| Treinamento EN — para o experimento simétrico | 833 | 331 | 93.253 |
| Avaliação EN | 167 | 66 | 18.168 |

A maioria dos textos originais do PUD foi escrita em inglês. Os temas do corpus e a origem traduzida de parte do material limitam a generalização para línguas inteiras.

Essa é uma divisão didática para tokenização. Na origem, o PUD classifica o material como conjunto de teste para análise sintática; o experimento não estabelece um novo benchmark padrão dessa tarefa. “Segmento” também é mais preciso que “frase”: uma unidade alinhada pode conter mais de uma frase gramatical.

A fonte russa está fixada na revisão `7284f9241af8755cbecdc6f6ce3eaf338f0503c4`, e a inglesa em `6e328e8195c04a297c1e375d21fe663be1ce6178`. O corpus é distribuído sob CC BY-SA 3.0, com atribuição às pessoas colaboradoras do PUD, às equipes de tradução do DFKI, ao Google e à comunidade Universal Dependencies. Os materiais do curso preservam o manifesto completo, as licenças e os avisos originais.

O tokenizador didático fixo é a versão `bbpe-course-1`: 256 bytes básicos, 4.096 fusões e 4.352 IDs. O SHA-256 de `bbpe_ru_4096.json` é `333abcfd91dcb03d6270e44ec171a36f856eeed4fdf0d5f1f099819822fa34cd`. Esse é o artefato que produz `[943,370,301]` para `Привет`. Outro treinador ou regra de desempate não precisa reproduzir esses identificadores.

### D.2. Razões arredondadas precisam de contagens brutas

O capítulo principal apresenta `bytes/token`. Preservar os denominadores facilita a verificação dos resultados. A tabela a seguir fornece as contagens de tokens quando cada **arquivo inteiro**, incluindo quebras de linha, é codificado:

| Fusões | Treinamento RU | Avaliação RU | Avaliação EN |
|---:|---:|---:|---:|
| 0 | 180.112 | 33.654 | 18.168 |
| 64 | 80.545 | 14.994 | 18.005 |
| 256 | 55.751 | 10.474 | 17.963 |
| 1.024 | 39.754 | 7.719 | 17.346 |
| 4.096 | 27.560 | 6.073 | 13.793 |

Por exemplo, $33\,654/6\,073\approx5.542$ bytes por token. Esse é o total de bytes dividido pelo total de tokens, não uma média aritmética das razões por frase. Essas regras de agregação atribuem pesos diferentes a exemplos curtos e longos e geralmente não coincidem.

As duas sequências de controle abaixo não fazem parte da avaliação alinhada e não podem substituí-la. Elas facilitam a observação do efeito sobre uma entrada específica:

| Fusões | `Внимание — это всё, что вам нужно.` | `Attention is all you need.` |
|---:|---:|---:|
| 0 | 61 | 26 |
| 64 | 35 | 26 |
| 256 | 19 | 26 |
| 1.024 | 15 | 26 |
| 4.096 | 13 | 22 |

Codificar os 167 exemplos alinhados **separadamente, sem acrescentar LF**, produz 6.079 tokens RU e 13.789 tokens EN. Esses totais diferem das colunas de arquivos inteiros. Um separador pode afetar a pré-tokenização e as fusões perto do limite de um fragmento; portanto, subtrair uma quantidade de caracteres de quebra de linha de uma contagem de tokens não a converte no outro protocolo de medição.

Fusões posteriores nesse experimento produzem uma economia menor por regra adicionada. Essa afirmação deve ser avaliada em relação ao **número** de fusões, não às distâncias visuais entre pontos em um eixo logarítmico escolhido arbitrariamente. Uma curva de aparência convincente não elimina a necessidade de definir a inclinação comparada.

### D.3. Quatro sequências são quatro observações, não quatro classificações

Para a **fertilidade**, defina uma palavra como uma correspondência de `\p{L}+|\p{N}+`: uma sequência contínua de letras ou dígitos. Isso é reproduzível, mas não é uma análise linguística de programas, fórmulas ou datas. Com o vocabulário de 4.096 fusões, os exemplos fornecem:

| Exemplo | Tokens | Sequências de letras/dígitos | Tokens por palavra | Bytes por token |
|---|---:|---:|---:|---:|
| Prosa em russo | 16 | 7 | 2,29 | 6,94 |
| Prosa em inglês | 44 | 8 | 5,50 | 1,18 |
| Python | 63 | 13 | 4,85 | 1,08 |
| Números e datas | 29 | 6 | 4,83 | 1,03 |

As sequências exatas aparecem a seguir. No exemplo Python, `\n` denota uma quebra de linha real, não uma barra invertida e uma letra literais.

```text
Языковые модели предсказывают следующий токен по контексту.
Language models predict the next token from context.
def encode(text):\n    return [merges.get(p, p) for p in pairs(text)]
1234 + 5678 = 6912; 2026-07-04
```

A sequência em inglês tem a maior fertilidade entre essas quatro observações. Isso é compatível com um vocabulário treinado em prosa russa, mas um único exemplo por categoria não consegue separar a língua do comprimento, da escolha lexical, da pontuação ou do conteúdo. Uma comparação entre domínios exige conjuntos de exemplos e uma visão de sua variabilidade.

Espaços em branco também fazem parte do experimento. `one two` contém sete bytes e seis tokens; `one  two` contém oito bytes e sete tokens. Suas razões de bytes por token são 1,1667 e 1,1429. “As mesmas palavras” não significa “a mesma entrada”. Da mesma forma, a **retenção em um único token** — a proporção de palavras selecionadas representadas por um token — exige decidir se uma palavra é codificada isoladamente, com um espaço inicial ou dentro de uma frase real.

Para um exemplo hipotético de agregação, suponha que um trecho curto tenha uma palavra representada por quatro tokens, enquanto um trecho mais longo tenha dez palavras representadas por dez tokens. A média dos dois valores de fertilidade é $(4+1)/2=2.5$. A razão dos totais é $(4+10)/(1+10)=14/11\approx1.273$. A primeira dá peso igual aos trechos; a segunda mede tokens por palavra contada em todo o conjunto. Nenhuma deve ser substituída silenciosamente pela outra.

**Caracteres por token** pode fornecer outra perspectiva, usando pontos de código como unidade de contagem de caracteres. Um relatório deve declarar essa escolha: contar agrupamentos de grafemas produziria outra grandeza. Isso complementa a medida em bytes sem se tornar uma medida de conteúdo semântico.

### D.4. Transformar uma observação em comparação controlada

Para perguntar sobre documentos novos, compare dados de treinamento e avaliação dentro de uma língua. Para perguntar sobre conteúdo equivalente, use textos alinhados. Para investigar o efeito da língua de treinamento, execute o experimento simétrico: treine outro tokenizador em inglês com um orçamento comparável e repita as verificações. O arquivo de treinamento EN é preservado exatamente para esse fim. Cada desenho controla uma parte diferente da explicação.

No uso multilíngue, diferenças na contagem de tokens podem afetar o custo e a quantidade de conteúdo que cabe. Mas bytes UTF-8 não são unidades de significado, e a fertilidade depende de como as palavras são contadas. Pesquisas sobre disparidades de tokenização entre línguas examinam consequências reais dessas diferenças; conclusões sobre um sistema específico ainda exigem os artefatos e dados desse sistema. [\[16\]](https://arxiv.org/abs/2305.15425)

Com uma tarifa fixa, três vezes mais tokens de entrada faturáveis significam três vezes o **custo de entrada**. Isso não estabelece a razão entre custos completos das solicitações: saídas, cache, ferramentas e entradas multimodais podem ser contabilizados separadamente. A latência também depende da implementação e da etapa de processamento, não apenas de uma medida de comprimento.

Para um serviço fechado, use seu método oficial de contagem e preserve a solicitação completa: modelo, mensagens, ferramentas e anexos. Para um modelo local, registre também a versão do tokenizador, a normalização, a política de tokens especiais e o modelo de formatação de chat. O resultado útil não é um rótulo que diga “melhor vocabulário”, mas uma resposta a uma pergunta específica sob condições declaradas.

Os dados, o tokenizador fixo e as métricas de referência estão disponíveis nos [materiais do Módulo 2](https://github.com/VladGKulikov/VladGKulikov.github.io/tree/main/public/downloads/modern-llms/modules/module-02/data). Os [notebooks do módulo](/courses/modern-llms/module-02/notebooks/) contêm o experimento completo de treinamento do vocabulário. Os valores deste capítulo pertencem àquela configuração fixa, não a um download arbitrário e recente de um corpus ou a outra versão de biblioteca.

## Apêndice E. Leitura de um artefato real de tokenizador

### E.1. Três números escondidos em “tamanho do vocabulário”

A pergunta “qual é o tamanho do vocabulário?” pode se referir a três grandezas. Seja $I$ o conjunto de **IDs únicos definidos**, combinando identificadores comuns e especiais. Então $|I|$ conta quantos IDs distintos o artefato realmente define.

O valor $R=\max(I)+1$ descreve o intervalo de índices que começa em zero. Se houver lacunas, $R>|I|$. Por fim, $V$ é a quantidade de linhas alocadas pela tabela de entrada do modelo e, na configuração usual, a quantidade de pontuações de saída. Em geral, é isso que o `vocab_size` da configuração de um modelo especifica. A indexação direta sem remapeamento separado exige $V\ge R$.

| Artefato | IDs comuns | IDs únicos adicionais | $\vert I\vert $ | $R$ | $V$ do modelo |
|---|---:|---:|---:|---:|---:|
| `o200k_base` | 199.998 | 2 | 200.000 | 200.019 | Não determinado pelo tokenizador |
| `o200k_harmony` / gpt-oss-120b | 199.998 | 1.090 | 201.088 | 201.088 | 201.088 |
| `Qwen/Qwen3-8B` | 151.643 | 26 | 151.669 | 151.669 | 151.936 |

No `o200k_base`, os IDs especiais são 199999 e 200018. Junto com os IDs comuns de 0 a 199997, eles deixam 19 valores não usados dentro do intervalo. `tiktoken.n_vocab` retorna $R$, não a cardinalidade de $I$. Por outro lado, o Qwen3-8B aloca 267 linhas a mais do que seus IDs definidos exigem. Essas linhas não podem ser automaticamente chamadas de novos tokens decodificáveis nem receber uma finalidade específica. A implementação precisa determinar se as posições correspondentes de saída são permitidas. [\[7\]](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py) [\[17\]](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/vocab_snapshot_2026-10-11.json)

### E.2. Harmony: mais nomes que identificadores

No código-fonte fixado do tiktoken, `o200k_harmony` herda os tokens comuns e a expressão regular de `o200k_base` e depois amplia o mapeamento de tokens especiais. O arquivo `.tiktoken` para unidades comuns armazena pares `base64(token_bytes) rank`. Nessa implementação, um rank serve tanto como ID do token comum quanto como sua prioridade de fusão.

Existem 199.998 IDs comuns. Há 1.091 **nomes** de tokens especiais, mas apenas 1.090 **IDs** especiais únicos. Não se trata de arredondamento: `<|endofprompt|>` e `<|reserved_200018|>` são nomes alternativos para o ID 200018. Portanto:

$$
|I|=199\,998+1\,090=201\,088.
$$

Dez nomes especiais não têm a forma `reserved`; os outros 1.081 têm a forma `<|reserved_N|>`. Um rótulo reservado não estabelece que sua linha já tenha sido treinada para uma função útil. Estamos inspecionando a estrutura do artefato, não inferindo detalhes de treinamento não divulgados a partir dos nomes.

As contagens exatas referem-se à revisão `4e71bbe0c078468e00fefbf94b39849389f346e5` do tiktoken. Essa precisão é mais útil que “aproximadamente 200.000 tokens” ao verificar o tamanho de um array, um ID permitido ou sua relação com a configuração do modelo. [\[7\]](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py)

### E.3. A grafia literal de um marcador de controle

A política da API determina o que acontece quando um texto se parece com um token especial registrado. No tiktoken, a chamada comum `encode()` rejeita essa sequência por padrão, a menos que seja explicitamente permitida. `encode_ordinary()` a preserva como texto comum. Passar o marcador em `allowed_special` autoriza sua interpretação especial.


```python
import tiktoken

enc = tiktoken.get_encoding("o200k_harmony")
text = "<|start|>"

ordinary = enc.encode_ordinary(text)
assert enc.decode(ordinary) == text

special = enc.encode(text, allowed_special={"<|start|>"})
assert special == [200006]  # For the pinned revision.

same_as_ordinary = enc.encode(text, disallowed_special=())
assert same_as_ordinary == ordinary
```

A última chamada desativa a verificação de sequências proibidas, mantendo o `allowed_special` **vazio por padrão**; por isso, usa unidades comuns. Se um token especial tiver sido permitido separadamente, apenas desativar a proibição não desfaz essa permissão. O comportamento depende da combinação de argumentos, detalhe que vale explicitar em uma explicação da API. [\[7\]](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py)

Esse trecho usa uma biblioteca separada e não faz parte do programa de teste independente do Apêndice C. Ele ilustra uma interface de produção; os IDs exatos devem ser conferidos no artefato fixado. Nem `o200k_harmony` nem a suposição de que toda sequência visível de papel seja um ID especial devem ser transferidos automaticamente a outro modelo.

### E.4. Quais arquivos respondem a quais perguntas?

Em artefatos do Hugging Face, inspecione separadamente `model.vocab`, `model.merges`, `pre_tokenizer` e `added_tokens` em `tokenizer.json`. `normalizer` descreve as transformações da entrada, `decoder` descreve a reconstrução, e outras etapas de processamento podem inserir tokens. `tokenizer_config.json` frequentemente contém o `chat_template` usado para serializar papéis e mensagens. São camadas diferentes: o modelo de formatação usa o tokenizador, mas não é o algoritmo BPE.

Em seguida, leia a **própria configuração do modelo**, em vez de tentar inferi-la inteiramente a partir do arquivo do tokenizador. Os valores a seguir vêm do registro fixado do curso de **11 de outubro de 2026**. A tabela compara apenas dimensões alocadas dos modelos — não qualidade, atualidade ou número de palavras em uma língua natural. [\[17\]](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/vocab_snapshot_2026-10-11.json)

| Configuração publicada | Campo lido | Valor |
|---|---|---:|
| `openai/gpt-oss-120b` | `vocab_size` | 201.088 |
| `deepseek-ai/DeepSeek-V4-Flash` | `vocab_size` | 129.280 |
| `Qwen/Qwen3-8B` | `vocab_size` | 151.936 |
| `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | `params.json: vocab_size` | 131.072 |
| `moonshotai/Kimi-K3` | `text_config.vocab_size` | 163.840 |
| `zai-org/GLM-5` | `vocab_size` | 154.880 |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | `vocab_size` | 131.072 |

O registro preserva revisões, URLs, hashes SHA-256 e cópias das fontes consultadas. As configurações de gpt-oss-120b, Qwen3-8B, DeepSeek-V4-Flash e Kimi-K3 têm o compartilhamento de pesos de entrada/saída desativado. Um **valor padrão de classe** de configuração é outro tipo de evidência: no código-fonte fixado, `Gemma3TextConfig` tem por padrão pesos compartilhados e dimensão de vocabulário 262208, enquanto `Llama4TextConfig` tem 202048. Um padrão de classe não é a configuração de todo checkpoint de sua família. [\[18\]](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/llama4/configuration_llama4.py)

É por isso que o exemplo histórico de memória do Llama-3.1-8B é mantido separado. Ele demonstra a aritmética para os valores declarados de $V$ e $d$, em vez de representar um artefato recém-obtido. No registro original, alguns arquivos de Llama, Gemma e Command A exigiam autorização e foram excluídos da tabela de leituras confirmadas.

### E.5. O que muda por trás de uma API fechada?

Para serviços como Claude ou Gemini, um vocabulário local pode não estar disponível. A resposta prática vem então do método oficial de contagem de tokens aplicado à solicitação específica. A documentação do Claude observa que uma estimativa preliminar pode diferir do uso real; o Gemini também faz a contagem depender do modelo selecionado e do conteúdo da entrada. Uma relação entre o Gemini e a família aberta Gemma não prova que a tokenização seja idêntica. [\[19\]](https://platform.claude.com/docs/en/build-with-claude/token-counting)

Um relatório reproduzível registra mais que o número retornado: modelo, data da chamada, versão da interface, mensagens, definições de ferramentas e partes multimodais também importam. Esse é o mesmo princípio do experimento local de BBPE. Uma medição se torna significativa quando o objeto e as condições que a produziram são preservados.

## Fontes e conexões com o curso

O experimento com corpus está fixado no PUD 2.15, e as configurações comparativas pertencem ao registro de 11 de outubro de 2026. Os valores descrevem esses artefatos, não os lançamentos mais recentes. Os pequenos cálculos e verificações do capítulo são reproduzíveis com seu programa incorporado.

**\[1\] Unicode Consortium — Segmentação de texto Unicode (UAX \#29)**  
[Unicode UAX \#29](https://www.unicode.org/reports/tr29/)  
Pontos de código, agrupamentos de grafemas e limites textuais. Os exemplos de bytes do capítulo são calculados diretamente usando UTF-8.

**\[2\] Gage (1994); Sennrich, Haddow e Birch (2016) — Byte Pair Encoding e unidades de subpalavras**  
[Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)  
Origens do BPE e das representações de subpalavras na tradução. O exemplo russo de seis etapas usa o algoritmo didático definido explicitamente.

**\[3\] Press e Wolf — Using the Output Embedding to Improve Language Models**  
[arXiv:1608.05859](https://arxiv.org/abs/1608.05859)  
Compartilhamento de pesos de entrada e saída. As matrizes numéricas deste capítulo são exemplos didáticos independentes.

**\[4\] OpenAI — configuração do gpt-oss-120b**  
[config.json, revisão b5c939d](https://huggingface.co/openai/gpt-oss-120b/blob/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json) · [Fonte preservada](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/sources_2026-10-11/configs__gpt-oss-120b.txt)  
Dimensão do vocabulário 201088, largura oculta 2880 e pesos de entrada/saída independentes. A revisão está fixada no registro do curso.

**\[5\] Meta — definições da arquitetura Llama 3.1**  
[llama-models oficial: sku_list.py](https://github.com/meta-llama/llama-models/blob/main/models/sku_list.py)  
Exemplo histórico do Llama-3.1-8B: largura 4096 e dimensão de vocabulário 128256. É mantido separado dos artefatos lidos no registro de 11 de outubro de 2026.

**\[6\] Universal Dependencies — Parallel Universal Dependencies, UD 2.15**  
[RU, revisão fixada](https://github.com/UniversalDependencies/UD_Russian-PUD/tree/7284f9241af8755cbecdc6f6ce3eaf338f0503c4) · [EN, revisão fixada](https://github.com/UniversalDependencies/UD_English-PUD/tree/6e328e8195c04a297c1e375d21fe663be1ce6178) · [corpus_manifest.json](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/corpus_manifest.json) · [reference_metrics.json](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/reference_metrics.json)  
Textos de origem e resultados preservados do experimento didático. Colaboradores do PUD, equipes de tradução do DFKI, Google e comunidade Universal Dependencies; CC BY-SA 3.0.

**\[7\] OpenAI — tiktoken, revisão 4e71bbe0c078468e00fefbf94b39849389f346e5**  
[Construtores de codificação](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken_ext/openai_public.py) · [API de codificação e n_vocab](https://github.com/openai/tiktoken/blob/4e71bbe0c078468e00fefbf94b39849389f346e5/tiktoken/core.py)  
Ranks, expressões regulares, nomes e IDs especiais, políticas de encode e semântica de n_vocab. As contagens exatas se referem a essa revisão.

**\[8\] OpenAI — formato de resposta Harmony**  
[Guia oficial do formato](https://developers.openai.com/cookbook/articles/openai-harmony) · [openai/harmony](https://github.com/openai/harmony)  
Estrutura de conversas e chamadas de ferramentas; nem todo componente visível do cabeçalho é um token especial.

**\[9\] Dosovitskiy et al. — An Image is Worth 16x16 Words**  
[arXiv:2010.11929](https://arxiv.org/abs/2010.11929)  
Imagens representadas como sequências de patches. A imagem de 896 × 896 com patches de 14 × 14 é um cálculo hipotético, não uma configuração atribuída ao artigo.

**\[10\] Défossez et al. — High Fidelity Neural Audio Compression (EnCodec)**  
[arXiv:2210.13438](https://arxiv.org/abs/2210.13438) · [SoundStream](https://arxiv.org/abs/2107.03312)  
Codecs neurais de áudio e quantização vetorial residual. O cálculo 50 × 8 ilustra parâmetros assumidos explicitamente.

**\[11\] Kudo e Richardson — SentencePiece**  
[arXiv:1808.06226](https://arxiv.org/abs/1808.06226) · [Implementação oficial](https://github.com/google/sentencepiece)  
Aprendizado de tokenizadores a partir de sequências brutas, BPE e Unigram e representação de espaços em branco.

**\[12\] SentencePiece — normalização e opções do modelo**  
[Documentação de normalização](https://google.github.io/sentencepiece/doc/normalization/) · [Opções](https://google.github.io/sentencepiece/doc/options/)  
Normalização nmt_nfkc, tratamento de espaços em branco e reversibilidade dependente da configuração.

**\[13\] Modelos de linguagem no nível de bytes — MEGABYTE, MambaByte, BLT**  
[MEGABYTE](https://arxiv.org/abs/2305.07185) · [MambaByte](https://arxiv.org/abs/2401.13660) · [Byte Latent Transformer](https://arxiv.org/abs/2412.09871)  
Formas diferentes de eliminar um vocabulário fixo de subpalavras aprendido; isso não elimina os bytes nem as estruturas intermediárias de patches.

**\[14\] Levy e Goldberg — Neural Word Embedding as Implicit Matrix Factorization**  
[NeurIPS 2014](https://papers.neurips.cc/paper_files/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) · [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/)  
Conexão entre SGNS e PMI deslocada sob os pressupostos declarados; GloVe usa outro objetivo.

**\[15\] NumPy — ufunc.at e indexação avançada**  
[numpy.ufunc.at](https://numpy.org/doc/2.4/reference/generated/numpy.ufunc.at.html) · [Semântica de indexação](https://numpy.org/doc/stable/user/basics.indexing.html)  
Acumulação em índices repetidos.

**\[16\] Petrov et al. — Language Model Tokenizers Introduce Unfairness Between Languages**  
[arXiv:2305.15425](https://arxiv.org/abs/2305.15425)  
Consequências das disparidades de tokenização entre línguas. Os resultados PUD deste capítulo referem-se apenas ao seu próprio experimento fixo.

**\[17\] Modern LLMs — registro de artefatos de vocabulário, 11 de outubro de 2026**  
[vocab_snapshot_2026-10-11.json](https://github.com/VladGKulikov/VladGKulikov.github.io/blob/main/public/downloads/modern-llms/modules/module-02/data/vocab_snapshot_2026-10-11.json) · [Fontes primárias preservadas](https://github.com/VladGKulikov/VladGKulikov.github.io/tree/main/public/downloads/modern-llms/modules/module-02/data/sources_2026-10-11) · [Configuração fixada do Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json)  
Revisões, campos, hashes, arquivos preservados e registros explícitos de artefatos indisponíveis. Não é um levantamento dos lançamentos mais recentes.

**\[18\] Hugging Face Transformers — classes de configuração, fonte fixada**  
[Llama4TextConfig](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/llama4/configuration_llama4.py) · [Gemma3TextConfig](https://github.com/huggingface/transformers/blob/536ecc007387a50e77603bb5d92100e9b07514cc/src/transformers/models/gemma3/configuration_gemma3.py)  
Valores padrão de classes, não valores obrigatórios para todo checkpoint.

**\[19\] Anthropic e Google — interfaces oficiais de contagem de tokens**  
[Contagem de tokens do Claude](https://platform.claude.com/docs/en/build-with-claude/token-counting) · [Contagem de tokens do Gemini](https://ai.google.dev/gemini-api/docs/tokens) · [Referência countTokens do Gemini](https://ai.google.dev/api/tokens)  
Contagem de uma solicitação estruturada específica; consulte a documentação do serviço para os tipos de entrada disponíveis e o comportamento da estimativa.

Conexões com o curso: [M1 — modelo e sistema](/courses/modern-llms/module-01/) · [M3 — o Transformer básico](/courses/modern-llms/module-03/) · [M4 — posição](/courses/modern-llms/module-04/) · [M13 — SFT e formatação de chat](/courses/modern-llms/module-14/) · [M16 — multimodalidade](/courses/modern-llms/module-16/).
