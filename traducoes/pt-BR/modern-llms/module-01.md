# Módulo 1. O panorama atual dos LLMs

Do modelo de linguagem ao sistema em funcionamento

Geralmente encontramos um modelo de linguagem quando ele começa a responder. Uma explicação aparece na tela, ou um trecho de código, uma tradução, uma solução. A interface faz a troca parecer simples. Quase tudo que a tornou possível permanece fora de vista: o treinamento em grandes conjuntos de dados, os cálculos dentro da rede, a escolha de cada continuação, a preparação da entrada e, às vezes, um programa inteiro coordenando buscas e ferramentas.

Ao longo deste curso, vamos revelar gradualmente essas partes ocultas. Acompanharemos como o texto se transforma em números, como esses números se transformam em uma distribuição de probabilidade, como o treinamento modifica um modelo e por que os mesmos pesos podem produzir resultados diferentes em condições distintas. Vamos ler equações, escrever código e construir um pequeno modelo próprio. Antes de examinar cada mecanismo, porém, precisamos ter uma visão do conjunto: quais questões dizem respeito à rede neural em si, quais dizem respeito ao seu treinamento e quais dizem respeito ao sistema que a coloca em funcionamento.

Vamos começar com uma tarefa que não exige conhecimento prévio de Transformers. Ao examiná-la, chegaremos a quase todos os temas centrais do curso.

**Como ler este capítulo.** O texto principal desenvolve uma linha de raciocínio contínua, apresentando cada conceito quando ele se torna necessário. As estimativas de recursos, um exemplo detalhado com um modelo aberto e as configurações do MiniLLM aparecem nos apêndices técnicos. Eles ampliam a discussão, mas não precisam ser lidos para compreender a próxima seção do capítulo principal.

Para começar, basta compreender uma rede neural, em termos gerais, como uma função treinável. Os cálculos nos apêndices pressupõem conhecimentos de álgebra e probabilidade condicional. Não é necessário conhecer o funcionamento interno de um Transformer.

## 1. Uma resposta, vários problemas a resolver

Suponha que estejamos construindo um assistente para os documentos internos de uma organização. Uma pessoa pergunta: “Por quantos dias devemos manter um registro de experimento após o encerramento do experimento?” O assistente precisa encontrar a regra aplicável, responder à pergunta e identificar o documento que fundamenta sua resposta.

Para começar, vamos manter apenas dois documentos na coleção. São exemplos fictícios, não exigências reais de retenção de dados.

**Documento A · Registros de experimentos**

Um registro de experimento deve ser mantido por 30 dias após o encerramento do experimento.

**Documento B · Exportações temporárias**

Uma exportação temporária deve ser excluída 7 dias após sua criação.

A resposta parece óbvia: “30 dias, de acordo com o Documento A.” Mas o que, exatamente, acabamos de considerar correto?

Primeiro, o assistente precisou distinguir um registro de experimento de uma exportação temporária. Os dois documentos tratam de dados armazenados e contêm um número de dias. Encontrar algumas palavras conhecidas não bastaria: é preciso relacionar o objeto da pergunta ao objeto ao qual a regra se aplica. O evento que inicia a contagem também importa. O encerramento de um experimento e a criação de um arquivo não são o mesmo evento. Por fim, a referência citada precisa sustentar a afirmação. “30 dias, de acordo com o Documento B” contém o número correto, mas a evidência errada.

Há ainda um requisito anterior: o assistente precisa ter acesso aos documentos. Se o programa não recuperou o Documento A ou nunca o forneceu ao modelo, uma instrução para “responder com base na fonte” não pode fornecer a fonte ausente. O modelo pode se recusar a responder, pedir mais informações ou produzir uma continuação plausível. Nenhuma dessas opções equivale a extrair uma regra de um documento que ele não consegue ver.

Mesmo esse pequeno exemplo contém várias formas distintas de falhar. O material relevante pode não ser encontrado. Pode ser encontrado, mas interpretado incorretamente. A regra pode ser lida corretamente, mas aplicada nas condições erradas. A resposta pode estar certa enquanto sua referência está errada. Para quem observa de fora, tudo isso pode parecer a mesma coisa: uma resposta ruim do assistente. No entanto, cada caso exige uma correção diferente.

Chegamos à nossa primeira distinção, que voltará ao longo do curso: **um modelo de linguagem não é a mesma coisa que o programa que o utiliza**. A rede neural realiza um cálculo específico. O programa decide o que fornecer como entrada, como organizar uma sequência de chamadas e o que conta como sucesso. Melhorar o sistema exige compreender ambos, sem atribuir a um deles o trabalho feito pelo outro.

Por enquanto, deixemos de lado a recuperação e a verificação de fontes. Suponha que a pergunta e os dois trechos já tenham chegado à rede neural. O que acontece em seguida?

## 2. O que um modelo de linguagem prevê

O texto de entrada é primeiro convertido em uma sequência de **tokens**. Um token pode ser uma palavra, parte de uma palavra, um sinal de pontuação ou outra unidade definida pelo tokenizador. Cada token recebe um identificador inteiro. O que chega ao modelo já não é uma sequência de caracteres no sentido humano comum, mas uma sequência de identificadores numéricos. O Módulo 2 explicará como essas unidades são escolhidas e por que o mesmo texto pode ter quantidades diferentes de tokens em modelos distintos.

Nosso objeto principal será o modelo de linguagem autorregressivo. A cada etapa, ele estima as probabilidades do próximo token dadas as informações anteriores disponíveis. “Autorregressivo” refere-se a essa ordem de construção: a sequência já formada fornece a condição para sua própria continuação.

Representemos o próximo token por $x_{t}$ e todos os tokens anteriores por $x_{<t}$. O cálculo central assume então uma forma notavelmente compacta:

$$
p_\theta(x_t\mid x_{<t})
$$

O subscrito $θ$ representa os parâmetros do modelo: os valores numéricos obtidos durante o treinamento. Leia a expressão como “a probabilidade do token $x_{t}$, dados o texto anterior e os parâmetros do modelo”. Essa sequência anterior pode incluir uma instrução, documentos, a pergunta da pessoa usuária e a parte da resposta gerada até então.

Imagine que o assistente tenha começado: “O registro do experimento deve ser mantido por...” O modelo atribui pontuações às possíveis continuações. Calcular uma distribuição, porém, não acrescenta nada à resposta por si só. Um **algoritmo de decodificação** escolhe o próximo token. Ele pode selecionar a opção mais provável ou fazer uma amostragem segundo uma regra especificada. O token escolhido é acrescentado à sequência e o cálculo se repete. A geração termina quando aparece o sinal de encerramento designado ou quando se atinge um limite imposto pelo programa.

1. **Sequência disponível**

   Instruções, pergunta, dados e resposta produzida até então

2. **Passagem direta pelo modelo**

   Estimativas de probabilidade para o próximo token

3. **Escolha de uma continuação**

   A regra de decodificação seleciona um token

4. **Próxima etapa**

   Acrescenta-se o token e repete-se o ciclo

O uso de um modelo treinado é chamado de **inferência**. Na inferência comum, os parâmetros $θ$ permanecem fixos. A sequência de entrada muda e, com ela, mudam as representações internas e a distribuição do próximo token. Assim, o mesmo modelo pode dar respostas diferentes a perguntas diferentes. Com uma regra de decodificação baseada em amostragem, ele também pode produzir respostas diferentes para a mesma entrada.

Essa descrição revela o que várias tarefas aparentemente distintas têm em comum. Tradução, respostas a perguntas sobre documentos, preenchimento de código e resolução de problemas podem ser formulados como a produção de um texto adequado sob determinada condição. O que elas compartilham é a forma do cálculo, não uma promessa de desempenho igualmente bom em todas as tarefas. O sucesso depende do que o modelo aprendeu e de a entrada ajudá-lo a aplicar essas capacidades.

A concisão da equação tampouco significa que o cálculo subjacente seja simples. Prever continuações de textos complexos pode exigir representações em camadas, dependências de longo alcance e transformações significativas de informações. “Prever o próximo token” descreve a saída e a tarefa de treinamento; por si só, essa descrição não demonstra que o algoritmo interno seja simples. A conclusão oposta seria igualmente equivocada: a capacidade de continuar um argumento não garante que ele esteja correto.

Acima de tudo, a probabilidade de um token não é a probabilidade de uma afirmação ser verdadeira. Um valor alto significa que o modelo atribui alta probabilidade àquela continuação naquele contexto. Sem justificativas adicionais, isso não constitui uma estimativa estatística de que uma regra de retenção seja válida, de que um artigo citado exista ou de que uma solução esteja correta. Essas conclusões exigem evidências e verificações próprias.

Estudaremos detalhadamente a abordagem autorregressiva. Ela não é a única disponível: o Módulo 12 apresenta outra maneira de construir texto, por meio da recuperação sucessiva de conteúdo mascarado. Por enquanto, identificamos nosso primeiro objeto bem definido: uma função que mapeia um contexto disponível para uma distribuição sobre continuações. A próxima pergunta é como essa função adquire um comportamento útil. [\[M20\]](/courses/modern-llms/module-20/)

## 3. Como os modelos aprendem a trabalhar com linguagem

Antes do treinamento, os parâmetros de uma rede neural ainda não definem um modelo de linguagem útil. Sua arquitetura especifica quais operações serão realizadas e como elas se conectam. Ela não fornece as regras do inglês ou do russo, a sintaxe de Python nem o conteúdo de um manual técnico. O treinamento precisa transformar regularidades dos dados em estruturas úteis nos parâmetros.

O **pré-treinamento** usa um grande corpus de textos. No cenário autorregressivo, o próprio texto fornece muitos exemplos de treinamento. O início de uma sequência serve como entrada; o próximo token, já conhecido a partir do corpus, serve como alvo. Um único trecho pode fornecer uma tarefa de previsão após seu primeiro token, outra após os dois primeiros, outra após os três primeiros e assim por diante. Nenhuma pessoa precisa rotular cada continuação separadamente. A supervisão vem da estrutura dos dados.

O modelo produz probabilidades, uma função de perda mede o quanto elas correspondem à continuação observada e um algoritmo de otimização ajusta os parâmetros. Atribuir probabilidade muito baixa ao próximo token efetivo gera uma penalidade maior. Repetido em muitos exemplos, esse processo busca melhorar a previsão em textos semelhantes aos dados de treinamento e, quando possível, transferir as regularidades aprendidas para casos novos. O Apêndice A apresenta o objetivo matemático; os Módulos 3 e 9 mostrarão como o cálculo funciona.

Conhecer o alvo durante o treinamento não é o mesmo que permitir que o modelo o veja ao fazer sua previsão. O programa de treinamento conhece os tokens corretos, mas um modelo autorregressivo não deve receber a resposta futura como parte do contexto a que tem acesso. Em um Transformer, uma máscara especial impõe essa restrição. Ainda assim, muitas posições de uma sequência de treinamento podem ser processadas em paralelo: ao contrário do que ocorre na geração, a entrada correta para cada posição já está disponível. Mais adiante, examinaremos como o acesso restrito ao futuro e o cálculo paralelo funcionam juntos.

O que um modelo pode obter desse processo? Prever bem um texto exige mais do que memorizar as frequências de palavras vizinhas. Uma continuação depende da gramática, do tema, do gênero, da notação, de fatos, da estrutura de um argumento e de afirmações feitas muitas frases antes. O treinamento cria pressão para formar representações que capturem essas dependências. Entretanto, não prescrevemos uma lista completa dessas representações nem recebemos uma garantia de que toda regularidade útil será descoberta.

Por isso, é útil pensar nos parâmetros treinados como uma representação distribuída de regularidades aprendidas, e não como uma coleção de documentos organizada em um índice. Um modelo pode memorizar sequências específicas — às vezes com grande precisão — e também generalizar para combinações que nunca encontrou. O equilíbrio depende dos dados, do procedimento de treinamento e da tarefa. Conseguir reproduzir um fato não significa que o modelo armazene um registro verificável dele, com fonte, data e condições de aplicação.

Considere novamente nosso assistente de documentos. O pré-treinamento pode lhe fornecer as habilidades linguísticas necessárias para distinguir “após a criação” de “após o encerramento”. A regra específica da organização, porém, pode nunca ter aparecido nos dados de treinamento. Ela pode até ter mudado ontem. Competência linguística e acesso à política atual resolvem problemas diferentes. Esperamos a primeira do modelo treinado; precisamos garantir o segundo pela maneira como o utilizamos.

O tamanho do modelo afeta o espaço de soluções possíveis, mas não determina o que será efetivamente aprendido. A quantidade, a composição e a qualidade dos dados também importam, assim como o orçamento de computação e o procedimento de otimização. O estudo Chinchilla apresentou um argumento particularmente claro para escolher conjuntamente o número de parâmetros e a quantidade de tokens de treinamento sob um orçamento de computação fixo, em vez de aumentar apenas os parâmetros. Suas relações empíricas pertencem a um contexto experimental específico; tratá-las como uma proporção eterna para qualquer treinamento seria perder o ponto central. [\[3\]](https://arxiv.org/abs/2203.15556)

A arquitetura, portanto, define uma maneira de calcular; o treinamento determina os parâmetros específicos desse sistema computacional. Mas prever bem um texto ainda não é o mesmo que ser um assistente útil.

## 4. Da previsão de texto ao comportamento útil

Um corpus de textos contém muitos tipos de continuação: explicações, diálogos, ficção, erros, argumentos, instruções e exemplos de comportamento que preferiríamos não reproduzir. Um modelo treinado para continuar esse corpus não tem obrigação de assumir o papel de um assistente cuidadoso. Diante de uma pergunta, ele pode continuar uma lista de perguntas, imitar a discussão ao redor ou produzir algo que pareça uma resposta sem atender à intenção da pessoa usuária.

Para tornar o comportamento desejado mais consistente, podemos usar o **ajuste fino supervisionado**, ou SFT, com instruções e respostas adequadas. Em vez de trechos arbitrários, os exemplos de treinamento demonstram como responder a solicitações específicas. O modelo aprende padrões de interação: seguir uma instrução, explicar uma ideia, transformar dados ou respeitar uma estrutura de saída solicitada. Isso também altera os parâmetros por meio de treinamento. Não se trata apenas de uma configuração aplicada a uma janela de conversa.

Para um assistente de documentos, exemplos de SFT podem mostrar como distinguir uma regra de uma exceção, citar uma fonte e reconhecer quando as evidências são insuficientes. Esses exemplos precisam demonstrar uma conexão real entre a resposta e o material fornecido. Se todos puderem ser imitados com uma frase confiante acompanhada do título plausível de um documento, o modelo poderá aprender esse padrão superficial em vez do comportamento pretendido.

Demonstrações não são a única fonte de supervisão. Comparar duas respostas e escolher a melhor costuma ser mais fácil do que escrever do zero uma resposta ideal para cada solicitação. O treinamento baseado em preferências usa esse tipo de retorno. Em um processo clássico de RLHF, primeiro se treina um modelo de recompensa para pontuar respostas; depois, usa-se aprendizado por reforço para atualizar o modelo de linguagem. O DPO segue outro caminho: otimiza o modelo diretamente com pares de preferência, sem uma etapa separada de otimização da política orientada por um modelo de recompensa treinado explicitamente. O Módulo 14 explorará por que essas distinções importam. [\[4\]](https://arxiv.org/abs/2203.02155), [\[5\]](https://arxiv.org/abs/2305.18290)

Algumas tarefas oferecem retorno por meio de um resultado verificável, em vez de uma preferência humana. Um programa passa nos testes especificados ou não passa; uma resposta numérica satisfaz a condição exigida ou não. Esses sinais podem ser valiosos, mas também têm limites. Passar em uma bateria incompleta de testes não demonstra que um programa esteja correto para todas as entradas. Coincidir com uma resposta de referência não valida necessariamente a explicação que a acompanha. A qualidade do treinamento depende não apenas do método de otimização, mas também de quanto a verificação representa fielmente o objetivo real.

O **pós-treinamento** — nome coletivo das etapas posteriores à fase principal de pré-treinamento — pode, portanto, mudar muito mais do que o tom de um modelo. Ele pode afetar o cumprimento de instruções, as estratégias de resolução de problemas, o uso de ferramentas, as respostas à incerteza e outros aspectos do comportamento. Isso não confere infalibilidade. Mesmo um excelente sinal de treinamento continua sendo uma descrição limitada do que desejamos.

Em nosso exemplo, a distinção prática é simples. Acrescentar “sempre cite sua fonte” a um prompt e treinar com respostas verificadas acompanhadas de referências são intervenções diferentes. A primeira muda a entrada atual. A segunda muda os parâmetros e pode influenciar muitas solicitações futuras. Verificar se um documento realmente sustenta uma resposta específica é uma terceira tarefa. Um estilo prestativo não substitui evidências.

Agora podemos interpretar com mais cuidado os nomes dos modelos lançados. Dois modelos com a mesma arquitetura e a mesma quantidade de parâmetros podem ter dados e históricos de treinamento diferentes. Um modelo base e sua versão ajustada não são simplesmente o mesmo objeto com configurações de interface diferentes. Para compreender a diferença, é preciso perguntar tanto como o modelo foi construído quanto como seus pesos foram obtidos.

## 5. O que muda durante uma conversa

Suponha que o assistente responda inicialmente com base no Documento A. A pessoa então acrescenta: “Uma diretriz especial se aplica ao experimento atual: mantenha o registro por 60 dias.” A resposta seguinte pode mudar. Surge uma pergunta natural: o modelo acabou de aprender algo?

Em uma interação comum por chat, a nova informação entrou no contexto enquanto os parâmetros da rede permaneceram inalterados. O modelo está aplicando a uma entrada diferente uma capacidade que já possui: levar em conta as condições da tarefa. Convém distinguir dois sentidos de “aprendizado”: adaptar o comportamento a exemplos no contexto atual e atualizar parâmetros por meio de um procedimento de otimização. Por fora, esses processos podem parecer semelhantes, embora funcionem de maneiras muito diferentes.

O **aprendizado em contexto** é a capacidade de usar exemplos ou uma descrição da tarefa fornecidos no prompt sem atualizar os pesos. Podemos, por exemplo, mostrar vários exemplos de rótulos de tipos de documento e pedir ao modelo que classifique novos documentos no mesmo formato. O artigo do GPT-3 colocou esse cenário no centro do estudo de grandes modelos de linguagem: nos experimentos relatados, novas tarefas eram especificadas em texto, sem atualizações por gradiente dos parâmetros do modelo. [\[2\]](https://arxiv.org/abs/2005.14165)

Mas uma nova frase no contexto não é automaticamente uma regra válida. Em nossa tarefa, a mensagem da pessoa usuária pode ser um esclarecimento legítimo, um erro ou uma afirmação sem fundamento. A especificação da tarefa e as políticas do sistema determinam o que conta como diretriz válida e qual fonte tem precedência. Ser capaz de usar uma informação é diferente de estar autorizado a tratá-la como referência de autoridade.

Também convém distinguir três lugares onde as informações podem residir. Os pesos codificam o resultado do treinamento. O contexto contém o que foi fornecido para o cálculo atual. Um armazenamento externo pode guardar documentos, histórico de interações, anotações e resultados de ações anteriores. Para que informações desse armazenamento influenciem uma chamada comum ao modelo, o programa precisa recuperá-las e apresentá-las em uma forma que o modelo possa processar.

**Pesos**

Atualizados durante o treinamento. Determinam como o modelo transforma sua entrada.

**Contexto**

Muda entre solicitações. Fornece as condições disponíveis para a resposta atual.

**Memória externa**

Gerenciada pelo programa. Armazena informações que podem ser recuperadas e fornecidas novamente.

Um assistente que parece “lembrar de toda a conversa” pode, portanto, depender de diferentes mecanismos. O programa pode fornecer todo o histórico disponível, apresentar um resumo ou selecionar alguns registros de um armazenamento. Essas escolhas determinam o que o modelo pode levar em conta e o que permanece fora de alcance. A distinção será central quando estudarmos RAG e agentes.

Também é possível atualizar pesos durante o uso do sistema, mas isso exige um procedimento planejado deliberadamente; não devemos presumir que ocorra a cada mensagem. Ao longo do percurso principal do curso, manteremos separados o treinamento que atualiza parâmetros e a inferência com pesos fixos. Essa distinção evitará muita ambiguidade quando discutirmos raciocínio, memória e adaptação.

Agora sabemos de onde vêm os parâmetros e o que chega à entrada. É hora de olhar para dentro do próprio cálculo, sem ainda detalhar cada matriz.

## 6. Por dentro do cálculo

Após a tokenização, cada identificador é mapeado para um vetor numérico: um **embedding**. Suas coordenadas não precisam ter rótulos humanos bem definidos, como “formalidade”, “data” ou “importância”. Um embedding é uma representação aprendida cujo significado depende de como o restante da rede a utiliza para resolver a tarefa.

O vetor inicial não consegue fazer todo o trabalho. A palavra inglesa “log”, por exemplo, pode se referir a um registro experimental, a um arquivo de eventos de sistema ou a um pedaço de madeira. As representações dos tokens precisam, portanto, ser transformadas levando em conta o que está ao seu redor. Repetir essa transformação contextual em vários níveis corresponde a uma parte substancial do trabalho da rede.

Na arquitetura **Transformer**, a atenção desempenha um papel central. Ela permite que a representação em uma posição utilize informações de outras posições permitidas na sequência. Uma pergunta sobre retenção pode exigir a conexão entre o nome de um objeto, um número de dias e o evento que inicia a contagem. A atenção fornece um mecanismo computacional para trocar essas informações; padrões úteis de interação surgem durante o treinamento. Ela é uma operação sobre vetores internos, não um programa separado de busca de documentos. [\[1\]](https://arxiv.org/abs/1706.03762)

Ao lado da atenção há uma rede de propagação direta, geralmente abreviada como **FFN**. Em sua forma básica, ela transforma separadamente a representação de cada posição, usando as mesmas matrizes aprendidas em todas elas. A atenção mistura informações entre posições; a FFN aplica uma transformação não linear às características resultantes. A alternância dessas operações possibilita representações cada vez mais complexas.

A rede também precisa de uma maneira de representar posições para levar a ordem em conta. A normalização e as conexões residuais ajudam a tornar treináveis os cálculos profundos; uma conexão residual soma a representação anterior ao resultado de uma nova transformação. Por enquanto, basta entender a finalidade desses componentes. Montaremos um Transformer básico no Módulo 3 e examinaremos separadamente posições, atenção e a estrutura interna dos blocos nos Módulos 4 a 6.

Ao final do cálculo, uma representação é convertida em pontuações para os tokens do vocabulário. A normalização dessas pontuações produz a distribuição do próximo token com que começamos. Assim, uma expressão probabilística compacta representa uma sequência longa, mas bem definida, de operações. Cada uma pode ser escrita como uma equação, implementada e verificada em um pequeno exemplo.

Por que o Transformer ocupa tanto espaço neste curso? Apresentada em 2017, a arquitetura combinou a troca de informações entre posições com um treinamento paralelo conveniente em sequências. Isso não significa que a área se restrinja ao estudo de um único projeto fixo. Suas variantes mudam a forma da atenção, os blocos de propagação direta, as representações posicionais e a organização do cálculo. Nomes semelhantes podem esconder percursos bastante diferentes pelos dados. [\[1\]](https://arxiv.org/abs/1706.03762)

Há também alternativas mais profundas. **Modelos de espaço de estados**, ou SSMs, podem transportar informações sobre o passado por meio de um estado que evolui, em vez de uma coleção completa de representações das posições anteriores acessíveis separadamente. Isso altera o equilíbrio entre memória, cálculo e acesso a detalhes do passado. A família Mamba mostra como as atualizações de estado podem depender da entrada atual; modelos híbridos combinam esses mecanismos com atenção. Vamos estudá-los no Módulo 8. [\[7\]](https://arxiv.org/abs/2312.00752)

Uma questão de projeto separada diz respeito à ordem em que uma resposta é construída. Um modelo autorregressivo a estende sequencialmente. Um modelo de linguagem por difusão pode, por sua vez, começar com uma sequência parcial ou inteiramente mascarada e refiná-la em várias etapas. O LLaDA, por exemplo, usa um Transformer para prever tokens mascarados. “Transformer” e “modelo de difusão”, portanto, não são necessariamente categorias opostas: um descreve uma arquitetura interna; o outro, um aspecto importante do treinamento e da geração. O Módulo 12 explicitará esses níveis. [\[8\]](https://arxiv.org/abs/2502.09992)

A ideia a reter por enquanto é simples. Um modelo de linguagem não é uma máquina específica com uma lista obrigatória de peças. Trata-se de uma classe de sistemas treináveis cujas arquiteturas fazem diferentes escolhas de compromisso no processamento de sequências. Para compará-las de maneira significativa, precisamos primeiro entender qual recurso uma escolha de projeto altera.

## 7. Por que a quantidade de parâmetros conta apenas parte da história

Quando conhecemos os modelos de linguagem, a quantidade de parâmetros parece um resumo atraente. É uma medida compacta, fácil de comparar e que parece expressar a capacidade em um único número. Mas a distinção entre arquitetura e treinamento já mostra onde essa intuição falha: uma mesma quantidade de parâmetros pode vir acompanhada de dados, procedimentos de treinamento e cálculos diferentes.

O tamanho, ainda assim, importa. Os parâmetros precisam ser armazenados e utilizados. Um modelo com 8 bilhões de parâmetros, cada um armazenado em dois bytes, precisa de 16 bilhões de bytes apenas para os valores dos pesos: 16 GB, ou aproximadamente 14,90 GiB. Essa não é a necessidade total de memória de um modelo em funcionamento. O estado associado ao contexto, os resultados intermediários, os buffers de trabalho e o próprio ambiente de execução também ocupam espaço. Mesmo assim, essa primeira estimativa estabelece a escala do problema.

Aqui e ao longo deste capítulo, B no tamanho de um modelo significa bilhão, ou 10⁹ parâmetros; T significa trilhão, ou 10¹². Para armazenamento, distinguimos o GB decimal do GiB binário: um GiB equivale a 2³⁰ bytes. É fácil ignorar a diferença em uma conversa, mas ela importa quando decidimos se um modelo caberá em um dispositivo.

Considere agora os blocos de propagação direta. Em um **modelo denso**, os tokens passam pelo mesmo conjunto desses blocos. Em uma **mistura de especialistas**, ou MoE, alguns blocos contêm uma coleção de sub-redes alternativas. Um pequeno roteador treinado escolhe apenas um subconjunto para cada token. Essas sub-redes são chamadas de especialistas. O termo descreve a arquitetura: não significa que um especialista necessariamente trate de matemática, outro de russo e um terceiro de programação. [\[6\]](https://arxiv.org/abs/2101.03961)

Uma MoE permite ampliar o conjunto total de parâmetros sem exigir que cada token use todos eles. Precisamos, portanto, de duas grandezas: a **quantidade total de parâmetros**, $N_{total}$, e a **quantidade de parâmetros ativos**, $N_{active}$, atribuída ao processamento de um token segundo uma convenção de contagem explícita.

Considere um modelo intencionalmente simplificado. Sua parte compartilhada contém 1 bilhão de parâmetros, enquanto seu banco de especialistas selecionáveis contém 16 partes iguais de 0,5 bilhão cada. Suponha que um token use duas dessas partes. A quantidade total é 1 + 16 × 0,5 = 9 bilhões de parâmetros; a quantidade ativa é 1 + 2 × 0,5 = 2 bilhões. Em um modelo real de várias camadas, o roteamento ocorre dentro de cada camada, e a parte compartilhada tem sua própria estrutura. O cálculo simplificado isola a distinção.

Esses dois números respondem a perguntas diferentes. O tamanho total ajuda a estimar o armazenamento dos pesos. O tamanho ativo oferece uma primeira indicação de parte do cálculo por token. Não podemos armazenar apenas os 2 bilhões selecionados em uma etapa e declarar o restante desnecessário: o próximo token pode seguir outro caminho. Os pesos podem ser distribuídos entre dispositivos ou carregados sob demanda, mas então a movimentação dos dados passa a fazer parte do custo.

Mesmo o tamanho ativo não é uma medida direta de velocidade. O tempo de execução depende do tráfego de memória, da comunicação entre dispositivos, do tamanho do lote e da eficiência com que a implementação utiliza o hardware. “Ativo” também precisa ser definido. A tabela completa de embeddings de entrada existe no modelo, por exemplo, mas um token específico geralmente seleciona apenas uma linha. A projeção de saída, por outro lado, pode ser usada para atribuir pontuações a todo o vocabulário. O Módulo 7 examinará essa distinção em código real. [\[M7\]](/courses/modern-llms/module-07/)

Outra maneira de reduzir a demanda de memória é a **quantização**: armazenar pesos com menos bits. Os valores são representados com menor precisão, e informações adicionais podem ser necessárias para recuperar suas escalas. Isso costuma reduzir o armazenamento, mas seu efeito sobre a qualidade e a velocidade depende do método e da implementação. Um formato de pesos de quatro bits não justifica dividir por quatro a memória de toda uma execução baseada em BF16. Nem todos os tensores precisam usar o mesmo formato, e o estado do contexto e os buffers de trabalho continuam existindo. O Módulo 11 é dedicado a essas questões.

A quantidade de parâmetros deve, portanto, ser interpretada junto com a arquitetura e o formato de armazenamento. A qualidade precisa ser testada separadamente. Um grande conjunto de pesos, um caminho ativo pequeno, um checkpoint compacto e uma resposta rápida são propriedades diferentes. Suas relações podem ser investigadas; nenhuma substitui universalmente as demais.

## 8. O custo de ler um documento longo

Voltemos ao assistente. Com apenas duas frases curtas, o comprimento quase não entrou na discussão. Uma coleção real contém políticas extensas, apêndices, tabelas e várias versões do mesmo documento. É tentador fornecer tudo de uma vez e deixar que o modelo encontre o que importa.

Para avaliar essa opção, precisamos da ideia de **janela de contexto**. Ela limita o comprimento da sequência que o modelo e o ambiente de execução conseguem processar em determinado modo. Em um cenário autorregressivo comum, a sequência inclui não apenas documentos, mas também instruções, histórico, a pergunta e a continuação gerada. Uma interface também pode impor limites separados de entrada e saída; por isso, os números documentados precisam ser considerados em conjunto.

Suponha que nosso ambiente didático permita uma sequência total de 8.192 tokens. As instruções, o histórico e a pergunta usam 1.000; os documentos usam 6.000; e queremos reservar 1.500 para a resposta. O total é 8.500 — 308 acima do limite. Documentos menores que a janela não deixam necessariamente espaço suficiente para a solicitação completa e a continuação desejada. Ainda não sabemos contar com precisão os tokens de uma sequência de texto; o Módulo 2 preencherá essa lacuna.

O comprimento aceito é apenas um aspecto do contexto. Outro é a qualidade com que o modelo usa as informações recebidas. Um modelo pode aceitar uma sequência e, ainda assim, deixar passar uma exceção importante, confundir trechos semelhantes ou não conectar informações distantes. Nos experimentos relatados em *Lost in the Middle*, o desempenho de alguns modelos e tarefas dependeu consideravelmente da posição da informação relevante. Foi uma observação experimental, não uma lei imutável para todos os modelos futuros. A lição mais ampla é testar o uso do contexto em vez de deduzi-lo do limite de tokens anunciado. [\[9\]](https://arxiv.org/abs/2307.03172)

Um terceiro aspecto é o custo de processamento. Para um Transformer autorregressivo, é útil distinguir duas fases. Primeiro vem o **prefill**, que processa a sequência de entrada já disponível. Seu resultado permite selecionar o primeiro token da continuação. Depois vem o **decode**, que processa sequencialmente os tokens acrescentados e escolhe a continuação seguinte. Grande parte da entrada pode ser processada em conjunto. Os tokens futuros da resposta ainda não são conhecidos, portanto a geração comum avança uma etapa de cada vez.

Essas fases produzem tipos diferentes de espera. Para quem usa o sistema, importam tanto o atraso até o primeiro token da resposta quanto a velocidade com que os demais chegam. A primeira medida é o **tempo até o primeiro token**, ou TTFT. Ela inclui não apenas o cálculo do modelo, mas também eventuais filas, preparação da solicitação e outros atrasos do sistema. O intervalo entre os tokens seguintes é a **latência entre tokens**, ou ITL. Uma resposta curta emitida rapidamente após uma longa espera pela leitura do documento tem um perfil de desempenho diferente de uma resposta gerada lentamente após uma entrada curta.

Para evitar recalcular todas as informações necessárias de posições anteriores, um Transformer geralmente mantém vetores relacionados à atenção em um **cache KV**. Por enquanto, sua função importa mais do que seus detalhes: ele é um estado numérico intermediário que permite a continuidade do cálculo. Não é nem o conjunto de pesos do modelo nem um banco externo de documentos. Com atenção completa, esse estado cresce com o comprimento da sequência mantida. Os Módulos 5 e 10 explicarão sua geometria e maneiras de reduzir seu custo; o Apêndice B já apresenta um exemplo numérico. [\[M5\]](/courses/modern-llms/module-05/), [\[M10\]](/courses/modern-llms/module-10/)

Nosso assistente agora enfrenta três perguntas independentes. O material cabe? O modelo consegue usá-lo de modo confiável para nossa tarefa? Os custos de memória, dinheiro e tempo são aceitáveis? “Suporta um contexto longo” responde apenas a parte da primeira pergunta.

Isso dá uma motivação concreta à recuperação de informações. Nem sempre é necessário fornecer todos os documentos; pode ser preferível encontrar alguns trechos relevantes. Encurtar a entrada, porém, tem seu próprio risco: a recuperação pode omitir uma condição ou exceção necessária. Contexto longo e recuperação não são degraus sucessivos de uma solução obsoleta para outra superior. São maneiras diferentes de organizar o acesso à informação, muitas vezes mais eficazes em conjunto e sempre dignas de teste na tarefa.

## 9. Gastar mais computação em uma resposta

Algumas perguntas pedem uma única afirmação explícita. Outras exigem conciliar várias regras, considerar uma exceção ou realizar um cálculo. Alguém poderia perguntar ao assistente: “O registro pode ser excluído se o prazo geral de retenção tiver expirado, mas a revisão do experimento ainda estiver em aberto?” Um único número recuperado não resolverá a questão. Precisamos de mais informações e de uma maneira de reuni-las.

Tendemos a pensar nas capacidades de um modelo como algo adquirido durante o treinamento. Mas o trabalho realizado depois que uma solicitação específica chega também afeta o resultado. O modelo pode desenvolver uma solução intermediária. O programa pode obter várias candidatas, verificá-las, fazer um cálculo com uma ferramenta ou recuperar mais evidências. Essas são maneiras diferentes de gastar mais **computação em tempo de teste**: computação dedicada a resolver a tarefa atual.

Esse orçamento não deve ser confundido com treinamento. O treinamento altera parâmetros e pode beneficiar muitas solicitações futuras. A resolução comum de problemas com pesos fixos altera a sequência, o estado intermediário e os resultados das ações. Um modelo pode ter sido treinado para usar uma estratégia produtiva; aplicar essa estratégia a uma nova pergunta é um processo diferente.

O trabalho adicional é útil quando trata de uma incerteza específica. Em nosso exemplo, o sistema poderia recuperar a política de exceções, comparar as condições e verificar se o prazo de retenção se aplica ao objeto correto. Reformular indefinidamente a mesma frase pouco adiantaria: a repetição não consegue fazer surgir uma fonte ausente. Mais computação e mais informações disponíveis são recursos diferentes, embora um sistema muitas vezes os utilize em conjunto.

A melhora também não é garantida quando as informações necessárias estão disponíveis. Várias tentativas podem repetir o mesmo erro. Um modelo encarregado da verificação pode preferir uma resposta persuasiva, porém incorreta. Etapas adicionais podem até transformar uma solução correta em uma resposta errada. Pesquisas sobre a alocação de computação em tempo de teste mostram que o valor de uma estratégia depende, entre outros fatores, da dificuldade da tarefa e de como as candidatas são avaliadas. Portanto, o orçamento e o procedimento de avaliação devem ser escolhidos em conjunto; mais computação não é automaticamente melhor. [\[10\]](https://arxiv.org/abs/2408.03314)

Isso nos dá uma maneira mais precisa de falar sobre “modelos de raciocínio”. Do ponto de vista da engenharia, as perguntas importantes são observáveis: como o resultado foi obtido, quais ações intermediárias foram permitidas, quantas tentativas foram feitas, quanto tempo e computação foram gastos e como a resposta final foi verificada. O comprimento de uma explicação intermediária não é, por si só, uma medida de profundidade de raciocínio ou de correção. Uma explicação pode ser uma saída útil, mas seu conteúdo também precisa ser avaliado.

O **esforço de raciocínio configurável** permite que o programa solicitante peça um nível de esforço. **Pensamento adaptativo** significa que o modelo ou um controlador decide se uma solicitação específica precisa de raciocínio adicional e quanto usar. Os dois podem funcionar em conjunto: a configuração de esforço orienta o comportamento, enquanto o trabalho efetivo varia conforme a solicitação. Uma configuração de esforço da interface às vezes solicita um modo de operação específico. Salvo especificação explícita em contrário, ela não deve ser interpretada como um número exato de operações ou de segundos. Comparar execuções exige registrar as condições reais: limites de saída, número de tentativas, ferramentas disponíveis e critério de parada.

O Módulo 15 desenvolverá essas ideias, incluindo a diferença entre produzir ao menos uma candidata correta e ser capaz de selecioná-la. Por enquanto, temos mais um nível de explicação: a qualidade observada depende não apenas dos pesos, mas também de como o sistema resolve a tarefa específica.

## 10. Quando o documento é uma imagem

Até agora, supusemos que os documentos já estivessem disponíveis como texto. Imagine agora uma política digitalizada. O prazo de retenção está em uma tabela, uma ressalva aparece abaixo dela e uma anotação na margem indica que uma versão anterior foi substituída. Aceitar o arquivo não basta. Para responder corretamente, o sistema precisa preservar as relações entre seus elementos.

Uma **modalidade** é um tipo de dado: texto, imagem, áudio ou vídeo. Um sistema multimodal trabalha com mais de uma modalidade. O nome, porém, por si só diz pouco sobre o projeto concreto. Um sistema pode aceitar imagens, mas produzir apenas texto. Pode reconhecer fala sem sintetizá-la. Pode gerar imagens e ainda assim não ter as capacidades de análise de documentos de que precisamos. Entradas e saídas devem ser descritas separadamente.

Em um projeto comum de processamento de imagens, um codificador dedicado converte a imagem em uma sequência de vetores, e um módulo de conexão transforma essas representações em uma forma utilizável pelo componente de linguagem. Outras arquiteturas combinam modalidades de maneiras diferentes. As representações visuais não precisam ser palavras comuns nem identificadores do vocabulário textual. Uma interface unificada não exige que todos os tipos de dados tenham o mesmo formato interno. O Módulo 16 examinará projetos concretos. [\[M16\]](/courses/modern-llms/module-16/)

Nosso assistente também tem outra opção: um programa separado pode primeiro reconhecer o texto e depois passar o resultado a um modelo que recebe apenas texto. Esse fluxo pode ser conveniente, mas introduz suas próprias formas de falha. A extração de tabelas pode perder a relação entre uma linha e uma coluna. O reconhecimento pode confundir um algarismo ou omitir uma anotação. O modelo de linguagem recebe, então, informações que já foram distorcidas. Responder com confiança a partir dessa entrada não consegue reparar uma perda ocorrida antes.

Fornecer imagens diretamente não elimina a necessidade de verificações. Um detalhe crucial pode ser pequeno demais para ser identificado; dividir a página em partes pode alterar quais relações ficam disponíveis; uma resolução maior normalmente exige mais recursos. Assim, “o modelo consegue ler imagens?” é apenas o começo da pergunta. Quais imagens, em qual modo de operação, com que precisão e a que custo?

Áudio e vídeo também introduzem o tempo. Responder a uma pergunta sobre a gravação de uma reunião pode exigir não apenas reconhecer palavras, mas associá-las a quem falou e aos momentos da gravação. Um vídeo pode exigir a conexão de eventos entre quadros. As escolhas de amostragem, representação e compressão passam a fazer parte das condições da tarefa, não são detalhes invisíveis de implementação.

Modalidades adicionais não apagam as distinções que já estabelecemos. Ainda existem parâmetros aprendidos, uma entrada atual, um procedimento de processamento e um sistema ao redor. Algumas informações simplesmente chegam em uma forma diferente de texto. Para entender o caminho do documento até a resposta, precisamos acompanhar onde e como essas informações se tornam uma representação utilizável pelo modelo.

## 11. Construir um sistema em torno do modelo

Agora podemos retomar as partes da tarefa que deixamos temporariamente de lado. Uma pessoa funcionária tem uma pergunta, a organização possui uma coleção de documentos e temos um modelo treinado. Um programa precisa conectar os três.

Em uma organização simples, o programa recupera trechos relevantes, acrescenta-os à pergunta e às instruções, chama o modelo e apresenta a resposta com suas fontes. Essa combinação de recuperação e geração é comumente chamada de **geração aumentada por recuperação**, ou RAG. As informações recuperadas passam a fazer parte das condições em que a resposta é produzida; usá-las não exige necessariamente treinar novamente o gerador a cada vez. O artigo original de RAG estudou uma arquitetura treinável específica. Na prática de engenharia, o termo também é usado de maneira mais ampla para sistemas de geração que recuperam material externo. [\[11\]](https://arxiv.org/abs/2005.11401), [\[M17\]](/courses/modern-llms/module-17/)

Nosso assistente pode falhar em qualquer ponto desse percurso. A política atual pode estar ausente da coleção. A recuperação pode retornar uma versão obsoleta. A divisão de um documento em trechos pode separar uma regra de sua exceção. Fragmentos semelhantes em excesso podem ocupar o contexto. O modelo pode associar a fonte errada à resposta. Para diagnosticar a falha, precisamos de registros suficientes para reconstruir qual material realmente chegou ao modelo e onde as informações necessárias se perderam.

Aqui fica particularmente clara a distinção entre melhorar um modelo e melhorar um sistema. Um modelo mais capaz pode conciliar melhor as condições dos trechos recuperados. Mas, se o documento atual estiver ausente da coleção disponível, o desejo de responder corretamente não reconstruirá seu conteúdo de forma confiável. Por outro lado, uma recuperação melhor pode melhorar consideravelmente os resultados sem alterar os pesos, quando o acesso à informação correta era o gargalo original.

Uma única busca predeterminada nem sempre basta. O assistente pode encontrar uma regra geral, perceber uma referência a uma diretriz separada e solicitar essa diretriz em seguida. Ou pode obter a data de encerramento do experimento em outro sistema e calcular o prazo. Temos então uma sequência de ações: escolher a próxima etapa, chamar uma ferramenta, receber o resultado, atualizar o contexto e continuar.

Neste curso, um **agente** é um sistema capaz de escolher e executar ações nesse ciclo para realizar uma tarefa. O programa que coordena as chamadas ao modelo e às ferramentas é a **estrutura de execução do agente** (*agent harness*). A sugestão de um modelo para “encontrar o documento” não realiza, por si só, uma busca. A ação ocorre quando o programa ao redor reconhece a solicitação, valida-a e invoca a ferramenta apropriada. ReAct é um exemplo de pesquisa sobre a organização da interação entre raciocínio e ação; o Módulo 18 examinará detalhadamente o ciclo do agente. [\[12\]](https://arxiv.org/abs/2210.03629), [\[M18\]](/courses/modern-llms/module-18/)

As permissões pertencem ao sistema de execução. Um assistente destinado apenas à leitura de documentos não tem motivo para receber permissão para modificá-los. Quando uma ação afeta dados de outras pessoas ou tem consequências irreversíveis, controles de acesso e aprovações exigidas devem impor os limites. Uma frase em um prompt não é uma barreira de segurança. Instruções podem orientar o comportamento; não substituem restrições técnicas à autoridade.

A mesma distinção se aplica ao conteúdo recuperado. Um documento externo pode conter texto semelhante a uma instrução para o assistente. Mas o documento foi fornecido como material de análise, não como fonte de novas permissões. Manter dados separados das instruções de controle torna-se especialmente importante quando o sistema pode agir. O Módulo 18 examinará os riscos resultantes e maneiras de limitar possíveis danos.

Por fim, o sistema determina quando parar e como verificar o resultado. “O modelo terminou de gerar” e “a tarefa está concluída” são eventos diferentes. Em nosso exemplo, ainda precisamos estabelecer que a resposta diz respeito ao objeto correto, respeita as condições aplicáveis e é sustentada por sua fonte. Com duas frases fictícias, podemos conferir isso manualmente. Uma coleção irrestrita de documentos exige um procedimento próprio de avaliação.

Uma única mensagem na interface pode, portanto, ser produto de uma chamada ao modelo ou de uma longa sequência de buscas, cálculos e verificações. A qualidade que observamos pertence àquela organização específica do trabalho. Nomear apenas o modelo não a descreve adequadamente.

## 12. Da compreensão à escolha

Começamos com a pergunta de uma pessoa funcionária. Agora podemos separar o problema em partes: as capacidades do modelo de linguagem, a disponibilidade dos documentos, a qualidade da recuperação, o comprimento do contexto, as configurações de geração e a verificação da resposta. É nesse ponto que a escolha de um modelo para a tarefa passa a fazer sentido.

Comece com um critério de aceitação. Em nosso exemplo didático, uma resposta é aceita se identificar o objeto e o prazo de retenção corretos, preservar o evento que inicia a contagem e citar um documento que a sustente. Quando o material disponível não contém uma resposta, declarar corretamente que a informação está ausente também pode contar como sucesso — desde que seja isso que a tarefa exige. Estamos avaliando se a tarefa foi tratada corretamente, e não se toda resposta contém uma afirmação confiante.

Uma comparação útil precisa de mais do que perguntas fáceis. Deve incluir objetos parecidos, exceções, versões conflitantes de documentos e informações ausentes. A composição desse conjunto determina o significado da avaliação. Testar apenas a extração de um número não diz nada sobre a conciliação de várias regras. Perguntas próximas demais dos exemplos usados para ajustar o sistema podem produzir uma estimativa otimista demais.

Para medir diferenças entre modelos, mantenha fixas as condições ao redor sempre que possível: a mesma coleção de documentos, o mesmo procedimento de recuperação, as mesmas perguntas, limites comparáveis e as mesmas verificações de aceitação. Alterar tanto o modelo quanto sua estrutura de execução também é um experimento válido, mas seu resultado compara dois sistemas completos. O Módulo 19 desenvolverá o planejamento dessas avaliações. [\[M19\]](/courses/modern-llms/module-19/)

Considere os seguintes resultados fictícios para duas candidatas. Todos os números são ilustrativos; nenhum é uma medição de um modelo real ou um preço atual. Cada candidata recebe as mesmas 200 perguntas na mesma estrutura de execução, com uma tentativa por pergunta.

| Medida | Candidata A | Candidata B |
|---|---:|---:|
| Perguntas avaliadas | 200 | 200 |
| Resultados aceitos | 100 | 180 |
| Taxa de aceitação | 50% | 90% |
| Custo total da avaliação, em unidades arbitrárias | 40 | 60 |
| Custo por pergunta | 0,20 | 0,30 |
| Custo por resultado aceito | 0,40 | ≈ 0,33 |

A candidata B custa mais por pergunta, mas menos por resultado aceito. Não há nenhuma regra de preço incomum. Apenas mudamos a unidade de comparação: precisamos de uma tarefa concluída com sucesso, não apenas de uma chamada ao modelo.

Em geral, a medida é:

$$
C_{\mathrm{accepted}}=\frac{C_{\mathrm{total}}}{n_{\mathrm{accepted}}}
$$

O numerador inclui todas as despesas dentro dos limites contábeis escolhidos: chamadas ao modelo, recuperação, ferramentas, verificação e novas tentativas, quando o procedimento as permite. O denominador conta os resultados aceitos, não todas as respostas geradas. Se nenhum resultado for aceito, não haverá custo observado finito por resultado aceito. Informe que não houve sucessos; não informe custo zero.

Essa medida não elimina a necessidade de um requisito de qualidade. Suponha que nosso piloto didático estabeleça uma taxa de aceitação mínima de 85% e que ambas as candidatas atendam ao limite de latência. Com base nessa execução, escolhemos B para testes adicionais: a taxa de sucesso de A é baixa demais, enquanto B tem taxa maior e custo menor por resultado aceito. Isso ainda não é uma decisão de implantação. Precisamos examinar o desempenho em outras perguntas, a incerteza da estimativa e a gravidade dos erros restantes.

Novas tentativas exigem cuidado especial. Não podemos presumir automaticamente que uma resposta malsucedida será corrigida por uma segunda tentativa independente. O mesmo documento ausente ou a mesma condição mal compreendida pode causar o erro novamente. O custo de um sistema confiável é mais bem estimado a partir de execuções completas observadas do que da promessa de “tentar mais uma vez”.

Agora podemos reunir nosso entendimento em dois registros concisos: um **perfil do modelo** e um **perfil do sistema**. O primeiro identifica o artefato treinado: versão, arquitetura, formatos de entrada e saída, limites documentados, disponibilidade dos pesos e informações de treinamento. O segundo registra como o utilizamos: documentos e ferramentas disponíveis, construção do prompt, permissões e procedimentos para medir qualidade, latência e custo. O Apêndice E fornece modelos para ambos.

Nem todo campo apresenta o mesmo tipo de evidência. Uma dimensão de matriz pode ser lida de uma configuração e conferida no código. Uma afirmação de desempenho pode ser encontrada no relatório do desenvolvedor. O desempenho em nossos documentos precisa ser medido sob condições especificadas. Se a arquitetura de um modelo fechado não foi divulgada, a entrada correta é “não publicada”, não um palpite baseado no nome do produto. Observar o desempenho não revela um detalhe arquitetural que permanece desconhecido.

O acesso também precisa de uma descrição concreta. Conseguir chamar uma API, baixar pesos, inspecionar o código e reproduzir o treinamento são propriedades diferentes. Pesos disponíveis não implicam acesso a todos os dados e procedimentos usados para obtê-los. As condições de uso precisam ser verificadas para a versão específica e seus componentes; o rótulo amplo “modelo aberto” não substitui essa leitura.

Os pesos salvos de um modelo são comumente chamados de **checkpoint**. A configuração registra dimensões e definições da arquitetura. O código define as operações. Um **cartão do modelo** (*model card*) acrescenta informações sobre uso pretendido, treinamento, limitações e avaliação. Nenhuma dessas fontes substitui as demais. A branch atual de um repositório pode mudar; portanto, uma análise reproduzível deve identificar uma revisão exata, não apenas uma família de modelos.

Os perfis são agora o resultado de um raciocínio, e não uma coleção de campos sem explicação. Sabemos por que parâmetros, contexto, treinamento e configurações de execução importam. Também sabemos por que uma tabela de especificações não pode substituir um experimento na tarefa que realmente precisamos resolver.

## 13. O que vamos construir

Compreender modelos existentes é valioso, mas descrições, por si só, só podem nos levar até certo ponto. Partes do mecanismo permanecem abstratas até que possamos inspecioná-las e modificá-las. Por isso, o curso conecta suas explicações a uma implementação própria: o **MiniLLM**, um pequeno modelo de linguagem treinável no qual podemos acompanhar todo o caminho, dos tokens às atualizações dos parâmetros e à geração.

Vamos abordá-lo de várias maneiras. Primeiro, um pequeno cálculo tornará uma equação mais concreta. Em seguida, um notebook nos permitirá variar a entrada e verificar dimensões dos arrays, unidades e casos-limite. A leitura de código aberto mostrará como um modelo existente implementa o mesmo mecanismo. Por fim, o projeto desenvolvido ao longo do curso reunirá as peças em um conjunto funcional. Essas atividades se complementam: um exemplo curto isola uma ideia; um projeto completo revela os acordos entre componentes que o tornam utilizável.

O MiniLLM não é uma promessa de reproduzir um grande assistente comercial em um computador doméstico. Seu objetivo é tornar o cálculo visível e acessível à experimentação. Poderemos contar parâmetros, treinar uma configuração viável, salvar pesos, alterar um detalhe da arquitetura e investigar as consequências. A qualidade obtida dependerá dos dados e do orçamento de treinamento, não apenas da montagem de blocos conhecidos.

O trabalho prático oferece variantes densas e MoE nos tamanhos S, M e L. As configurações pequenas permitem experimentos curtos; as maiores possibilitam investigações mais amplas e estimativas de recursos. Os perfis L são opcionais e exigem um orçamento separado. O perfil L-MoE, particularmente grande, é especialmente útil para o planejamento de recursos. As dimensões exatas estão reunidas no Apêndice D, onde são fáceis de consultar sem interromper nosso primeiro contato com o projeto.

O projeto final principal tem um escopo claro: um modelo de texto autorregressivo. Multimodalidade, recuperação de documentos e agentes são tópicos separados e possíveis extensões, não uma promessa de incluir tudo na implementação obrigatória do MiniLLM. Treinamento distribuído, kernels computacionais especializados e uma plataforma de produção tolerante a falhas também exigem preparação própria. Aprenderemos a compreender as restrições associadas, sem apresentar uma implementação didática como um sistema pronto para produção.

A sequência do curso pode agora ser lida como um caminho da representação dos dados até um modelo completo e funcional. O Módulo 2 aborda tokens e embeddings; o Módulo 3 monta um Transformer básico. Os Módulos 4 a 8 exploram informações posicionais, atenção, estrutura interna dos blocos, especialistas e maneiras alternativas de reter informações sobre o passado. Com essas peças em mãos, o Módulo 9 pode apresentar uma explicação detalhada sobre dados, otimização e orçamento de treinamento.

Os Módulos 10 a 12 voltam ao uso de um modelo treinado: memória do estado do contexto, geração mais rápida, quantização e uma ordem alternativa para construir texto. Os Módulos 13 a 15 estudam o comportamento útil por meio de demonstrações, feedback e computação durante a resolução de problemas. Os Módulos 16 a 18 ampliam o escopo da interação para imagens, áudio e vídeo, documentos externos, ferramentas e ações. O Módulo 19 reúne essas questões em um procedimento de avaliação.

O Módulo 20 suplementar percorre o caminho inverso, reunindo os componentes em uma construção matemática completa. Aqui, estamos aprendendo a reconhecer os principais objetos e a fazer as perguntas certas. Lá, poderemos acompanhar cada transformação essencial: de um identificador de token, passando pela rede, até as probabilidades e, depois, até uma perda, um gradiente, uma atualização dos pesos e a próxima etapa de geração. [\[M20\]](/courses/modern-llms/module-20/)

Um novo nome de modelo ou uma sigla desconhecida em um relatório técnico deixará, então, de ser um fato isolado a memorizar. Perguntaremos qual parte de um cálculo conhecido mudou, que problema a mudança resolve e qual compromisso ela introduz. Essa forma de leitura continua útil mesmo depois que os produtos e suas posições em tabelas comparativas mudam.

## 14. O que levar adiante

Começamos com uma resposta curta extraída de um documento e, aos poucos, revelamos vários objetos distintos. Um modelo de linguagem calcula uma distribuição sobre continuações. O treinamento molda os parâmetros desse cálculo. O contexto fornece as informações e condições da tarefa atual. Um algoritmo de geração transforma distribuições em uma sequência de tokens. O programa ao redor fornece material, gerencia ações e determina como o resultado será verificado.

Essas distinções nos dão uma maneira de investigar falhas, em vez de apenas registrá-las. Quando uma resposta está errada, podemos perguntar se as informações necessárias estavam disponíveis, se foram representadas fielmente, se o modelo as relacionou corretamente e se a verificação detectou o erro. Quando uma resposta é cara ou lenta demais, podemos examinar separadamente o armazenamento dos pesos, o processamento da entrada, o estado do contexto e o orçamento para ações adicionais. Quando um novo modelo parece atraente em uma ficha técnica, podemos perguntar quais dessas propriedades realmente importam para nossa tarefa.

A escolha de um modelo, portanto, começa com a compreensão e termina com testes. A arquitetura e o histórico de treinamento ajudam a formular uma hipótese sobre a adequação de uma candidata. A medição sob condições especificadas mostra quanto essa hipótese se sustenta. Um perfil registra tanto o objeto comparado quanto as condições do experimento, para que um resultado bem-sucedido não se reduza à afirmação vaga de que “o modelo funciona bem”.

Para o assistente de documentos, já podemos definir a tarefa, distinguir um número correto de uma resposta fundamentada e explicar como a recuperação, o contexto e a verificação afetam o resultado. Ainda assim, uma de nossas primeiras perguntas práticas continua em aberto: quanto texto realmente caberá na entrada do modelo escolhido?

Contar palavras ou caracteres não resolverá a questão. Precisamos entender exatamente como uma sequência de caracteres se transforma em uma sequência de identificadores e depois nos vetores sobre os quais a rede opera. É aí que começa o próximo módulo.

Próximo: [Módulo 2. Tokenização e embeddings →](/courses/modern-llms/module-02/)

Do texto legível por pessoas à entrada do modelo.

------------------------------------------------------------------------

Os apêndices podem ser lidos independentemente, conforme a necessidade. Eles reúnem cálculos, configurações, material de referência e exercícios que desenvolvem com mais detalhes técnicos as ideias do capítulo.

## Apêndice A. Probabilidade, treinamento e geração

Um exame mais detalhado das seções 2 a 5. Este apêndice apresenta uma primeira leitura matemática; os Módulos 3, 9 e 20 relacionam a notação ao cálculo completo.

### A.1. Das probabilidades de tokens à probabilidade de uma sequência

Para uma sequência $x_{1:T}$, a fatoração autorregressiva é:

$$
p_\theta(x_{1:T})=\prod_{t=1}^{T}p_\theta(x_t\mid x_{<t})
$$

Para o primeiro token, a condição pode conter um marcador especial de início ou um prefixo fornecido. Quando modelamos apenas a resposta a uma solicitação, a solicitação disponível também condiciona cada fator. O princípio permanece o mesmo: a probabilidade de uma sequência é expressa por meio das probabilidades de suas continuações sucessivas.

Essa equação descreve a distribuição do modelo. Um algoritmo de geração pode utilizá-la de maneiras diferentes. A amostragem direta das distribuições condicionais originais produz uma amostra da distribuição autorregressiva correspondente. Selecionar de forma gulosa o token mais provável, alterar a temperatura ou restringir o conjunto de candidatas define outro procedimento de produção de texto. Portanto, não podemos igualar a probabilidade de uma sequência segundo o modelo à sua frequência sob um procedimento arbitrário de decodificação.

### A.2. O objetivo de treinamento

Para $T$ previsões incluídas no objetivo, a média padrão da log-verossimilhança negativa é:

$$
\mathcal{L}(\theta)=-\frac{1}{T}\sum_{t=1}^{T}\log p_\theta(x_t\mid x_{<t})
$$

Aqui usamos logaritmos naturais. As posições que não devem contribuir para o treinamento são excluídas por uma máscara, e a normalização usa a quantidade de tokens incluídos. No SFT, por exemplo, a convenção de mascaramento determina quais partes de uma conversa contribuem para a perda.

Se o token observado receber probabilidade 0,5, sua contribuição será −ln 0,5 ≈ 0,693. Aumentar a probabilidade para 0,9 reduz essa contribuição para −ln 0,9 ≈ 0,105. Minimizar essa perda incentiva o modelo a atribuir mais probabilidade às continuações observadas. Isso não instala uma medida separada e universal da veracidade factual de toda afirmação possível. O conteúdo e a estrutura dos dados de treinamento continuam essenciais.

A atualização mais simples por descida do gradiente é:

$$
\theta\leftarrow\theta-\eta\nabla_\theta\mathcal{L}(\theta)
$$

Aqui, $η$ é uma taxa de aprendizado positiva. A equação ilustra a atualização dos parâmetros, não toda a variedade de otimizadores usados no curso; o Módulo 9 desenvolve procedimentos mais completos. A geração comum não realiza essa atualização. Ela calcula uma distribuição, seleciona um token e altera a entrada da etapa seguinte. [\[M3\]](/courses/modern-llms/module-03/), [\[M9\]](/courses/modern-llms/module-09/), [\[M20\]](/courses/modern-llms/module-20/)

## Apêndice B. Primeiras estimativas de memória e computação

Um exame mais detalhado das seções 7 a 9. Sempre informe o que uma estimativa contabiliza: pesos, operações matriciais ou estado do contexto. Somar essas estimativas ainda não substitui a medição de um sistema em funcionamento.

### B.1. Memória para os pesos

Sejam $N_{total}$ a quantidade total de parâmetros e $b$ o número efetivo de bits de armazenamento por parâmetro. Então:

$$
\operatorname{Mem}_{\mathrm{weights}}\approx N_{\mathrm{total}}\frac{b}{8}\ \text{bytes}
$$

O armazenamento uniforme em BF16 fornece $b$ = 16, ou dois bytes por peso. Com quantização, o custo efetivo de armazenamento pode incluir escalas de grupo e outras informações necessárias. Quando partes diferentes de um modelo usam formatos distintos, some separadamente suas necessidades de armazenamento em vez de atribuir uma única largura nominal em bits ao checkpoint inteiro.

Para 8 × 10⁹ parâmetros em BF16, o resultado é 16 × 10⁹ bytes = 16 GB ≈ 14,90 GiB. Uma representação idealizada de quatro bits para cada parâmetro resultaria em 4 GB ≈ 3,73 GiB. Esse segundo número exclui armazenamento adicional e formatos mistos; não é uma promessa sobre o tamanho de um arquivo real nem sobre a memória mínima necessária para executar o modelo.

O treinamento exige memória adicional para gradientes, estado do otimizador e resultados intermediários salvos. O total de bytes por parâmetro em uma execução de treinamento depende da precisão numérica, do otimizador, de como o estado é distribuído e de outras escolhas. A estimativa do arquivo de pesos não deve ser apresentada como uma necessidade de memória para treinamento.

### B.2. Interpretando a aproximação 2N

Uma multiplicação matriz-vetor exige aproximadamente uma multiplicação e uma adição para cada peso usado. Pela nossa convenção, elas contam como duas operações de ponto flutuante. Uma estimativa comum para o trabalho matricial dependente dos pesos é, portanto:

$$
\operatorname{FLOP/token}\approx2N_{\mathrm{active}}
$$

A grandeza $N_{active}$ deve corresponder à convenção computacional declarada. A fórmula não inclui todas as interações de atenção com o contexto, o roteamento, as funções de ativação, a seleção de tokens, a movimentação de dados ou outras despesas adicionais. Contar um viés como “parâmetro ativo” também não o transforma em uma multiplicação matricial. Trata-se de uma estimativa de ordem de grandeza, não de uma contagem exata de instruções.

FLOP mede uma quantidade de trabalho; FLOP/s mede uma taxa. Mesmo o conhecimento exato da primeira não determinaria a segunda. Em hardware real, a leitura dos pesos e do estado em cache pode ser um grande gargalo; uma MoE também pode exigir comunicação entre dispositivos. Consequentemente, a razão entre parâmetros totais e ativos não é um fator de aceleração garantido.

Para um modelo denso treinado em $D$ tokens, outra aproximação conhecida é:

$$
C_{\mathrm{train}}\approx6ND
$$

Aqui, $N$ conta os pesos incluídos no modelo de cálculo matricial escolhido. O fator 6 aproxima as passagens direta e reversa. Contextos longos, arquiteturas diferentes e trabalho adicional exigem correções. Para uma MoE, não podemos simplesmente inserir a quantidade total de parâmetros dos especialistas como se todos processassem cada token. O Módulo 9 discute a derivação e os limites dessa aproximação. [\[M9\]](/courses/modern-llms/module-09/)

### B.3. Memória acrescentada pelo contexto

O cache KV comum mantém dois conjuntos de vetores: chaves e valores. Sejam $L$ o número de camadas idênticas armazenadas em cache, $H_{kv}$ o número de cabeças de chave/valor, $d_{h}$ a dimensão de cada cabeça e $b_{KV}$ o número de **bytes** por elemento. Cada token mantido exige então:

$$
M_{\mathrm{KV/token}}=2LH_{\mathrm{kv}}d_hb_{\mathrm{KV}}
$$

O fator 2 contabiliza tanto as chaves quanto os valores. Observe as unidades: $b$ na estimativa dos pesos foi medido em bits, enquanto $b_{KV}$ aqui é medido em bytes. Para uma solicitação que mantém $T$ posições com atenção completa em todas as camadas, multiplique o resultado por $T$.

Use as dimensões retomadas nos Módulos 5 e 10: 36 camadas, 8 cabeças KV, 64 componentes por cabeça e armazenamento BF16 com dois bytes por componente. O cálculo fornece 2 × 36 × 8 × 64 × 2 = 73.728 bytes = 72 KiB por token. Manter 131.072 tokens exige, então, exatamente 9 GiB para uma solicitação.

Agora suponha que apenas 18 camadas mantenham todas as posições, enquanto as outras 18 mantenham uma janela das 128 posições mais recentes. Uma implementação que realmente limite o cache local a essa janela fornece:

$$
\frac{2\cdot8\cdot64\cdot2\cdot(18\cdot131072+18\cdot128)}{2^{30}}=4.50439453125\ \text{GiB}
$$

A estimativa é de aproximadamente 4,5044 GiB, em vez de 9 GiB. Não mudamos nem a dimensão das cabeças nem o número de camadas, mas o número de posições mantidas em algumas delas. Uma implementação diferente de armazenamento pode usar outra quantidade de memória. O cálculo exclui estruturas de controle, buffers temporários e custos adicionais de alocação.

Em geral, várias solicitações independentes exigem a contabilização do estado de cada uma. É possível compartilhar um prefixo idêntico com suporte adequado do ambiente de execução, mas isso não deve ser presumido para todos os sistemas. Arquiteturas mistas, representações comprimidas e blocos recorrentes também precisam de cálculos próprios. [\[M5\]](/courses/modern-llms/module-05/), [\[M10\]](/courses/modern-llms/module-10/)

## Apêndice C. Um artefato aberto que podemos inspecionar

Material de referência para uma análise mais detalhada. Usamos gpt-oss-120b e Llama 4 Scout como exemplos concretos relacionados a módulos posteriores, não como recomendações ou afirmações sobre líderes atuais.

### C.1. O que a configuração do gpt-oss-120b nos diz

Uma configuração aberta permite substituir descrições gerais por dimensões exatas. A variante do gpt-oss-120b examinada aqui tem os seguintes campos relevantes:

| Componente ou configuração | Valor | Explicado em |
|---|---|---|
| Tamanho do vocabulário | 201.088 | M2 |
| Número de camadas; largura da representação | 36; 2.880 | M3, M6 |
| Cabeças de consulta / cabeças KV; dimensão da cabeça | 64 / 8; 64 | M5 |
| Especialistas por camada / selecionados por token | 128 / 4 | M7 |
| Camadas de atenção completa e de atenção local | 18 e 18, alternadas | M5, M10 |
| Tamanho da janela local | 128 | M5 |
| Comprimento posicional máximo na configuração | 131.072 | M4 |

Os valores vêm de `config.json`. Para identificar um estado específico do arquivo, usamos a revisão `8c0580383cb1e6a9157669336ade6797a024cd9a`. Nesta etapa, os nomes dos mecanismos são indicações do caminho, não conceitos que se espera que você domine em uma primeira leitura. [\[14\]](https://huggingface.co/openai/gpt-oss-120b/blob/8c0580383cb1e6a9157669336ade6797a024cd9a/config.json)

A configuração, ainda assim, não é uma descrição completa do cálculo. A função de ativação exata, a presença de vieses e os componentes treináveis de normalização da atenção, por exemplo, precisam ser conferidos na implementação. Um limite posicional também não revela todo o histórico de treinamento em diferentes comprimentos de sequência. As dimensões nos dizem a geometria do modelo, não toda a sua história.

### C.2. Quantidades total e ativa de parâmetros

O Módulo 7 usa a seguinte contagem por componente para o gpt-oss-120b:

| Componente | Parâmetros |
|---|---:|
| Duas matrizes de vocabulário | 1.158.266.880 |
| Atenção em todas as camadas, incluindo vieses | 955.802.880 |
| Banco completo de especialistas, incluindo vieses | 114.701.598.720 |
| Roteadores | 13.275.648 |
| Parâmetros de normalização | 210.240 |
| Parâmetros treináveis de *attention sink* | 2.304 |
| **Total** | **116.829.156.672** |

Pela convenção computacional do curso, o caminho ativo inclui a projeção completa do vocabulário de saída, os parâmetros dos blocos compartilhados e quatro dos 128 especialistas em cada camada. Ele não inclui toda a tabela de embeddings de entrada: selecionar uma linha não é tratado como multiplicar pela tabela inteira. O resultado é de **5.132.849.472** parâmetros ativos. Esses valores são compatíveis com a descrição arredondada de 117B no total e 5,1B ativos. [\[M7\]](/courses/modern-llms/module-07/), [\[13\]](https://openai.com/index/introducing-gpt-oss/)

Podemos verificar o total ativo diretamente pela tabela. Subtraia do total o banco completo de especialistas e uma matriz de vocabulário de entrada; depois, acrescente 4/128 do banco de especialistas. Isso verifica a aritmética da convenção escolhida. Não substitui a leitura da arquitetura nem implica que cada parâmetro contribua igualmente para o tempo de execução.

### C.3. Formatos dos pesos e armazenamento efetivo

A versão gpt-oss usa pesos de especialistas MXFP4 de poucos bits; outros componentes podem usar formatos diferentes. Para uma estimativa didática de armazenamento agrupado, considere quatro bits por valor mais uma escala de oito bits para cada grupo de 32 valores. O custo efetivo é 4 + 8/32 = 4,25 bits por peso. [\[13\]](https://openai.com/index/introducing-gpt-oss/), [\[14\]](https://huggingface.co/openai/gpt-oss-120b/blob/8c0580383cb1e6a9157669336ade6797a024cd9a/config.json)

Se todos os 117 bilhões de parâmetros arredondados fossem armazenados dessa maneira, o resultado seria 117 × 10⁹ × 4,25 / 8 = 62,15625 GB ≈ 57,89 GiB. “Se todos” é essencial: este é um cálculo idealizado, não o tamanho de um checkpoint específico nem toda a memória necessária para executá-lo. Uma versão real deve ser contabilizada tensor por tensor e formato por formato. Um modelo em execução também precisa do estado do contexto e de buffers de trabalho.

### C.4. Tamanhos semelhantes, sistemas diferentes

| Propriedade | gpt-oss-120b | Llama 4 Scout |
|---|---|---|
| Parâmetros totais / ativos publicados | 117B / 5,1B | 109B / 17B |
| Entrada e saída documentadas | Texto → texto | Texto e imagens → texto |
| Comprimento de contexto anunciado | 131.072 tokens | 10M de tokens no modo de operação especificado |
| O que nossa tarefa exige verificar mais imediatamente | Configurações de geração, representação dos documentos, memória | Qualidade de leitura de imagens, comportamento em contexto longo, custo de recursos |

A tabela registra propriedades de artefatos publicados específicos, não resultados de uma comparação própria de qualidade. Os comprimentos de contexto são afirmações dos desenvolvedores; não medimos aqui a utilidade nesses comprimentos. Esses limites também não garantem que um sistema completo caiba em determinado dispositivo. [\[13\]](https://openai.com/index/introducing-gpt-oss/), [\[14\]](https://huggingface.co/openai/gpt-oss-120b/blob/8c0580383cb1e6a9157669336ade6797a024cd9a/config.json), [\[15\]](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct)

Mesmo essa breve comparação mostra por que a quantidade total de parâmetros é uma base inadequada para a escolha. Documentos em texto e páginas digitalizadas impõem requisitos diferentes; a computação ativa e o armazenamento também diferem. Uma decisão exige medições sob uma especificação de tarefa comum, não uma conclusão tirada de um único número grande.

## Apêndice D. Tamanhos do MiniLLM e mapa do curso

Material de referência para a seção 13, incluindo as dimensões dos seis perfis didáticos do MiniLLM.

### D.1. Perfis densos e MoE

| Perfil | Camadas × largura | Vocabulário | Contexto | Denso, milhões | MoE total, milhões | MoE ativo, milhões |
|---|---|---:|---:|---:|---:|---:|
| S | 6 × 256 | 8.192 | 512 | 6,33 | 20,36 | 6,59 |
| M | 8 × 512 | 16.384 | 1.024 | 30,94 | 174,88 | 30,37 |
| L | 20 × 2.048 | 32.768 | 2.048 | 1.020,35 | 10.020,54 | 1.055,21 |

Cada par denso/MoE compartilha as mesmas dimensões externas: profundidade, largura, vocabulário e comprimento de contexto configurado. As quantidades de parâmetros são apresentadas em milhões, arredondadas para duas casas decimais. A convenção do trabalho prático conta integralmente as matrizes compartilhadas, incluindo as matrizes de vocabulário; entre os especialistas selecionáveis, conta apenas aqueles usados no caminho de um token. Para um modelo denso, essa convenção fornece a quantidade total de parâmetros.

Essa convenção **difere** da convenção computacional do gpt-oss no Apêndice C, na qual toda a tabela de embeddings de entrada é excluída do caminho ativo. Definições diferentes são aceitáveis quando declaradas explicitamente. Comparar seus resultados como se medissem exatamente a mesma grandeza não é aceitável.

O perfil S é adequado para verificações curtas de ponta a ponta; o M permite experimentos didáticos mais extensos. O L leva o modelo denso a aproximadamente um bilhão de parâmetros e a variante MoE a aproximadamente dez bilhões de parâmetros no total. Esses tamanhos não obrigam você a treinar as maiores configurações. Os exercícios obrigatórios também usam variantes menores; o perfil grande define uma escala opcional de pesquisa e seu próprio orçamento.

### D.2. Para onde leva cada pergunta

| Pergunta levantada no Módulo 1 | Continue em |
|---|---|
| Como uma sequência de caracteres se transforma em uma sequência de tokens e depois em vetores? | [M2. Tokenização e embeddings](/courses/modern-llms/module-02/) |
| Como vetores se tornam probabilidades? | [M3. O Transformer básico](/courses/modern-llms/module-03/) |
| Como a ordem é representada e como funcionam os blocos internos? | [M4. Posições](/courses/modern-llms/module-04/), [M5. Atenção](/courses/modern-llms/module-05/), [M6. Anatomia dos blocos](/courses/modern-llms/module-06/) |
| Como o caminho computacional de um token pode mudar? | [M7. MoE](/courses/modern-llms/module-07/), [M8. SSMs e híbridos](/courses/modern-llms/module-08/) |
| Como os pesos são aprendidos e como a computação de treinamento deve ser alocada? | [M9. Pré-treinamento](/courses/modern-llms/module-09/) |
| O que determina o uso de memória e o custo da inferência? | [M10. Caches KV](/courses/modern-llms/module-10/), [M11. Decodificação especulativa e quantização](/courses/modern-llms/module-11/) |
| O texto precisa ser gerado da esquerda para a direita? | [M12. LLMs de difusão](/courses/modern-llms/module-12/) |
| Como podemos tornar o comportamento do modelo mais útil? | [M13. SFT](/courses/modern-llms/module-13/), [M14. Feedback](/courses/modern-llms/module-14/), [M15. Computação em tempo de teste](/courses/modern-llms/module-15/) |
| Como os modelos podem trabalhar com outros dados e um ambiente externo? | [M16. Multimodalidade](/courses/modern-llms/module-16/), [M17. RAG](/courses/modern-llms/module-17/), [M18. Agentes](/courses/modern-llms/module-18/) |
| Que evidências tornam um sistema adequado à sua tarefa? | [M19. Avaliação de modelos e sistemas](/courses/modern-llms/module-19/) |
| Como as peças matemáticas se encaixam? | [M20. A construção completa](/courses/modern-llms/module-20/) |

## Apêndice E. Dois perfis e uma forma de ler novos lançamentos

Uma continuação prática da seção 12. Um perfil é um registro conciso de perguntas que compreendemos, não um substituto para explicação ou medição.

### E.1. O perfil do modelo

| Campo | O que registrar |
|---|---|
| Identidade | Nome exato do artefato, versão ou revisão e data da consulta |
| Arquitetura e parâmetros | Projeto, quantidades total/ativa e convenção de contagem; “não publicado” para detalhes não divulgados |
| Treinamento | Etapas e dados documentados; onde terminam as informações publicadas |
| Entradas e saídas | Modalidades, tokenizador, formato de mensagens e componentes necessários |
| Contexto e geração | Limites documentados de entrada, sequência total e saída; modos de operação disponíveis |
| Artefatos e acesso | Pesos, configuração, código, cartão do modelo e condições de uso |
| Evidências | Fontes das especificações e referências de avaliação, incluindo as condições dessas avaliações |

### E.2. O perfil do sistema

| Campo | O que registrar |
|---|---|
| Modelo e ambiente de execução | Versão exata, formato dos pesos, ambiente de execução e configurações de geração |
| Informações disponíveis | Coleção de documentos e versão, recuperação, processamento de imagens e memória externa |
| Construção da entrada | Instruções, montagem do contexto e truncamento ou resumo do histórico |
| Ações e autoridade | Ferramentas, permissões, acesso à rede, isolamento e aprovações necessárias |
| Orçamento para resolução de problemas | Limites de tempo, saída, número de chamadas e novas tentativas |
| Verificação | Conjunto de tarefas, critérios de aceitação, procedimento de avaliação e gravidade dos erros |
| Resultados observados | Qualidade, incerteza, latência, custo e causas de falha |

Essas tabelas não têm um tamanho universalmente obrigatório. Um pequeno experimento pode exigir apenas um registro breve; uma comparação reproduzível precisará de mais detalhes. O que importa não é o número de células preenchidas, mas se outra pessoa consegue entender o que foi investigado e o que o resultado significa.

### E.3. Ler um anúncio sem extrapolar suas afirmações

Um novo lançamento pode envolver vários eventos distintos: publicação de uma descrição, acesso a um serviço, disponibilidade de pesos e divulgação de código ou dados de treinamento. Um deles não estabelece que os outros tenham ocorrido. Da mesma forma, um identificador de modelo de API, uma versão de checkpoint e o nome de um modo apresentado à pessoa usuária podem se referir a níveis diferentes de um produto.

Leia qualquer resultado de benchmark divulgado junto com seu protocolo. Qual variante do modelo foi testada? Quais ferramentas ela podia usar? Quantas tentativas foram permitidas? Como a computação foi alocada e quem ou o que verificou a resposta? Condições ausentes limitam as conclusões possíveis. É melhor manter explicitamente um campo desconhecido do que preenchê-lo com uma reconstrução convincente sem respaldo em evidências.

A história da área é mais útil quando vista como uma história de restrições que vêm sendo enfrentadas: processamento de sequências, escala do treinamento, qualidade dos dados, comportamento útil, memória durante a geração, acesso a informações externas e alocação de computação por solicitação. Essas direções coexistem. Elas não formam uma única escada na qual um nome novo automaticamente torna obsoleta uma arquitetura ou técnica de engenharia anterior.

Catálogos de lançamentos datados e tabelas de preços podem ser mantidos separadamente. Sem uma tarefa especificada, uma classificação dos “melhores modelos de hoje” não substitui a compreensão, e nomes que mudam rapidamente não devem determinar a estrutura de uma introdução. Os artefatos do Apêndice C continuam sendo exemplos didáticos inspecionáveis depois que versões mais recentes aparecem.

## Fontes e conexões com o curso

As referências do capítulo apontam para artigos e módulos que fundamentam distinções específicas. As duas políticas de retenção, o exemplo de orçamento de contexto e a comparação A/B são exemplos didáticos fictícios. O MiniLLM e a contagem exata do gpt-oss usam as convenções numéricas adotadas neste curso. O capítulo não faz afirmações sobre preços atuais de mercado ou classificações de modelos.

### Pesquisas e artefatos abertos

**\[1\]** Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017. A arquitetura Transformer original: atenção e processamento paralelo de sequências.

**\[2\]** Brown et al. [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165), 2020. Especificação de tarefas por exemplos em contexto sem atualização dos pesos.

**\[3\]** Hoffmann et al. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556), 2022. Escolha conjunta do tamanho do modelo e do volume de dados sob um orçamento computacional limitado.

**\[4\]** Ouyang et al. [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155), 2022. Demonstrações, preferências e RLHF.

**\[5\]** Rafailov et al. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290), 2023. Treinamento direto com preferências.

**\[6\]** Fedus, Zoph, Shazeer. [Switch Transformers](https://arxiv.org/abs/2101.03961), 2021. Ativação esparsa de especialistas e suas restrições.

**\[7\]** Gu, Dao. [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752), 2023. Atualizações de estado dependentes da entrada.

**\[8\]** Nie et al. [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992), 2025. LLaDA, mascaramento e reconstrução de tokens.

**\[9\]** Liu et al. [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172), 2023. Teste do uso de informações em contextos longos.

**\[10\]** Snell et al. [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314), 2024. Alocação de computação durante a resolução de problemas.

**\[11\]** Lewis et al. [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401), 2020. Combinação de um modelo paramétrico com recuperação externa.

**\[12\]** Yao et al. [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629), 2022. Ciclos que conectam raciocínio do modelo, ações e observações.

**\[13\]** OpenAI. [Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/), 5 de agosto de 2025. Os modelos publicados e suas especificações; usado como evidência sobre uma versão específica, não como classificação atual.

**\[14\]** OpenAI. [gpt-oss-120b: config.json](https://huggingface.co/openai/gpt-oss-120b/blob/8c0580383cb1e6a9157669336ade6797a024cd9a/config.json), revisão fixada `8c0580383cb1e6a9157669336ade6797a024cd9a`. Dimensões da arquitetura e formatos da versão.

**\[15\]** Meta. [Llama 4 Scout: cartão oficial do modelo](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct). Quantidades de parâmetros, modalidades e comprimento de contexto informados.

### Material do curso

**\[M3\]** [M3. O Transformer básico](/courses/modern-llms/module-03/): cálculo direto, máscaras, treinamento e geração.

**\[M5\]** [M5. Mecanismos modernos de atenção](/courses/modern-llms/module-05/): GQA, geometria KV e esquemas mistos de atenção.

**\[M7\]** [M7. Mistura de especialistas](/courses/modern-llms/module-07/): contagens total e ativa por componente e suas convenções.

**\[M9\]** [M9. Pré-treinamento](/courses/modern-llms/module-09/): dados, otimização e orçamentos computacionais.

**\[M10\]** [M10. Caches KV e inferência eficiente](/courses/modern-llms/module-10/): estado, prefill, decode e memória.

**\[M16\]** [M16. LLMs multimodais](/courses/modern-llms/module-16/): representações e formas de conectar modalidades.

**\[M17\]** [M17. Embeddings, recuperação e RAG](/courses/modern-llms/module-17/): acesso a documentos e uso de fontes.

**\[M18\]** [M18. Agentes e uso de ferramentas](/courses/modern-llms/module-18/): execução, estado e autoridade.

**\[M19\]** [M19. Avaliação de LLMs modernos](/courses/modern-llms/module-19/): protocolos, avaliação específica da tarefa e decisões de engenharia.

**\[M20\]** [M20. O LLM completo](/courses/modern-llms/module-20/): distinção entre cálculo direto, treinamento e geração, seguida da montagem do MiniLLM.
