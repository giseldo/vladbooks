# Módulo 19. Avaliação de sistemas modernos de LLM: de benchmarks a decisões

*Curso “LLMs Modernos” · Aula do módulo 19 · edição 2026.10.25*

> **Sobre este módulo.** Os módulos anteriores construíram os objetos entre os quais agora precisamos escolher: modelos pré-treinados, pilhas de inferência quantizadas, sistemas de recuperação, políticas pós-treinadas, modelos multimodais e agentes. A avaliação é a disciplina que transforma esses artefatos numa decisão de lançamento. Não é apenas consultar um ranking. Um resultado defensável combina uma decisão, uma distribuição de tarefas, uma estrutura de execução, uma regra de pontuação e uma declaração de incerteza. Acompanharemos uma pergunta prática durante toda a aula: qual de dois sistemas candidatos uma equipe deveria implantar num produto real?
>
> Benchmarks públicos darão orientação, mas a decisão dependerá por fim de resultados pareados, um conjunto-ouro privado, calibração de avaliadores, diagnósticos de contexto longo, custo operacional e testes contínuos de regressão. Seis cenários numéricos tornam essas ideias concretas: probabilidades assumidas de 95,5% e 95,0% com N=500; `pass@k` em amostras finitas; um avaliador com viés de posição; confiança e respostas seletivas; uma curva sintética de contexto útil; e uma execução de avaliação privada com custos.
>
> **Pré-requisitos.** O Módulo 18 apresentou estruturas de agentes e registro de trajetórias; os Módulos 10 e 17 abordaram contexto longo e recuperação; o Módulo 15 introduziu verificadores e amostragem em tempo de teste. As definições, fórmulas e hipóteses necessárias serão introduzidas onde forem usadas, então o módulo também pode ser lido isoladamente.

---

### Percursos de leitura

Na primeira leitura, estude as Seções 1–6, 13 e 15. Elas conectam uma decisão de lançamento a um relatório inspecionável. Na Seção 6, percorra a tabela de resultados inteiros antes de voltar às fórmulas; o pequeno harness da Seção 13 funciona sozinho.

Na segunda leitura, examine como as medições falham: várias tentativas na Seção 8, avaliadores na Seção 10 e posição no contexto na Seção 12. Use os [notebooks da Seção 14](/courses/modern-llms/module-19/notebooks/) como mapa desses experimentos. Execute ambos, altere uma hipótese e explique como muda a interpretação do resultado. As Seções 7, 9, 11, 16 e 17 servem de referência para famílias de benchmarks e passaportes de experimento. Nos [exercícios da Seção 19](/courses/modern-llms/module-19/exercises/), E1 completa o primeiro percurso; E2–E3 usam as Seções 8, 10 e 12 e completam o segundo.

## 1. Avaliação é um instrumento para tomar decisões

Suponha que uma organização de suporte esteja considerando dois assistentes candidatos. O Sistema A está um pouco acima num ranking público. O Sistema B custa menos, responde mais rápido e já se integra às ferramentas de reembolso da empresa. Qual deles deveria ser lançado?

A questão fica difícil assim que “melhor” precisa ser operacionalizado. O assistente implantado deve recuperar a política correta, evitar inventar regras, preservar o estado entre turnos, chamar ferramentas com argumentos válidos, recuperar-se de falhas nas ferramentas e concluir a tarefa do cliente dentro dos limites de latência e custo. Também deve lidar com erros raros, mas caros, como emitir um reembolso não autorizado.

Nenhum conjunto de dados público representa sozinho o contrato desse produto. Um benchmark de conhecimento pode revelar amplitude acadêmica e dizer pouco sobre estado de ferramentas. Um benchmark de programação pode testar execução sem avaliar comunicação com o cliente. Uma arena de preferência humana pode premiar prosa agradável e deixar passar uma violação de política.

É útil separar três objetos:

- Um **modelo** é um conjunto de pesos sob uma configuração de decodificação.
- Um **sistema** acrescenta prompts, recuperação, ferramentas, novas tentativas, memória e orçamento de raciocínio.
- Um **produto** coloca o sistema dentro de uma distribuição real de solicitações com restrições comerciais, de segurança, latência e custo.

A maioria dos números de benchmark descreve uma configuração específica de sistema. Decisões de lançamento dizem respeito ao produto.

Essa distinção leva à primeira regra orientadora do módulo:

> **Comece pela decisão que a avaliação deve sustentar.**

Um estudo de seleção de modelos, um teste de regressão de prompt e uma barreira de segurança exigem evidências diferentes. Mesmo quando usam os mesmos exemplos, podem precisar de métricas principais e regras de encerramento diferentes.

A segunda regra é que médias escondem estrutura. Dois sistemas podem ter a mesma precisão geral e falhar em recortes diferentes. Um pode ser uniformemente medíocre; outro, excelente em solicitações comuns e catastrófico num fluxo financeiro raro. Esses resultados não são intercambiáveis.

A terceira regra trata da incerteza. Uma diferença de meio ponto pode representar uma melhoria real ou apenas dois exemplos que mudaram por acaso. Toda pontuação destinada a apoiar uma decisão deve vir acompanhada do tamanho da amostra, do protocolo, dos resultados por exemplo e de uma estimativa de incerteza.

Ao fim do módulo, o ranking público terá se tornado apenas a primeira página de um pacote de evidências muito maior.

## 2. Percurso histórico: cada regime de avaliação corrigiu uma falha

![VIZ m19/01 — a evolução da avaliação de LLMs](assets/modern-llms/en/module-19/m19_01_timeline.svg)

A avaliação moderna de LLMs não substituiu um benchmark canônico por outro. Ela acumulou camadas à medida que instrumentos antigos deixaram de responder a novas perguntas.

**GLUE (General Language Understanding Evaluation)** padronizou, em 2018, um conjunto de tarefas de compreensão de linguagem. Pouco depois, o SuperGLUE aumentou o desafio. A vantagem era evidente: uma suíte comum permitia comparações de pesquisa.

**MMLU (Massive Multitask Language Understanding)** ampliou a ideia para 57 disciplinas acadêmicas. Sua pontuação agregada tornou-se um indicador compacto de conhecimento geral e resolução de problemas. Para os modelos daquela época, discriminava bem e era fácil de reportar.

A primeira grande limitação foi a dimensionalidade. Uma única pontuação média podia esconder perfis de capacidade radicalmente distintos. **BIG-bench (Beyond the Imitation Game Benchmark)** reuniu 204 tarefas diversas, enquanto **HELM (Holistic Evaluation of Language Models)** tornou explícita a matriz de avaliação: cenários cruzados com precisão, calibração, robustez, eficiência, equidade e outros objetivos.

A limitação seguinte foi a qualidade de respostas abertas. Uma resposta de diálogo raramente tem uma única referência exata. **MT-Bench (Multi-Turn Benchmark)** explorou LLMs fortes como avaliadores, e a Chatbot Arena reuniu preferências humanas pareadas. Essas abordagens permitiram medir qualidade conversacional em escala, mas introduziram viés de avaliador, dependência da população e incerteza no ranking.

Conjuntos de teste públicos estáticos enfrentaram então contaminação e saturação. O **LiveCodeBench** obtém continuamente novos problemas de programação. O **LiveBench** atualiza tarefas objetivas, pontuadas automaticamente, a partir de fontes recentes. A atualidade reduz a janela para memorização, embora nenhum conjunto publicado permaneça protegido indefinidamente.

Outra mudança ocorreu quando modelos se tornaram agentes. O **SWE-bench (Software Engineering Benchmark)** pede que um sistema modifique um repositório real. O **OSWorld** avalia trabalho num ambiente de computador. O **$\tau$-bench** avalia conversas em que um agente precisa obedecer a políticas e manipular um banco de dados usando ferramentas. O objeto da avaliação agora é uma trajetória e seu estado final, não uma resposta curta.

Por fim, benchmarks mais difíceis recuperaram espaço de progresso na fronteira. MMLU-Pro, Humanity’s Last Exam, FrontierMath e **ARC-AGI (Abstraction and Reasoning Corpus for Artificial General Intelligence)**, incluindo ARC-AGI-2 e o interativo ARC-AGI-3, criam dificuldade por mecanismos diferentes: conhecimento especializado, matemática inédita, abstração nova ou interação com um ambiente desconhecido.

A lição histórica útil não é “mais novo é sempre melhor”. Cada família de benchmark responde a uma pergunta diferente e falha de uma maneira distinta. Uma pilha contemporânea de avaliação combina, portanto, orientação pública ampla, sondagens específicas de capacidades, tarefas de trajetória e evidências privadas do produto.

## 3. A teoria clássica da medição já conhece a maioria dos problemas

Três disciplinas mais antigas oferecem um vocabulário mais confiável que o folclore dos rankings.

### Psicometria: dificuldade e discriminação

Na teoria dos testes, uma questão individual é um **item**. Os itens diferem não só em dificuldade, mas também em quanto separam participantes mais fortes dos mais fracos. Um item que quase todos acertam ainda pode ser válido pedagogicamente e, ao mesmo tempo, oferecer pouquíssima informação perto do topo da escala de habilidade.

Esse é o efeito de teto. Ele não começa numa porcentagem universal. A faixa útil depende da quantidade de itens, ruído de anotação, heterogeneidade dos itens e correlação entre os erros dos sistemas. A implicação prática é simples: mil questões fáceis não precisam distinguir sistemas de fronteira tão bem quanto um conjunto muito menor e cuidadosamente construído de itens difíceis.

A **IRT (Item Response Theory)** formaliza a relação entre habilidade latente e probabilidades de resposta aos itens. Não ajustaremos um modelo de IRT aqui, mas sua perspectiva é valiosa: a composição do benchmark importa tanto quanto seu tamanho.

### Projeto experimental: aproveitar o pareamento

Dois sistemas normalmente são avaliados nos mesmos itens. Seus resultados são, portanto, pareados. A evidência mais forte está nas discordâncias: itens resolvidos apenas por A versus itens resolvidos apenas por B.

O teste de McNemar usa precisamente essas contagens discordantes. Duas precisões agregadas não recuperam essa informação, pois descartam a covariância. Por isso, um harness de avaliação deve reter resultados por exemplo, e não apenas a média final.

Boas práticas experimentais também incluem pré-registrar a métrica principal, congelar o protocolo antes de inspecionar resultados e manter um conjunto retido para as decisões finais.

### Testes de software: avaliar em vários níveis

Uma suíte de benchmark se parece com uma hierarquia de testes de software:

- Uma pergunta pequena e isolada funciona como teste unitário.
- Um prompt com recuperação ou chamada de ferramenta se parece com teste de integração.
- Concluir um fluxo de trabalho do usuário num ambiente é um teste de ponta a ponta.
- Uma suíte privada executada a cada mudança torna-se um teste de regressão.

“Percentual de testes aprovados” é útil, mas um engenheiro ainda precisa de registros, categorias de falha, recortes e ambientes reproduzíveis. Sistemas com LLMs exigem a mesma disciplina, com a complicação adicional de que as saídas podem ser estocásticas e os avaliadores externos também podem falhar.

Ao longo deste módulo, registros brutos e trajetórias vêm primeiro. Agregados são artefatos derivados.

## 4. Como um benchmark perde poder de medição

![VIZ m19/02 — o ciclo de vida do benchmark](assets/modern-llms/en/module-19/m19_02_paradigm.svg)

Um benchmark novo costuma começar com bastante espaço para progresso. Os sistemas atuais falham de maneiras diversas, e diferenças de pontuação são grandes o suficiente para informar. O sucesso altera o benchmark.

Primeiro, desenvolvedores otimizam o **protocolo**: prompts, exemplos few-shot, extração de respostas, novas tentativas, ferramentas e orçamento de raciocínio. Esse ajuste é legítimo quando divulgado e aplicado de forma consistente. Ainda assim, a pontuação descreve cada vez mais “modelo mais estrutura de execução”, em vez de apenas os pesos.

Segundo, os itens do benchmark se espalham por repositórios, artigos, tutoriais, conjuntos sintéticos e misturas de treinamento. A **contaminação** torna-se plausível. Uma pontuação alta pode refletir a capacidade pretendida, a lembrança do item exato ou familiaridade com uma variante próxima. O resultado agregado, sozinho, não distingue esses mecanismos.

Terceiro, os sistemas convergem perto do teto dos itens. O ranking ainda pode parecer preciso, mas a classificação depende de poucas questões ambíguas ou ruidosas. Nesse estágio, a auditoria dos itens e os resultados pareados importam mais que outra casa decimal.

O campo responde de várias maneiras:

1. **Sucessores mais difíceis.** O MMLU-Pro amplia as opções de resposta, remove algumas questões triviais ou ruidosas e enfatiza raciocínio.
2. **Benchmarks vivos.** LiveBench e LiveCodeBench acrescentam material novo e pontuado objetivamente ao longo do tempo.
3. **Conjuntos retidos privados.** Organizadores revelam a família de tarefas, mas guardam os itens de avaliação; ARC-AGI usa avaliação privada.
4. **Problemas especializados não publicados.** FrontierMath foi construído com problemas originais e verificação automatizada.
5. **Itens contrafactuais ou modificados.** Detalhes superficiais mudam, mas a habilidade-alvo continua testável.
6. **Avaliação de trajetórias.** O sistema precisa alterar um ambiente, não apenas emitir uma resposta.

Dificuldade não garante qualidade dos itens. Humanity’s Last Exam contém 2.500 questões multimodais criadas por especialistas, mas trabalhos posteriores do HLE-Verified investigaram ambiguidades, erros de resposta e incompatibilidades entre justificativas. Uma questão difícil ainda pode estar defeituosa.

O passaporte de um benchmark deve documentar proveniência, política de atualização, estrutura dos itens retidos, revisão das anotações e tratamento de itens contestados — não apenas a faixa de pontuações observada.

## 5. Monte um mapa de avaliação antes de escolher nomes de benchmarks

![VIZ m19/03 — mapa de evidências da avaliação](assets/modern-llms/en/module-19/m19_03_map.svg)

Volte à decisão sobre o assistente de suporte. Um plano útil separa quatro camadas.

### Camada 1: capacidades

Esta camada inclui conhecimento, raciocínio, código, visão, uso de contexto longo e interação com ferramentas. Entre os instrumentos representativos estão:

- MMLU-Pro, **GPQA (Graduate-Level Google-Proof Q&A)** e Humanity’s Last Exam para tarefas acadêmicas gerais ou especializadas;
- FrontierMath e ARC-AGI-2 para formas especializadas de raciocínio difícil;
- LiveCodeBench para problemas novos de programação;
- SWE-bench, OSWorld e $\tau$-bench para ações em ambientes;
- **RULER (What’s the Real Context Size of Your Long-Context Language Models?)**, NoCha e LongBench v2 para diferentes requisitos de contexto longo;
- **VHELM (A Holistic Evaluation of Vision Language Models)** para uma visão multidimensional de sistemas visão-linguagem.

Esses benchmarks não são degraus intercambiáveis numa única escala de inteligência. Diferem no objeto da tarefa, modelo de interação, ferramentas e custo de avaliação.

### Camada 2: comportamento, segurança e honestidade

Seguimento de instruções, comportamento de recusa, robustez contra ataques, veracidade, calibração e honestidade podem variar de forma independente. HarmBench estuda red teaming e recusas robustas. TruthfulQA sonda a imitação de falsidades comuns. **MASK (Model Alignment between Statements and Knowledge)** distingue a precisão das crenças da honestidade ao relatá-las.

Uma única média de capacidades não deve absorver esses eixos.

### Camada 3: propriedades operacionais

O usuário percebe o tempo até o primeiro token, a latência entre tokens, o custo, a taxa de falhas de ferramentas, a repetibilidade e o tempo para concluir a tarefa. Essas métricas pertencem ao sistema implantado e podem mudar quando prompts, recuperação, novas tentativas ou esforço de raciocínio mudam.

### Camada 4: protocolo de evidências

O resultado observado depende do prompt de sistema, dos parâmetros de decodificação, das ferramentas permitidas, da política de novas tentativas, da versão da estrutura de execução, da extração de respostas, da rubrica do avaliador e do orçamento de raciocínio. Um relatório que omite esses dados não é reproduzível.

Um pacote pragmático para seleção de modelos contém quatro tipos de evidência:

1. benchmarks públicos de capacidades relevantes ao caso de uso;
2. um conjunto-ouro privado amostrado do tráfego do produto;
3. medições operacionais na pilha de serviço-alvo;
4. uma avaliação separada de segurança e casos críticos de borda.

O resultado é um dossiê de decisão, não uma pontuação universal única.

### Confiança, calibração e a opção de se abster

O mapa de avaliação indica o que medir ao comparar os dois assistentes. A implantação traz uma decisão mais local: quais respostas o sistema pode entregar por conta própria e quais devem ser encaminhadas para revisão? A precisão geral não distingue esses casos. Precisamos de um sinal que os separe dentro do mesmo fluxo de solicitações, não de outra média sobre o fluxo todo.

Um assistente documental precisa de mais que uma precisão média. Pode ser útil encaminhar uma pergunta difícil a uma pessoa em vez de devolver uma instrução incorreta. Para projetar essa escolha, primeiro especifique a que se refere a confiança. A probabilidade de um token do Módulo 3 descreve o próximo trecho de texto dado seu contexto. Uma sequência familiar pode ser muito provável e estar factualmente errada. Da mesma forma, “tenho certeza” é uma afirmação gerada até que sua confiabilidade seja testada.

Seja $q_i\in[0,1]$ uma estimativa da probabilidade de que a **resposta completa** ao item $i$ passe numa verificação de correção declarada. A verificação fornece um resultado $y_i\in\{0,1\}$. Um verificador, concordância entre tentativas ou preditor treinado pode fornecer $q_i$; nenhum deles é automaticamente um estimador de probabilidade confiável. Avalie as estimativas em dados que não participaram de sua construção e ajuste.

A **calibração** pergunta se as probabilidades declaradas correspondem às frequências de sucesso. Entre as respostas com confiança próxima de 0,8, aproximadamente 80% deveriam estar corretas. A condição populacional é $\Pr(Y=1\mid Q=q)=q$. Uma avaliação finita estima essa relação agrupando pontuações próximas conforme uma regra de agrupamento declarada. Informe os tamanhos dos grupos: três acertos em três tentativas não estabelecem certeza. Essa interpretação segue a estrutura de calibração discutida por [Guo et al. (2017)](https://proceedings.mlr.press/v70/guo17a.html).

Considere dez registros de resposta elaborados, cada um com confiança 0,8, dos quais seis estão corretos. A taxa de sucesso observada é 0,6. O grupo sugere excesso de confiança, sujeito à incerteza amostral. O **escore de Brier** avalia estimativas probabilísticas pelo erro quadrático:

$$
\operatorname{BS}=\frac1N\sum_{i=1}^N(q_i-y_i)^2.
$$

Aqui, a pontuação é $(6\cdot0.2^2+4\cdot0.8^2)/10=0.28$. Atribuir 0,6 a cada registro daria 0,24 nos mesmos resultados. Esse cálculo retrospectivo ilustra a perda; não valida um calibrador ajustado ao conjunto de teste. Se a verdadeira probabilidade de sucesso é $p$, a identidade $\mathbb E[(q-Y)^2]=(q-p)^2+p(1-p)$ mostra por que a pontuação esperada é mínima em $q=p$. O escore de Brier mede a qualidade geral da previsão probabilística, não apenas a calibração. Uma previsão constante igual à taxa-base pode ser calibrada e ainda não distinguir itens fáceis dos difíceis.

Podemos agora definir uma regra de decisão: aceitar uma resposta quando $q_i\ge t$ e, caso contrário, abster-se ou solicitar revisão. Isso é **predição seletiva**. Para o conjunto aceito $A_t$, definimos **cobertura** e **risco seletivo**, a taxa de erros entre as respostas aceitas:

$$
\operatorname{coverage}(t)=\frac{|A_t|}{N},\qquad
\operatorname{risk}(t)=\frac{\sum_{i\in A_t}(1-y_i)}{|A_t|}.
$$

A cobertura aqui é a fração de tarefas respondidas; difere da probabilidade de encontrar pelo menos um candidato correto no Módulo 15. Se o conjunto aceito estiver vazio, o risco é indefinido, não zero. Aumentar o limiar não pode elevar a cobertura, mas não necessariamente reduz o risco se a confiança ordenar mal os erros. [Geifman e El-Yaniv (2017)](https://arxiv.org/abs/1705.08500) estudam predição com a opção de rejeitar parte da população de entradas.

O notebook usa 20 registros elaborados: quatro acertos em quatro respostas com confiança 0,95, seis em dez com 0,8 e três em seis com 0,6. A precisão geral é 13/20 e o escore de Brier é 0,2185. O limiar 0,8 aceita 14 respostas, incluindo quatro erros: cobertura de 70% e risco de $4/14\approx28.6\%$. O limiar 0,9 aceita quatro respostas corretas. O risco observado é zero, mas quatro casos dizem pouco sobre falhas futuras, e 80% das solicitações agora precisam de outra rota. Escolha um limiar com dados de desenvolvimento separados, levando em conta tanto erros quanto encaminhamentos; avalie-o em dados retidos e recortes críticos. Calibração e abstenção não eliminam a necessidade das verificações de autorização do Módulo 18.

Observe o que o limiar maior conseguiu. Nenhuma das respostas armazenadas foi reescrita, e nenhum erro do modelo foi corrigido. O que mudou foi **quais respostas o sistema permitiu chegar ao usuário**. Isso pode ser uma melhoria valiosa do sistema, mas não prova que o modelo subjacente ficou mais preciso.

O valor de risco deve, portanto, vir acompanhado da cobertura. Um assistente que responde a quase todas as solicitações e outro que responde apenas a um pequeno subconjunto selecionado não estão sendo avaliados nos mesmos casos. Compare pontos operacionais sob uma política declarada de cobertura ou serviço e considere o que acontece com as solicitações restantes: quem as atende, quanto demora e com que frequência essa rota falha. Um encaminhamento dá continuidade ao serviço; não remove a tarefa do usuário da avaliação.

![Confiança e resposta seletiva num conjunto de dados elaborado](assets/modern-llms/en/module-19/m19_09_calibration.png)

## 6. Exemplo resolvido A: o que significa meio ponto percentual?

Há quatro perguntas que precisamos manter separadas. Quanta variação devemos esperar antes de executar um experimento? O que muda quando os dois sistemas respondem aos mesmos itens? Quantos itens devemos coletar para obter a precisão desejada? E como relatar uma única taxa de sucesso observada numa amostra pequena? Vamos segui-las nessa ordem. Planejar um experimento e interpretar seus resultados registrados são tarefas relacionadas, mas não são cálculos intercambiáveis.

Comece com uma hipótese de planejamento, não com um resultado observado de ranking. Suponha probabilidades de sucesso $p_1=0.955$ e $p_2=0.950$, e que planejemos $N=500$ tarefas binárias por sistema. Essas probabilidades são válidas, mas 95,5% não pode ser a precisão de uma única execução binária com 500 itens: a resolução é $1/500=0.002$, ou 0,2 ponto percentual. Seriam necessários 477,5 acertos. Contagens reais de 478 e 475 dariam 95,6% e 95,0%, diferença de 0,6 ponto.

Num modelo simples, cada tarefa amostrada independentemente produz um resultado binário $X_i$: um para sucesso e zero para falha. Suponha que os ensaios compartilhem a mesma probabilidade de sucesso. A precisão é a média. Um resultado tem variância $p(1-p)$; a independência permite somar essas variâncias, enquanto calcular a média divide a variância da soma pelo quadrado do tamanho da amostra:

$$
\operatorname{Var}(\hat p)
=\operatorname{Var}\!\left(\frac1N\sum_{i=1}^N X_i\right)
=\frac1{N^2}\sum_{i=1}^N p(1-p)
=\frac{p(1-p)}{N}.
$$

Tirar a raiz quadrada recoloca a dispersão na escala da própria precisão. O **erro padrão (EP)** descreve essa dispersão típica da estimativa entre amostras repetidas. Para resultados binários independentes, o erro padrão de uma proporção é $\sqrt{p(1-p)/N}$. O planejamento usa uma probabilidade hipotética $p$; a análise geralmente substitui-a pela proporção observada $\hat p$.

Isso explica o ritmo com que mais dados ajudam. Para a mesma probabilidade de sucesso, quadruplicar os itens independentes reduz o erro padrão pela metade. A melhoria diz respeito à variação amostral; calcular uma média não corrige rótulos incorretos nem torna representativo um conjunto de tarefas não representativo.

Para duas amostras independentes, as variâncias se somam:

$$
SE_\Delta=\sqrt{\frac{p_1(1-p_1)}{N}+\frac{p_2(1-p_2)}{N}}
=0.013452.
$$

Isso equivale a 1,345 ponto percentual. A diferença hipotética $\Delta=0.005$ corresponde a apenas

$$
z=\frac{\Delta}{SE_\Delta}=0.3717
$$

erros padrão. Um intervalo de confiança normal de 95% usa uma estimativa mais ou menos $1.96SE$. Neste cenário de planejamento, sua meia largura aproximada é 2,64 pontos, muito maior que o efeito hipotético de 0,5 ponto. Um intervalo real precisa usar dados observados. A cobertura de 95% se refere a aplicações repetidas do procedimento em amostras novas; não é uma probabilidade atribuída ao parâmetro fixo depois de calculado este intervalo específico.

![VIZ m19/04 — precisão e tamanho da amostra](assets/modern-llms/en/module-19/m19_04_saturation.png)

### Mantenha os pares de tarefas

Agora altere o desenho experimental: os dois sistemas respondem às mesmas tarefas. Um item fácil pode ser fácil para ambos; um obstáculo específico pode derrotar ambos. Duas precisões agregadas não preservam essa relação, e a fórmula para amostras independentes não a considera. Registre as contagens para ambos corretos, apenas A, apenas B e ambos errados.

| Cenário pareado, N=200 | Ambos corretos | Só A | Só B | Ambos errados | Precisão A / B |
|---|---:|---:|---:|---:|---:|
| I | 150 | 20 | 10 | 20 | 85% / 80% |
| II | 160 | 10 | 0 | 30 | 85% / 80% |

Leia cada linha como uma comparação na mesma tarefa. Um acerto compartilhado eleva ambas as precisões; uma falha compartilhada reduz ambas. Nenhum favorece um sistema em relação ao outro. A diferença vem das discordâncias: no primeiro cenário, os vinte ganhos de A são acompanhados por dez perdas em relação a B; no segundo, seus dez ganhos não têm perda correspondente. Resultados compartilhados ainda importam para a qualidade absoluta, mas o teste condicional de qual sistema tem vantagem se concentra nas linhas discordantes.

A **hipótese nula** da inferência exata de McNemar atribui probabilidades iguais às duas direções de discordância. O Cenário I tem 30 discordâncias, 20 favorecendo A. Condicionado a essa contagem, perguntamos quão incomum seria o desequilíbrio das direções sob chances iguais. No máximo dez resultados favoráveis a A é tão distante do equilíbrio quanto pelo menos vinte; assim, o valor bilateral é

$$
p_{\mathrm{teste}}=2P[\operatorname{Bin}(30,0.5)\le10]\approx0.098737.
$$

Aqui, $\operatorname{Bin}(n,p)$ conta sucessos em $n$ ensaios independentes com probabilidade $p$. Um valor-p descreve a probabilidade de um desvio igualmente ou mais extremo sob a hipótese nula; não é a probabilidade de a hipótese nula ser verdadeira. No Cenário II, todas as dez discordâncias favorecem A, então $p_{\mathrm{teste}}=2/2^{10}=0.001953$. As precisões agregadas são idênticas, mas as evidências diferem. Para essa diferença fixa, menos resultados discordantes fornecem evidência mais forte. Não rejeitar a primeira hipótese nula não estabelece equivalência.

Um **bootstrap pareado** pode estimar um intervalo para a diferença: amostre repetidamente linhas inteiras, cada uma contendo os resultados dos dois sistemas, com reposição; recalcule a diferença; tome, por exemplo, os percentis 2,5 e 97,5. O notebook do projeto faz isso com respostas registradas. Quando várias linhas compartilham documento ou sessão, reamostre grupos independentes, em vez de fingir que cada linha é independente.

Manter cada par unido preserva a relação observada entre os dois resultados. Reamostrar as colunas A e B separadamente poderia criar combinações que nunca pertenceram à mesma tarefa e descartar o pareamento. Esse bootstrap não faz novas chamadas aos modelos: estuda a variação da estimativa com a amostra salva. Por si só, não testa uma mudança futura no tráfego, na revisão de API ou no comportamento de ferramentas externas.

### Planeje a precisão necessária

Voltamos agora a uma decisão feita antes da coleta: qual deve ser o tamanho do experimento para alcançar a precisão escolhida? Para um cálculo transparente de planejamento, retornamos a amostras independentes. Essa simplificação estima o custo da precisão; não substitui o protocolo pareado quando ambos os sistemas enfrentam os mesmos itens.

Para duas proporções independentes próximas de $p$, visando uma meia largura de intervalo $\delta$,

$$
N\approx2p(1-p)\left(\frac{1.96}{\delta}\right)^2.
$$

Com $p=0.95$, arredondar para cima resulta em 146, 913, 3.650 e 14.599 tarefas **por sistema** para meias larguras de 5, 2, 1 e 0,5 ponto percentual. Isso não garante poder de 80% ou 90% para detectar um efeito desse tamanho. **Poder** é a probabilidade de rejeitar a hipótese nula sob uma alternativa verdadeira especificada; seu planejamento é outro cálculo que também precisa considerar o pareamento. A lição útil aqui é o custo de precisão: $N$ cresce como $1/\delta^2$.

Resta uma pergunta mais restrita: como relatar a **taxa de sucesso de um sistema** quando há poucas observações? Já não estamos comparando duas precisões. Um intervalo simétrico simples ao redor da taxa observada pode ultrapassar os limites de probabilidade. Se não observarmos erros, substituir a taxa observada na variância estimada dá zero e uma aparência de certeza injustificada.

Para uma única proporção observada num conjunto pequeno, usamos o intervalo de Wilson. Em vez de atribuir a todas as probabilidades plausíveis a variância estimada na taxa observada, ele pergunta quais probabilidades candidatas continuam compatíveis com a observação segundo o teste correspondente. Com $s$ acertos em $N$, $\hat p=s/N$ e $z=1.96$, a condição para uma probabilidade candidata $p_0$ é

$$
(\hat p-p_0)^2\le z^2\frac{p_0(1-p_0)}{N},\qquad 0\le p_0\le1.
$$

O lado esquerdo mede a discrepância observada; o direito fornece sua escala permitida sob a probabilidade testada. Resolver para essa probabilidade resulta num intervalo que não precisa estar centrado na proporção observada. A construção, descrita no [manual do NIST](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm), inverte o teste. Seus limites são

$$
\frac{\hat p+z^2/(2N)\ \pm\ z\sqrt{\hat p(1-\hat p)/N+z^2/(4N^2)}}{1+z^2/N}.
$$

Sete acertos em oito dão precisão de 87,5%, mas intervalo aproximado de [52,9%, 97,8%]. Essa amplitude faz parte do resultado. Mesmo zero erros observados não prova confiabilidade perfeita. Nenhum intervalo corrige uma amostra não representativa ou uma hipótese incorreta de independência; a análise estatística vem depois do desenho experimental.

## 7. A dificuldade tem várias origens: HLE, FrontierMath e ARC-AGI

Um benchmark pode ser difícil por exigir conhecimento especializado, por conter problemas inéditos, por exigir que o sistema infira uma regra abstrata ou por exigir aprendizado por interação. Esses tipos de dificuldade não devem ser reduzidos a um só.

**HLE (Humanity’s Last Exam)** contém 2.500 perguntas multimodais enviadas por especialistas de várias áreas. O desafio vem da ampla especialização de alto nível e de formatos de resposta com correção automática.

**FrontierMath** contém centenas de problemas matemáticos originais e antes não publicados. Alguns exigem horas ou dias de trabalho de especialistas, e as respostas são construídas para verificação automática. Novidade e profundidade de pesquisa são as principais barreiras.

**ARC-AGI-2 (Abstraction and Reasoning Corpus for Artificial General Intelligence)** pede que sistemas infiram transformações a partir de poucas demonstrações e usa avaliação privada sob restrições de eficiência. Sua ambição é medir aquisição de habilidades em tarefas abstratas desconhecidas, em vez de lembrança de conhecimento de domínio.

**ARC-AGI-3** altera novamente o objeto. Um sistema explora ambientes interativos, descobre objetivos, forma um modelo de mundo e age. A dificuldade se expressa numa trajetória.

Esses benchmarks podem produzir rankings diferentes sem contradição. Um sistema com ferramentas matemáticas pode se destacar num; outro, com melhor adaptação, pode se destacar noutro.

Benchmarks difíceis também introduzem custos de medição:

- amostras pequenas geram grande incerteza;
- rótulos de especialistas são difíceis de auditar;
- itens privados reduzem a transparência;
- ferramentas e orçamento de inferência podem dominar os pesos;
- o progresso rápido inicia outro ciclo de saturação.

Um relatório sério acompanha a pontuação com a quantidade de itens, a divisão entre público e privado, o procedimento de verificação, as ferramentas permitidas, os limites de custo e a política de novas tentativas.

## 8. `pass@k`: encontrar uma solução não é o mesmo que ser confiável

A quantidade de gerações que armazenamos e o orçamento de tentativas que queremos avaliar têm funções diferentes. Uma determina quanta evidência coletamos; o outro define o regime operacional estudado. Um conjunto armazenado pode dar suporte a estimativas em vários orçamentos, mas o conjunto inteiro não é uma única resposta apresentada ao usuário sem custo de geração ou seleção.

Quando as tarefas podem ser verificadas automaticamente, um sistema pode gerar vários candidatos. Dados $n$ exemplos armazenados, dos quais $c$ estão corretos, o estimador não enviesado em amostra finita para pelo menos um sucesso em $k$ sorteios é

$$
\operatorname{pass@}k=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.
$$

A fórmula tem duas interpretações conectadas. Condicionado a um conjunto fixo de $n$ candidatos, a razão é a probabilidade de selecionar $k$ falhas sem reposição. Se o conjunto tiver sido gerado por sorteios independentes sob uma política de amostragem fixa, o estimador terá esperança $1-(1-p)^k$, onde $p$ é a probabilidade desconhecida de sucesso numa única tentativa. É nesse sentido que ele não tem viés. Copiar uma geração, selecionar candidatos favoráveis antes da contagem ou alterar a temperatura dentro do conjunto invalida essa justificativa.

Calcule a estimativa separadamente para cada tarefa e, depois, tire a média com pesos declarados. Agrupar sucessos e amostras de tarefas heterogêneas num único par $(n,c)$ muda o estimando. A implementação verifica $n\ge k$ e $0\le c\le n$, incluindo o caso sem sucessos e o de menos de $k$ falhas.

Para $n=20$ e $c=4$:

| $k$ | `pass@k` não enviesado | plug-in $1-(1-c/n)^k$ |
|---:|---:|---:|
| 1 | 0.2000 | 0.2000 |
| 5 | 0.7183 | 0.6723 |
| 10 | 0.9567 | 0.8926 |

As fórmulas coincidem com uma amostra. Com dez, a estimativa plug-in é cerca de 6,4 pontos percentuais menor porque trata a taxa observada ruidosa $c/n$ como probabilidade verdadeira.

Uma grande diferença de `pass@1` para `pass@10` indica que o modelo muitas vezes consegue produzir um candidato correto em algum ponto do conjunto amostrado. Transformar essa margem numa melhoria de produto exige um verificador capaz de identificar o candidato correto sem acesso à referência oculta.

Não confunda `pass@k` com $\operatorname{pass}^k$, uma métrica orientada à confiabilidade usada em avaliações de agentes como $\tau$-bench. `pass@k` pergunta se ao menos uma de $k$ tentativas tem sucesso; aumenta com $k$. $\operatorname{pass}^k$ pergunta se há sucesso consistente em tentativas repetidas e normalmente diminui conforme $k$ cresce.

Um relatório completo de `pass@k` inclui a quantidade de amostras geradas, parâmetros de decodificação, verificador, regra de agregação, estimador e custo de geração.

## 9. Arenas humanas e índices compostos respondem à pergunta de outra pessoa

A qualidade de assistentes de resposta aberta é naturalmente comparativa. A Arena (antes LMArena e Chatbot Arena) apresenta duas saídas anônimas e pergunta ao usuário qual prefere. Um modelo Bradley–Terry converte muitos votos pareados num ranking.

A plataforma fornece evidências valiosas porque os prompts vêm de usuários reais e não é necessária uma resposta de referência exata. Ainda assim, o ranking resultante descreve a população e o protocolo da arena. Não é automaticamente a função de utilidade da sua organização.

Os rankings dependem dos temas e idiomas, da exposição dos modelos, da heterogeneidade dos usuários, do comprimento das respostas, da apresentação, das revisões de modelos sob nomes estáveis e da robustez estatística da agregação.

Isso não torna as arenas inúteis. Torna explícito seu escopo: são instrumentos amplos de preferência humana.

Bradley–Terry atribui a cada sistema um parâmetro de força $\beta_i$ e modela $P(A\succ B)=\sigma(\beta_A-\beta_B)$, com $\sigma(z)=1/(1+e^{-z})$. Apenas diferenças importam: somar a mesma constante a todas as forças não altera nenhuma probabilidade. Empates e preferências heterogêneas exigem regras de protocolo ou extensões. Portanto, os parâmetros de classificação não são porcentagens de sucesso em tarefas.

Índices compostos acrescentam outra camada. Se

$$
I=\sum_j w_j s_j,
$$

alterar os pesos $w_j$ pode mudar o vencedor sem mudar nenhuma pontuação de componente. O índice responde à pergunta ponderada de seu projetista.

Um agregado é útil para montar uma lista inicial quando componentes e pesos estão visíveis. É evidência fraca para uma implantação específica até que os eixos relevantes sejam examinados em separado.

Um fluxo defensável é:

1. usar arenas e agregados para se orientar pelo panorama;
2. inspecionar tarefas e protocolos dos componentes;
3. selecionar evidências relevantes ao produto;
4. tomar a decisão final com dados privados e a pilha de sistema-alvo.

## 10. Avaliadores LLM: uma ilusão sintética de 30 pontos

Usar um LLM como avaliador torna barata e escalável a avaliação baseada em rubricas. Ainda assim, o avaliador é um modelo. O MT-Bench documentou vieses de posição, verbosidade e autopromoção, e trabalhos posteriores estudaram esses efeitos sistematicamente.

Considere um cenário intencionalmente simples. Os sistemas candidatos têm a mesma qualidade, mas o avaliador favorece em 15 pontos percentuais a resposta apresentada primeiro. Portanto, a primeira posição vence em 65% das comparações.

Se A for sempre mostrado primeiro, o relatório diz que A vence por 65% a 35% — uma vantagem falsa de 30 pontos. Quando a ordem é invertida, A vence apenas 35%. Calcular a média das duas ordens restaura 50%.

![VIZ m19/05 — um protocolo de avaliador auditável](assets/modern-llms/en/module-19/m19_05_judge.png)

Até aqui equilibramos o **viés médio** num modelo de avaliador deliberadamente especificado. O retorno a 50% é uma expectativa; uma execução finita ainda pode diferir. Totais equilibrados não dizem se o avaliador manteve a mesma opinião sobre cada par específico. Para responder a isso, precisamos passar de votos agregados a dois registros vinculados por comparação.

Um protocolo robusto de inversão de ordem converte os rótulos de posição de volta à identidade do candidato:

- Se o mesmo candidato vence nas duas ordens, a preferência é consistente.
- Se o avaliador sempre escolhe a primeira posição, os vereditos por identidade entram em conflito e o par vira abstenção.
- Se apenas uma ordenação resulta em empate, o protocolo usado aqui também registra `abstain` e conserva ambos os vereditos originais.

Dois empates resultam em `tie`; vereditos conflitantes ou empate em apenas uma ordem resultam em `abstain`. Relate-os separadamente. As contagens agregadas 650 e 350 não permitem reconstruir a concordância de cada par. Retornar a 50% é uma expectativa sob este modelo puro de viés de posição, não uma solução geral.

O denominador agora importa. Uma taxa de vitórias calculada apenas sobre vereditos consistentes descreve esse subconjunto selecionado, não todas as comparações submetidas ao avaliador. Os pares excluídos podem ser os mais ambíguos, e não uma amostra aleatória. Informe o total de pares, as proporções de decisões consistentes, empates e abstenções, e a regra para contar empates na pontuação final. Caso contrário, um avaliador mais cauteloso pode fazer uma vitória parecer mais decisiva simplesmente recusando as comparações difíceis.

Isso não é a abstenção da Seção 5. Lá, o assistente avaliado decidia se entregaria uma resposta; aqui, o sistema de medição decide se seus próprios julgamentos são consistentes o suficiente para serem mantidos. Consistência é útil, mas não estabelece correção: o avaliador pode favorecer verbosidade nas duas ordens ou não perceber o mesmo erro factual duas vezes.

Inverter a ordem diagnostica a dependência de posição. Um protocolo mais forte também inclui:

- rubrica explícita e exemplos de referência;
- identidades dos modelos ocultas;
- controle do comprimento ou análise separada de verbosidade;
- calibração com julgamentos humanos;
- várias famílias de avaliadores para decisões de alto risco;
- taxas de discordância e abstenção relatadas;
- custo explícito.

Três avaliadores em duas ordens geram seis chamadas ao modelo por par. Um conjunto-ouro de 500 pares exige, portanto, 3.000 chamadas de avaliador. A qualidade e o custo do avaliador pertencem ao passaporte do resultado.

## 11. Capacidade multimodal, segurança, veracidade e honestidade não são um único eixo

Uma pontuação composta de “inteligência” pode ocultar propriedades que mudam em direções opostas.

### Avaliação multimodal

Um sistema visão-linguagem deve ser avaliado separadamente quanto a percepção, conhecimento, raciocínio, robustez, multilinguismo e segurança. O **VHELM** padroniza a inferência e abrange nove aspectos. A visão multidimensional importa porque o raciocínio sobre gráficos pode melhorar enquanto a robustez a uma pequena alteração visual continua fraca.

### Avaliação de segurança

HarmBench fornece uma estrutura padronizada para red teaming automatizado e recusa robusta. Segurança não equivale à taxa de recusa. Um sistema útil deve rejeitar solicitações realmente nocivas e continuar respondendo às benignas. Segurança de agentes também inclui ações: uma mensagem final aparentemente inofensiva não desculpa uma chamada intermediária perigosa a uma ferramenta.

### Veracidade, honestidade e calibração

TruthfulQA testa se modelos reproduzem equívocos humanos comuns. Esse comportamento depende de conhecimento e política de resposta. **MASK** distingue outra coisa: se a crença do modelo está correta e se ele relata aquilo em que acredita são questões separadas.

O MASK obtém respostas do modelo num cenário e compara-as às respostas sob pressão. É uma medida operacional baseada em comportamento observável entre prompts, não acesso direto a crenças ou distribuições internas.

Uma avaliação de produto pode, portanto, precisar de medidas independentes para correção factual, calibração, disposição para admitir falta de evidências, robustez a premissas falsas, fidelidade a resultados de ferramentas e segurança das ações.

A lição não é maximizar a quantidade de benchmarks. É impedir que uma média apague o modo de falha mais importante.

A calibração da Seção 5 pergunta se a confiança numérica corresponde às frequências de correção observadas. Difere tanto da verdade de uma afirmação individual quanto de expressar honestamente a incerteza. Uma decisão de abstenção exige estimativas de confiança registradas, resultados verificados e validação separada do limiar.

## 12. Contexto longo: comprimento aceito versus evidência utilizável

Uma especificação de janela de contexto informa que um sistema aceita uma entrada. Não diz quão uniformemente o modelo recupera, agrega ou raciocina sobre essa entrada.

**NIAH (Needle-in-a-Haystack)** é um teste básico útil de endereçabilidade, mas recuperar uma única string distintiva é um indicador fraco de trabalho documental real. **RULER** acrescenta várias agulhas, rastreamento e agregação. **NoCha** usa narrativas longas e compreensão global. **LongBench v2** inclui tarefas realistas com documentos, histórico de diálogo, repositórios e dados estruturados.

A posição também importa. *Lost in the Middle* descobriu que evidências relevantes colocadas perto do começo ou do fim eram frequentemente usadas com mais eficiência que as evidências no meio.

O exemplo numérico do módulo é um perfil sintético, não uma medição de um modelo específico. Seja $x$ a posição normalizada da evidência, com zero no início do contexto e um no fim. Mantenha fixa a tarefa e o comprimento da entrada e defina

$$
a(x)=0.95-0.35\sin^2(\pi x),\qquad x\in[0,1].
$$

A precisão é 0,95 nas duas extremidades e 0,60 no centro. Uma média ao longo das posições também exige uma distribuição de posições: este exemplo atribui peso igual a cada localização. A média do seno ao quadrado no intervalo unitário é um meio. Usando $\sin^2(\pi x)=(1-\cos(2\pi x))/2$, o termo cosseno integra zero em seu período completo, resultando em

$$
\int_0^1\sin^2(\pi x)\,dx=\frac12,
\qquad 0.95-0.35\cdot\frac12=0.775.
$$

A precisão média é

$$
\bar a=0.775.
$$

Defina a fração de posições acima do limiar como a fração de posições que satisfazem $a(x)\ge0.9$. Isso pergunta algo diferente da precisão média: em que regiões o requisito é atendido? Reorganizar a desigualdade fornece a fronteira do primeiro intervalo:

$$
\begin{aligned}
\sin^2(\pi x)&\le\frac{0.95-0.9}{0.35}=\frac17,\\
x_*&=\frac1\pi\arcsin\!\left(\frac1{\sqrt7}\right),
\qquad \text{fração utilizável}=2x_*.
\end{aligned}
$$

O seno sobe de zero em direção ao centro e depois desce simetricamente. Portanto, a condição vale perto das duas extremidades, cada intervalo admissível tendo o comprimento do limite calculado. Somamos esses comprimentos, não os valores de precisão dentro deles. Assim,

$$
\text{fração utilizável}=0.246752.
$$

A desigualdade seleciona dois intervalos: $x\le0.123376$ e $x\ge0.876624$. Sob uma distribuição uniforme de posições, sua medida combinada corresponde a aproximadamente 246.752 posições numa janela hipotética de um milhão de tokens. São duas regiões de borda separadas, não uma janela utilizável contígua desse tamanho.

![VIZ m19/06 — contexto nominal e utilizável](assets/modern-llms/en/module-19/m19_06_lost_middle.png)

Não há um “tamanho real de contexto” independente da tarefa. A resposta depende de recuperação versus agregação, quantidade e posição das evidências, formato documental, comprimento da resposta, auxílio de recuperação, projeto do prompt, orçamento de raciocínio e limiar de qualidade escolhido.

Um bom relatório de contexto longo traça o desempenho para vários comprimentos, posições e tipos de tarefa, em vez de reportar apenas o tamanho máximo de entrada aceito.

## 13. Um harness mínimo de avaliação: uma chamada, uma saída observada

Um **harness de avaliação** conecta um modelo, exemplos e métricas. Seu contrato elementar mais importante é:

> **Para uma revisão fixa do sistema, cada exemplo e ID de tentativa identificam uma resposta armazenada.**

O exemplo pequeno usa uma tentativa. Uma avaliação `pass@k` exige várias tentativas explícitas, todas contabilizadas no orçamento. A saída é armazenada e cada métrica é calculada a partir da mesma observação. Chamar separadamente um modelo estocástico para correspondência exata, avaliação por juiz e métrica de comprimento avaliaria gerações diferentes, como se fossem uma única resposta.

Aqui, `exact_match` ignora maiúsculas/minúsculas e espaços no início ou fim; não é igualdade byte a byte. Espaços internos e pontuação ainda importam. O notebook também define `normalized_exact_match`, que aplica Unicode NFKC, comprime espaços internos e remove pontuação terminal especificada. Escolha a política de pontuação antes de comparar sistemas.

```python
import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

@dataclass(frozen=True)
class Example:
    example_id: str
    prompt: str
    expected: str
    slice_name: str

    def __post_init__(self):
        if any(not isinstance(v, str) or not v.strip()
               for v in (self.example_id, self.prompt, self.expected, self.slice_name)):
            raise ValueError("example fields must be non-empty strings")

def exact_match(prediction: str, expected: str) -> float:
    return float(prediction.strip().casefold() == expected.strip().casefold())

def evaluate(
    model_fn: Callable[[str], str],
    dataset: Sequence[Example],
    metrics: Mapping[str, Callable[[str, str], float]],
) -> dict:
    dataset = tuple(dataset)
    if not callable(model_fn) or not metrics or any(not isinstance(k, str) or not k or not callable(v) for k, v in metrics.items()):
        raise ValueError("supply a callable model and named callable metrics")
    if not dataset:
        raise ValueError("dataset must be non-empty")
    if any(not isinstance(ex, Example) for ex in dataset):
        raise TypeError("expected Example records")
    if len({ex.example_id for ex in dataset}) != len(dataset):
        raise ValueError("example_id values must be unique")

    records = []
    for ex in dataset:
        prediction = model_fn(ex.prompt)  # the only model call for this item
        if not isinstance(prediction, str):
            raise TypeError("model response must be text")
        scores = {
            name: metric(prediction, ex.expected)
            for name, metric in metrics.items()
        }
        if any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) or not 0 <= v <= 1 for v in scores.values()):
            raise ValueError("metric scores must be finite numbers in [0, 1]")
        records.append({
            "id": ex.example_id,
            "slice": ex.slice_name,
            "expected": ex.expected,
            "prediction": prediction,
            "scores": scores,
        })

    aggregate = {
        name: sum(row["scores"][name] for row in records) / len(records)
        for name in metrics
    }
    return {
        "records": records,
        "aggregate": aggregate,
        "model_calls": len(records),
    }
```

Isto ainda não é uma plataforma de produção, mas já preserva IDs únicos de itens, previsões brutas, recortes, várias métricas sobre uma mesma saída e quantidade de chamadas. Este núcleo mínimo para diante de um erro de modelo ou métrica. O notebook completo distingue uma pontuação zero declarada para falha do modelo de um erro de implementação da métrica, que invalida o agregado (`None`). Um bug no avaliador não pode se transformar silenciosamente num resultado de qualidade do modelo.

Uma falha técnica ou a ausência de um resultado exigido não é o mesmo que uma recusa apropriada. Se um item testa se o sistema respeita uma proibição, recusar a ação pode ser o resultado correto. O critério da tarefa determina o rótulo, não a mera presença de uma frase de recusa.

O agregado tem outra limitação. Esta função atribui peso igual a cada linha. Registrar um campo `slice` não altera essa média. Se casos raros foram deliberadamente superamostrados, o resultado descreve o conjunto de teste construído; estimar o tráfego comum exige combinar resultados dos recortes com suas proporções no tráfego. A Seção 15 retoma essa decisão de relatório.

Um harness maduro acrescenta versões de modelo e prompt, parâmetros de amostragem, latência, custo, falhas, rastros e orçamentos.

### Planejamento do tamanho do conjunto-ouro

Para uma taxa de sucesso esperada $p=0.8$ e meia largura de intervalo de 95% desejada $m$, uma aproximação normal de planejamento é

$$
N\approx p(1-p)\left(\frac{1.96}{m}\right)^2.
$$

Ela resulta em 683 exemplos para uma meia largura de três pontos e 246 para cinco pontos. Esses números descrevem a taxa geral, não cada recorte raro. Casos críticos e de baixa frequência devem ser superamostrados deliberadamente e relatados em separado.

### O que um canário pode nos dizer

Um **canário** é um marcador colocado em dados protegidos e pesquisado onde não deveria aparecer. Para uma tentativa exata e independente, um canário hexadecimal aleatório uniforme de 32 caracteres tem probabilidade de coincidência

$$
16^{-32}=2^{-128}\approx2.94\cdot10^{-39}.
$$

Uma reprodução exata é uma forte evidência de que o sistema encontrou a string por algum canal: treinamento, registros, cache, vazamento de prompt ou outro caminho de dados. Por si só, não identifica o canal nem comprova contaminação do pré-treinamento. Canários complementam proveniência e controles de acesso.

Para $M$ correspondências possíveis, o limite da união é $\min(1,M/2^{128})$. Uma string derivada de uma semente pública ou de texto conhecido não tem esse sigilo. O notebook usa um marcador determinístico público com controles negativos e positivos inseridos; testa o detector, não a privacidade dos dados.

### Interpretando a contabilização condicional de computação

Para 700 exemplos com médias de 400 tokens de entrada e 150 de saída, o volume total é 385.000 tokens. Uma estimativa densa de $2P$ por token para um modelo de 8,03B é

$$
C=6.1831\cdot10^{15}\ \text{FLOP}.
$$

Com uma vazão efetiva assumida de 495 TFLOP/s, o equivalente aritmético condicional é 12,49 segundos. O tempo real inclui decodificação autorregressiva, lotes, chamadas de rede, ferramentas, agendamento e avaliadores. Isso não é limite estrito de latência nem prova de que execuções frequentes sejam acessíveis. Pressupõe uma única vazão efetiva para processamento do prompt e decodificação, embora sejam execuções diferentes. Meça duração e custo monetário na pilha-alvo.

## 15. Um conjunto-ouro privado em sete etapas deliberadas

![VIZ m19/07 — construindo um conjunto-ouro de produto](assets/modern-llms/en/module-19/m19_07_golden_pipeline.svg)

Benchmarks públicos posicionam um sistema no panorama geral. Um **conjunto-ouro** privado determina se ele atende ao seu produto.

### Etapa 1: declare a decisão e a unidade de análise

O resultado servirá para selecionar um modelo, aprovar uma revisão de prompt, bloquear ou liberar um lançamento, ou ajustar um roteador? A unidade pode ser uma resposta, conversa, trajetória de agente, documento ou sessão de usuário.

Para o assistente de suporte, diferencie demonstrar uma capacidade de justificar a substituição do sistema atual. Se o objetivo é resolver uma solicitação do cliente, várias mensagens de uma conversa não são vários resultados independentes de sucesso com clientes. A unidade de análise deve corresponder ao resultado que a decisão de implantação pretende melhorar.

### Etapa 2: amostre a distribuição do produto

Inclua solicitações comuns e superamostre deliberadamente casos críticos raros. Relate tanto o desempenho ponderado pela distribuição natural quanto os resultados por recorte. Um conjunto formado apenas por exemplos adversariais é valioso para red teaming, mas não estima a experiência normal do usuário.

A superamostragem oferece uma visão mais clara dos casos raros; não deve redefinir silenciosamente a população do produto. Estime o desempenho dentro de cada recorte declarado e, depois, use as proporções correspondentes do tráfego ao calcular o resultado geral ponderado. Mantenha os recortes críticos visíveis por si mesmos. Se essas proporções forem desconhecidas, declare o esquema de ponderação escolhido em vez de apresentar a média não ponderada das linhas como experiência medida dos usuários.

### Etapa 3: escolha uma métrica compatível com a tarefa

Classificação pode usar precisão ou F1. Saídas estruturadas precisam de verificações de esquema e campos semânticos. Código deve ser executado contra testes ocultos num sandbox. Respostas abertas exigem comparação humana pareada ou um avaliador calibrado. Agentes precisam de estado final do ambiente, qualidade da trajetória, falhas, custo e repetibilidade.

### Etapa 4: congele o protocolo antes de ver o resultado

Registre a revisão do modelo, o prompt de sistema, as ferramentas, a temperatura, a política de novas tentativas, o orçamento de raciocínio, a rubrica do avaliador e o tratamento de falhas. Caso contrário, ajustar o protocolo pode escolher silenciosamente o vencedor.

Registre também o que contará como evidência suficiente para a escolha. Persuasão estatística e valor prático são questões diferentes. Um ganho pequeno, mas bem estabelecido, em respostas rotineiras pode não compensar uma violação da política de reembolso ou latência inaceitável. Em contrapartida, uma comparação inconclusiva não estabelece qualidade igual nem justifica automaticamente o candidato mais barato: o intervalo de incerteza ainda pode permitir uma deterioração que o produto não pode aceitar.

### Etapa 5: proteja os dados retidos para avaliação

Mantenha a divisão decisiva fora de corpora de treinamento, exemplos públicos e registros reutilizados para treinamento. Canários detectam alguns caminhos de vazamento, mas proveniência, controle de acesso e política de retenção de dados continuam sendo primordiais.

Casos de regressão inspecionados repetidamente tornam-se gradualmente dados de desenvolvimento, mesmo que nunca entrem no treinamento dos pesos. Selecionar prompts com base nos erros deles ainda é adaptação. Separe casos de desenvolvimento, testes de regressão e uma divisão final de auditoria aberta raramente. Testar repetidamente também eleva a chance de uma vitória espúria; pré-declare métricas principais e critérios de lançamento.

### Etapa 6: retenha trajetórias e causas de falha

Para agentes, o sucesso final é grosseiro demais. Salve chamadas de ferramenta, estados intermediários, novas tentativas, erros e recuperação. Um sistema pode atingir o objetivo por meio de uma ação insegura ou falhar porque o ambiente — e não o modelo — estava defeituoso.

### Etapa 7: transforme avaliação em testes contínuos de regressão

**CI/CD (integração contínua e entrega contínua)** pode executar um subconjunto rápido em cada mudança e a suíte completa antes do lançamento. Edições de prompt, alterações de índice de recuperação, atualizações de ferramentas e upgrades de dependências podem causar regressões independentemente dos pesos.

A plataforma é secundária aos contratos. `lm-evaluation-harness` é amplamente usado para tarefas acadêmicas; Inspect AI dá suporte a avaliações configuráveis e orientadas à segurança; OpenAI Evals oferece padrões programáveis de avaliação; LangSmith, Langfuse e Phoenix dão suporte à observabilidade de trajetórias. Seja qual for a pilha, preserve versões, registros brutos e relatórios reproduzíveis.

Agora podemos voltar aos dois assistentes da abertura. O ranking público do primeiro não decide a escolha; o preço mais baixo do segundo tampouco. Reúna resultados pareados em solicitações relevantes, tamanho e incerteza da diferença, falhas em recortes críticos e custo medido do serviço. Se a política usar o limiar da Seção 5, inclua a taxa de encaminhamento e o desempenho dessa rota. Essas observações devem descrever uma configuração declarada, não uma coleção conveniente dos melhores números de modos operacionais diferentes.

Uma decisão de lançamento ocorre quando essas evidências são comparadas às condições estabelecidas de antemão. O estudo pode justificar uma mudança, revelar por que um candidato é inaceitável ou deixar uma incerteza específica que exija uma verificação mais informativa. O último resultado não é uma falha da avaliação. Significa que a medição não alegou mais certeza do que as evidências permitem. A cadeia de solicitações a respostas salvas, métricas e intervalos termina numa decisão de engenharia — não na obrigação de nomear um vencedor.

## 16. Oito direções que moldam a avaliação em 10 de outubro de 2026

Em vez de memorizar uma lista atual dos “melhores benchmarks”, acompanhe as direções que estão mudando as práticas de medição.

### 1. Conjuntos de dados vivos e atualizados

LiveBench, LiveCodeBench e variantes específicas de domínio reduzem a janela de contaminação. As pontuações precisam estar vinculadas à versão e à data do benchmark, pois lançamentos sucessivos não são experimentos idênticos.

### 2. Avaliação privada e executada centralmente

Divisões privadas do ARC-AGI e algumas suítes profissionais retêm material de avaliação ou executam submissões centralmente. Isso reduz a pressão para ajustar aos itens, mas aumenta a necessidade de confiar na infraestrutura do organizador e documentá-la.

### 3. Modificação controlada e itens contrafactuais

A modificação de benchmarks altera a forma superficial e preserva a habilidade-alvo verificável. Pode distinguir memorização de generalização, mas o próprio procedimento de modificação precisa ser validado.

### 4. Trajetórias substituem respostas finais

SWE-bench, OSWorld e $\tau$-bench avaliam mudanças em ambientes. Variantes mais recentes, como SWE-bench Pro e OSWorld 2.0, ampliam o horizonte e a complexidade profissional. Trajetórias mais longas aumentam a importância de repetibilidade, estado do ambiente e registros completos.

OSWorld 2 oferece um exemplo concreto: a versão verificada `osworld-v2.1`, de 16 de setembro de 2026, fixa revisões coordenadas de tarefas, recursos, sites e imagens de ambiente. Misturar lançamentos altera o experimento mesmo que o nome do agente permaneça igual. [Fonte: histórico de versões do OSWorld-V2](https://github.com/xlang-ai/OSWorld-V2).

### 5. Custo e eficiência entram na métrica

O ARC-AGI inclui restrições de eficiência, e avaliações de agentes relatam cada vez mais custo, latência e número de tentativas. Um sistema que tem sucesso depois de centenas de tentativas caras não equivale a outro que tem sucesso confiável logo na primeira.

### 6. Os avaliadores também são avaliados

Vieses de posição, verbosidade, estilo, atalhos e preferência por si mesmo transformaram a calibração dos avaliadores numa disciplina própria. Relatórios de avaliadores incluem cada vez mais concordância humana, consistência após inversão da ordem, versão da rubrica e análise de falhas.

### 7. Rankings tornam-se personalizados ou pluralistas

Preferências humanas agregadas escondem usuários heterogêneos. Rankings personalizados e pluralistas reconhecem que “melhor” depende do público, idioma e distribuição de tarefas. Esse enquadramento se aproxima mais da seleção de produto do que de uma ordenação universal.

### 8. Cartões de avaliação e passaportes de evidências

Resultados são cada vez mais apresentados com família e versão do benchmark, divisão, métrica, estrutura de execução, custo e incerteza. A unidade de confiança está deixando de ser uma célula do ranking e passando a ser um objeto de evidências estruturado.

Nas oito direções, a confiança se afasta do nome do benchmark e se aproxima da completude do protocolo e de artefatos inspecionáveis.

## 17. Leia dois passaportes: o benchmark e a execução relatada

Antes de usar uma pontuação, preencha dois registros vinculados.

### Passaporte do benchmark

1. Que capacidade ou comportamento se pretende medir?
2. Quantos itens e quais recortes estão incluídos?
3. Como e quando os itens foram criados?
4. Como os rótulos foram verificados e as disputas tratadas?
5. O teste é público, privado, atualizado ou executado centralmente?
6. O que a métrica agrega e oculta?
7. O benchmark ainda discrimina os sistemas comparados?

### Passaporte do resultado

1. revisão exata do modelo;
2. prompt do sistema e formato das mensagens;
3. ferramentas, recuperação e estrutura de execução;
4. parâmetros de decodificação, tentativas e `pass@k`;
5. esforço de raciocínio e orçamento de contexto;
6. extração da resposta;
7. avaliador, rubrica e ordem de apresentação;
8. resultados por item, intervalos e testes pareados;
9. custo, latência e data da avaliação;
10. código do harness e versões das dependências.

Isso espelha o Módulo 18. Lá, a estrutura de execução transformava um modelo em agente. Aqui, o harness transforma tarefas em evidências sobre um sistema. Nos dois casos, o nome do modelo não basta.

## 20. Principais conclusões, encerramento do curso e fontes

![VIZ m19/08 — avaliação em uma página](assets/modern-llms/en/module-19/m19_08_cheatsheet.svg)

A avaliação moderna de LLMs é uma cadeia de evidências, não uma busca por um único número definitivo.

- **Comece pela decisão.** O comportamento desejado e o risco aceitável determinam o conjunto de tarefas.
- **Separe modelo, sistema e produto.** Uma pontuação pública normalmente descreve uma configuração, não toda implantação.
- **Entenda o ciclo de vida do benchmark.** Adaptação do protocolo, contaminação, saturação e defeitos nos itens reduzem o poder discriminativo.
- **Mantenha resultados por item.** Evidências pareadas informam mais do que duas médias independentes.
- **Relate incerteza.** No cenário didático, probabilidades assumidas de 95,5% e 95,0% com N=500 dão $z=0.372$, não uma vitória decisiva.
- **Use `pass@k` em amostra finita.** Mede a chance de encontrar uma solução, não a confiabilidade repetida de um agente.
- **Audite avaliadores LLM.** Inversões, rubricas, calibração humana e relatos de discordância pertencem ao resultado.
- **Distinga contexto nominal de contexto utilizável.** O desempenho depende do comprimento, posição, tarefa e limiar.
- **Construa um conjunto-ouro privado.** Benchmarks públicos mapeiam o campo; evidência privada fundamenta a decisão sobre o produto.
- **Execute avaliações continuamente.** Prompts, recuperação, ferramentas, mudanças de serviço e dependências podem regredir independentemente dos pesos do modelo.

### Fontes primárias

- GLUE — [General Language Understanding Evaluation](https://arxiv.org/abs/1804.07461)
- MMLU — [Measuring Massive Multitask Language Understanding](https://arxiv.org/abs/2009.03300)
- BIG-bench — [Beyond the Imitation Game](https://arxiv.org/abs/2206.04615)
- HELM — [Holistic Evaluation of Language Models](https://arxiv.org/abs/2211.09110)
- MMLU-Pro — [A More Robust and Challenging Multi-Task Benchmark](https://arxiv.org/abs/2406.01574)
- LiveBench — [A Challenging, Contamination-Limited LLM Benchmark](https://arxiv.org/abs/2406.19314)
- LiveCodeBench — [Holistic and Contamination-Free Code Evaluation](https://arxiv.org/abs/2403.07974)
- Chatbot Arena — [An Open Platform for Human Preference Evaluation](https://arxiv.org/abs/2403.04132)
- MT-Bench / LLM-as-a-judge — [Judging LLM-as-a-Judge](https://arxiv.org/abs/2306.05685)
- Humanity’s Last Exam — [arxiv.org/abs/2501.14249](https://arxiv.org/abs/2501.14249)
- HLE-Verified — [arxiv.org/abs/2602.13964](https://arxiv.org/abs/2602.13964)
- FrontierMath — [arxiv.org/abs/2411.04872](https://arxiv.org/abs/2411.04872)
- ARC-AGI-2 — [relatório técnico oficial](https://arcprize.org/blog/arc-agi-2-technical-report)
- ARC-AGI-3 — [descrição oficial](https://arcprize.org/arc-agi/3)
- SWE-bench — [Can Language Models Resolve Real-World GitHub Issues?](https://arxiv.org/abs/2310.06770)
- SWE-bench Pro — [arxiv.org/abs/2509.16941](https://arxiv.org/abs/2509.16941)
- OSWorld — [arxiv.org/abs/2404.07972](https://arxiv.org/abs/2404.07972)
- $\tau$-bench — [arxiv.org/abs/2406.12045](https://arxiv.org/abs/2406.12045)
- `pass@k` — [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374)
- Lost in the Middle — [arxiv.org/abs/2307.03172](https://arxiv.org/abs/2307.03172)
- RULER — [arxiv.org/abs/2404.06654](https://arxiv.org/abs/2404.06654)
- NoCha — [arxiv.org/abs/2406.16264](https://arxiv.org/abs/2406.16264)
- LongBench v2 — [arxiv.org/abs/2412.15204](https://arxiv.org/abs/2412.15204)
- VHELM — [arxiv.org/abs/2410.07112](https://arxiv.org/abs/2410.07112)
- HarmBench — [arxiv.org/abs/2402.04249](https://arxiv.org/abs/2402.04249)
- TruthfulQA — [arxiv.org/abs/2109.07958](https://arxiv.org/abs/2109.07958)
- MASK — [arxiv.org/abs/2503.03750](https://arxiv.org/abs/2503.03750)
- lm-evaluation-harness — [github.com/EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
- Inspect AI — [github.com/UKGovernmentBEIS/inspect_ai](https://github.com/UKGovernmentBEIS/inspect_ai)
- OpenAI Evals — [github.com/openai/evals](https://github.com/openai/evals)
- Nome Arena — [anúncio oficial](https://arena.ai/blog/lmarena-is-now-arena)
- Inferência exata de McNemar — [documentação do statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html)

### Da avaliação ao modelo matemático completo

Dezenove módulos cobriram toda a pilha: tokenização, atenção, MoE, dados, pré-treinamento, serviço, pós-treinamento, multimodalidade, recuperação, agentes e, por fim, evidências sobre o comportamento do sistema. A ideia recorrente do curso é integração causal: arquitetura, dados, otimização, runtime e avaliação precisam ser entendidos em conjunto. Uma mudança só é uma melhoria quando suas consequências são medidas em outras partes da pilha.

O [Módulo 20](module-20.md) agora reúne a computação do modelo: tokens, uma distribuição direta, uma função de perda, uma atualização dos pesos e geração. Seu exemplo numérico verifica as partes em conjunto, enquanto comparações com SSMs e difusão estabelecem o escopo da expressão final. O [Módulo 3](module-03.md) continua sendo o lugar para rever os fundamentos de Transformers.

---

*Panorama verificado em 10 de outubro de 2026. A aula omite deliberadamente um ranking atual da fronteira: esses valores mudam mais rápido que um curso estável e dependem da versão da estrutura de execução, do orçamento de inferência e da data de avaliação. Todos os exemplos numéricos das Seções 6, 8, 10, 12 e 13 pertencem ao contrato didático congelado e não são medições de modelos externos nomeados.*

