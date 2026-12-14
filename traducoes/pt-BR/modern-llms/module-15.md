# Módulo 15. Modelos de raciocínio e computação no momento do teste

> **Sobre este módulo.** Os módulos anteriores aprimoraram o modelo antes da implantação: o pré-treinamento construiu a política-base, o ajuste fino supervisionado moldou sua interface e o aprendizado baseado em feedback alterou quais saídas ele prefere. Este módulo estuda outra alavanca. Mesmo com os pesos fixos, o sistema pode dedicar mais computação a uma solicitação específica. Pode prolongar um caminho de solução, amostrar várias alternativas, verificá-las ou encaminhar prompts difíceis para um procedimento mais caro.
>
> Esses mecanismos costumam ser agrupados sob o termo *computação no momento do teste*, mas cada um oferece algo diferente. Uma trajetória mais longa aprofunda uma busca. Candidatos em paralelo ampliam a distribuição de busca. Um verificador transforma a geração de candidatos em seleção. Um controlador adaptativo decide em quais prompts vale a pena pagar por cada tipo de trabalho.
>
> Vamos considerar juntos a qualidade e o custo dos sistemas. Por isso, acompanharemos os tokens de raciocínio até a latência de decodificação, os FLOPs, a memória KV e a concorrência. Os números de serviço são cenários didáticos explícitos, não alegações de desempenho sobre um fornecedor ou acelerador específico.
>
> **Para estudar mais.** Todo o conteúdo necessário a este módulo é desenvolvido aqui. O curso complementar *RL para LLMs* aprofunda RLVR, GRPO, treinamento orientado por verificadores e ambientes interativos, especialmente nos módulos 9 e 10. *Teoria da Informação para ML* oferece um tratamento mais amplo de ensembles, incerteza e valor de observações adicionais.

## Percursos de leitura

**Primeira leitura.** Acompanhe as §§1–5 e depois leia as §§6–7 para entender a diferença entre encontrar um candidato correto e selecioná-lo. Continue pelas §§8–12 e §§15–17. Inicialmente, as tabelas servem para mostrar o que muda à medida que o orçamento aumenta. Use a [§18](/courses/modern-llms/module-15/tests/) para verificar se você consegue identificar o gerador, o verificador e o custo do trabalho de cada um.

**Segunda leitura.** Derive as probabilidades nas §§6–7, reproduza os cálculos das §§10–12 e execute a §13 junto com o [notebook da §14](/courses/modern-llms/module-15/notebooks/). Faça os [exercícios da §19](/courses/modern-llms/module-15/exercises/), prestando atenção às regras para empates, à independência e à diferença entre um limite de orçamento e o consumo efetivo.

**Consulta.** As §§4 e 17 fornecem uma lista para comparar APIs; a §15 compara contratos de verificação. Os exemplos de APIs registram condições observadas em uma data específica e não representam uma classificação permanente de modelos.

Os pré-requisitos são probabilidade condicional, a contabilidade do cache KV do Módulo 10 e a distinção entre SFT e RL dos Módulos 13–14. RLVR significa aprendizado por reforço com recompensas verificáveis, como uma checagem de resposta exata ou testes executáveis. Neste módulo, um sinal de verificação relacionado também orientará a inferência enquanto os pesos do modelo permanecem fixos.

---

## 1. Um segundo eixo de escala

Precisamos definir quatro termos antes de comparar políticas. Uma **trajetória** é uma sequência de ações intermediárias que termina em uma resposta. Um **candidato** é o resultado de uma tentativa que pode ser comparado com outros. Um **verificador** confere ou pontua o candidato; um **seletor** usa essas evidências para escolher uma resposta. Em **best-of-N**, o sistema gera $N$ candidatos e retorna aquele com a melhor classificação segundo uma regra especificada. “Melhor” é determinado por essa regra, que pode divergir da correção.

Em geral, avaliamos um modelo de linguagem grande como se ele tivesse uma única chance: entra um prompt e sai uma conclusão. Essa convenção oculta uma escolha importante de projeto. Também podemos perguntar o desempenho do mesmo modelo treinado quando lhe permitimos gastar mais computação no problema apresentado.

Há três maneiras gerais de gastar esse orçamento.

- **Aprofundar.** Continuar uma trajetória, revisar uma etapa intermediária, executar um plano mais longo ou intercalar raciocínio e ferramentas.
- **Ampliar.** Produzir candidatos independentes, talvez com um ou vários agentes, e depois agregá-los ou selecionar um.
- **Alocar de forma adaptativa.** Dar um caminho curto às entradas fáceis e reservar a busca mais cara para solicitações que pareçam difíceis ou incertas.

As três abordagens precisam de uma regra de decisão. Uma cadeia longa precisa de uma condição de parada. Um conjunto de candidatos precisa de um seletor. Um sistema adaptativo precisa de um sinal que indique se vale a pena fazer mais trabalho.

Por isso, escalar a inferência não significa simplesmente “aumentar a inteligência”. É um algoritmo para alocar um recurso finito. Snell et al. mostraram que a alocação mais eficaz variava bastante conforme a dificuldade do prompt. Na configuração experimental dos autores, o roteamento com computação ótima usou a computação de teste com eficiência mais de quatro vezes maior que uma referência simples de best-of-N. Em uma avaliação com FLOPs equiparados e um subconjunto de tarefas, um modelo menor também superou outro catorze vezes maior. São resultados específicos do estudo, mas a lição geral é que **a política de alocação faz parte do método**. [Snell et al., 2024](https://arxiv.org/abs/2408.03314)

![VIZ m15/01 — o segundo eixo de escala](assets/modern-llms/en/module-15/m15_01_timeline.svg)
*Dos primeiros sistemas públicos de raciocínio aos contratos de inferência controláveis e adaptativos.*

---

## 2. De trajetórias mais longas a controles explícitos

Prompts de cadeia de pensamento, consistência automática e fluxos de gerar e testar são anteriores à geração atual de modelos de raciocínio. A mudança entre 2024 e 2026 foi mais específica: o treinamento dos modelos e as interfaces de produto passaram a tratar a computação de inferência como um recurso que podia ser escalado deliberadamente.

O anúncio do o1 pela OpenAI, em setembro de 2024, descreveu a melhora de desempenho em dois eixos: mais computação de aprendizado por reforço durante o treinamento e mais tempo dedicado ao raciocínio no momento do teste. O artigo público não divulgou a receita completa, mas apresentou a escala na inferência como uma afirmação central, em vez de um truque de prompt. [OpenAI, 2024](https://openai.com/index/learning-to-reason-with-llms/)

O DeepSeek-R1 apresentou uma descrição de treinamento muito mais inspecionável em janeiro de 2025. O R1-Zero usou aprendizado por reforço em grande escala com sinais verificáveis, sem uma fase supervisionada preliminar. O modelo desenvolveu soluções mais longas, comportamento de autocorreção e correções de rumo, mas também apresentou problemas de legibilidade e mistura de idiomas. O pipeline completo do R1 combinou dados de inicialização a frio, RL focado em raciocínio, amostragem por rejeição, novo SFT e objetivos de RL mais abrangentes. [DeepSeek-R1, 2025](https://arxiv.org/abs/2501.12948)

Em **11 de outubro de 2026**, controles de inferência já eram comuns em APIs de modelos, mas seus contratos não eram padronizados.

- **GPT-6.1 Sol** aceita níveis de esforço `low`, `medium` (padrão), `high`, `xhigh` e `max`. Não aceita `none` nem `minimal`.
- **Claude Opus 5.5** usa raciocínio adaptativo. Nesse modelo, `budget_tokens` manual e a desativação do raciocínio não estão disponíveis. O nível de esforço e a exibição do conteúdo intermediário são controles separados.
- **Gemini 3.8 Flash pela API Interactions** aceita `generation_config.thinking_level` com os valores `low`, `medium` ou `high`. O padrão é `medium`. O nome do campo pertence a essa superfície específica da API.
- **Kimi K3** sempre raciocina e aceita `low`, `high` e `max` em `reasoning_effort`. O padrão documentado é `max`.
- Segundo o desenvolvedor, **Inkling** foi treinado para permitir o controle do esforço de raciocínio. Essa afirmação descreve esse modelo e não estabelece um padrão comum para outras APIs.

Os nomes dos níveis são próprios de cada API. Uma configuração `high` não implica uma contagem comum de tokens, uma meta de latência, um algoritmo de busca ou uma regra de cobrança. A documentação informa quais controles existem, mas raramente revela toda a computação interna. [API OpenAI](https://developers.openai.com/api/docs/models/gpt-6.1-sol) · [Anthropic](https://platform.claude.com/docs/en/build-with-claude/thinking) · [API Gemini](https://ai.google.dev/gemini-api/docs/thinking) · [Kimi K3](https://platform.kimi.ai/docs/guide/kimi-k3-quickstart) · [Inkling](https://thinkingmachines.ai/news/introducing-inkling/)

A mudança histórica importante não foi o início da emissão de textos intermediários pelos modelos. Foi a possibilidade de **configurar a profundidade do raciocínio, a amplitude da busca e o roteamento como parâmetros do sistema em produção**.

---


## 3. Três ideias antigas por trás da computação no momento do teste

Os sistemas modernos de raciocínio recombinam vários padrões clássicos.

### Computação interruptível

Um algoritmo interruptível (*anytime*) retorna cedo uma resposta utilizável e a aprimora enquanto houver recursos disponíveis. Busca, planejamento e otimização numérica têm exemplos desse tipo. Um modelo de raciocínio bem projetado deve oferecer a mesma propriedade: o tempo adicional deve ser opcional, e o sistema precisa poder parar com um resultado coerente.

Um limite de tokens, por si só, não cria um algoritmo interruptível. Um corte rígido pode deixar uma derivação inacabada ou impedir que haja uma resposta final. Um controlador prático pode reter o melhor candidato verificado até então e devolvê-lo quando o orçamento acabar. Assim, uma tentativa nova e incompleta não apaga um resultado utilizável que já existe.

### Busca estocástica repetida

Se uma tentativa tem alguma probabilidade de sucesso diferente de zero, reinícios independentes aumentam a chance de surgir um caminho bem-sucedido. É a mesma intuição que fundamenta ensembles e busca aleatorizada. Ainda assim, um conjunto que contém uma resposta correta só é útil se o sistema conseguir identificá-la.

### Gerar e testar

Síntese de programas, demonstração de teoremas e planejamento muitas vezes separam a proposta da validação. Gere um candidato, execute um compilador, testes unitários, um núcleo de prova ou um simulador e mantenha o que passar. Essa configuração é especialmente atraente quando a geração é incerta, mas a verificação é barata e exata.

O mapeamento é direto:

- o raciocínio sequencial é uma forma de aprofundar a busca;
- várias conclusões formam um ensemble estocástico;
- um verificador fornece a regra de aceitação ou classificação;
- um controlador adaptativo é uma metapolítica sobre essas escolhas.

![VIZ m15/02 — profundidade, amplitude e adaptação](assets/modern-llms/en/module-15/m15_02_modes.svg)
*Três maneiras de gastar computação na inferência: aprofundar um caminho, ampliar o conjunto de candidatos ou rotear de modo adaptativo.*

---

## 4. O que caracteriza um modelo de raciocínio?

A expressão pode ser interpretada de forma exagerada. Uma cadeia de texto visível não garante um registro fiel da computação interna, e uma cadeia oculta não é automaticamente mais rigorosa. Usaremos uma definição funcional:

> Um **modelo de raciocínio** é treinado ou implantado de modo que computação adicional antes da resposta final possa ser usada de forma produtiva.

É útil distinguir o modelo treinado do procedimento que o utiliza. Os pesos determinam quais continuações estão disponíveis para certo contexto. O procedimento de inferência determina qual contexto a próxima etapa recebe, quantas tentativas são feitas e quais evidências selecionam o resultado. Permitir mais tempo não especifica nenhuma dessas decisões por si só. A seção 8 acompanhará essa distinção em uma única trajetória que evolui.

Essa propriedade tem várias dimensões separáveis.

**Representação.** O trabalho intermediário pode ser exposto, oculto, resumido, colocado em um campo específico da mensagem ou representado por assinaturas opacas necessárias à continuidade. Um token `<think>` no template de chat estabelece um formato, não garante uma capacidade.

**Controle.** O usuário pode especificar um alvo de tokens, selecionar um nível de esforço, ativar um modo adaptativo ou não ter controle direto algum.

**Topologia.** Aumentar o esforço de um único modelo e iniciar vários trabalhadores são escolhas diferentes. Uma configuração `max` não especifica a quantidade de candidatos em paralelo. A Meta descreve o Muse Spark 1.1 como compatível com planejamento e delegação em estruturas de execução de agentes. Quando a estrutura escolhida delega tarefas, a avaliação deve contabilizar a computação de todos os trabalhadores. Isso descreve o comportamento oferecido pelo sistema e não estabelece a arquitetura interna do modelo. [Muse Spark 1.1](https://ai.meta.com/blog/introducing-muse-spark-meta-model-api/)

**Contabilização.** Tokens de raciocínio podem consumir o limite de saída e ser cobrados mesmo quando apenas um resumo fica visível. O Gemini informa separadamente o uso de tokens de pensamento nos metadados e cobra os tokens de raciocínio gerados subjacentes. [API Gemini](https://ai.google.dev/gemini-api/docs/thinking)

**Estado entre turnos.** Algumas APIs exigem que a aplicação devolva mensagens completas do assistente, assinaturas de pensamento ou itens de raciocínio após chamadas a ferramentas. Descartar esses campos pode eliminar estado útil ou violar o protocolo.

Uma comparação adequada exige mais do que um rótulo de esforço. Ela precisa informar a profundidade de uma trajetória, o número de tentativas paralelas, a regra de seleção, o contrato de visibilidade e o modelo de contabilização.

---

## 5. O que o DeepSeek-R1 nos ensina sobre o treinamento de raciocínio

O DeepSeek-R1 é útil porque seu relatório separa um resultado exploratório de RL de um sistema implantável em várias etapas.

No Módulo 14, usamos essa receita para explicar como o treinamento altera uma política. Aqui, a pergunta é outra: que comportamentos o treinamento precisa tornar disponíveis para que etapas adicionais de inferência sejam úteis? Aumentar um limite permite mais trabalho, mas não ensina por si só o modelo a verificar um resultado nem a escolher outro caminho.

### R1-Zero como experimento controlado

O checkpoint inicial é o DeepSeek-V3-Base pré-treinado. A expressão “sem SFT preliminar” descreve a etapa de pós-treinamento de raciocínio. O conhecimento linguístico e as representações já existem. O experimento não treina um modelo de linguagem do zero usando apenas recompensas.

O R1-Zero não recebeu um aquecimento supervisionado que lhe ensinasse como deveria ser uma solução longa. Ele foi otimizado por aprendizado por reforço com recompensas verificáveis e restrições de formatação. Durante o treinamento, as soluções ficaram mais longas e passaram a exibir comportamentos como verificar trabalho anterior e tentar outro caminho.

A conclusão defensável não é que um modelo de linguagem tenha adquirido cognição humana. É mais restrita: **uma política pode descobrir estratégias computacionais no nível dos tokens quando a exploração é combinada com uma recompensa informativa e verificável**.

O experimento também revelou o custo de otimizar a correção isoladamente. As saídas podiam ser difíceis de ler, mudar de idioma ou usar um formato inconveniente. Um assistente útil precisa tanto de comportamento para resolver problemas quanto de uma interface estável para as pessoas.

### O pipeline completo do R1

A receita completa acrescenta várias etapas:

1. um pequeno conjunto de SFT de inicialização a frio para produzir raciocínios legíveis;
2. aprendizado por reforço focado em raciocínio;
3. coleta de trajetórias bem-sucedidas do checkpoint de RL, seguida de SFT do DeepSeek-V3-Base com essas trajetórias e uma mistura de dados mais ampla;
4. aprendizado por reforço adicional para objetivos gerais de utilidade, segurança e seguimento de instruções.

Essa receita ajuda a superar a falsa escolha entre SFT e RL. Dados supervisionados estabelecem um formato utilizável. O RL explora sob uma recompensa. Trajetórias selecionadas viram novos dados. Um pós-treinamento mais amplo restaura o contrato completo de interação.

![VIZ m15/03 — a receita do DeepSeek-R1](assets/modern-llms/en/module-15/m15_03_r1_pipeline.svg)
*O R1-Zero isola o mecanismo de RL; o DeepSeek-R1 o combina com dados de inicialização a frio e pós-treinamento mais amplo.*

---

## 6. Escala paralela, exemplo resolvido A: a votação pode piorar antes de melhorar

Antes de contar votos, defina a que cada voto se refere. Duas respostas podem chegar ao mesmo resultado por caminhos de raciocínio completamente diferentes. A consistência automática agrega as respostas finais, não cópias idênticas de todo o texto de raciocínio. Por isso, extraímos uma resposta de cada trajetória e normalizamos formas equivalentes antes de contar. Os caminhos podem ser diversos mesmo quando as conclusões coincidem. [Wang et al., 2022](https://arxiv.org/abs/2203.11171)

Suponha que uma resposta amostrada de forma independente esteja correta com probabilidade

$$
p=0.4.
$$

Quando está errada, ela se distribui uniformemente entre seis alternativas incorretas distintas. Amostramos $N$ respostas e retornamos a resposta normalizada mais frequente.

A resposta correta é menos provável que todos os erros somados, mas é mais provável que qualquer resposta incorreta individual. A votação compara as opções separadamente, sem agrupar todos os erros em uma única classe oposta. Por isso, uma taxa individual de acerto inferior à metade não descarta, por si só, uma votação por pluralidade útil.

Ainda falta especificar o procedimento. O que ocorre quando várias respostas empatam na maior contagem? Vamos comparar duas regras exatas:

- **empate conta como falha:** a resposta correta precisa ser a única moda;
- **escolha aleatória entre as modas:** sorteamos uniformemente entre todas as respostas empatadas em primeiro lugar.

Uma **alternativa** (*distractor*) é uma resposta incorreta. A **moda** é a opção mais frequente. Trata-se de uma votação por pluralidade. A vencedora não precisa receber mais da metade dos votos. Seja $c_i$ a contagem de ocorrências da resposta $i$, reservando o índice 0 para a resposta correta. Então $q_0=0.4$ e $q_1=\dots=q_6=0.1$. A independência dá a probabilidade multinomial

$$
P(c_0,\ldots,c_6)=\frac{N!}{\prod_{i=0}^{6}c_i!}\prod_{i=0}^{6}q_i^{c_i},
\qquad \sum_{i=0}^{6}c_i=N.
$$

O termo com fatoriais conta quantas sequências produzem as mesmas contagens. Para a regra estrita, somamos as probabilidades dos resultados que satisfazem $c_0>\max_{i>0}c_i$. Para o desempate aleatório, incluímos também resultados em que a resposta correta empata em primeiro lugar, ponderando-os por $1/k$ quando $k$ opções dividem a liderança.

Para $N=3$, a resposta correta precisa aparecer duas ou três vezes para ser a única moda. Uma verificação independente é, portanto, $3p^2(1-p)+p^3=0.352$. Com amostras maiores, uma moda única pode vencer sem maioria absoluta, então é necessário considerar o vetor completo de contagens.

A enumeração dos resultados multinomiais fornece:

| $N$ | Sucesso com moda única | Desempate aleatório |
|---:|---:|---:|
| 1 | 0.400 | 0.400 |
| 3 | 0.352 | 0.472 |
| 5 | 0.509 | 0.596 |
| 9 | 0.671 | 0.737 |
| 17 | 0.857 | 0.889 |

Para $N=3$, a probabilidade de empate entre as opções mais frequentes é 0.48. Sob a regra estrita, três amostras são piores que uma. Não é um paradoxo. É um lembrete de que o tratamento de empates faz parte do algoritmo.

Um protocolo reproduzível de consistência automática também precisa definir a normalização das respostas. `0.5`, `1/2` e `50%` são equivalentes? Expressões algebricamente equivalentes são convertidas para uma forma canônica? As saídas de código são comparadas como texto ou por execução? Pequenas escolhas de implementação podem dominar o ganho aparente de amostragens extras.

![VIZ m15/04 — votação e verificação](assets/modern-llms/en/module-15/m15_04_maj_vs_verifier.png)
*Políticas exatas de votação, cobertura do oráculo e seleção por um verificador ruidoso.*

O estudo *Large Language Monkeys* mostrou que amostragens repetidas podem ampliar a cobertura em faixas muito grandes de contagens de amostra. Em domínios verificáveis automaticamente, a cobertura pode se traduzir diretamente em tarefas resolvidas. Quando a seleção depende de votação por maioria ou de modelos de recompensa imperfeitos, o seletor pode atingir um platô enquanto o gerador continua produzindo candidatos corretos. [Brown et al., 2024](https://arxiv.org/abs/2407.21787)

---

## 7. Exemplo resolvido B — Cobertura não é precisão da seleção

A votação usa a frequência como aproximação da correção. Um verificador usa evidências sobre o próprio candidato. Antes de modelarmos um verificador imperfeito, precisamos estabelecer um limite superior.

Para tentativas independentes, cada uma com probabilidade de sucesso $p$, a probabilidade de pelo menos um entre $N$ candidatos estar correto é

$$
P_{\mathrm{cobertura}}(N)=1-(1-p)^N.
$$

Com $p=0.4$:

| $N$ | Cobertura pelo oráculo |
|---:|---:|
| 1 | 0.400 |
| 3 | 0.784 |
| 5 | 0.922 |
| 9 | 0.990 |
| 17 | 0.9998 |

Essa curva indica o que um oráculo *poderia* recuperar. Ela não diz se um modelo de classificação real encontrará o candidato correto.

Considere um verificador de aprovação ou rejeição com **taxa de verdadeiros positivos (TPR)** igual a 0,90. Ele aceita um candidato correto com probabilidade 0,90. Sua **taxa de falsos positivos (FPR)** é 0,05. Ele aceita um candidato incorreto com probabilidade 0,05. Condicionalmente à correção, as verificações são independentes entre candidatos. Escolhemos uniformemente entre os candidatos aceitos. Se nenhum passar, escolhemos uniformemente em todo o conjunto gerado. Essa política precisa resulta em:

| $N$ | Precisão com verificador ruidoso |
|---:|---:|
| 1 | 0.400 |
| 3 | 0.728 |
| 5 | 0.851 |
| 9 | 0.913 |
| 17 | 0.923 |

O limite fica perto de 0,923, acima da TPR de 0,90 do verificador. Para entender por quê, definimos $a$ como a probabilidade de um candidato qualquer ser aceito e $q$ como a taxa de correção entre os candidatos aceitos:

$$
a=p\,\mathrm{TPR}+(1-p)\,\mathrm{FPR},\qquad
q=\frac{p\,\mathrm{TPR}}{a}.
$$

Há dois caminhos mutuamente exclusivos até a saída do seletor. Quando a probabilidade de aceitação está estritamente entre zero e um, a probabilidade de todos os candidatos serem rejeitados é $(1-a)^N$. Caso contrário, pelo menos um passa. Como as tentativas são independentes e seguem a mesma distribuição, a escolha uniforme entre os aceitos tem probabilidade $q$ de estar correta. O filtro altera a composição desse conjunto. O seletor não ordena os candidatos aceitos entre si.

Se todos forem rejeitados, a alternativa selecionada será um candidato rejeitado. Sua probabilidade de estar correta é $p(1-\mathrm{TPR})/(1-a)$, e não o valor inicial $p$, pois a rejeição agora também fornece informação. Somando as probabilidades ponderadas pelos dois caminhos, temos

$$
S_N
=q\left[1-(1-a)^N\right]
+\frac{p(1-\mathrm{TPR})}{1-a}(1-a)^N,
\qquad 0<a<1.
$$

A probabilidade total de haver um candidato correto é a soma de suas partes aceita e rejeitada. Usando essa decomposição e simplificando, chegamos à expressão compacta para $a>0$:

$$
S_N=q+(p-q)(1-a)^{N-1}.
$$

O expoente diminui em uma unidade pela simplificação da probabilidade condicional, não porque um candidato tenha escapado da verificação. Para $a=1$, aplique diretamente a regra: todos são aceitos, então a escolha uniforme mantém a taxa de sucesso original. Se $a=0$, nada é aceito e $S_N=p$.

Neste exemplo, $a=0.39$ e $q=0.36/0.39=12/13\approx0.92308$. Um candidato dá $S_1=p$. Um conjunto grande converge para $q$. TPR é a probabilidade de aceitar dado que o candidato está correto; $q$ inverte essa condição. Confundi-las altera o limite previsto.

Com taxas constantes e TPR maior que FPR, esse modelo melhora monotonicamente. Para o desempenho cair quando a busca aumenta, é necessário algum mecanismo adicional, como selecionar uma pontuação ruidosa extrema ou buscar ativamente candidatos que explorem o verificador. O segundo caso se parece com a exploração de recompensas discutida no Módulo 14.

Também é preciso ter cuidado com a hipótese de independência. Erros perfeitamente correlacionados não geram ganho de cobertura. Além disso, mesmo que as tentativas sejam independentes em cada tarefa, não se pode substituir a acurácia média das tarefas na fórmula de cobertura. Se metade das tarefas tiver $p=0$ e metade tiver $p=0.8$, a média será 0,4, mas a cobertura com três tentativas será $0.5[1-(1-0.8)^3]=0.496$, e não 0.784. A dificuldade da tarefa é compartilhada entre suas tentativas.

Uma hierarquia razoável de verificação é:

1. um verificador formal ou uma regra executável determinística;
2. testes unitários e restrições explícitas;
3. um processo especializado ou modelo de resultados;
4. um avaliador geral baseado em LLM, com critérios documentados;
5. votação quando não houver um sinal mais forte.

Um avaliador baseado em LLM não deve substituir um compilador ou núcleo de prova apenas por conveniência.

---

## 8. Escala sequencial e ampliação forçada do orçamento

A inferência paralela reinicia a busca. A inferência sequencial dá a uma trajetória mais espaço para evoluir.

Por que outra etapa ajudaria se os parâmetros do modelo não mudaram? Lembre-se da computação autorregressiva do Módulo 3. A próxima previsão depende do prompt e da continuação já produzida. Um resultado intermediário, uma decomposição escolhida ou uma contradição detectada passam a fazer parte do contexto das etapas seguintes. A mesma função aprendida agora é aplicada a uma entrada diferente.

A sequência pode, portanto, servir como registro de trabalho. Etapas posteriores podem usar resultados produzidos antes. Isso não torna o registro correto nem faz com que sua formulação descreva fielmente toda a computação interna. A ressalva da seção 4 continua valendo. Ela explica de onde pode vir o benefício: uma etapa adicional útil trabalha com um estado em evolução, em vez de apenas repetir uma conclusão anterior.

Continuar uma solução e verificar uma solução concluída trazem benefícios diferentes. A continuação desenvolve as hipóteses atuais. Uma chamada de verificação recebe o candidato e uma tarefa distinta: testá-lo em relação à pergunta ou às evidências de ferramentas. O mesmo modelo pode fazer as duas chamadas, mas as entradas e as funções são diferentes. Um limite de saída maior não substitui essa organização.

O artigo s1 fornece uma demonstração clara. Os autores selecionaram 1.000 exemplos difíceis, diversos e de alta qualidade sobre raciocínio, ajustaram o Qwen2.5-32B-Instruct e depois controlaram o comprimento do raciocínio sem atualizar os pesos. O procedimento de **ampliação forçada do orçamento** (*budget forcing*) permitia:

- prolongar um rastro acrescentando `Wait` quando o modelo tentava terminar;
- encurtá-lo forçando a transição para a resposta final.

Na configuração relatada para o AIME 2024, aumentar o orçamento elevou o resultado do s1-32B de 50% para 57%. Isso é uma evidência sobre um modelo e um protocolo de avaliação, não uma lei segundo a qual toda tarefa melhora a cada token adicional. [Muennighoff et al., 2025](https://arxiv.org/abs/2501.19393)

A intervenção altera a decodificação e mantém os pesos fixos. Em vez de encerrar, o modelo recebe outra oportunidade de aplicar as operações aprendidas. Pode derivar algo novo ou encontrar uma solução que havia deixado passar. A palavra `Wait`, porém, não fornece fatos externos ausentes nem garante que a continuação será produtiva. Uma chamada de ferramenta ou uma fonte recuperada altera as evidências no contexto por outro mecanismo.

A computação sequencial pode sustentar várias políticas: continuar a derivação atual, inserir verificações explícitas, revisitar um ponto de ramificação, alternar entre planejamento e execução de ferramentas ou parar cedo quando as evidências forem suficientes.

Revisitar uma ramificação não apaga necessariamente os tokens já emitidos. Uma única trajetória pode rejeitar em texto uma hipótese anterior e seguir por outra direção. Um controlador externo pode, em vez disso, iniciar outro ramo a partir de um estado salvo. Em ambos os casos, o procedimento precisa especificar o contexto da próxima tentativa e o que será preservado do resultado anterior. Um orçamento maior, por si só, não organiza essa revisão.

Um sistema maduro precisa saber parar tanto quanto precisa saber continuar. Escalar a inferência inclui aprender quando **não** prosseguir.

## 9. Modos de falha do raciocínio prolongado

Tokens adicionais só são úteis quando mudam a computação em uma direção produtiva.

**Pensar demais.** O modelo pode chegar rapidamente à resposta correta e depois revisá-la para uma resposta errada. Estudos empíricos encontraram relações não monotônicas entre o comprimento da cadeia e a precisão. Às vezes, selecionar rastros mais curtos supera usar rastros mais longos. O efeito depende do modelo, da tarefa e do protocolo de seleção. [Hassid et al., 2025; v2 de 2026](https://arxiv.org/abs/2505.17813)

O comprimento e a correção podem estar correlacionados porque tarefas mais difíceis levam a tentativas mais longas. Comparar trajetórias para o mesmo prompt reduz esse fator de confusão, mas não atribui aleatoriamente o comprimento: em parte, o próprio modelo escolhe quando parar. Para estimar o efeito de um orçamento adicional, atribua orçamentos diferentes aos mesmos prompts, repita as amostragens e mantenha fixo o protocolo de seleção.

É aqui que a ideia de computação interruptível da seção 3 se torna útil. O candidato mais recente não precisa substituir o melhor resultado verificado até então. Reter um resultado permite interromper uma continuação improdutiva sem perder a resposta anterior. Essa proteção depende da confiabilidade da regra de comparação. Se um verificador preferir por engano a revisão, guardar a resposta antiga não garante que ela será devolvida.

**Continuação redundante.** O modelo pode repetir a mesma hipótese sem criar um novo estado de busca.

**Acúmulo de erros.** Uma premissa falsa no início passa a fazer parte do contexto e influencia cada etapa posterior. A fluência pode aumentar enquanto a correção diminui.

**Exploração do verificador.** Um processo de busca pode otimizar qualquer sinal que receba. Se o verificador recompensa uma forma persuasiva, uma busca mais longa pode encontrar mais erros convincentes.

O [notebook do módulo (§14)](/courses/modern-llms/module-15/notebooks/) contém uma ilustração deliberadamente sintética. Tarefas difíceis melhoram com orçamento adicional, enquanto a precisão em tarefas fáceis acaba diminuindo. As curvas demonstram um mecanismo possível. Não são medições de um modelo implantado.

![VIZ m15/05 — parada na busca executável](assets/modern-llms/en/module-15/m15_05_paradigms.svg)
*Busca executável de polinômios: chamadas reais e custo de duas regras de parada. O laboratório é explicado na §14.*

![VIZ m15/06 — limites e modos de falha](assets/modern-llms/en/module-15/m15_06_pitfalls.svg)
*Falhas observáveis da busca: erros correlacionados, verificação fraca, continuação improdutiva, truncamento e custo.*

---

## 10. Exemplo resolvido C — Uma escala ilustrativa de orçamentos

Os rótulos de esforço dos provedores não correspondem a uma contagem universal de tokens. Para analisar o custo do sistema, usaremos um cenário explícito do curso, sem fingir que estamos reconstruindo uma API.

Hipóteses:

- um decodificador denso com $8.03\times10^9$ parâmetros;
- velocidade de decodificação sequencial fixada em 209,4 tokens por segundo, como hipótese do curso;
- 512 tokens para uma resposta-base curta;
- orçamentos ilustrativos de 1 mil, 4 mil, 16 mil e 64 mil tokens gerados.

Uma aproximação comum para o trabalho de multiplicação pelas matrizes de pesos densas é

$$
C_{\text{decodificação}}\approx 2N_pT,
$$

e a latência sem lotes é

$$
t\approx\frac{T}{209.4}.
$$

| Faixa ilustrativa | Tokens | Latência | Estimativa de FLOPs das multiplicações pelas matrizes de pesos | Em relação a 512 tokens |
|---|---:|---:|---:|---:|
| Base curta | 512 | 2,45 s | $8.22\times10^{12}$ | 1× |
| Pequena | 1.000 | 4,78 s | $1.61\times10^{13}$ | 1,95× |
| Média | 4.000 | 19,10 s | $6.42\times10^{13}$ | 7,81× |
| Grande | 16.000 | 76,41 s | $2.57\times10^{14}$ | 31,25× |
| Muito grande | 64.000 | 305,64 s | $1.03\times10^{15}$ | 125× |

O fator dois conta a multiplicação e a adição como duas operações. A aproximação $2N_pT$ é útil quando predominam as multiplicações pelas matrizes de pesos. Ela não inclui o processamento do prompt, os produtos de atenção sobre um contexto crescente, as ferramentas nem a verificação. A arquitetura também afeta quais parâmetros realizam operações. Não se pode simplesmente substituir aqui a contagem total de parâmetros armazenados de um modelo MoE.

A latência linear decorre da hipótese de uma taxa constante de 209,4 tokens/s. A vazão real de decodificação depende do comprimento do contexto, do tamanho dos lotes e da carga. A fila e o prefill também aumentam o tempo da solicitação. Um sistema com vários candidatos deve contar inclusive as tentativas descartadas. Ainda assim, o cálculo transmite a escala da troca: cinco segundos e cinco minutos permitem interações diferentes.

Por isso, profundidade e amplitude devem ser comparadas sob um orçamento definido. Tentativas concorrentes podem reduzir a espera em relação a executá-las uma após a outra, mas o trabalho total continua somando e várias continuações precisam manter estado ativo. Uma única cadeia longa preserva as dependências sequenciais. Igualar a contagem de tokens gerados não iguala a latência da resposta nem o pico de memória. A próxima seção isola o custo de memória, em vez de tratá-lo como outra medida de velocidade.

Estender uma trajetória de 2 mil para 8 mil tokens acrescenta

$$
\Delta t=\frac{8000-2000}{209.4}\approx28.65\text{ s}.
$$

A equação de custo não permite decidir se esse acréscimo vale a pena. Para isso, é preciso medir empiricamente a curva de qualidade na carga de trabalho pretendida.

---

## 11. Exemplo resolvido D — O custo KV de um pensamento

Considere um decodificador com atenção plena que retém todo o histórico. Nesse modelo, cada token gerado acrescenta vetores K e V em todas as camadas de atenção.

Considere um modelo ilustrativo com 32 camadas, largura KV de 1.024 por camada e armazenamento bf16. Os bytes KV por token são

$$
M_{\text{token}}
=2\;(K,V)\times32\times1024\times2
=131072\text{ bytes}=128\text{ KiB}.
$$

| Comprimento do raciocínio | KV por solicitação |
|---:|---:|
| 512 | 0,0625 GiB |
| 1 mil | 0,122 GiB |
| 4 mil | 0,488 GiB |
| 16 mil | 1,953 GiB |
| 64 mil | 7,8125 GiB |

A tabela contabiliza KV apenas para **tokens gerados**, mantendo o histórico completo nas 32 camadas. Um prompt com $P$ tokens altera o total para $128(P+T)$ KiB. Com $P=4096$ e $T=4000$, isso corresponde a $0,98828125$ GiB, em vez de $0,48828125$ GiB para a continuação sem o prompt. Arquiteturas com janela de atenção ou híbridas exigem contabilidade por camada. Prefixos compartilhados podem reduzir o armazenamento físico entre candidatos.

Os limites abaixo pressupõem um prefixo de entrada de comprimento zero e um dispositivo didático com **80 GiB** de capacidade disponível. Essa é uma hipótese explícita de capacidade, não uma conversão da especificação comercial de todo dispositivo anunciado como “80 GB”.

Os pesos bf16 de um modelo de 8,03 bilhões de parâmetros ocupam cerca de 14,96 GiB. Se todos os bytes restantes em um dispositivo de 80 GiB fossem dedicados ao KV, os limites superiores seriam 1.040 solicitações simultâneas de 512 tokens, 532 de 1 mil, 133 de 4 mil, 33 de 16 mil e apenas 8 de 64 mil tokens.

Esses números não são previsões de vazão. Eles omitem ativações, fragmentação, estado do escalonador, formação de lotes e reserva do tempo de execução. Reservar 8 GiB reduz os valores para comprimentos de 1 mil a 64 mil para 467, 116, 29 e 7. Ainda assim, o cálculo revela a ordem de grandeza: passar de 512 para 64 mil tokens reduz em cerca de 130 vezes o limite de concorrência determinado pelo KV.

Por isso, as técnicas de serviço do Módulo 10 — alocação paginada, quantização de KV, transferência para armazenamento externo e armazenamento em camadas — tornam-se centrais para cargas de trabalho de raciocínio, em vez de otimizações opcionais.

![VIZ m15/07 — a economia do raciocínio longo](assets/modern-llms/en/module-15/m15_07_economics.png)
*Tempo de decodificação presumido, memória KV com e sem prompt e limite de concorrência determinado apenas pelo KV.*

---

## 12. Exemplo resolvido E — Por que a alocação adaptativa importa

Até aqui, comparamos maneiras de gastar um orçamento definido. Mas todas as solicitações precisam receber o mesmo orçamento desde o início? Comecemos com um caso ideal, em que sabemos antecipadamente o orçamento necessário. O cálculo revelará a oportunidade. Depois, perguntaremos o que um controlador real precisaria saber para aproveitá-la.

Suponha uma carga de trabalho com três classes:

- 70% de solicitações fáceis que precisam de cerca de 500 tokens;
- 20% de solicitações médias que precisam de 4.000 tokens;
- 10% de solicitações difíceis que precisam de 32.000 tokens.

Suponha que cada orçamento atribuído seja totalmente consumido e que o roteador identifique perfeitamente a classe de cada tarefa. Um limite máximo uniforme custa 32.000 tokens por solicitação. Já a mistura roteada custa

$$
\mathbb{E}[T]
=0.7(500)+0.2(4000)+0.1(32000)
=4350.
$$

A razão é

$$
\frac{32000}{4350}\approx7.36.
$$

Este cálculo pressupõe um roteador perfeito e o consumo integral de cada orçamento atribuído. Um limite máximo não é consumo. Um modelo autorizado a usar 32.000 tokens pode parar bem antes disso. Uma comparação real precisa medir os tokens efetivamente usados e a qualidade, incluindo o trabalho necessário para decidir o roteamento.

Um controlador implantado não observa a classe oculta usada no cálculo. Ele pode tomar dois tipos de decisão. O **roteamento inicial** escolhe um modo com base no prompt e em características baratas, antes de começar a resolver. O **controle sequencial** inicia com trabalho limitado e reavalia a situação. Um candidato, uma resposta de ferramenta ou uma verificação fornece evidências indisponíveis no início.

A dificuldade é relativa ao modelo e ao procedimento disponíveis. Uma resposta incompleta pode precisar de uma derivação mais longa, mas talvez esteja presa a uma hipótese inicial ou careça de evidências. Continuar, iniciar outra tentativa e consultar uma ferramenta disponível enfrentam obstáculos distintos. Chamar tudo de “difícil” não informa ao controlador por qual ação vale a pena pagar. A distinção entre revisões sequenciais, tentativas independentes e busca guiada por verificadores também é importante no estudo que abriu este módulo. [Snell et al., 2024](https://arxiv.org/abs/2408.03314)

Entre os sinais possíveis estão um classificador barato de dificuldade, a incerteza após uma primeira tentativa curta, a concordância entre amostras, um limiar do verificador ou um sinal do ambiente, como a aprovação nos testes. Alguns podem orientar o roteamento inicial; outros só existem depois que o sistema já realizou algum trabalho.

A primeira simulação do notebook calcula previamente todos os rótulos e pontuações dos candidatos. Em seguida, pergunta quantas entradas uma política inspecionaria antes de alcançar uma pontuação 0,82 ou esgotar 16 tentativas. Nessa mistura fixa, ela inspeciona 4,02 candidatos em média e alcança precisão de 0,886, em comparação com 0,632 em uma única tentativa e 0,940 selecionando entre os dezesseis candidatos. São comparações entre políticas usando os mesmos dados. A simulação vetorizada, por si só, não economiza chamadas ao gerador.

O limiar 0,82 pertence à escala de pontuação do verificador. Escrever esse número não demonstra que haja probabilidade igualmente alta de a resposta aceita estar correta. Para essa interpretação, seria necessário ter evidências que relacionassem as pontuações aos resultados em dados apropriados. Um limiar útil também pode se comportar de outra forma quando a mistura de tarefas ou o gerador de candidatos muda.

Interprete os três resultados como uma troca, não como uma melhora gratuita. A parada antecipada usa menos candidatos e supera uma única tentativa, mas fica abaixo da seleção entre todo o conjunto. Ela para quando sua regra considera suficientes as evidências, embora um candidato ainda não visto possa ser melhor. A utilidade dessa troca depende do erro permitido, da latência e do custo, não apenas do número médio de tentativas.

Um laboratório separado de busca por programas gera candidatos dentro do ciclo e realmente interrompe chamadas futuras. A [§14](/courses/modern-llms/module-15/notebooks/) explica o experimento. A distinção determina o que foi economizado: a inspeção de entradas já calculadas ou uma geração que deixou de ocorrer. Neste último caso, a verificação e a decisão de parar ainda consomem tempo e devem entrar na contabilidade de ponta a ponta.

Escolha limiares ou orçamentos em uma partição de calibração e avalie a política congelada em tarefas reservadas. A primeira partição ajuda a selecionar uma troca. A segunda testa essa escolha fixa. Ajustar a regra usando as respostas do teste final tornaria a comparação otimista.

A inferência adaptativa é, portanto, um problema de classificação e controle sob ruído. Um roteador pode desperdiçar computação em entradas fáceis ou parar cedo demais em tarefas difíceis. O custo desses erros faz parte da avaliação.

O orçamento deixa de ser apenas um limite inicial. Cada evidência nova pode alterar a escolha entre parar, continuar, tentar outro candidato e verificar melhor um candidato existente. A próxima chamada útil não precisa gerar outra solução. Às vezes, o gargalo está na seleção, e não na geração. Por isso, vamos examinar o verificador mais de perto.

---

## 13. Código de nível 1: deixando explícitas as hipóteses de seleção e custo

A primeira função calcula a cobertura do oráculo. Deliberadamente, ela não tenta modelar um seletor.

```python
"""Coverage, noisy selection and scoped inference accounting."""
import math
from dataclasses import dataclass

def positive_count(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(name + " must be a positive integer")

def probability(value, name):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(name + " must be finite and lie in [0, 1]")

def oracle_coverage(p_correct, n):
    """At least one success in n independent, identically distributed attempts."""
    positive_count(n, "n")
    probability(p_correct, "p_correct")
    if p_correct == 1:
        return 1.0
    return -math.expm1(n * math.log1p(-p_correct))

def noisy_selection(p, n, tpr, fpr):
    """Uniform accepted candidate; uniform pool fallback if none are accepted."""
    positive_count(n, "n")
    for name, value in (("p", p), ("tpr", tpr), ("fpr", fpr)):
        probability(value, name)
    acceptance = p*tpr + (1-p)*fpr
    if acceptance == 0 or n == 1:
        return p
    precision = p*tpr/acceptance
    if acceptance == 1:
        return precision
    log_survival = (n-1)*math.log1p(-acceptance)
    # A non-negative mixture avoids cancellation for tiny probabilities.
    return p*math.exp(log_survival) + precision*(-math.expm1(log_survival))

@dataclass(frozen=True)
class ReasoningCost:
    parameters: float = 8.03e9
    tokens_per_second: float = 209.4
    layers: int = 32
    kv_width: int = 1024
    bytes_per_element: int = 2

    def __post_init__(self):
        for name in ("parameters", "tokens_per_second"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be finite and positive")
        for name in ("layers", "kv_width", "bytes_per_element"):
            positive_count(getattr(self, name), name)

    @property
    def kv_bytes_per_token(self):
        return 2*self.layers*self.kv_width*self.bytes_per_element

    def estimate(self, tokens, prompt_tokens=0):
        positive_count(tokens, "tokens")
        if isinstance(prompt_tokens, bool) or not isinstance(prompt_tokens, int) or prompt_tokens < 0:
            raise ValueError("prompt_tokens must be a non-negative integer")
        return dict(decode_seconds=tokens/self.tokens_per_second,
                    parameter_matmul_flops=2*self.parameters*tokens,
                    generated_kv_gib=self.kv_bytes_per_token*tokens/2**30,
                    total_kv_gib=self.kv_bytes_per_token*(tokens+prompt_tokens)/2**30)

scenario = ReasoningCost()
assert abs(noisy_selection(.4, 17, .9, .05)-.923)<.001
assert oracle_coverage(1e-18, 1) > 0  # direct 1-(1-p)**n loses this value
assert noisy_selection(1e-18, 1, 1, 0) == 1e-18
assert math.isclose(noisy_selection(1e-18, 2, 1, 0), 2e-18, rel_tol=1e-15)
```

A expressão logarítmica de cobertura mantém a precisão em probabilidades muito pequenas. O cálculo direto de `1-(1-p)**n` pode resultar em zero para $p=10^{-18}$ e $n=1$ com aritmética comum de ponto flutuante. A função de seleção implementa a forma fechada da seção 7. Contagens e dimensões precisam ser inteiros; `True` não é um orçamento válido.

O objeto de custo separa o KV recém-gerado do KV total, que inclui o prompt. Seu campo `parameter_matmul_flops` estima o trabalho das multiplicações pelas matrizes de pesos, enquanto `decode_seconds` pressupõe uma taxa fixa. Nenhum dos campos mede uma solicitação completa de serviço.

---

## 15. Famílias de verificadores

Um verificador não é um único tipo de componente arquitetural. Tarefas diferentes permitem evidências diferentes.

As seções 6 e 7 fixaram uma regra de seleção. Na seção 12, uma pontuação serviu para decidir quando parar. Agora precisamos perguntar quando essa pontuação fica disponível e quais decisões pode apoiar. Um veredito sobre uma resposta concluída ajuda a escolher um resultado final. O feedback sobre uma etapa intermediária pode redirecionar a busca antes de pagarmos por toda a tentativa.

Os nomes a seguir classificam aspectos distintos da verificação. A distinção entre resultado e processo descreve o que está sendo avaliado. “Generativo” descreve como o veredito é produzido, possivelmente por meio de uma análise antes do token de veredito. O raciocínio dentro do avaliador é outra propriedade desse procedimento. As categorias podem se sobrepor. Elas não representam gerações mutuamente exclusivas de modelos de recompensa.

### Verificações executáveis exatas

Um compilador, uma suíte de testes unitários, um sistema de álgebra simbólica, um núcleo de provas ou um simulador de ambiente pode fornecer um sinal transparente. Essas verificações ainda podem ser incompletas. Testes não cobrem todos os comportamentos, mas sua semântica costuma ser mais clara que a de um avaliador aprendido.

O resultado certifica a propriedade efetivamente verificada. Compilar com sucesso não equivale a atender ao requisito do usuário, e passar por uma suíte finita não prova o comportamento para todas as entradas. Verificações executáveis são valiosas porque a condição é explícita. Saber se ela cobre a tarefa inteira é outra questão.

### Modelos de recompensa pelo resultado

Um modelo de resultado pontua uma solução completa. Os rótulos são relativamente baratos, mas o feedback é esparso. Uma pontuação baixa não identifica a etapa que falhou.

Isso se encaixa em um procedimento simples de best-of-N. Os candidatos já existem, e o sistema precisa escolher um deles. Porém, uma tentativa longa malsucedida já consumiu seu orçamento de geração. Uma pontuação pelo resultado pode impedir que ela seja devolvida, mas não recupera o trabalho gasto para produzi-la.

### Modelos de recompensa pelo processo

Um PRM pontua etapas intermediárias. O estudo *Let's Verify Step by Step* lançou o PRM800K, que contém 800.000 rótulos humanos no nível de cada etapa, e relatou que a supervisão do processo superou a supervisão do resultado no contexto matemático estudado. Esse feedback pode orientar a busca e eliminar caminhos incorretos mais cedo. Nesse estudo, ele exigiu que pessoas anotassem soluções matemáticas. [Lightman et al., 2023](https://arxiv.org/abs/2305.20050)

A anotação humana não é um requisito que defina um PRM. O Math-Shepherd, por exemplo, constrói rótulos para supervisão do processo automaticamente. Mudar a origem dos rótulos não elimina a necessidade de avaliar se eles acompanham etapas válidas de raciocínio e generalizam para novos problemas. [Wang et al., 2024](https://arxiv.org/abs/2312.08935)

Quando a busca consulta o PRM antes da conclusão, a pontuação pode ajudar a decidir qual ramo receberá mais trabalho. O benefício não é apenas obter feedback mais detalhado. A decisão chega a tempo de alterar o gasto de recursos. Ainda assim, a pontuação não escolhe a ação por conta própria. O controlador precisa decidir quanto confiar nela. Uma rejeição falsa pode podar um caminho útil, e verificações frequentes acrescentam custo. Um PRM também pode ordenar soluções concluídas, portanto a pontuação por etapa, por si só, não especifica um algoritmo de busca. [Snell et al., 2024](https://arxiv.org/abs/2408.03314)

### Verificadores generativos

O GenRM formula a verificação como previsão do próximo token. O modelo pode produzir uma crítica, enquanto a probabilidade de um token de veredito fornece a pontuação. Isso permite usar cadeia de pensamento e amostragem repetida no próprio verificador. Nos protocolos do artigo, os experimentos publicados melhoraram a seleção Best-of-N em relação a várias referências discriminativas. Não devemos generalizar esse resultado para todos os domínios. [Zhang et al., 2024](https://arxiv.org/abs/2408.15240)

A sequência adicional passa a ser usada para verificar uma solução proposta, em vez de resolver o problema original. A amostragem repetida pode ampliar o conjunto de candidatos ou produzir várias avaliações do mesmo candidato. Neste segundo caso, gastamos computação sem que o gerador de respostas faça uma nova tentativa. Esse custo deve ser contabilizado junto ao da geração, e o benefício deve ser medido pela resposta final selecionada, não pelo comprimento ou poder de persuasão da crítica.

### Modelos de recompensa com raciocínio

O RM-R1 trata a avaliação como uma tarefa de raciocínio. Ele gera rubricas ou análises antes do veredito e usa uma receita em duas etapas que combina destilação de rastros de raciocínio e RLVR. É uma família de pesquisa com artefatos publicados, não uma etapa obrigatória para toda modelagem de recompensas. [Chen et al., 2025](https://arxiv.org/abs/2505.02387)

![VIZ m15/08 — famílias de verificadores](assets/modern-llms/en/module-15/m15_08_verifier_stack.svg)
*Contratos de verificação: regras executáveis, modelos de resultado e de processo, avaliadores generativos e modelos de recompensa com raciocínio.*

O RL de raciocínio é mais direto quando as recompensas podem ser verificadas objetivamente. Escrita criativa, aconselhamento e estética não têm uma única resposta correta. Nesses casos, um verificador aprendido representa uma preferência ou uma rubrica, em vez de correção matemática.

Isso nos traz de volta à alocação adaptativa. Se o sistema raramente propõe um candidato utilizável, gerar mais candidatos pode ajudar. Se bons candidatos já aparecem, mas a seleção não os identifica, vale considerar investir mais em verificação. Nenhum dos dois gastos é melhor por definição. Compare o procedimento completo, avaliando a qualidade do resultado e as chamadas pagas em ambos os componentes.

---

## 16. Destilando rastros de raciocínio

A DeepSeek publicou seis modelos densos R1-Distill, de 1,5B a 70B parâmetros, treinados com dados gerados pelo R1. O lançamento tornou visível um caminho prático: soluções longas bem-sucedidas de um professor forte podem virar dados supervisionados para um aluno menor. [DeepSeek-R1, 2025](https://arxiv.org/abs/2501.12948)

Um aluno pode absorver:

- o formato superficial da decomposição;
- operações intermediárias recorrentes;
- hábitos de verificação e revisão;
- distribuições de comprimento e estilo;
- heurísticas de domínio representadas nos rastros.

A destilação atualiza os pesos do aluno. Seus dados podem ensinar novos conhecimentos, representações e procedimentos. Portanto, o checkpoint inicial não é um limite imutável de capacidade. O aluno não recebe os parâmetros do professor nem uma garantia de comportamento equivalente. Capacidade, qualidade e diversidade dos dados, objetivo de treinamento e distribuição de avaliação afetam o resultado.

Isso difere da seção 8. Ampliar a inferência com pesos fixos muda o trabalho de uma solicitação. A destilação muda a função usada nas solicitações futuras. As duas abordagens se beneficiam de soluções verificadas, mas gastam computação em etapas diferentes.

Convém distinguir três alegações:

1. **transferência de formato:** o modelo produz um rastro de raciocínio organizado;
2. **transferência de procedimento:** aplica padrões presentes nos dados de treinamento;
3. **generalização fora da distribuição:** precisa ser testada em novas famílias de tarefas e depende da capacidade do modelo, da diversidade dos dados e do objetivo de treinamento.

Um modelo “destilado para raciocínio” deve, portanto, ser avaliado por seus próprios méritos, incluindo qualidade, eficiência de tokens, calibração e modos de falha.

![VIZ m15/09 — destilação de raciocínio](assets/modern-llms/en/module-15/m15_09_distill_2026.svg)
*Rastros do professor transferem procedimentos úteis por meio de atualizações dos pesos. O aluno resultante precisa de avaliação separada.*

---

## 17. Lendo o passaporte de um modelo

Em 11 de outubro de 2026, saber que um modelo “oferece suporte a raciocínio” não basta para implantá-lo. Um passaporte útil responde pelo menos a sete perguntas.

1. **Como o raciocínio é ativado?** Está sempre ligado, é adaptativo, selecionado por nível de esforço ou controlado por uma meta de tokens? Pode ser desativado?
2. **Que tipo de computação escala?** Uma trajetória mais longa, vários candidatos, subagentes ou uma combinação?
3. **O que fica visível?** Rastros completos, resumos, um campo separado, assinaturas opacas ou apenas a resposta final?
4. **O que é cobrado e limitado?** Os tokens de raciocínio contam como saída e consomem `max_tokens`? Aparecem nos metadados de uso?
5. **Como isso interage com ferramentas?** O cliente precisa preservar mensagens completas do assistente, assinaturas ou itens de raciocínio entre chamadas?
6. **Quais são as consequências para o sistema?** Meça a latência mediana e de cauda, o comprimento do raciocínio, o tamanho da memória KV e a concorrência na carga de trabalho real.
7. **Como a qualidade foi comparada?** Com custos, tempos de parede ou quantidades de tokens gerados iguais, ou com configurações irrestritas? Foram permitidas ferramentas e vários agentes?

Esse passaporte separa a capacidade do modelo da política de serviço. Também evita comparações acidentais entre a profundidade de uma trajetória única e a amplitude de vários agentes.

![VIZ m15/10 — passaporte de inferência](assets/modern-llms/en/module-15/m15_10_cheatsheet.svg)
*Cada linha registra parte de um protocolo reproduzível. O nome do modelo não substitui esses detalhes.*

---

## 20. Principais conclusões e fontes

- A computação no momento do teste é um eixo real de escala, mas não substitui gratuitamente um modelo-base capaz.
- Profundidade sequencial, amplitude paralela e alocação adaptativa enfrentam modos de falha diferentes.
- Amostragens repetidas aumentam a cobertura. A qualidade da seleção determina quanto dessa cobertura se converte em acertos.
- O tratamento de empates, a normalização de respostas e a dependência entre amostras fazem parte do algoritmo de consistência automática.
- Um verificador pode se tornar o gargalo e também pode ser explorado.
- Com taxa fixa de decodificação e cache de histórico completo, o tempo de decodificação e a memória KV crescem linearmente com o comprimento gerado. O efeito sobre a latência e a concorrência pode ser severo.
- Orçamentos adaptativos são úteis porque a dificuldade das solicitações varia e a qualidade não precisa crescer monotonicamente com o comprimento da cadeia.
- A destilação transfere procedimentos e rastros visíveis, não toda a capacidade do professor.
- Comparar sistemas de raciocínio exige um passaporte com controles, profundidade e amplitude, visibilidade, cobrança, continuidade das ferramentas, custo do sistema e protocolo de avaliação.

**Fontes primárias:**

- [OpenAI — Aprendendo a raciocinar com LLMs](https://openai.com/index/learning-to-reason-with-llms/)
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948)
- [Escalonamento ótimo da computação de teste em LLMs](https://arxiv.org/abs/2408.03314)
- [Large Language Monkeys](https://arxiv.org/abs/2407.21787)
- [s1: escalonamento simples no momento do teste](https://arxiv.org/abs/2501.19393)
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)
- [Verificadores generativos](https://arxiv.org/abs/2408.15240)
- [RM-R1: modelagem de recompensas como raciocínio](https://arxiv.org/abs/2505.02387)
- [Orientação de modelos da API OpenAI](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
- [Documentação de raciocínio da Anthropic](https://platform.claude.com/docs/en/build-with-claude/thinking)
- [Documentação de raciocínio da API Gemini](https://ai.google.dev/gemini-api/docs/thinking)
- [Início rápido do Kimi K3](https://platform.kimi.ai/docs/guide/kimi-k3-quickstart)
- [Thinking Machines — Inkling](https://thinkingmachines.ai/news/introducing-inkling/)
- [Meta — Muse Spark 1.1](https://ai.meta.com/blog/introducing-muse-spark-meta-model-api/)

**Instantâneo dos detalhes atuais das APIs:** 11 de outubro de 2026.

**Próximo:** o [Módulo 16 aborda LLMs multimodais](/courses/modern-llms/module-16/). Aqui, tentativas adicionais, verificações e tokens de raciocínio consumiram o orçamento. No próximo módulo, veremos como representações de imagem, áudio e vídeo o consomem antes de o sistema começar a responder.

---

*Panorama verificado em 11 de outubro de 2026. Os controles atuais das APIs foram conferidos na documentação oficial e os resultados de pesquisa nas publicações primárias. As estimativas didáticas de latência, memória e custo são reproduzidas por cálculos locais e valem apenas sob as hipóteses declaradas.*

