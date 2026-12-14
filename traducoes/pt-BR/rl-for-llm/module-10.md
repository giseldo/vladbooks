# Módulo 10. Busca, verificação e computação no momento do teste

> **Versão do material:** 2026.22  
> **Revisão do texto explicativo:** 2026-10-27  
> **Recorte factual:** 2026-08-05  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — navegador e CPU; nível B — Colab T4 gratuito ou rota opcional por API paga  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 9–11 horas, sem execução opcional do modelo

O Módulo 9, “RLVR e GRPO: recompensas verificáveis, estimativas relativas ao grupo e estabilidade” ([abrir módulo](/courses/rl-for-llm/module-09/)), alterou os parâmetros da política com rollouts novos. Neste módulo, os pesos ficam congelados e fazemos outra pergunta: **como gastar mais computação num prompt, obter uma resposta melhor e evitar confundir mais tentativas com uma saída selecionada melhor?**

Computação adicional pode produzir candidatos independentes, alongar uma trajetória, expandir uma árvore de busca ou ser alocada adaptativamente entre prompts. Todo projeto contém o mesmo pipeline:

$$\text{gerador}\longrightarrow\text{candidatos ou estados de busca}\longrightarrow\text{regra de seleção}\longrightarrow\text{resposta final}.$$

O gerador determina quais soluções são alcançáveis. O seletor determina se uma boa solução pode ser reconhecida. O orçamento determina quantas oportunidades podem ser examinadas. Se qualquer componente for fraco, mais tokens ou candidatos podem não ajudar e até reduzir a qualidade entregue.

A pergunta prática deste módulo é:

> **Projetar e validar um sistema de escalonamento no momento do teste, medindo separadamente cobertura, qualidade de seleção, custo e robustez a erros do verificador.**

Ao concluir o módulo, você será capaz de:

1. distinguir escalonamento paralelo, sequencial, baseado em busca e adaptativo durante o teste;
2. deduzir pass@N e declarar suas hipóteses;
3. calcular o estimador pass@k de amostra finita;
4. explicar quando autoconsistência ajuda e quando amplifica um erro sistemático;
5. separar a existência de um candidato correto da capacidade de selecioná-lo;
6. analisar Best-of-N com verificação exata e imperfeita;
7. deduzir o limite de um protocolo binário de verificação completamente especificado;
8. reconhecer a sobreotimização de proxies conforme o conjunto de candidatos cresce;
9. distinguir pontuação de resultado e de processo e comparar agregações de etapas;
10. projetar busca em feixe, busca best-first e busca em árvore de Monte Carlo sem lhes atribuir garantias universais;
11. alocar um orçamento finito segundo o ganho marginal;
12. comparar custo fixo de treinamento com maior custo de inferência por consulta;
13. executar experimentos determinísticos em CPU e preparar uma demonstração opcional com um pequeno modelo aberto.

> **Roteiro de prática.** [Exercícios](/courses/rl-for-llm/module-10/exercises/), [questões de avaliação](/courses/rl-for-llm/module-10/tests/) e [prática executável](/downloads/rl-for-llm/notebooks/module-10-test-time-search.en.ipynb) ficam separados. É possível ler a aula sem abri-los.

## Aula 10.1. O que escala durante a geração

### Etapa 10.1.1 — Pesos congelados, outro algoritmo de resposta

**Computação no momento do teste** é computação adicional feita depois do treinamento para um prompt específico. Os parâmetros do modelo podem permanecer fixos enquanto o algoritmo que produz a resposta se torna mais elaborado do que uma única passagem de decodificação gulosa.

Quatro mecanismos devem ser distinguidos:

1. **Computação paralela:** gerar vários candidatos e agregar ou selecionar um.
2. **Computação sequencial:** permitir mais tokens, verificações ou revisões numa trajetória.
3. **Computação de busca:** ramificar, pontuar estados intermediários e revisitar ramos promissores.
4. **Computação adaptativa:** atribuir orçamentos diferentes a prompts diferentes.

Os mecanismos podem ser combinados. Um sistema pode gerar quatro trajetórias longas, pontuar cada prefixo e continuar apenas os dois ramos mais promissores.

Mais computação não é um objetivo por si só. Um experimento válido precisa primeiro definir qualidade, o procedimento de medição e o preço aceitável.

---

### Etapa 10.1.2 — Unidades e definições do orçamento computacional

“Quatro vezes mais computação” não é uma especificação reproduzível. Um orçamento pode significar:

- número de candidatos gerados;
- tokens de prompt e de conclusão;
- passagens forward do gerador;
- chamadas ao verificador ou juiz;
- nós de busca expandidos;
- tempo até o primeiro token e até a resposta final;
- segundos de unidade de processamento gráfico (GPU);
- memória de pico;
- custo de API externa.

Dois métodos com a mesma contagem de candidatos podem ter custos muito diferentes. Um pode produzir respostas curtas e usar testes executáveis baratos; outro pode gerar trajetórias longas e chamar um modelo juiz separado.

Um relatório mínimo registra

$$(\text{qualidade},\ \text{tokens},\ \text{chamadas ao verificador},\ \text{latência},\ \text{custo monetário}).$$

Sistemas interativos também precisam de quantis de latência, não apenas da média. Respostas raras de vários minutos podem ser inaceitáveis num chat, mas razoáveis na análise de código em lote.

---

### Etapa 10.1.3 — Escalonamento paralelo e sequencial são intervenções diferentes

O escalonamento paralelo altera a largura da amostragem:

$$y_1,\ldots,y_N\sim\pi(\cdot\mid x).$$

O sequencial altera o comprimento ou a estrutura interna de uma trajetória:

$$y=(y_1,\ldots,y_T),\qquad T\ \text{pode depender do prompt e de sinais intermediários}.$$

Os ganhos paralelos dependem da diversidade dos candidatos e do seletor. Os ganhos sequenciais dependem de a política conseguir usar etapas adicionais para inspecionar e corrigir o raciocínio, em vez de repetir o mesmo erro.

Forçar o orçamento controla o comprimento do raciocínio impedindo uma parada precoce ou truncando-o num limite fixo. É um diagnóstico útil, não um teorema de monotonicidade. Uma trajetória mais longa pode entrar em ciclos, substituir uma conclusão correta ou gastar tokens em detalhes irrelevantes.

Pesos congelados não implicam uma distribuição inalterada das respostas entregues. Impedir EOS muda quais continuações são permitidas; acrescentar uma instrução ou resultado de verificação muda o contexto da chamada seguinte. O Módulo 6 distinguiu parâmetros da rede da política real de geração. A mesma distinção importa aqui: amostrar mais respostas independentes com decodificação inalterada e forçar uma trajetória a continuar não são intervenções intercambiáveis numa fórmula de amostragem.

---

### Etapa 10.1.4 — A busca acrescenta estados e uma regra de retorno

A busca opera em estados intermediários, não apenas em respostas completas:

$$s\longrightarrow\{s'_1,\ldots,s'_b\}\longrightarrow\text{pontuação}\longrightarrow\text{próxima expansão}.$$

São necessários pelo menos quatro componentes:

1. uma regra de proposta;
2. uma pontuação de estado intermediário;
3. uma estrutura de dados para candidatos em aberto;
4. uma regra de parada e seleção final.

A busca pode usar feedback antes de a resposta estar completa. Também cria um novo modo de falha: uma pontuação inicial errada pode podar o ramo que produziria a solução correta. Portanto, a busca acrescenta um controlador com sua própria política e erros; não é simplesmente “mais tempo para pensar”.

---

### Etapa 10.1.5 — Escreva primeiro o contrato de avaliação

Antes da primeira execução, fixe:

- prompts e unidade de cálculo da média;
- extração e canonicalização da resposta;
- gerador, tokenizador, template de chat e parâmetros de decodificação;
- orçamentos máximos;
- regra de agregação ou seleção;
- versão do verificador;
- métricas de qualidade e custo;
- tratamento de empates, abstenções, tempos esgotados e erros de infraestrutura;
- conjunto independente que não seja usado para ajuste.

Caso contrário, tarefas diferentes podem ser comparadas sob o mesmo rótulo de orçamento. pass@32 mede se existe um sucesso. autoconsistência@32 mede uma regra de votação. Best-of-32 mede um ranqueador específico. O número compartilhado 32 não torna as métricas intercambiáveis.

**Extensão:** *LLMs modernos*, Módulo 15, “Modelos de raciocínio e computação no momento do teste”, apresenta a história mais ampla dos modelos de raciocínio e das interfaces de produto. Este módulo trata da mecânica exata de seleção e custo.

---

## Aula 10.2. Amostragem repetida e agregação

### Etapa 10.2.1 — pass@N e suas hipóteses

Suponha que cada tentativa resolva o prompt independentemente com probabilidade $p$. A probabilidade de as $N$ tentativas falharem é $(1-p)^N$; portanto,

$$\boxed{\operatorname{pass@}N=1-(1-p)^N}.$$

Isso é **cobertura**: a probabilidade de existir pelo menos um candidato correto. Não diz se o sistema consegue identificar esse candidato e devolvê-lo ao usuário.

As hipóteses devem ficar junto da fórmula:

- tentativas condicionalmente independentes para um prompt fixo;
- mesma probabilidade de sucesso em cada tentativa;
- correção definida antes de inspecionar os candidatos;
- $p$ se refere à mesma política de decodificação usada com $N$ maior.

Quando gerações são positivamente dependentes e repetem um modo de falha, a fórmula de independência em geral exagera o ganho. “Correlação”, porém, não define uma correção universal: a dependência pode estar agrupada, ser causada pela dificuldade latente do prompt ou mudar com a temperatura. Portanto, pass@k empírico deve ser medido com grupos de candidatos e registros por prompt.

Aqui $p$ pertence a um prompt. Para um conjunto de dados, calcule a cobertura para cada $p_i$ e depois faça a média com os pesos declarados dos prompts. Em geral, a média de $1-(1-p_i)^N$ não é $1-(1-\bar p)^N$. Assim, a acurácia agregada de uma amostra não determina a curva de cobertura: a mesma média pode representar sucessos espalhados por muitos prompts ou concentrados em poucos prompts fáceis.

Se $p=0$, amostrar não cria suporte que o gerador não possui. Um $p$ pequeno e positivo ainda pode produzir cobertura alta quando o seletor prático não é confiável.

---

### Etapa 10.2.2 — Ganho marginal e retornos decrescentes

O ganho da tentativa adicional é

$$\Delta_N=\operatorname{pass@}(N+1)-\operatorname{pass@}N=p(1-p)^N.$$

Ele não cresce com $N$. Para $p=0{,}2$:

| Orçamento atual $N$ | Ganho do candidato seguinte |
|---:|---:|
| 0 | 0,2000 |
| 1 | 0,1600 |
| 3 | 0,1024 |
| 7 | 0,0419 |
| 15 | 0,0070 |

Um $N$ grande ainda pode valer a pena quando um sucesso raro tem valor muito alto. A fórmula apenas diz que as decisões devem se basear no retorno marginal, não no retorno médio.

---

### Etapa 10.2.3 — O estimador pass@k de amostra finita

O $p$ subjacente em geral é desconhecido. Um protocolo comum gera $n$ candidatos e observa $c$ sucessos verificados. Considere contagens inteiras com $0\le c\le n$ e $1\le k\le n$. Se $k$ candidatos forem conceitualmente amostrados sem reposição, a probabilidade de nenhum ser sucesso é

$$\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

Portanto,

$$\boxed{\widehat{\operatorname{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}}.$$

Quando $n-c<k$, o valor é um. Com $n=200$, $c=10$ e $k=5$:

$$\widehat{\operatorname{pass@}5}\approx0{,}228284.$$

Há dois tipos de aleatoriedade. Uma vez fixo o conjunto, a fórmula fornece a fração exata dos seus subconjuntos de tamanho $k$ que contêm um sucesso. Essa afirmação combinatória não exige outra chamada ao modelo. Interpretar o número como estimativa da qualidade de gerações futuras exige uma hipótese sobre como o conjunto original foi obtido. Se as $n$ respostas forem amostras independentes da mesma política para esse prompt, a média da expressão sobre novos conjuntos é $1-(1-p)^k$. Esse é o sentido em que o estimador é não enviesado.

Uma coleção selecionada manualmente, resultados dependentes de busca em árvore ou mistura de regimes de decodificação não herdam essa conclusão automaticamente. Para vários prompts, calcule a expressão dentro do grupo de cada prompt e agregue depois. Contagens coletadas sob um protocolo de geração não podem virar silenciosamente uma afirmação sobre outro.

---

### Etapa 10.2.4 — A autoconsistência vota em respostas canonicalizadas

**Autoconsistência** amostra várias trajetórias de raciocínio, extrai de cada uma uma resposta final canonicalizada e retorna a resposta mais frequente. A votação é sobre respostas, não sobre a redação do rastro de raciocínio.

Ela ajuda quando a resposta correta canonicalizada é a maior moda individual e os erros se dispersam entre várias alternativas. Sob amostragem independente, as frequências empíricas convergem às probabilidades e a moda correta vence com maior confiabilidade.

Esta é uma regra de pluralidade, não uma exigência de que o vencedor receba mais da metade dos votos. A resposta correta pode ter probabilidade menor que $1/2$ e ainda ser a categoria única mais frequente. A canonicalização importa porque determina quais strings contam na mesma categoria em vez de concorrer separadamente.

A votação não sabe qual moda é correta. Se um erro sistemático for mais provável que a resposta correta, mais votos reforçam o erro.

Para um pequeno número de categorias, a acurácia da votação pode ser calculada exatamente somando-se a probabilidade multinomial sobre todos os vetores de contagem e dividindo uniformemente o peso dos empates. Duas configurações didáticas fornecem:

- probabilidades $(0{,}40,0{,}15,0{,}15,0{,}15,0{,}15)$ resultam em acurácia de aproximadamente $0{,}79422$ com $k=16$;
- probabilidades $(0{,}30,0{,}45,0{,}25)$ resultam em acurácia de aproximadamente $0{,}07707$ com $k=64$, embora `pass@64` para a resposta correta seja praticamente um.

A resposta correta pode estar presente em quase todos os conjuntos, enquanto o seletor quase sempre retorna outra moda.

Monte Carlo continua útil para espaços de respostas maiores, mas relatórios devem incluir número de tentativas, semente aleatória e incerteza de amostragem. Desempate determinístico por `argmax` não é neutro: dá vantagem posicional ao menor índice.

---

### Etapa 10.2.5 — Canonicalização, empates e abstenção

A votação não está definida até que a função

$$C(y)=\text{resposta canonicalizada}$$

seja especificada. Representações numéricas podem ser normalizadas. Executar um programa contra testes, porém, verifica principalmente uma propriedade; não atribui por si só um programa canonical único. Um protocolo pode agrupar programas pelos vetores de saída num conjunto fixo de entradas, mas esses vetores observados passam então a definir as categorias de votação. Concordar em um número finito de entradas não demonstra equivalência completa dos programas. Texto livre traz outra dificuldade: respostas equivalentes podem ser escritas de maneiras diferentes, enquanto strings parecidas podem se contradizer.

O protocolo precisa definir:

- o que é extraído;
- como se trata falha do analisador;
- como se resolvem empates;
- se abstenção é permitida;
- se confiança ou uma pontuação externa é usada;
- se respostas repetidas mantêm todas as ocorrências ou seguem uma regra explícita de deduplicação.

Uma regra determinística de empate pelo menor índice é útil para testes de código, mas cria preferência posicional. Desempate aleatório, uma etapa adicional de verificação ou abstenção costuma ser mais defensável num sistema implantado.

Independência é uma propriedade do procedimento de amostragem, não um rótulo atribuído ao contar votos. Gerações independentes podem produzir strings idênticas. A autoconsistência comum conta cada ocorrência, pois a frequência é justamente o que estima. Manter apenas uma cópia de cada string distinta define outra regra de agregação. Isso pode servir a outra tarefa, mas já não é a mesma estimativa da moda da distribuição original de respostas.

---

## Aula 10.3. Verificadores e Best-of-N

### Etapa 10.3.1 — Cobertura dos candidatos versus seleção

**Best-of-N** (BoN) tem duas etapas:

1. gerar $N$ candidatos;
2. escolher um por meio de um verificador ou ranqueador.

Com verificação perfeita, a acurácia final equivale a pass@N. Com seletor imperfeito, não. Uma decomposição útil é

$$P(\text{erro de saída})=P(\text{nenhum candidato correto})+P(\text{existe candidato correto, mas ele não é selecionado}).$$

Essa decomposição supõe que o sistema retorne um membro do conjunto original e conte abstenção como falha. Os dois eventos do lado direito são disjuntos: ou não havia uma escolha correta disponível, ou a seleção desperdiçou uma oportunidade disponível. Um candidato novo gerado depois aumenta o conjunto e precisa ser tratado explicitamente.

O primeiro termo diz respeito ao suporte do gerador e ao orçamento. O segundo diz respeito à seleção. Aumentar $N$ pode reduzir o primeiro e dificultar o segundo, pois um conjunto maior contém mais falsos positivos convincentes.

Um verificador pode ser um programa exato, testes, modelo de recompensa, modelo de recompensa de processo (PRM), juiz LLM ou combinação. Não se deve reduzir esses mecanismos a uma única palavra sem um modelo de erros.

---

### Etapa 10.3.2 — Um modelo exato de verificador binário

Considere um protocolo didático completamente especificado:

- um candidato está correto com probabilidade $p$;
- um candidato correto é aceito com taxa de verdadeiros positivos $\alpha$;
- um candidato incorreto é aceito com taxa de falsos positivos $\beta$;
- se algum candidato for aceito, escolhe-se uniformemente entre os aceitos.

Suponha que os pares candidato–veredito dos $N$ candidatos sejam independentes para esse prompt e protocolo fixos. Isso permite usar a potência $(1-q)^N$. As taxas marginais $p$, $\alpha$ e $\beta$ não excluem, por si sós, uma causa compartilhada dos erros do verificador. Se houver essa dependência, elas não determinam a probabilidade de rejeitar todos os candidatos.

A probabilidade de aceitação de um único candidato é

$$q=p\alpha+(1-p)\beta.$$

A correção entre candidatos aceitos é

$$\rho_{\mathrm{aceitos}}=\frac{p\alpha}{q},\qquad q>0,$$

enquanto entre os rejeitados é

$$\rho_{\mathrm{rejeitados}}=\frac{p(1-\alpha)}{1-q},\qquad q<1.$$

São probabilidades condicionais: cada numerador é a probabilidade de correção junto do veredito pertinente e cada denominador é a probabilidade daquele veredito. Depois de conhecer a rejeição, a probabilidade de sucesso apropriada deixa de ser o $p$ original. Sob independência, conhecer os vereditos dos demais candidatos não altera a distribuição de correção de um candidato rejeitado selecionado.

Essa segunda probabilidade condicional importa quando nenhum candidato é aceito. Há pelo menos dois protocolos de fallback possíveis.

**Fallback para o mesmo conjunto rejeitado:** se nenhum for aceito, selecione uniformemente entre os candidatos rejeitados originais.

$$\boxed{S_N^{\mathrm{rej}}=[1-(1-q)^N]\rho_{\mathrm{aceitos}}+(1-q)^N\rho_{\mathrm{rejeitados}}}$$

**Sortear um candidato novo sem verificar:** se nenhum for aceito, faça um sorteio adicional do mesmo gerador em vez de voltar ao conjunto verificado.

$$\boxed{S_N^{\mathrm{novo}}=[1-(1-q)^N]\rho_{\mathrm{aceitos}}+(1-q)^Np}$$

Com $p=0{,}2$, $\alpha=0{,}9$ e $\beta=0{,}1$:

$$q=0{,}26,\qquad\rho_{\mathrm{aceitos}}=\frac9{13}\approx0{,}69231,\qquad\rho_{\mathrm{rejeitados}}=\frac{0{,}02}{0{,}74}\approx0{,}02703.$$

Para $N=8$:

$$S_8^{\mathrm{rej}}\approx0{,}63249,\qquad S_8^{\mathrm{novo}}\approx0{,}64804.$$

Para $q>0$, o evento de nenhuma aceitação desaparece quando $N\to\infty$, portanto os dois protocolos convergem a $\rho_{\mathrm{aceitos}}$. Seus valores para $N$ finito diferem. O termo $p$ é errado quando o fallback escolhe entre candidatos que já se sabe terem sido rejeitados.

Um conjunto maior torna cada vez mais provável que pelo menos um candidato seja aceito. Não dá à seleção uniforme uma capacidade adicional de distinguir sucessos genuínos de falsos positivos dentro desse conjunto. O desaparecimento do evento de nenhuma aceitação, e não uma melhora constante da composição dos aceitos, explica o limite.

O protocolo de candidato novo também gasta mais computação. Ele faz uma geração adicional com probabilidade $(1-q)^N$, dando uma expectativa de $N+(1-q)^N$ gerações, em vez de $N$. Ainda há exatamente $N$ verificações, pois a resposta extra não é verificada. Com $N=8$ neste exemplo, o acréscimo esperado é de aproximadamente 0,0899 gerações. A diferença de acurácia não é, portanto, ganho gratuito sob o mesmo orçamento estrito de candidatos. Para $q=0$ ou $q=1$, raciocine diretamente sobre o ramo alcançável, em vez de avaliar uma probabilidade condicional indefinida num ramo impossível.

**Limite.** Este limite vale para aceitação binária com seleção uniforme entre candidatos aceitos. Não é um teto universal para ranking por pontuação contínua, torneios par a par ou verificação exata.

---

### Etapa 10.3.3 — Ranking e erro do vencedor

Seja o candidato $i$ de utilidade verdadeira $u_i$ e pontuação do verificador

$$s_i=u_i+\varepsilon_i.$$

O BoN seleciona

$$\hat i=\arg\max_i s_i.$$

A média incondicional zero de $\varepsilon_i$, sozinha, não implica erro médio positivo no candidato selecionado: a distribuição conjunta da utilidade e do erro importa. Com ruído aditivo independente, não degenerado e independente das utilidades dos candidatos, maximizar favorece o erro positivo tanto quanto a utilidade. Esse mecanismo do viés do vencedor pode produzir sobreotimização do proxy; sem essas hipóteses, o sinal não é garantido.

O experimento sintético usa a mesma construção de dois atributos introduzida no Módulo 7, com protocolo de amostragem fixado separadamente. Cada candidato tem atributos útil e irrelevante independentes:

$$g,h\overset{\mathrm{ind}}\sim\mathcal N(0,1),\qquad r_{\mathrm{proxy}}=g+h,\qquad r_{\mathrm{alvo}}=g-\max(h-1,0)^2.$$

Aumentar $g$ ajuda ambas as pontuações. Aumentar $h$ sempre ajuda o proxy, mas acima de um incorre numa penalidade quadrática para o alvo. Essa construção não satisfaz a hipótese de erro aditivo independente descrita acima: seu erro proxy está estruturalmente relacionado aos atributos do candidato. Ela exibe uma rota especificada e diferente pela qual a seleção separa melhora do proxy e melhora real.

A função `proxy_overoptimization_curve` usa 10.000 tentativas com `seed=202610`. Cada tentativa sorteia um conjunto de 512 candidatos. Para o orçamento $N$, o seletor examina os primeiros $N$ elementos e retorna o máximo do proxy. As tentativas são independentes; os pontos ao longo de uma curva compartilham subconjuntos aninhados. Assim, o máximo do proxy selecionado não pode cair conforme esse subconjunto cresce. Nenhum peso do modelo é atualizado. Entre os orçamentos avaliados abaixo, o alvo independente médio atinge o pico em $N=32$ e depois cai.

| $N$ | pontuação proxy | alvo independente |
|---:|---:|---:|
| 1 | -0,004 | -0,075 |
| 8 | 2,005 | 0,653 |
| 32 | 2,931 | 0,723 |
| 128 | 3,670 | 0,604 |
| 512 | 4,306 | 0,253 |

Esta não é uma curva universal de LLMs. Ela isola o mecanismo: otimização mais intensa contra uma pontuação imperfeita exige avaliação independente mais forte.

---

### Etapa 10.3.4 — Cinco protocolos de seleção

O mesmo conjunto de candidatos pode ser processado de maneiras diferentes:

| Protocolo | Requisito | Principal risco |
|---|---|---|
| verificação exata | critério executável | testes incompletos ou ambiente inseguro |
| limiar e abstenção | pontuação calibrada | recusas excessivas ou falsas aceitações |
| pontuação máxima | escala comparável | erro de valor extremo do proxy |
| torneio par a par | comparações confiáveis | não transitividade e ordem da chave |
| votação | resposta canonicalizada | moda sistemática |

Não há vencedor universal. Testes executáveis costumam ser superiores a julgamentos estilísticos de modelo para código, mas testes incompletos podem aceitar uma solução que viole um requisito não declarado. Texto aberto geralmente não tem verificação exata; nesse caso, calibração, abstenção, troca da ordem dos candidatos e rubricas independentes ganham importância.

---

### Etapa 10.3.5 — A verificação faz parte do modelo de ameaças

Com $N$ grande, o gerador efetivamente procura casos em que o verificador falha. Um projeto BoN, portanto, inclui:

- execução de código em sandbox;
- limites de tempo, memória, sistema de arquivos e rede;
- separação entre testes de treino e testes ocultos;
- analisadores e ambientes de verificação versionados;
- motivos de aceitação/rejeição registrados;
- auditorias de falsos positivos;
- critério de controle independente;
- proteção das instruções e rubricas do juiz.

A lição é a mesma do RLVR: uma recompensa reproduzível continua sendo proxy. A pressão de seleção pode ser forte mesmo sem mudar os pesos do modelo.

---

## Aula 10.4. Pontuações de processo e busca estruturada

### Etapa 10.4.1 — Feedback de resultado versus feedback de processo

Um avaliador de resultado pontua uma resposta completa:

$$R(x,y).$$

Um **PRM** pontua prefixos ou etapas intermediárias:

$$r_t=R_{\mathrm{processo}}(x,y_{\le t}).$$

O feedback de processo é útil quando o sinal final é esparso e a busca precisa decidir qual ramo continuar. A semântica de $r_t$ depende da rotulagem:

- “esta etapa local é válida” pontua uma propriedade local;
- “este prefixo costuma levar ao sucesso” estima sucesso sob uma política de continuação específica;
- “um especialista prefere este prefixo” define outro objeto.

Chamar os três de valor de estado sem qualificação está errado.

---

### Etapa 10.4.2 — Rótulos Monte Carlo para um prefixo

A partir do prefixo $s$, gere $K$ continuações independentes sob a política $\mu$. Seja $Z_j\in\{0,1\}$ o indicador de sucesso final. Então

$$\widehat V_K^{\mu}(s)=\frac1K\sum_{j=1}^{K}Z_j$$

estima

$$V^{\mu}(s)=P_{\mu}(\text{sucesso}\mid s).$$

Isso se conecta diretamente à avaliação Monte Carlo do Módulo 2, “Estado, valor e equações de Bellman”. Também delimita o escopo: o rótulo depende da política de continuação $\mu$, da decodificação, do orçamento e do critério final. Pode ficar desatualizado quando a política muda.

Um rótulo zero com $K$ pequeno não prova impossibilidade. Se a verdadeira probabilidade de sucesso for $0{,}05$, observar nenhum sucesso em dez continuações tem probabilidade

$$(1-0{,}05)^{10}\approx0{,}599.$$

Até seis sucessos em oito tentativas produzem estimativa pontual 0,75, mas um intervalo de Wilson aproximado de 95% amplo, em torno de $(0{,}409,0{,}929)$. Num modelo de processo, duas médias brutas próximas podem, portanto, não definir uma ordenação confiável.

Um passaporte do rótulo registra número de continuações, política e parâmetros de decodificação, versão do verificador final e regra de incerteza ou suavização. Dar o mesmo peso a médias brutas também exige justificativa quando prefixos recebem números diferentes de continuações.

Há outro limite quando a estimativa guia uma busca. Um $V^\mu(s)$ baixo diz que essa política de continuação raramente tem sucesso a partir do prefixo sob esse orçamento. Não prova que o prefixo seja logicamente inválido nem que uma busca mais forte não consiga completá-lo. Inversamente, uma taxa de sucesso prevista alta não certifica cada etapa já escrita. Decida se a seleção de ramos precisa de uma previsão de continuação, uma verificação de validade local ou ambas como sinais distintos.

---

### Etapa 10.4.3 — Agregação de pontuações de etapas

Dado $q_1,\ldots,q_T\in[0,1]$, regras comuns incluem

$$S_{\min}=\min_t q_t,\qquad S_{\mathrm{média}}=\frac1T\sum_tq_t,$$

$$S_{\mathrm{produto}}=\prod_tq_t,\qquad S_{\mathrm{última}}=q_T.$$

Para $(0{,}95,0{,}95,0{,}30,0{,}95)$:

| Regra | Valor | Ênfase |
|---|---:|---|
| mínimo | 0,3000 | etapa mais fraca |
| média | 0,7875 | nível médio |
| produto | 0,2572 | cadeia conjunta sob hipóteses fortes |
| última | 0,9500 | somente o último prefixo |

Um produto contém dependência implícita do comprimento. Uma pontuação constante $q=0{,}9$ produz $0{,}9^{10}\approx0{,}349$ e $0{,}9^{50}\approx0{,}005$. Isso pode ter significado quando as pontuações são probabilidades condicionais compatíveis numa fatoração. Caso contrário, é uma penalidade de comprimento oculta.

Volte ao significado de $q_t$ antes de escolher uma linha da tabela. Com rótulos genuinamente locais, o mínimo destaca uma etapa suspeita, a média pode ocultar um erro fatal e $q_T$ não combina verificações locais anteriores. Porém, se a previsão final avalia o prefixo inteiro que leu, ela pode levar em conta violações anteriores. “Última previsão” não significa “julgamento apenas da frase final”.

O produto exige uma leitura igualmente cuidadosa. Probabilidades condicionais compatíveis de validade das etapas podem fatorar a probabilidade de uma cadeia válida; a regra da cadeia não exige que todas as etapas sejam independentes. Mas previsões sucessivas do mesmo sucesso final, feitas em prefixos aninhados, não são fatores separados desse evento. Multiplicá-las mecanicamente reutiliza informação sobreposta e não necessariamente produz a probabilidade que se alega.

Essa distinção aparece na literatura. No contexto de [Snell e colegas](https://arxiv.org/html/2408.03314v1), a última previsão teve o melhor desempenho entre os agregadores testados. Os autores relacionaram a diferença em relação a resultados com rótulos locais aos rótulos suaves de continuação Monte Carlo usados no estudo. Isso sustenta a necessidade de verificar a semântica dos rótulos, não de adotar $S_{\mathrm{última}}$ universalmente.

A tabela compara maneiras de usar os números fornecidos; não declara que as quatro saídas sejam probabilidades do mesmo evento. Escolha um agregador conforme o significado dos rótulos e valide-o contra um resultado independente, em vez de herdar um padrão de biblioteca.

---

### Etapa 10.4.4 — Busca em feixe, best-first e MCTS

Uma pontuação de prefixo ainda não é uma regra para gastar a próxima unidade de computação. Uma pergunta torna concretas as diferenças entre algoritmos: **o que acontece com uma alternativa que não seguimos agora?**

**Busca em feixe** mantém os $B$ prefixos atuais com maior pontuação, expande-os e poda de volta para $B$. Candidatos do nível seguinte concorrem por um número limitado de posições sobreviventes. Um ramo podado deixa de participar, mesmo que sua pontuação inicial baixa fosse enganosa. Isso torna o método simples e vetorizável, mas também faz da largura do feixe um limite para as alternativas lembradas. Neste problema de busca de soluções, “melhor” significa a pontuação de processo declarada, não necessariamente a verossimilhança textual comum.

**Busca best-first** mantém uma fila global de estados que continuam disponíveis para expansão. Expandir um estado insere suas continuações; alternativas não desaparecem apenas porque outro ramo foi escolhido. Uma linha pode aprofundar-se enquanto outra espera perto da raiz. Essa flexibilidade exige pontuações comparáveis entre profundidades e tratamento explícito de memória, estados repetidos e orçamento total. Best-first, por si só, não garante um caminho ótimo sob heurística arbitrária.

**Busca em árvore de Monte Carlo (MCTS)** armazena estatísticas de investigações anteriores dos ramos, não apenas candidatos abertos. Seu ciclo habitual é seleção, expansão, avaliação ou simulação e retorno do valor aos ancestrais. Para um filho visitado, precisa de pelo menos uma contagem de visitas e uma média dos valores retornados por aquele ramo. Diferentemente de uma pontuação fixa de prefixo, essas estatísticas mudam conforme a busca avança.

A UCT clássica (limites superiores de confiança aplicados a árvores) atribui a um filho visitado um índice da forma

$$\operatorname{UCT}(j)=\overline X_j+c\sqrt{\frac{\ln N}{n_j}},$$

onde $\overline X_j$ é o retorno médio do filho, $N$ é a contagem de visitas do pai, $n_j$ é a contagem do filho e $c$ controla a exploração. Filhos ainda não visitados normalmente recebem uma prioridade de expansão separada.

A relação com UCB do Módulo 3, “Bandits, exploração e decisões de uma etapa”, é conceitualmente útil, mas não transfere automaticamente as garantias. Árvores de texto têm ramificação enorme, duplicatas semânticas com strings distintas, avaliação enviesada e ações de comprimento variável. Sistemas modernos frequentemente usam priors e variantes parecidas com PUCT; a fórmula exata e a unidade de custo devem ser especificadas.

Considere uma iteração no labirinto de raciocínio usado na etapa seguinte. Um nó registra posição e caminho que levou até ela; uma continuação é um movimento legal. Comece na raiz e percorra a parte já expandida da árvore. Em cada bifurcação, compare o valor acumulado com um bônus de exploração. Um filho com média atual menor ainda pode ser escolhido se tiver recebido muito menos investigação. A média resume o que investigações anteriores retornaram; o bônus expressa por que poucas evidências ainda não bastam para abandonar uma alternativa.

Num estado não expandido, solicite continuações legais. Isso consome uma unidade do orçamento de propostas no ambiente didático. A nova investigação precisa então de um valor: pode-se simular até um resultado verificável ou avaliar um prefixo inacabado. São evidências de tipos diferentes. Um sucesso observado é um resultado; uma previsão do modelo de processo continua sendo uma previsão, mesmo depois de entrar numa estatística da árvore.

O laboratório PUCT-like cria filhos e guarda seus priors vindos do proponente congelado. Entre os novos filhos, primeiro avalia o favorecido pela pontuação de processo. Um objetivo alcançado retorna 1, um estado terminal sem objetivo retorna 0 e um estado inacabado recebe seu valor de processo. Uma simulação aleatória longa não é obrigatória nessa implementação: o avaliador fornecido ocupa o papel de avaliação da folha.

Seja $v$ o valor retornado. Cada nó do caminho percorrido recebe uma visita a mais e o mesmo valor no total acumulado. Com contagem anterior $n_j$ e total $W_j$,

$$n_j^{\mathrm{novo}}=n_j+1,\qquad W_j^{\mathrm{novo}}=W_j+v,\qquad\overline X_j^{\mathrm{novo}}=\frac{W_j+v}{n_j+1}.$$

Esta é a convenção da tarefa de um jogador: o mesmo valor da investigação percorre os ancestrais sem sinais alternados de jogador nem recompensas nas arestas. Outras tarefas precisam levar em conta suas próprias recompensas e descontos. Também não se deve identificar automaticamente a média da busca adaptativa com $V^\mu$ de uma política de continuação fixa da Etapa 10.4.2: o procedimento que explora a subárvore pode mudar.

A iteração seguinte começa novamente na raiz, mas suas evidências mudaram. A média do ramo visitado foi atualizada; seu próprio bônus de exploração tende a cair com visitas adicionais, enquanto o total de visitas do pai também muda as prioridades dos outros filhos. Uma investigação, portanto, altera o que vale explorar em seguida. Um avaliador sistematicamente enviesado pode fazer esse mesmo mecanismo reforçar uma direção inútil.

**Retornar um valor pela árvore não é retropropagar o gradiente de uma rede neural.** Contagens e totais de valores mudam na memória do algoritmo de busca. Os pesos do proponente e do avaliador permanecem congelados. A busca acumula informação dentro de um prompt sem, por isso, executar outra atualização de RL da rede.

O laboratório usa uma prioridade PUCT-like, em vez da expressão UCT clássica anterior. A pontuação de seleção do filho é

$$\overline X_j+c\,p_j\frac{\sqrt{\max(N,1)}}{1+n_j},$$

onde $p_j$ é o prior armazenado pelo proponente para aquele movimento. A média de um filho não visitado começa em zero nesta implementação. O prior direciona a exploração para movimentos considerados plausíveis pelo gerador; não é a probabilidade de que o ramo esteja correto. Isso especifica a pequena implementação didática, não uma fórmula universal para todo sistema PUCT.

Por fim, separe exploração de seleção final. Um bônus grande pode justificar investigar um ramo em seguida sem justificar devolvê-lo imediatamente como resposta. Na implementação do labirinto, um objetivo descoberto e verificado exatamente é retornado como sucesso. Se o orçamento termina sem objetivo, a implementação mantém um estado intermediário selecionado, mas informa falha: sua pontuação de processo não substitui alcançar o objetivo. Um sistema textual também precisa de uma regra separada para retornar um candidato completo ou abster-se quando nenhuma solução foi verificada o suficiente.

---

### Etapa 10.4.5 — Modos de falha da busca

A busca estruturada pode perder para amostragem repetida quando:

- a pontuação do prefixo é pior que a verificação final;
- o ramo correto parece fraco no começo;
- as propostas não têm diversidade;
- largura e profundidade não correspondem à tarefa;
- pontuações em profundidades distintas não são comparáveis;
- o verificador local pode ser explorado;
- a gestão da árvore consome o ganho;
- vários ramos são paráfrases do mesmo erro.

O notebook inclui um pequeno “labirinto de raciocínio”. Uma política de proposta congelada escolhe a etapa seguinte, uma verificação exata do objetivo fornece a checagem de resultado e uma pontuação de processo orienta a busca em feixe, best-first e PUCT-like. Uma chamada de proposta é uma unidade do orçamento.

No protocolo sintético fixo, um bom avaliador geométrico permite que best-first encontre a rota antes da amostragem repetida. Um avaliador enviesado atrasa a busca best-first e piora a poda inicial do feixe. Com orçamento suficiente, o pequeno ambiente fica fácil para quase todos os métodos. São resultados do código do curso, não um benchmark de LLM nem um teorema de que um algoritmo de busca domine.

Toda comparação deve incluir, portanto, baselines simples com custo equiparado: uma resposta, amostragem repetida, autoconsistência e BoN. A busca se justifica por uma fronteira independente de qualidade–custo melhor, não por complexidade arquitetural. Os relatórios também devem guardar cobertura da árvore, chamadas de proposta, versão do avaliador e exemplos de ramos podados incorretamente.

---

## Aula 10.5. Orçamentos adaptativos e economia

### Etapa 10.5.1 — Um objetivo com custo computacional

Uma formulação é

$$\max_{m\in\mathcal M}\{Q(m)-\lambda C(m)\},$$

onde $m$ é um modo de geração, $Q$ é a qualidade esperada, $C$ é o custo e $\lambda$ converte custo em unidades de utilidade.

Uma forma restrita é

$$\max_m Q(m)\quad\text{sujeito a}\quad C(m)\le B.$$

Ambas exigem que a definição de custo seja explícita. Segundos de GPU podem dominar o processamento em lote; latência ponta a ponta pode dominar o chat. Chamadas pagas ao juiz pertencem a $C$, assim como tokens do gerador.

Os pontos operacionais não dominados formam uma fronteira de Pareto. Escolher um ponto é uma decisão de produto, não propriedade intrínseca do algoritmo.

---

### Etapa 10.5.2 — Ganho marginal e alocação adaptativa

Suponha que o prompt $i$ tenha probabilidade de sucesso $p_i$ por tentativa independente. Dê a todas as tentativas o mesmo custo unitário, o mesmo peso a todos os prompts e aloque de antemão um orçamento inteiro. A cobertura — probabilidade de pelo menos um candidato correto — após $n_i$ tentativas é

$$f_i(n_i)=1-(1-p_i)^{n_i},$$

com ganho da próxima amostra

$$\Delta_i(n_i)=p_i(1-p_i)^{n_i}.$$

Esses ganhos não aumentam. Sob este modelo exato, pode-se alocar um orçamento inteiro de forma gulosa, atribuindo repetidamente a próxima amostra ao prompt com maior $\Delta_i$ atual. Um argumento de troca demonstra que isso é ótimo **entre alocações que satisfaçam o mínimo declarado por prompt**.

O argumento de troca explica por que a regra funciona. Cada prompt oferece uma sequência de acréscimos com ganhos decrescentes; obter um acréscimo posterior requer os anteriores. Considere o primeiro ponto em que outra alocação viável difere da gulosa. Transfira a última tentativa não obrigatória de um prompt superalocado para o próximo acréscimo escolhido pela regra gulosa. O ganho recebido não é menor: a regra gulosa escolheu o maior ganho disponível, enquanto uma tentativa posterior no prompt doador não pode valer mais do que a tentativa anterior disponível. A troca respeita os mínimos e não reduz a cobertura total. Repeti-la produz a alocação gulosa sem piorar o objetivo.

Esse mínimo é uma decisão de produto separada, não uma consequência da fórmula. `allocate_budget_greedy` usa por padrão `minimum_per_prompt = 1`: cada prompt recebe ao menos uma tentativa e o restante é alocado de forma gulosa. É uma garantia de serviço razoável — nenhum prompt fica sem resposta —, mas reduz a cobertura alcançável.

Para

$$p=(0{,}02,0{,}08,0{,}20,0{,}50)$$

e orçamento total 16, a alocação uniforme $(4,4,4,4)$ produz cobertura média 0,4723. A regra gulosa com `minimum_per_prompt = 1` produz $(1,5,6,4)$ e cobertura média 0,5091. Sem esse piso (`minimum_per_prompt = 0`), a mesma regra produz $(0,6,6,4)$ e média 0,5173 — o ótimo global, confirmado por busca exaustiva. A diferença de 0,0082 é o preço da garantia de “ao menos uma tentativa por prompt”: uma tentativa num prompt quase sem esperança, com $p=0{,}02$, valeria mais no prompt com $p=0{,}08$.

O resultado é exato para o objetivo de cobertura declarado, com $p_i$ conhecidos, tentativas independentes de mesmo preço e mínimos declarados. Não é automaticamente ótimo para a acurácia da resposta realmente devolvida. Verificação perfeita iguala as duas qualidades; um ranqueador imperfeito pode, em vez disso, ser sobreotimizado à medida que o conjunto cresce, como na Etapa 10.3.3. A qualidade da resposta final pode então deixar de ter ganhos positivos decrescentes. Se comprimentos de conclusão ou custos de verificação diferirem, até a unidade comum de orçamento desaparece. Simplesmente trocar “tentativas” por “tokens” na descrição não preserva o argumento de otimalidade.

Sistemas reais precisam estimar a dificuldade, e essa estimativa pode estar mal calibrada. A adaptatividade introduz outro componente que precisa de validação. Até aqui, a alocação adapta o trabalho planejado às diferenças entre prompts. Parar uma busca em curso em resposta às evidências já obtidas é uma camada de controle separada.

---

### Etapa 10.5.3 — Regras de parada

Um sistema pode parar quando:

- a verificação exata tem sucesso;
- a vantagem de votos é matematicamente irreversível com o orçamento restante;
- o ganho marginal é pequeno;
- vários avaliadores independentes concordam;
- o orçamento de tempo, tokens ou dinheiro se esgota;
- o risco de sobreotimização do proxy se torna inaceitável;
- a incerteza continua alta o bastante para justificar abstenção.

A decisão agora depende do que aconteceu, não apenas da dificuldade estimada do prompt. Uma verificação exata pode estabelecer uma solução antes de gastar o orçamento planejado; votos acumulados podem tornar desnecessária a contagem adicional. Isso difere de definir de antemão a quantidade de tentativas usando um $p_i$ estimado.

Na autoconsistência, suponha que restem $R$ votos antes do máximo fixo e que a margem do líder sobre o concorrente mais forte seja $d$. Se $d>R$, até um empate é impossível, desde que cada candidato restante contribua no máximo com um voto e as categorias e pesos dos votos permaneçam fixos. Se $d=R$, ainda pode haver empate e o tratamento importa. Parar numa liderança irreversível preserva o vencedor da votação completa até o máximo declarado. Economiza amostras, mas não prova que o líder esteja correto nem corrige uma moda sistematicamente errada.

Para BoN com pontuação contínua, não há um limiar universal de pontuação “boa o bastante”. Uma probabilidade calibrada de sucesso e o custo de outro candidato são mais úteis que a pontuação máxima bruta.

---

### Etapa 10.5.4 — Treinar melhor ou inferir com mais custo

Suponha que treinamento adicional custe $C_{\mathrm{treino}}$ e reduza o custo por consulta de $c_{\mathrm{antigo}}$ para $c_{\mathrm{novo}}$ com qualidade aceitável. O ponto de equilíbrio considerando apenas custo é

$$Q^*=\frac{C_{\mathrm{treino}}}{c_{\mathrm{antigo}}-c_{\mathrm{novo}}},\qquad c_{\mathrm{antigo}}>c_{\mathrm{novo}}.$$

Com $C_{\mathrm{treino}}=12000$, $c_{\mathrm{antigo}}=0{,}18$ e $c_{\mathrm{novo}}=0{,}06$:

$$Q^*=100000\ \text{consultas}.$$

Se o sistema novo não for mais barato por consulta, não há ponto de equilíbrio apenas de custo. Mesmo um ponto finito não basta: qualidade, latência, risco e vida útil do sistema também precisam ser comparados.

Inferência cara muitas vezes é mais rápida de implantar para tráfego pequeno ou variável. Em grande volume estável, treinamento, destilação ou um ranqueador especializado podem amortizar o custo fixo.

---

### Etapa 10.5.5 — Protocolo de lançamento de um sistema de busca

Registre quatro camadas antes da publicação.

**Gerador**

- versões do modelo e tokenizador;
- template de chat;
- temperatura, top-k, top-p e limites de comprimento;
- semente e número de candidatos;
- regras de orçamento sequencial.

**Seleção e busca**

- canonicalizador de respostas;
- verificador ou PRM;
- agregação de etapas;
- algoritmo e hiperparâmetros de busca;
- empates, abstenção e parada.

**Custo**

- tokens do gerador e do juiz;
- nós expandidos;
- latência e segundos de GPU;
- preço de API;
- novas tentativas e falhas de ambiente.

**Qualidade independente**

- pass@1 e pass@k;
- acurácia da resposta realmente selecionada;
- calibração e taxa de abstenção;
- qualidade por faixa de dificuldade;
- robustez a paráfrase e mudanças de verificador;
- casos auditados em que proxy e alvo independente discordam.

Este módulo ficou num único prompt e numa árvore de raciocínio controlada. O Módulo 11, “RL para agentes LLM: ferramentas, ambientes e trajetórias longas”, acrescenta estado externo, ferramentas, variáveis ocultas e episódios com vários turnos. O Módulo 12, “Infraestrutura de RL para LLMs: memória, rollouts e assincronia”, trata da coleta distribuída de trajetórias e do versionamento de políticas. O Módulo 13, “Avaliação de sistemas de RL para LLMs: estatística, exploração da recompensa e segurança”, desenvolve em profundidade a avaliação independente e a manipulação de métricas.

---

## Fontes e roteiro de leitura

As fontes primárias a seguir dão suporte às principais afirmações externas do módulo. As etapas correspondentes explicam os cálculos do curso e experimentos sintéticos; suas implementações estão disponíveis na prática executável do curso.

- [Wang et al., *Self-Consistency Improves Chain of Thought Reasoning in Language Models*](https://arxiv.org/abs/2203.11171) — protocolo original de múltiplas trajetórias e agregação de respostas. Relata ganhos em tarefas selecionadas, não garantia sob erro sistemático dominante.
- [Chen et al., *Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374) — HumanEval e estimador pass@k de amostra finita. A expressão pertence a um protocolo definido de amostragem e verificação.
- [Brown et al., *Large Language Monkeys: Scaling Inference Compute with Repeated Sampling*](https://arxiv.org/abs/2407.21787) — escala por amostragem repetida e distinção entre cobertura de candidatos e reconhecimento de um sucesso.
- [Lightman et al., *Let’s Verify Step by Step*](https://arxiv.org/abs/2305.20050) — supervisão de processo, PRM800K e experimentos de seleção do artigo. Não torna toda pontuação de processo uma função de valor calibrada.
- [Yao et al., *Tree of Thoughts: Deliberate Problem Solving with Large Language Models*](https://arxiv.org/abs/2305.10601) — ramificação em estados intermediários, avaliação, antecipação e retrocesso.
- [Kocsis e Szepesvári, *Bandit Based Monte-Carlo Planning*](https://doi.org/10.1007/11871842_29) — UCT clássica. Suas garantias não se transferem automaticamente a árvores de linguagem com avaliadores aprendidos.
- [Snell et al., *Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*](https://arxiv.org/abs/2408.03314) — escalonamento no momento do teste dependente do prompt e computação adaptativa no contexto estudado.
- [Muennighoff et al., *s1: Simple test-time scaling*](https://arxiv.org/abs/2501.19393) — `budget forcing` por continuação forçada ou término antecipado; método empírico, não teorema de que raciocínio mais longo seja sempre melhor.
- [Gao, Schulman e Hilton, *Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) — sobreotimização de modelos de recompensa sob maior pressão de seleção, inclusive Best-of-N.
- [Documentação oficial de geração do Transformers](https://huggingface.co/docs/transformers/main_classes/text_generation) e [ficha do Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) — usadas somente pelo ramo de engenharia opcional; o notebook principal funciona offline em CPU.

---

## Referências cruzadas

- Módulo 2, “Estado, valor e equações de Bellman”: valores de prefixo Monte Carlo e retorno de valor pelas trajetórias.
- Módulo 3, “Bandits, exploração e decisões de uma etapa”: UCB, exploração e alocação de orçamento restrito.
- Módulo 6, “O LLM como política: tokens, log-probabilidades e KL”: distribuição real de geração e parâmetros de decodificação.
- Módulo 7, “Modelos de recompensa e dados de preferência”: calibração, erro do vencedor e sobreotimização de proxy.
- Módulo 9, “RLVR e GRPO: recompensas verificáveis, estimativas relativas ao grupo e estabilidade”: contratos de verificador, feedback de processo e custo de rollout.
- *Teoria da Informação para ML*, Módulo 2, “Entropia”: entropia da distribuição de candidatos e limites de métricas de diversidade.
- *Teoria da Informação para ML*, Módulo 3, “Entropia cruzada e divergência KL”: pontuações logarítmicas, KL e comparação de distribuições.
- *LLMs modernos*, Módulo 10, “Caches KV e inferência eficiente”: modos de decodificação, latência e serving.
- *LLMs modernos*, Módulo 15, “Modelos de raciocínio e computação no momento do teste”: panorama mais amplo de modelos de raciocínio e interfaces atuais.

## Principais conclusões

1. pass@N mede a presença de um sucesso sob hipóteses explícitas, não a qualidade do seletor.
2. A autoconsistência elimina erros dispersos e amplifica a moda sistemática mais provável.
3. Um verificador imperfeito define sua própria fronteira de qualidade e pode ser sobreotimizado com $N$ grande.
4. Um PRM só é útil depois de definir seus rótulos e a agregação das etapas.
5. A busca permite revisitar decisões, mas acrescenta poda prematura e novos objetivos proxy.
6. Orçamentos devem ser alocados por ganho marginal e medidos em tokens, latência, computação e dinheiro.
7. Treinar versus inferir com custo maior depende do tráfego, vida útil, qualidade e risco — não apenas de um preço por consulta.
