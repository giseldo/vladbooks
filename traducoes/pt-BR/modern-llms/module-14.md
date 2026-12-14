# Módulo 14. Aprendendo com feedback: RLHF, DPO, RLOO e GRPO

*LLMs modernos · Aula do módulo 14 · revisão 25 de outubro de 2026*

> **Sobre este módulo.** O Módulo 13 ensinou um modelo a imitar demonstrações. Isso basta quando o comportamento desejado pode ser expresso por uma boa resposta de referência. Muitos objetivos de alinhamento são diferentes: duas respostas podem ser válidas e, ainda assim, diferir em utilidade, calibração, tom ou segurança. Outras tarefas permitem obter um sinal direto de testes unitários, um verificador de teoremas, um simulador ou um ambiente interativo.
>
> Uma comparação indica qual resposta é preferida; um verificador informa o resultado de uma tarefa. Nenhum dos dois sinais especifica como o modelo deve aprender com ele. Vamos desenvolver três caminhos: ajustar um avaliador separado, transformar pares de preferência diretamente em uma função de perda ou comparar várias respostas recém-geradas para o mesmo prompt. Os nomes dos métodos serão úteis quando essas escolhas estiverem claras.
>
> O módulo adota uma perspectiva de engenharia. Vamos identificar o sinal consumido por cada método, os modelos e dados necessários, o que suas equações estimam e por que gerar trajetórias pode custar mais do que a própria atualização dos parâmetros.
>
> **Para estudar mais.** O módulo é autossuficiente. O curso complementar do autor, *RL para LLMs*, desenvolve gradientes de política, modelos de recompensa, PPO, DPO, RLOO, GRPO/RLVR, ambientes interativos, infraestrutura de trajetórias e exploração de recompensas com muito mais profundidade.
>
> **Pré-requisitos.** É útil conhecer o SFT do Módulo 13, as estimativas de memória dos estados dos parâmetros usadas nos Módulos 9 e 13 e a distinção entre prefill e decode do Módulo 10. Tudo o que é necessário às derivações abaixo será reapresentado, portanto o módulo permanece autossuficiente.
>
> **Percursos de leitura.** Na primeira leitura, acompanhe as §§1, 3–7 e 9: identifique o sinal de feedback e depois veja como ele altera a probabilidade de uma resposta. Na §8, concentre-se nos dados exigidos por cada método. Use as §§10–11 para interpretar os custos e leia a §15 sobre recompensas verificáveis e limitações dos verificadores. Execute o [notebook da §14](/courses/modern-llms/module-14/notebooks/) e responda às questões Q1–Q4 na [§18](/courses/modern-llms/module-14/tests/); a Q5 acompanha a discussão de referência da §17. Na segunda leitura, trabalhe a derivação do DPO, as questões de ponderação e viés nas §§9 e 12 e os [projetos da §19](/courses/modern-llms/module-14/exercises/). Trate as §§2, 8 e 16–17 como um mapa de referência; pode deixar para depois a memorização dos nomes dos métodos, até que a mecânica esteja clara.

---

## 1. O sinal mudou: da imitação ao julgamento

Uma demonstração responde a uma pergunta concreta: *qual resposta o modelo deve imitar neste contexto?* Dados de preferência respondem a outra: *em direção a qual destas respostas o modelo deve se mover?*

Essa diferença importa sempre que não existe um alvo canônico. Suponha que duas explicações sejam factualmente corretas. Uma é concisa e responde diretamente ao equívoco do usuário; a outra é mais completa, mas dedica um parágrafo ao contexto. Um conjunto supervisionado precisa escolher um dos textos como alvo. Um conjunto de preferências pode preservar a comparação sem fingir que a resposta vencedora é a única continuação aceitável.

Há outra fonte de supervisão especialmente importante para raciocínio. Uma resposta pode ser verificada por testes unitários, um verificador simbólico, uma resposta exata ou o estado terminal de um ambiente. Nesse caso, o feedback não precisa expressar uma preferência humana: pode ser um resultado mensurável.

Uma **política** é o modelo treinável visto como uma distribuição sobre respostas. Escrevemos $\pi_\theta(y\mid x)$ para a probabilidade da conclusão $y$ dado o prompt $x$ e os parâmetros $\theta$. Uma resposta amostrada, seu contexto e seu feedback formam uma trajetória; produzi-la é uma execução (*rollout*). Em uma tarefa não interativa, uma resposta completa pode constituir toda a trajetória. “Online” significa que o treinamento coleta dados novos à medida que a política muda; não significa que seja necessária uma conexão com a internet.

A origem do feedback e o momento da coleta de dados são escolhas independentes. Julgamentos humanos ou de modelos, assim como verificações programáticas, podem ser aplicados a respostas armazenadas ou recém-coletadas. Vamos contrastar dois fluxos de trabalho comuns.

- **Otimização offline de preferências** consome uma coleção fixa de pares ou rótulos. A receita original do DPO é um exemplo.
- **Aprendizado por reforço online** amostra novas conclusões da política em treinamento, atribui pontuações e atualiza a política a partir dessas trajetórias. PPO, RLOO e GRPO pertencem a esta categoria.

O treinamento offline é mais fácil de reproduzir e não paga pela geração a cada etapa do otimizador. Seu ponto cego é a mudança de distribuição: o conjunto de dados reflete as políticas que produziram as respostas armazenadas, que talvez já não correspondam à política após várias épocas de treinamento. O RL online acompanha a distribuição da política em movimento, mas o sistema precisa gerar, pontuar, transportar e, às vezes, descartar um grande número de trajetórias.

O restante do módulo pode ser lido como três respostas diferentes a uma pergunta de projeto: **em que objeto matemático uma comparação deve se transformar?** Em um modelo escalar de recompensa, uma perda de classificação pareada ou uma vantagem relativa dentro de um grupo de conclusões amostradas.

Mantenha o objetivo separado do procedimento de coleta. Estudamos a receita original de DPO com pares fixos, mas também é possível coletar pares de preferência novos entre rodadas de DPO. Da mesma forma, um verificador define a origem das recompensas, não qual otimizador ou estimador de grupo deve consumi-las.

## 2. Da modelagem de recompensas ao RL em escala de ambiente

![VIZ m14/01 — a evolução do ciclo de pós-treinamento](assets/modern-llms/en/module-14/m14_01_timeline.svg)

O pipeline moderno não surgiu de uma só vez.

**Christiano et al. (2017)** mostraram como comparações humanas podiam treinar um modelo de recompensa para um agente. O **InstructGPT (2022)** adaptou esse padrão aos modelos de linguagem: o ajuste fino supervisionado produziu um assistente inicial, um modelo de recompensa aprendeu com respostas ranqueadas e o PPO otimizou o assistente enquanto um termo KL limitava seu afastamento da política de referência.

O **DPO (2023)** removeu a etapa de RL online para uma classe específica de objetivos de preferência. Ao expressar a recompensa ótima por meio da razão entre a política treinada e a política de referência, converteu o problema em uma perda supervisionada pareada.

Em 2024, o trabalho avançou em duas direções úteis. IPO, KTO, SimPO e ORPO exploraram perdas diretas e contratos de dados alternativos. RLOO e GRPO revisitaram métodos leves de gradiente de política que constroem referências a partir de várias respostas para o mesmo prompt, em vez de treinar um crítico separado.

Os lançamentos abertos em torno de **DeepSeek-R1**, **DAPO** e **Dr. GRPO**, em 2025, tornaram o RL baseado em verificadores um tema central na pesquisa sobre modelos de raciocínio. O passo seguinte foi arquitetural, e não apenas algorítmico. Em 2026, pilhas abertas como **verl**, **NeMo RL** e **NeMo Gym** passaram a expor trabalhadores de geração de trajetórias, ambientes interativos, filas assíncronas e controles de atualidade das trajetórias como componentes de primeira classe.

Essa é a mudança histórica importante. O pós-treinamento já não é bem descrito como “executar PPO uma vez depois do SFT”. Para agentes e tarefas de raciocínio longo, ele se parece cada vez mais com um sistema distribuído de geração de dados, no qual o otimizador é apenas uma das etapas.

## 3. Três ideias clássicas que ajudam a entender o novo vocabulário

É mais fácil entender a otimização de preferências quando partimos de três construções clássicas.

### Como o modelo de Bradley–Terry relaciona a escolha entre dois itens à diferença de pontuação

Atribua a cada item uma pontuação escalar latente. No modelo de Bradley–Terry, a probabilidade de o item $i$ vencer o item $j$ é dada por

$$
P(i\succ j)=\sigma(s_i-s_j).
$$

No RLHF, os itens são respostas e a pontuação é uma recompensa aprendida. A função de perda usual do modelo de recompensa é

$$
\mathcal L_{\mathrm{RM}}
=-\log\sigma(r_w-r_l),
$$

Trata-se, portanto, de uma aplicação da regressão logística a comparações entre pares. Essa técnica antecede os LLMs.

A sigmoide $\sigma(u)=1/(1+e^{-u})$ transforma uma diferença real de pontuação em uma probabilidade entre zero e um. Os índices $w$ e $l$ indicam, respectivamente, a resposta preferida e a rejeitada. A rejeição significa apenas que a resposta perdeu essa comparação. Ela pode estar factualmente correta.

### Como o REINFORCE reduz a variância sem alterar a esperança

No módulo 13, tínhamos um token-alvo e uma função de perda diferenciável. Aqui, o modelo primeiro sorteia uma resposta e um verificador avalia o resultado. O verificador pode executar um teste unitário ou inspecionar uma tarefa concluída. Tanto a amostra discreta quanto o resultado do teste podem ser não diferenciáveis. Podemos, porém, calcular a derivada da probabilidade de voltar a gerar aquela resposta.

Comece com um prompt fixo e trate a resposta inteira como uma única ação. Durante a atualização da política, mantenha fixa a recompensa atribuída a cada resposta possível. Podemos representar um verificador estocástico por sua recompensa esperada condicional. Para simplificar, suponha que o conjunto de respostas seja finito, como acontece quando há um limite de comprimento, e que as probabilidades da política sejam positivas. Em um espaço infinito, precisamos ainda de condições que permitam trocar a ordem da derivação e da soma.

Seja $J(\theta)$ a recompensa esperada para os parâmetros $\theta$. Em uma tarefa de uma etapa, $J(\theta)=\mathbb E_{s,a\sim\pi_\theta}[R]$. Em tarefas com várias etapas, $R$ representa o retorno futuro. Antes de calcular a média sobre os prompts, escrevemos o objetivo para um único prompt fixo.

$$
\begin{aligned}
J_x(\theta)&=\sum_y\pi_\theta(y\mid x)R(x,y),\\
\nabla_\theta J_x(\theta)
&=\sum_y R(x,y)\nabla_\theta\pi_\theta(y\mid x)\\
&=\sum_y\pi_\theta(y\mid x)R(x,y)\nabla_\theta\log\pi_\theta(y\mid x).
\end{aligned}
$$

Na segunda linha, derivamos a probabilidade e mantemos a recompensa fixa. A última linha usa uma propriedade da derivada do logaritmo. A derivada de uma probabilidade é igual à própria probabilidade multiplicada pela derivada de seu logaritmo. Com isso, voltamos a expressar o resultado como uma esperança. Podemos então amostrar respostas da política atual e calcular a média dos gradientes ponderados pelas recompensas, sem enumerar todas as respostas possíveis.

É assim que contornamos a falta de diferenciabilidade do verificador. Sua saída passa a ser o coeficiente de uma log-probabilidade diferenciável. Se usarmos um avaliador aprendido, também o manteremos fixo durante a atualização. Quando a recompensa depende explicitamente dos parâmetros da política em otimização, precisamos tratar sua derivada em separado. O argumento anterior não justifica omitir esse termo.

Ao reintroduzir a média sobre uma distribuição fixa de prompts e retomar a notação geral de estados e ações, obtemos

$$
\nabla J(\theta)
=\mathbb E\left[R\,\nabla\log\pi_\theta(a\mid s)\right].
$$

Uma resposta amostrada indica uma direção sujeita a ruído. Ela não revela qual token levou ao sucesso. Um coeficiente positivo contribui na direção que aumenta a log-probabilidade daquela resposta. Um coeficiente negativo inverte o sentido da contribuição. Isso descreve um único termo do gradiente. Como há parâmetros compartilhados e outros termos, uma etapa completa do otimizador pode afetar as probabilidades de várias respostas de forma interdependente.

Amostras distintas podem produzir estimativas do gradiente muito diferentes. Uma maneira natural de reduzir essa variação é avaliar cada resposta em relação ao desempenho que se costuma alcançar para aquele prompt. À primeira vista, porém, subtrair um valor de referência parece alterar o objetivo. Por que podemos fazer isso?

A explicação está na normalização das probabilidades. Para um prompt fixo, o gradiente médio da log-probabilidade é zero.

$$
\sum_y\pi_\theta(y\mid x)\nabla_\theta\log\pi_\theta(y\mid x)
=\nabla_\theta\sum_y\pi_\theta(y\mid x)
=\nabla_\theta 1=0.
$$

Se o valor de referência (*baseline*) depender do prompt e for independente da resposta amostrada, podemos colocá-lo em evidência fora do somatório.

$$
\mathbb E_{y\sim\pi_\theta(\cdot\mid x)}
\left[b(x)\nabla_\theta\log\pi_\theta(y\mid x)\right]=0.
$$

Como essa contribuição é nula em esperança, subtrair uma referência independente da ação preserva o gradiente esperado.

$$
\nabla J(\theta)
=\mathbb E\left[(R-b)\,\nabla\log\pi_\theta(a\mid s)\right].
$$

Uma referência bem escolhida pode reduzir a variância do estimador sem deslocar sua média. A identidade garante a ausência de viés, mas uma referência arbitrária pode não reduzir a variância.

É preciso distinguir duas condições. A independência em relação à ação é uma propriedade estatística. Interromper a propagação de gradientes pela referência é uma decisão de implementação. Chamar `detach` interrompe a propagação. Se o cálculo da referência já inclui a recompensa da própria resposta amostrada, retirar a referência do grafo de diferenciação mantém essa dependência estatística.

O RLOO calcula $b$ a partir das demais respostas amostradas para o mesmo prompt. O GRPO usa estatísticas do grupo inteiro. Essa segunda opção é conveniente, mas substituir uma função de valor por essas estatísticas pode introduzir viés.

Nessas equações, $s$ é o contexto anterior à ação, $a$ é a ação amostrada e $R$ é sua recompensa. A ação pode ser uma resposta inteira ou um único token. No segundo caso, o contexto inclui o prefixo já gerado. Chamamos o resíduo $A=R-b$ de **vantagem**. Ao calcular esse gradiente de política, trate a referência como constante. As recompensas das demais respostas fornecem uma referência independente da ação quando, dado o prompt, as respostas são amostras condicionalmente independentes geradas pelo mesmo amostrador com parâmetros fixos.

Em uma trajetória de várias etapas, aplicamos o mesmo raciocínio às ações nos contextos visitados, usando o retorno futuro de cada ação. Por enquanto, o caso da resposta completa já mostra como um teste automatizado pode treinar uma política e por que outras respostas ao mesmo prompt podem ajudar. O material [Spinning Up — Otimização de políticas](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) apresenta a derivação geral e as condições que a referência deve satisfazer.

### A utilidade em relação a um ponto de referência na teoria da perspectiva

Os julgamentos humanos costumam ser assimétricos em torno de um ponto de referência. Ganhos e perdas de mesma magnitude podem ter efeitos subjetivos diferentes. O KTO explora essa ideia para aprender com exemplos individuais desejáveis e indesejáveis, dispensando a formação explícita de pares.

Essas três ideias correspondem a três geometrias distintas. A primeira considera diferenças de pontuação entre pares, a segunda usa vantagens no gradiente de política e a terceira mede a utilidade em relação a um ponto de referência.

> **Para estudar mais.** Os módulos 7 e 8 de *RL para LLMs* apresentam a derivação completa do DPO, a interpretação do termo KL em termos de entropia máxima e o funcionamento do PPO. O módulo 8 de *Teoria da Informação para Aprendizado de Máquina* aborda o papel da regularização por KL na teoria da informação.

## 4. O contrato algorítmico do RLHF clássico

**RLHF** significa aprendizado por reforço com feedback humano. Denotamos por $\pi_{\mathrm{ref}}$ a política obtida após o SFT.

**Etapa 1 — Ajuste fino supervisionado.** As demonstrações orientam o modelo-base para uma distribuição de respostas úteis.

**Etapa 2 — Modelagem de recompensas.** Para um prompt $x$, os anotadores comparam duas respostas e indicam qual preferem, $y_w$, e qual rejeitam, $y_l$. Treinamos o modelo de recompensa $r_\phi$ com a seguinte função de perda.

$$
\mathcal L_{\mathrm{RM}}
=-\log\sigma\left(r_\phi(x,y_w)-r_\phi(x,y_l)\right).
$$

O anotador indica apenas a vencedora, sem atribuir uma recompensa numérica a cada resposta. O modelo aprende pontuações cuja diferença torna provável o resultado observado. Somar a mesma constante às duas pontuações mantém a comparação inalterada. Assim, o sinal permite identificar diferenças relativas, mas não estabelece uma unidade absoluta de utilidade. Depois do ajuste, o avaliador pode pontuar novas respostas, embora seus julgamentos continuem sujeitos a erros de generalização.

**Etapa 3 — Otimização da política com PPO (*Proximal Policy Optimization*).** Geramos respostas por amostragem da política atual e otimizamos essa política para maximizar a recompensa aprendida, mantendo-a próxima da referência.

$$
\max_\theta\;
\mathbb E_{x,\,y\sim\pi_\theta}
\left[r_\phi(x,y)\right]
-\beta\,\mathbb E_x\!\left[\mathrm{KL}\!\left(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right)\right].
$$

O coeficiente positivo $\beta$ determina a penalidade pelo afastamento da referência, e $\mathbb E_x$ indica a média sobre os prompts de treinamento. Retomando a definição da divergência KL do módulo 13, usamos aqui a seguinte direção.

$$
\mathrm{KL}(\pi_\theta\|\pi_{\mathrm{ref}}\mid x)
=\sum_y\pi_\theta(y\mid x)\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.
$$

A soma abrange as respostas completas. Calculamos a média do logaritmo da razão segundo a política atual. Essa penalidade incentiva a proximidade com uma referência fixa, sem impor um limite à magnitude ou à velocidade de cada atualização. O PPO também modifica o objetivo em função da política que coletou o lote atual. A seção 9 trata desse mecanismo em separado. Nenhum dos dois mecanismos corrige uma recompensa equivocada ou garante um comportamento seguro.

**O crítico** prevê a recompensa futura esperada a partir do contexto atual. Comparar o retorno observado com essa previsão ajuda a estimar a vantagem, ou seja, quanto a ação superou a expectativa. Já o modelo de recompensa pontua uma resposta com base nas preferências aprendidas.

Assim, o crítico aprende o valor de referência da formulação da seção 3. Quanto se poderia esperar de retorno antes de conhecer a continuação? Avaliar com precisão uma resposta completa e prever o retorno a partir de um contexto parcial são tarefas distintas. Mais adiante, quando dispensarmos o crítico separado, usaremos como referência as estatísticas das demais respostas ao mesmo prompt.

O fluxo clássico reúne quatro funções distintas, desempenhadas pela política, pela política de referência, pelo modelo de recompensa e pelo crítico, também chamado de modelo de valor. Em produção, esses componentes podem compartilhar uma rede-base. Também é possível distribuir os estados entre dispositivos, quantizar os modelos congelados ou executar cada função em uma máquina diferente. A expressão “quatro modelos” descreve a organização do algoritmo. Cada acelerador pode operar sem manter em memória quatro checkpoints completos e independentes.

![VIZ m14/02 — o contrato do RLHF clássico](assets/modern-llms/en/module-14/m14_02_rlhf.svg)

## 5. Exemplo resolvido A — Inversão de um modelo de Bradley–Terry

Definindo $\Delta r=r_w-r_l$, obtemos

$$
P(y_w\succ y_l)=\sigma(\Delta r).
$$

| $\Delta r$ | 0,5 | 1,0 | 2,0 | 4,0 |
|---|---:|---:|---:|---:|
| $P(y_w\succ y_l)$ | 0,622 | 0,731 | 0,881 | 0,982 |

Nesse modelo, uma diferença de 1 corresponde a uma probabilidade de preferência de aproximadamente 73%. Com uma diferença de 2, a probabilidade sobe para cerca de 88%. As unidades variam conforme a escala definida pelo modelo e por sua regularização.

Também podemos inverter a equação. Se uma resposta vence 75% das comparações, o logit correspondente é

$$
\Delta r
=\log\frac{0.75}{0.25}
=\log 3
\approx1.099.
$$

Esse cálculo converte uma taxa de vitória empírica para o sistema de coordenadas de um modelo logístico de comparação. Ele não fornece uma medida objetiva da utilidade para as pessoas. Voltaremos a encontrar esse sistema de coordenadas no DPO, em que $\beta$ controla a escala dos logaritmos das razões entre as probabilidades das políticas.

## 6. Como o DPO dispensa o modelo explícito de recompensa

A **otimização direta de preferências (DPO, do inglês *Direct Preference Optimization*)** parte do objetivo regularizado pela divergência KL da seção 4. O primeiro passo é entender a relação entre uma recompensa e a política que a maximizaria. Precisamos estabelecer essa relação antes de tentar dispensar o modelo de recompensa.

Fixe o prompt, a função de recompensa e a política de referência. Por enquanto, admita qualquer distribuição de respostas, sem restringir a escolha às distribuições que uma rede neural específica consegue representar. Para um coeficiente de regularização positivo e um prompt fixo, o objetivo é

$$
J_x(\pi)=\sum_y\pi(y\mid x)
\left[r(x,y)-\beta\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}\right].
$$

O termo de recompensa favorece respostas com pontuação alta. O segundo termo penaliza o afastamento da referência. Podemos resolver o problema reescrevendo toda a expressão como uma única divergência KL somada a uma constante. Vamos propor uma distribuição candidata e depois verificar se ela é ótima.

$$
\pi^*(y\mid x)
\propto
\pi_{\mathrm{ref}}(y\mid x)
\exp\!\left(\frac{r(x,y)}{\beta}\right).
$$

Para converter os pesos proporcionais em probabilidades, dividimos cada um deles pela soma de normalização

$$
Z(x)=\sum_y\pi_{\mathrm{ref}}(y\mid x)\exp\!\left(\frac{r(x,y)}{\beta}\right).
$$

Suponha que o normalizador seja finito e que a referência atribua probabilidade positiva a todas as respostas em análise. Substitua o segundo argumento da divergência KL pela distribuição candidata normalizada. Para qualquer política admissível, temos

$$
\begin{aligned}
\mathrm{KL}(\pi\|\pi^*\mid x)
&=\sum_y\pi(y\mid x)
\left[\log\frac{\pi(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
-\frac{r(x,y)}{\beta}+\log Z(x)\right]\\
&=\log Z(x)-\frac{J_x(\pi)}{\beta}.
\end{aligned}
$$

Como o logaritmo do normalizador é o mesmo para todas as respostas, somar suas contribuições equivale a multiplicá-lo por um. Reorganizando os termos, obtemos

$$
J_x(\pi)=\beta\log Z(x)-\beta\,\mathrm{KL}(\pi\|\pi^*\mid x).
$$

O primeiro termo é constante em relação à política que estamos escolhendo. O segundo é sempre menor ou igual a zero e atinge zero quando as distribuições coincidem. Isso prova que a candidata maximiza o objetivo original. A exponencial da recompensa decorre diretamente da combinação de uma recompensa linear com uma penalidade logarítmica relativa à referência.

Encontramos o ótimo entre as distribuições de respostas para uma recompensa específica. Isso não garante que uma rede finita treinada com um número limitado de comparações consiga alcançá-lo. A solução, porém, fornece a relação algébrica de que precisamos. Isolando a recompensa, obtemos

$$
r(x,y)
=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
+\beta\log Z(x).
$$

O termo de partição depende apenas do prompt. Ao calcular a diferença entre as recompensas, esse termo se cancela, assim como ocorre no modelo de Bradley–Terry quando somamos a mesma constante às duas pontuações. Podemos, portanto, expressar a probabilidade de preferência por meio de razões entre as probabilidades das políticas sem calcular o normalizador.

Agora passamos da solução analítica a um modelo treinável. Desconhecemos a política ideal. Podemos evitar a etapa de ajustar uma recompensa e depois aplicar RL para encontrar a política ótima. Para isso, inserimos a política parametrizada no modelo de comparação que acabamos de deduzir e ajustamos seus parâmetros às vitórias observadas. Não pressupomos que a rede já seja ótima. O treinamento busca fazer com que suas previsões concordem com as comparações.

Tomando o negativo do logaritmo da probabilidade da escolha observada, obtemos a perda para o par.

$$
\mathcal L_{\mathrm{DPO}}
=-\log\sigma\!\left(
\beta\left[
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)}
-
\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\right]
\right).
$$

A expressão

$$
\hat r_\theta(x,y)
=\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}
$$

costuma receber o nome de **recompensa implícita**. Para interpretar o termo, é preciso lembrar que o DPO não produz uma função de recompensa autônoma capaz de avaliar por conta própria saídas arbitrárias de modelos. A recompensa é definida a partir de duas políticas, sob as hipóteses do modelo de preferências adotado.

A formulação original do DPO usa pares fixos no treinamento e dispensa a geração de respostas a cada etapa. Se calcularmos previamente as log-probabilidades da referência para esses pares, podemos retirar o checkpoint de referência do processo de otimização. Pares novos exigem novos valores de referência. Mudanças na tokenização ou na política de referência invalidam os valores correspondentes armazenados em cache. Assim, ainda podemos usar o cache quando renovamos o conjunto de dados, desde que façamos os cálculos adicionais e mantenhamos os registros atualizados.

Podemos calcular a pontuação implícita de uma resposta nova sempre que ambas as políticas lhe atribuírem probabilidade positiva. O cálculo depende das duas políticas e, por isso, não funciona como um avaliador treinado de forma independente. Uma diferença positiva de recompensa implícita indica a ordenação em relação à referência. Ela não permite tirar conclusões sobre a qualidade das respostas além do que sustentam as comparações de treinamento.

Para uma resposta, $\log\pi_\theta(y\mid x)$ é a soma de $\log\pi_\theta(y_t\mid x,y_{<t})$ sobre seus tokens-alvo. Como no módulo 13, alinhe cada alvo uma única vez com os logits da posição anterior e depois exclua as posições do prompt e do preenchimento. As duas políticas devem usar o mesmo template de diálogo, a mesma tokenização e a mesma convenção para marcar o fim da resposta. Caso contrário, a diferença entre as log-probabilidades também refletirá divergências de representação.

![VIZ m14/03 — otimização direta com pares de preferência](assets/modern-llms/en/module-14/m14_03_dpo.svg)

## 7. Exemplo resolvido B — Interpretando a margem do DPO

No par I, a resposta preferida tem log-probabilidades $-12.0$ e $-13.0$ sob a política atual e a política de referência, respectivamente. Sua razão logarítmica é, portanto, $+1.0$. Para a resposta rejeitada, os valores são $-11.5$ e $-10.8$, resultando em uma razão logarítmica de $-0.7$.

Com $\beta=0.1$,

$$
z=0.1\,[1.0-(-0.7)]=0.170.
$$

Observe o que a própria política atual indica. A resposta preferida tem log-probabilidade $-12$, abaixo de $-11.5$ para a resposta rejeitada. Nesse sentido absoluto, ela ainda é menos provável. A margem positiva do DPO expressa outra ordenação: quanto a probabilidade de cada resposta mudou em relação à referência. É essencial manter essas comparações separadas para interpretar o exemplo.

Para esse par, a perda e o módulo da derivada em relação a $z$ são

$$
\mathcal L=-\log\sigma(0.170)=0.6118,
\qquad
\left|\frac{\partial\mathcal L}{\partial z}\right|
=\sigma(-z)=0.4576.
$$

No par II, mantemos os valores da política e usamos as log-probabilidades de referência $(-12.8,-11.65)$ para as respostas preferida e rejeitada. As razões logarítmicas são $0.8$ e $0.15$, com diferença de $0.65$. Assim, $z=0.065$ e o módulo da derivada é 0.4838. Na fronteira de decisão, em que $z=0$, o módulo vale 0.5. Para um par ordenado incorretamente, com $z<0$, ele supera 0.5 e se aproxima de 1 conforme $z$ se torna muito negativo. Portanto, um par próximo da fronteira exerce uma força maior que um par já bem ordenado, enquanto um par muito mal ordenado recebe um peso local ainda maior.

Se avaliarmos o par I com $\beta=0.5$, então $z=0.85$, a perda cai para 0.356 e $\sigma(-z)$ passa a 0.299. Esse número, por si só, não indica que o treinamento ficou mais fraco. O gradiente em relação aos parâmetros do modelo também contém o fator $\beta$, e $\beta$ altera a escala usada para julgar o movimento da política em relação à referência. Na prática, deve ser ajustado levando em conta a deriva KL, a qualidade das respostas e a distribuição das margens dos pares.

O último elo liga a margem escalar aos pesos da rede. Como a referência é fixa, a regra da cadeia resulta em

$$
\nabla_\theta\mathcal L_{\mathrm{DPO}}
=-\beta\sigma(-z)
\left[\nabla_\theta\log\pi_\theta(y_w\mid x)
-\nabla_\theta\log\pi_\theta(y_l\mid x)\right].
$$

Minimizar a perda significa avançar na direção oposta à desse gradiente. O par exerce pressão a favor da resposta preferida em relação à rejeitada; o escalar que aparece fora dos colchetes determina a intensidade dessa pressão. Agora vemos os dois papéis do coeficiente. Ele multiplica diretamente o gradiente e também altera o argumento da sigmoide. Parâmetros compartilhados, outros pares e o tamanho finito de cada etapa do otimizador impedem garantir que uma probabilidade aumente independentemente enquanto a outra diminui. A equação mostra o caminho completo do aprendizado: comparação, margem relativa à referência, peso do par e gradientes das log-probabilidades.

![VIZ m14/04 — uma sigmoide, duas interpretações](assets/modern-llms/en/module-14/m14_04_bt_dpo.png)

## 8. Perdas diretas de preferência diferem pelo contrato, não pela marca

É mais fácil navegar por essa família de métodos quando descrevemos cada um pelos dados que espera, pela referência que usa e pela margem que busca criar.

### IPO: definir uma diferença finita

A **Otimização de Preferências por Identidade (IPO)** é derivada como um caso especial da estrutura mais ampla $\Psi$PO. Ela substitui a pressão logística ilimitada do DPO por um objetivo que busca uma diferença finita de preferência. Isso pode ser útil quando os rótulos contêm ruído ou quando muitos pares são realmente parecidos.

A diferença finita é uma hipótese indutiva, não uma correção gratuita. Um alvo inadequado pode ajustar de menos preferências fortes ou codificar uma calibração incorreta.

### KTO: aprender com exemplos desejáveis e indesejáveis

A **Otimização Kahneman–Tversky (KTO)** dispensa a exigência de que cada rótulo venha em um par. Cada exemplo é marcado como desejável ou indesejável e avaliado em relação a um ponto de referência.

Pode ser mais fácil coletar uma avaliação para uma única resposta, pois não é necessário apresentar uma alternativa. Em contrapartida, não se identifica qual resposta seria comparada. Uma avaliação binária isolada ou uma escolha binária entre duas respostas não especifica diretamente a intensidade da preferência nem o motivo. Para isso, são necessárias anotações ou explicações adicionais. A utilidade do feedback por exemplo depende da qualidade dos exemplos negativos, do equilíbrio entre classes e do ponto de referência.

### SimPO: recompensa por sequência sem modelo de referência

A **Otimização Simples de Preferências (SimPO)** usa a log-probabilidade média da sequência como recompensa implícita e acrescenta uma margem-alvo. A normalização pelo comprimento substitui a soma das log-probabilidades dos tokens pela média, enquanto a ausência de um modelo de referência separado reduz memória e computação.

A normalização pelo comprimento altera o incentivo. Ela não garante neutralidade quanto ao tamanho das respostas em todos os conjuntos de dados e protocolos de avaliação.

Defina $\bar\ell_\theta(y)=\log\pi_\theta(y\mid x)/|y|$ como a log-probabilidade média por token de uma conclusão. Um par no SimPO contribui com $-\log\sigma(\beta[\bar\ell_\theta(y_w)-\bar\ell_\theta(y_l)]-\gamma)$, em que $\gamma$ define a margem-alvo. A amostragem autorregressiva comum segue o produto das probabilidades dos tokens. Ela não ordena respostas completas por essa média. Portanto, a normalização pelo comprimento é uma escolha de objetivo cujo efeito deve ser avaliado nos comprimentos e na qualidade das respostas geradas.

### ORPO: alinhamento de preferências no próprio ajuste por instruções

A **Otimização por Razão de Chances de Preferência (ORPO)** combina a verossimilhança da resposta preferida com uma penalidade baseada na razão de chances para a resposta rejeitada. Ela dispensa um modelo de referência e foi concebida como um objetivo monolítico de ajuste por instruções, em vez de uma etapa de alinhamento separada.

O pipeline mais simples cria um acoplamento maior entre os componentes. Quando os resultados pioram, é preciso diagnosticar em conjunto a parte supervisionada e a parte de preferências.

DPO continua sendo uma referência sólida e reproduzível. KTO é atraente para feedback por exemplo, SimPO para configurações sem modelo de referência, ORPO para uma única etapa conjunta e IPO quando uma diferença-alvo finita representa melhor as anotações.

![VIZ m14/05 — mapa dos métodos diretos de preferência](assets/modern-llms/en/module-14/m14_05_dpo_family.svg)

## 9. RLOO e GRPO: usando outras trajetórias como referência

Pares offline não acompanham a política indefinidamente. Em tarefas verificáveis, muitas vezes é melhor gerar novas respostas com a política atual e pontuá-las imediatamente.

A recompensa já informa como cada resposta se saiu. O grupo fornece uma segunda comparação: como esse resultado se compara às outras tentativas para o mesmo prompt? Isso não substitui o verificador externo por uma votação. É uma forma de obter um valor de referência para ponderar os gradientes, repetindo amostragens da mesma política sob as mesmas condições.

O **REINFORCE Leave-One-Out (RLOO)** amostra $G$ respostas para um prompt. Para a resposta $i$, a recompensa média das outras $G-1$ respostas serve de referência:

$$
b_i=\frac{1}{G-1}\sum_{j\ne i}r_j,
\qquad
A_i=r_i-b_i.
$$

Sob as hipóteses usuais de independência condicional, a referência não depende da resposta $i$ e preserva a esperança do gradiente REINFORCE.

A condição explicada na seção 3 fica mais concreta aqui. Mantemos o prompt fixo e amostramos respostas independentemente da mesma política congelada. A média das outras respostas é aleatória, mas não inclui a recompensa daquela cujo gradiente está ponderando. Além disso, é condicionalmente independente dela. Portanto, sua contribuição média para o gradiente é zero. Se algum mecanismo adicional acoplar as amostras, chamá-las de leave-one-out não basta para estabelecer independência.

A **Otimização de Política Relativa ao Grupo (GRPO)** padroniza as recompensas usando estatísticas de todo o grupo:

$$
A_i=\frac{r_i-\operatorname{mean}(r_{1:G})}
{\operatorname{std}(r_{1:G})}.
$$

A vantagem é inserida em um objetivo com clipping no estilo PPO, sem exigir um modelo de valor aprendido. O GRPO costuma ser associado ao RLVR, embora a recompensa também possa vir de um avaliador aprendido.

Considere o vetor binário de recompensas

```text
[1, 0, 0, 1, 0, 0, 1, 0].
```

A média é 0,375 e o desvio padrão populacional é 0,4841. As respostas bem-sucedidas recebem

$$
A_+=1.291,
$$

e as malsucedidas recebem

$$
A_-=-0.775.
$$

A soma das vantagens é zero. Isso decorre do centramento dentro do grupo e não prova que o estimador seja igual à vantagem esperada verdadeira. Como cada amostra participa das estatísticas usadas para normalizá-la, métodos relativos ao grupo podem introduzir vieses que dependem da dificuldade e do comprimento.

Uma soma nula também não significa que a atualização dos pesos seja nula. Cada vantagem multiplica um vetor de gradiente de log-probabilidade diferente. Os coeficientes escalares podem se cancelar, mas os vetores ponderados podem não se cancelar. O centramento serve para distinguir quais respostas amostradas devem ganhar probabilidade em relação às demais.

Um grupo com recompensas idênticas tem variância zero. Se as recompensas forem Bernoulli com probabilidade de sucesso de 0,3 e $G=8$, a probabilidade de o grupo inteiro ter sucesso ou fracassar é

$$
0.3^8+0.7^8=0.0577.
$$

Esse grupo não contém informação para ordenar respostas. Ignorá-lo, amostrar novamente ou atribuir vantagens zero são escolhas explícitas de política. Somar um epsilon ao denominador apenas evita uma exceção numérica.

Usamos o desvio padrão populacional, `ddof=0`. Trocar por `ddof=1` multiplica as vantagens por $\sqrt{(G-1)/G}$ e altera a escala da atualização para a mesma taxa de aprendizado. Recompensas iguais geram vantagens nulas para o gradiente de política, mas uma penalidade KL separada ainda pode atualizar o modelo. Descartar um grupo também muda o denominador da média; coletar outro grupo exige trajetórias adicionais.

**Transformando uma vantagem em atualização.** Até aqui, pontuamos respostas completas, enquanto a rede produz uma distribuição em cada posição de token. A fatoração autorregressiva conecta as duas coisas, pois a log-probabilidade de uma resposta é a soma das log-probabilidades dos tokens. Antes de introduzir clipping ou escolher pesos por comprimento, a forma básica do gradiente ponderado é

$$
\begin{aligned}
\hat g&=\frac1G\sum_{i=1}^G A_i\nabla_\theta\log\pi_\theta(y_i\mid x),\\
\nabla_\theta\log\pi_\theta(y_i\mid x)
&=\sum_{t=1}^{|y_i|}\nabla_\theta
\log\pi_\theta(y_{i,t}\mid x,y_{i,<t}).
\end{aligned}
$$

Nesta forma inicial, o resultado de cada resposta pondera as contribuições de todos os seus tokens. Isso não prova que cada token causou o sucesso nem que mereça a mesma pontuação local. O verificador julgou o resultado completo. A equação explica como esse resultado pode chegar aos parâmetros do modelo autorregressivo. As propriedades estatísticas do estimador ainda dependem de como as vantagens foram construídas. A normalização por comprimento abaixo acrescenta outra escolha de pesos para as respostas.

Congele a política de amostragem $\pi_{\mathrm{old}}$ para um lote de trajetórias. Ela é diferente de $\pi_{\mathrm{ref}}$. A primeira acompanha os lotes sucessivos de trajetórias; a segunda serve de referência de longo prazo. No início, a política treinável coincide com a que coletou as respostas. Se reutilizarmos o lote por várias etapas do otimizador, as probabilidades dos tokens registrados começarão a mudar.

Compare a nova probabilidade de cada token registrado à anterior, no mesmo prefixo. A razão começa em um e mede quanto aquela continuação específica foi fortalecida ou enfraquecida. Ela entra em um objetivo local no estilo PPO. Não é uma razão de verossimilhança da trajetória inteira. A razão de um token não corrige mudanças arbitrárias na distribuição de todos os prefixos registrados. Para o token $t$ da resposta $i$, definimos

$$
\rho_{i,t}=\frac{\pi_\theta(y_{i,t}\mid x,y_{i,<t})}
{\pi_{\mathrm{old}}(y_{i,t}\mid x,y_{i,<t})},
\qquad
q_{i,t}=\min\!\left(\rho_{i,t}A_i,\,
\operatorname{clip}(\rho_{i,t},1-\epsilon_{\mathrm{low}},1+\epsilon_{\mathrm{high}})A_i\right).
$$

Maximize uma média de $q$, ou minimize seu negativo, tratando as probabilidades antigas e as vantagens como constantes. Primeiro, observe o termo sem clipping. Seu gradiente é

$$
\nabla_\theta(\rho_{i,t}A_i)
=\rho_{i,t}A_i\nabla_\theta
\log\pi_\theta(y_{i,t}\mid x,y_{i,<t}).
$$

Quando as políticas atual e antiga coincidem, a razão vale um e recuperamos a direção conhecida do gradiente ponderado para aquele token. Conforme a otimização avança, a razão reflete a probabilidade alterada. O clipping limita o benefício adicional de avançar demais na direção indicada pela vantagem.

Com vantagem positiva, aumentar a probabilidade melhora o termo sem clipping. Quando a razão ultrapassa o limite superior, o ramo com clipping fica fixo e o mínimo o seleciona. Aumentar ainda mais a probabilidade não traz benefício adicional por esse termo. O movimento na direção errada é diferente. Se a probabilidade cair, o mínimo mantém o valor sem clipping, que piora, em vez de ocultá-lo atrás de um limite inferior.

Com vantagem negativa, reduzir a probabilidade torna a contribuição negativa menos intensa e melhora o objetivo maximizado. Abaixo do limite inferior, o ramo com clipping restringe essa melhora. Aumentar a probabilidade do token desfavorecido continua sendo prejudicial. O mínimo não impõe um limite simétrico a toda mudança. Ele restringe melhorias excessivas e mantém a penalidade para movimentos adversos.

O clipping molda o objetivo, mas não garante que todas as razões de probabilidade permaneçam dentro do intervalo após uma etapa do otimizador. Pesos compartilhados mudam muitas probabilidades de uma vez, inclusive aquelas cujos termos individuais já atingiram um platô. [PPO-Clip no Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html) desenvolve a mesma interpretação dos dois sinais.

O denominador faz parte do algoritmo. O GRPO original calcula primeiro a média dos tokens dentro de cada resposta e depois a média entre respostas, $G^{-1}\sum_i |y_i|^{-1}\sum_t q_{i,t}$. A média por token divide $\sum_{i,t}q_{i,t}$ por $\sum_i|y_i|$. O exemplo numérico do notebook usa essa normalização, assim como esse componente do DAPO. Se as respostas tiverem comprimentos 1 e 3 e valores constantes por token iguais a 2 e 0, essas médias serão 1 e 0,5, respectivamente. O preenchimento não entra em nenhuma soma. Se houver regularização KL, especifique seu coeficiente e sua normalização separadamente.

![VIZ m14/06 — vantagens relativas ao grupo](assets/modern-llms/en/module-14/m14_06_grpo.svg)

## 10. Exemplo resolvido D — Um modelo de memória deliberadamente simplificado

Considere um modelo com 8,03 bilhões de parâmetros. Para o modelo didático com Adam, conte 16 bytes por parâmetro: pesos bf16 (2), gradientes bf16 (2), uma cópia-mestre fp32 (4) e dois estados fp32 do Adam (4 + 4). Uma cópia congelada em bf16 custa 2 bytes por parâmetro. Outras escolhas de precisão e otimizador alteram essa contabilidade.

Um modelo treinável ocupa

$$
\frac{8.03\times10^9\times16}{2^{30}}
=119.7\ \text{GiB},
$$

enquanto uma cópia congelada ocupa 14,96 GiB.

Para uma configuração didática transparente de PPO, contamos duas redes completas treináveis, a política e o crítico, e duas redes congeladas, a política de referência e o modelo de recompensa:

$$
\frac{36\cdot8.03\cdot10^9}{2^{30}}\approx269.2\ \text{GiB}.
$$

O DPO com uma política de referência residente usa

$$
\frac{18\cdot8.03\cdot10^9}{2^{30}}\approx134.6\ \text{GiB}.
$$

Sob essas hipóteses, a razão é exatamente 2,00, e o crítico representa cerca de 44% do total do PPO.

Este esquema ilustra a composição da memória, sem estimar o uso de um cluster real. Ele omite ativações, estado KV das trajetórias, buffers temporários, fragmentação de parâmetros entre dispositivos, redes-base compartilhadas, PEFT, variantes do otimizador e posicionamento distribuído. Um sistema GRPO ainda pode precisar de um modelo de referência para a KL, de uma cópia para amostragem e de trabalhadores dedicados à geração de trajetórias.

Em um conjunto fixo de dados para DPO, armazenar em cache as log-probabilidades da referência permite retirar o checkpoint congelado da etapa de otimização. O orçamento persistente para os estados do modelo então se aproxima do caso de SFT. Essa propriedade pertence ao fluxo de trabalho offline e não a toda implementação possível de DPO.

## 11. Exemplo resolvido E — A geração de trajetórias pode custar muito mais que a atualização

Considere um lote ilustrativo de RLVR com:

- 256 prompts;
- 8 respostas para cada prompt;
- 4.000 tokens gerados por resposta.

O volume de trajetórias é

$$
256\times8\times4000=8{,}192{,}000
$$

tokens.

Com cada um dos oito aceleradores gerando a 209,4 tokens/s, a geração leva

$$
\frac{8{,}192{,}000}{8\times209.4}
=4890.2\ \text{s}
=81.5\ \text{min}.
$$

Estimamos uma passagem de treinamento usando $6ND$ para um modelo de 8,03 bilhões de parâmetros. Com 990 TFLOP/s por acelerador e MFU de 40% nos oito aceleradores, a estimativa é $6\cdot8.03\cdot10^9\cdot8{,}192{,}000/(8\cdot990\cdot10^{12}\cdot0.4\cdot60)\approx2.076444$ minutos.

Calcule a razão antes de arredondar qualquer duração. Com seis casas decimais, temos

$$
81.502706/2.076444\approx39.2511.
$$

O GRPO não garante esse número. Ele decorre do comprimento escolhido para as respostas, da vazão, do tamanho do modelo e da utilização assumida. O exemplo mostra que a decodificação autorregressiva pode determinar o tempo de parede do RL, superando a retropropagação.

Essa observação motiva quatro técnicas de sistema:

1. inferência mais rápida e barata para gerar trajetórias;
2. alocação adaptativa do número de amostras e do comprimento das respostas;
3. sobreposição da geração de trajetórias com a otimização;
4. controle explícito da defasagem da política no treinamento assíncrono.

verl e NeMo RL oferecem arquiteturas com geração e treinamento separados ou assíncronos. O ganho traz um custo: enquanto aguardam nas filas, trajetórias geradas por parâmetros antigos ficam cada vez mais fora da distribuição da política atual.

Os 209,4 tokens/s são uma taxa agregada presumida por dispositivo para determinada configuração de lotes, não uma taxa garantida por usuário. O cálculo conta os tokens gerados e uma passagem de treinamento sobre eles. O processamento dos prompts, o prefill, a avaliação da recompensa e da referência, épocas extras de otimização e comunicação também exigem computação. Contabilize esses fatores separadamente antes de usar a estimativa para dimensionar um sistema.

![VIZ m14/07 — os custos do RL baseado em grupos](assets/modern-llms/en/module-14/m14_07_grpo_memory.png)

## 12. O que as variantes posteriores do GRPO procuram corrigir

A adoção do GRPO expôs vários modos de falha independentes: grupos sem sinal relativo, colapso da exploração, viés em relação ao comprimento das respostas, viés ligado à dificuldade dos prompts e custo alto de amostragem. Os métodos posteriores devem ser entendidos como correções específicas, não como uma sequência única de posições em um ranking.

### DAPO: uma receita completa para grande escala

A **Otimização de Política com Clipping Desacoplado e Amostragem Dinâmica (DAPO)** combina quatro mecanismos.

1. **Clip-Higher** usa um limite superior para a razão mais amplo que o limite inferior e, assim, favorece a exploração.
2. **Amostragem Dinâmica** descarta grupos com recompensas iguais e continua coletando até reunir no lote grupos informativos em quantidade suficiente.
3. **Perda de Gradiente de Política no Nível do Token** altera a unidade de média, fazendo respostas longas e curtas contribuírem de forma diferente da média por resposta.
4. **Modelagem de Recompensa para Respostas Longas** suaviza a recompensa perto do limite de truncamento.

A receita publicada também define como zero a penalidade KL explícita. Essa é uma escolha empírica de sistema, não um teorema geral de que a regularização em relação à referência seja desnecessária.

### Dr. GRPO: examinando a própria normalização

O artigo **Understanding R1-Zero-Like Training** argumenta que a normalização pelo comprimento das respostas e pelo desvio padrão do grupo pode introduzir viés de otimização. A variante Dr. GRPO remove partes dessa normalização e melhora a eficiência de tokens nos experimentos dos autores.

O artigo também apresenta um ponto metodológico mais amplo. O checkpoint-base já determina quais comportamentos o RL pode amplificar. Um “momento eureca” observado durante o treinamento não deve ser automaticamente interpretado como uma capacidade criada do nada.

### 2025–2026: análise teórica das vantagens relativas ao grupo

Análises recentes estudam o viés sistemático associado à dificuldade dos prompts e reinterpretam o GRPO como um objetivo contrastivo. Esses resultados não tornam o GRPO inútil. Eles substituem a explicação simplista de que “a média do grupo é um crítico gratuito” por uma interpretação mais precisa: a normalização relativa ao grupo é um estimador prático com vieses indutivos identificáveis.

Uma implementação séria precisa documentar pelo menos seis escolhas:

- definição da recompensa;
- tratamento de grupos com variância zero;
- unidade de média: prompt, conclusão ou token;
- posição e coeficiente do termo KL;
- atualidade dos dados das trajetórias;
- evolução da dificuldade dos prompts e do comprimento das respostas.

Um exemplo exato e pequeno revela uma fonte de viés. Seja $a$ uma variável de Bernoulli com $p=\sigma(\theta)$ e recompensa $a$. O gradiente verdadeiro da recompensa é $p(1-p)$. Subtrair a média do grupo inteiro, que inclui a própria amostra, produz esperança $(G-1)p(1-p)/G$. Uma referência leave-one-out preserva $p(1-p)$.

Para ver de onde vem esse fator, fixamos o prompt e extraímos respostas independentes de uma política. A recompensa média do grupo é a média dos resultados binários. A derivada da log-probabilidade de um resultado individual tem uma forma simples:

$$
\bar a=\frac1G\sum_{j=1}^G a_j,
\qquad
\frac{\partial}{\partial\theta}\log\pi_\theta(a_i)=a_i-p.
$$

Ela é positiva quando há sucesso, negativa quando há falha e tem esperança zero. A média do grupo inteiro subtrai parte da própria recompensa da resposta atual, com peso igual ao inverso do tamanho do grupo. As recompensas das outras respostas são independentes desse resultado. Separando esses termos, obtemos

$$
\begin{aligned}
\mathbb E[(a_i-\bar a)(a_i-p)]
&=\left(1-\frac1G\right)\mathbb E[a_i(a_i-p)]
-\frac1G\sum_{j\ne i}\mathbb E[a_j]\mathbb E[a_i-p]\\
&=\frac{G-1}{G}\,p(1-p).
\end{aligned}
$$

As contribuições das respostas irmãs desaparecem pela mesma propriedade da referência demonstrada na seção 3. O termo da própria resposta não desaparece, pois sua recompensa está relacionada ao próprio gradiente de pontuação. A referência leave-one-out exclui essa recompensa e, por isso, preserva o gradiente esperado completo. Tirar a média das contribuições do grupo não altera essas esperanças.

Para $p=0.3$ e $G=8$, os resultados são 0,18375 e 0,21. Esse cálculo não divide pelo desvio padrão, o que introduziria outra dependência do grupo amostrado. O notebook enumera todos os $2^8$ grupos antes de comparar o resultado com uma simulação.

Com tamanho de grupo fixo, esse exemplo restrito altera apenas a escala por uma constante. Ele não demonstra que ajustar a taxa de aprendizado corrija todas as diferenças introduzidas pelo GRPO. Um desvio padrão aleatório, a seleção de grupos e a normalização por comprimento podem mudar os pesos relativos de prompts e respostas. Convém separar duas perguntas: o estimador corresponde ao gradiente do objetivo original? E qual objetivo é definido pela ponderação escolhida?

Dr. GRPO usa um denominador de tokens constante, $G L_{\max}$, e remove a escala da recompensa pelo desvio padrão do grupo. Um denominador constante difere tanto de uma média por resposta quanto de uma média pelo número real de tokens gerados. Portanto, a designação “GRPO”, por si só, não traz informação suficiente para reproduzir uma execução de treinamento.

![VIZ m14/08 — categorias de correções do GRPO](assets/modern-llms/en/module-14/m14_08_grpo_line.svg)

## 13. Código de nível um: o núcleo numérico

As funções a seguir reproduzem os exemplos fixos do módulo. Elas são intencionalmente menores que um treinador. O objetivo é tornar explícito o contrato de cada cálculo.

```python
import math
import numpy as np

def stable_sigmoid(x):
    """Numerically stable sigmoid."""
    x = np.asarray(x, dtype=np.float64)
    return np.exp(-np.logaddexp(0.0, -x))

def dpo_loss(policy_lp_w, policy_lp_l, ref_lp_w, ref_lp_l, beta=0.1):
    """DPO from completion-token log-probability sums."""
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be finite and positive")

    pw, pl, rw, rl = np.broadcast_arrays(
        np.asarray(policy_lp_w, dtype=float),
        np.asarray(policy_lp_l, dtype=float),
        np.asarray(ref_lp_w, dtype=float),
        np.asarray(ref_lp_l, dtype=float),
    )
    if not all(np.all(np.isfinite(v)) for v in (pw, pl, rw, rl)):
        raise ValueError("log probabilities must be finite")

    z = beta * ((pw - rw) - (pl - rl))
    loss = np.logaddexp(0.0, -z)
    local_slope = stable_sigmoid(-z)
    return loss, local_slope, z > 0

def grpo_advantages(rewards, *, on_degenerate="raise"):
    """Population normalization with explicit zero-variance handling."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1 or r.size < 2 or not np.all(np.isfinite(r)):
        raise ValueError("rewards must be a finite one-dimensional group of size >= 2")

    if on_degenerate not in ("raise", "zeros"):
        raise ValueError("on_degenerate must be raise or zeros")
    std = float(r.std(ddof=0))
    if std == 0.0:
        if on_degenerate == "zeros":
            return np.zeros_like(r)
        raise ValueError("the group contains no relative signal")
    return (r - r.mean()) / std

def stage_memory_gib(n_params, stack):
    """Teaching estimate of persistent model states, excluding activations."""
    if not math.isfinite(n_params) or n_params <= 0:
        raise ValueError("n_params must be finite and positive")
    bytes_per_parameter = {"train": 16, "frozen_bf16": 2}
    return sum(bytes_per_parameter[kind] * n_params for kind in stack) / 2**30

ppo = stage_memory_gib(
    8.03e9,
    ["train", "train", "frozen_bf16", "frozen_bf16"],
)
dpo = stage_memory_gib(8.03e9, ["train", "frozen_bf16"])
```

`np.logaddexp(0, -z)` é a forma numericamente estável de $-\log\sigma(z)$. `local_slope` é o módulo da derivada em relação à margem escalar, não a norma do gradiente dos parâmetros. `grpo_advantages` exige que quem chama a função decida o que fazer com um grupo cuja variância é zero. O nome e a docstring de `stage_memory_gib` declaram sua limitação: ativações e o estado das trajetórias não entram na estimativa de memória do modelo.

## 15. RLVR também obedece à lei de Goodhart

O **aprendizado por reforço com recompensas verificáveis (RLVR)** substitui um indicador subjetivo de recompensa por um verificador programático. Testes unitários, comparação com uma resposta exata, verificadores de provas e condições de sucesso de um ambiente podem fornecer uma supervisão especialmente clara.

“Verificável” não significa “impossível de explorar”. A política otimiza o verificador disponível, não a intenção por trás dele.

- Uma suíte de testes incompleta pode recompensar um programa frágil.
- Um analisador pode aceitar um formato especial de saída que contorne o raciocínio pretendido.
- Uma recompensa pelo resultado final não distingue uma solução robusta de um palpite de sorte.
- Um limite rígido de comprimento pode incentivar o encerramento prematuro ou o preenchimento de todo o orçamento.
- Quando os prompts fáceis passam a ser respondidos corretamente em todos os casos, deixam de contribuir sinal relativo para métodos baseados em grupos.

Um painel maduro de RLVR acompanha mais do que a recompensa média. Ele monitora o comprimento das respostas, a taxa de grupos com variância zero, a entropia da política, as falhas do verificador, os testes reservados e as trajetórias amostradas que foram revisadas por pessoas.

O limite entre SFT e RL é permeável. Trajetórias de alta qualidade podem ser reaproveitadas em uma nova mistura de demonstrações. Inversamente, um checkpoint de SFT pode servir como política inicial para RL online. Receitas sólidas de pós-treinamento alternam esses sinais em vez de tratá-los como abordagens incompatíveis.

## 16. Três abordagens abertas: RLAIF, raciocínio em várias etapas e ambientes

### IA Constitucional e RLAIF

A IA Constitucional usa um conjunto escrito de princípios para ampliar a supervisão. Na fase supervisionada, um modelo gera uma resposta, faz uma crítica com base em um princípio selecionado e produz uma revisão. As respostas revisadas passam a compor os dados de ajuste fino. Na fase de RL, um modelo avalia pares, um modelo de preferências é treinado com esses rótulos de IA e a política é otimizada com base nele. Essa segunda etapa é comumente chamada **aprendizado por reforço com feedback de IA (RLAIF)**.

O feedback de IA reduz a quantidade necessária de comparações humanas. A governança, porém, continua tendo custos. É preciso elaborar a constituição, calibrar o avaliador, medir vieses sistemáticos e auditar modos de falha que se reforçam mutuamente.

### DeepSeek-R1 como receita pública em várias etapas

O DeepSeek-R1 documenta quatro etapas distintas:

1. SFT de inicialização a frio com uma pequena coleção de demonstrações longas de raciocínio;
2. RL focado em raciocínio, com recompensas verificáveis;
3. amostragem por rejeição, seguida de outra etapa de SFT;
4. RL mais amplo, cobrindo objetivos gerais de utilidade e segurança.

O R1-Zero inicia a etapa de RL diretamente a partir de um modelo-base. Ele demonstra que RL em grande escala guiado por verificadores pode amplificar comportamentos de raciocínio sem uma etapa preliminar de SFT, embora também relate problemas de legibilidade e mistura de idiomas. Análises posteriores enfatizam que o modelo-base já contém boa parte da estrutura que o RL seleciona e fortalece.

### Ambientes interativos

Um problema matemático de turno único pode ser representado por um prompt, uma resposta e um verificador. Um agente que usa navegador, terminal ou ferramenta de software percorre uma sequência de observações e ações. O ambiente precisa executar as ferramentas, preservar o estado, devolver erros e definir o sucesso.

O **NeMo Gym** trata um ambiente como a combinação de dados, estrutura de execução do agente, ferramentas e lógica de verificação. O **NeMo RL** e o **verl** oferecem suporte a trajetórias com vários turnos e sistemas que separam a geração do treinamento. Esse é o sentido operacional de RL nativo de ambientes: o ambiente faz parte da especificação de treinamento, não é apenas uma função de recompensa final.

Quando um modelo proprietário não tem uma receita pública completa de pós-treinamento, seu comportamento não preenche essa lacuna de evidências. O esforço de raciocínio ajustável, cadeias de pensamento ocultas ou o bom uso de ferramentas não permitem identificar univocamente PPO, DPO, GRPO, destilação ou uma mistura específica. O comportamento público não deve ser apresentado como evidência de um algoritmo não divulgado.

![VIZ m14/09 — dos pares aos ambientes](assets/modern-llms/en/module-14/m14_09_landscape.svg)

## 17. Como ler o passaporte de pós-treinamento

O nome de um algoritmo não basta para reproduzir ou avaliar um sistema de pós-treinamento.

### Dados e distribuição da política

- Os exemplos são demonstrações, pares de preferência, rótulos por resposta ou trajetórias online?
- Qual política gerou as respostas: o ator atual, um checkpoint anterior ou um professor mais forte?
- As trajetórias são reutilizadas? Por quanto tempo?
- Como são controlados a contaminação dos benchmarks e a sobreposição entre treino e avaliação?

### Contrato da recompensa

- O feedback vem de pessoas, de um avaliador aprendido, de regras determinísticas, de testes ou de um ambiente?
- A recompensa é atribuída uma vez por resposta ou ao longo da trajetória?
- Como são tratados o sucesso parcial, a ambiguidade, o truncamento e as chamadas inválidas de ferramentas?
- Que evidências demonstram a precisão do próprio verificador?

### Otimização

- O algoritmo é offline, segue a política atual ou é deliberadamente fora da política?
- Quais funções estão presentes: política atual, política antiga, referência, crítico e modelo de recompensa?
- Em que ponto se aplica a regularização KL?
- A perda é calculada pela média de prompts, respostas ou tokens?
- O que acontece com grupos de variância zero e recompensas extremas?

### Sistemas

- Os trabalhadores de geração de trajetórias e de treinamento ficam juntos ou separados?
- O ciclo é síncrono, fica uma etapa atrasado ou é totalmente assíncrono?
- Como se limita a defasagem das trajetórias?
- Que fração do tempo é gasta em decodificação, verificação, comunicação e otimização?

Quando essas informações não são fornecidas, a conclusão honesta é “a receita exata não foi divulgada”. Indícios comportamentais ajudam na avaliação, mas não permitem reconstruir com certeza a pilha de treinamento.

## 20. Principais conclusões e fontes

![VIZ m14/10 — otimização de preferências em uma página](assets/modern-llms/en/module-14/m14_10_cheatsheet.svg)

**Diferencie os sinais.** Demonstrações especificam um alvo. Preferências ordenam alternativas. Verificadores pontuam resultados. Especifique separadamente o formato do feedback, o procedimento de coleta de dados e a regra de atualização.

**RLHF clássico.** O SFT alimenta a modelagem de recompensas, que alimenta o PPO sob controle da KL. As quatro funções lógicas não precisam corresponder a quatro checkpoints completos e independentes em toda implementação.

**Bradley–Terry.** $P(y_w\succ y_l)=\sigma(r_w-r_l)$. Uma taxa de vitória de 75% corresponde a $\log3\approx1.099$ nesse modelo de comparação.

**DPO.** A recompensa implícita é a razão entre as probabilidades da política atual e da referência. A receita original do DPO usa pares offline e não requer geração de trajetórias nem um modelo de recompensa treinado separadamente.

**Variantes diretas.** IPO busca uma geometria diferente para a margem; KTO consome rótulos individuais de exemplos desejáveis ou indesejáveis; SimPO dispensa a referência e normaliza pelo comprimento; ORPO combina a verossimilhança supervisionada e a pressão de preferências em um único objetivo.

**RLOO e GRPO.** Ambos comparam trajetórias amostradas para o mesmo prompt. O RLOO usa uma referência leave-one-out. O GRPO padroniza pelo grupo inteiro e dispensa o crítico aprendido, mas seu estimador tem vieses identificáveis e casos de variância zero.

**Cenários fixos.** O modelo didático de estados persistentes estima 269,2 GiB para PPO e 134,6 GiB para DPO com uma política de referência residente. O cenário de geração de trajetórias produz uma razão de 39,3 entre o tempo de geração e uma passagem de treinamento. Ambos são cálculos condicionais às hipóteses declaradas.

**RLVR.** Um verificador programático reduz a subjetividade, mas continua sendo um alvo que pode ser explorado. A qualidade dos verificadores, as distribuições de comprimento, a entropia, os grupos degenerados e as tarefas reservadas fazem parte do contrato de avaliação.

**Mudança nos sistemas.** O pós-treinamento moderno por RL usa cada vez mais ambientes interativos, grupos de trabalhadores separados, filas assíncronas e controles explícitos de atualidade.

**Fontes primárias:**

- Christiano et al., *Aprendizado profundo por reforço a partir de preferências humanas* — [arxiv.org/abs/1706.03741](https://arxiv.org/abs/1706.03741)
- Ouyang et al., *Treinando modelos de linguagem para seguir instruções com feedback humano* — [arxiv.org/abs/2203.02155](https://arxiv.org/abs/2203.02155)
- Rafailov et al., *Otimização direta de preferências* — [arxiv.org/abs/2305.18290](https://arxiv.org/abs/2305.18290)
- Azar et al., $\Psi$PO / IPO — [arxiv.org/abs/2310.12036](https://arxiv.org/abs/2310.12036)
- Ethayarajh et al., KTO — [arxiv.org/abs/2402.01306](https://arxiv.org/abs/2402.01306)
- Meng et al., SimPO — [arxiv.org/abs/2405.14734](https://arxiv.org/abs/2405.14734)
- Hong et al., ORPO — [arxiv.org/abs/2403.07691](https://arxiv.org/abs/2403.07691)
- Ahmadian et al., RLOO — [arxiv.org/abs/2402.14740](https://arxiv.org/abs/2402.14740)
- Shao et al., DeepSeekMath / GRPO — [arxiv.org/abs/2402.03300](https://arxiv.org/abs/2402.03300)
- Guo et al., DeepSeek-R1 — [arxiv.org/abs/2501.12948](https://arxiv.org/abs/2501.12948)
- Yu et al., DAPO — [arxiv.org/abs/2503.14476](https://arxiv.org/abs/2503.14476)
- Liu et al., *Understanding R1-Zero-Like Training* / Dr. GRPO — [arxiv.org/abs/2503.20783](https://arxiv.org/abs/2503.20783)
- Wu et al., *It Takes Two: Your GRPO Is Secretly DPO* — [arxiv.org/abs/2510.00977](https://arxiv.org/abs/2510.00977)
- Yang et al., *Your Group-Relative Advantage Is Biased* — [arxiv.org/abs/2601.08521](https://arxiv.org/abs/2601.08521)
- Bai et al., IA Constitucional — [arxiv.org/abs/2212.08073](https://arxiv.org/abs/2212.08073)
- Lambert et al., Tülu 3 — [arxiv.org/abs/2411.15124](https://arxiv.org/abs/2411.15124)
- NeMo Gym — [docs.nvidia.com/nemo/gym](https://docs.nvidia.com/nemo/gym/)
- NeMo RL — [github.com/NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)
- verl — [github.com/verl-project/verl](https://github.com/verl-project/verl)

**Próximo:** o Módulo 15 estuda modelos de raciocínio e computação no momento do teste. Aqui alteramos a política. No próximo módulo, decidiremos quanto de computação uma política já treinada deve usar para uma solicitação específica.
