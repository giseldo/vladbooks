# Módulo 5. Aprender com dados fixos: imitação, métodos deep Q e RL off-line

> **Versão do material:** 2026.10  
> **Revisão do texto:** 2026-10-26  
> **Recorte factual:** 2026-08-05  
> **Idioma:** PT-BR  
> **Prática principal:** NumPy para cálculos locais e um notebook PyTorch separado, em inglês, com ambiente KeyDoorGrid autossuficiente, BC, DAgger, DQN, Double DQN, restrição no estilo de BCQ, CQL, IQL, FQE, Decision Transformer e um pipeline no nível de token inspirado em ILQL  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 9–13 horas, incluindo o notebook principal; o perfil completo de experimentos é opcional

No [Módulo 4](/courses/rl-for-llm/module-04/), uma política atualizada podia coletar outro lote de trajetórias e descobrir se seu comportamento havia melhorado. Este módulo pergunta o que ainda é possível **quando não haverá um próximo lote do ambiente**. Demonstrações, registros de transição, recompensas e pares de preferência continuam disponíveis. O aprendiz pode revisitá-los repetidamente, mas não pode perguntar o que teria acontecido depois de uma escolha ausente nos registros.

Evitar novas interações pode reduzir tanto os custos de coleta quanto os riscos da exploração. Também elimina uma forma de corrigir previsões equivocadas. Uma ação não observada pode continuar incerta não porque a rede seja pequena demais, mas porque várias explicações incompatíveis se ajustam exatamente às mesmas observações.

Vamos abordar essa restrição em etapas. A clonagem comportamental mostra primeiro o que se aprende imitando demonstrações. DAgger acrescenta rótulos nos estados visitados pelo aprendiz, enquanto o DQN comum continua reabastecendo um buffer de transições. **Esses dois métodos ainda têm acesso a novas interações.** Eles permitem ver o que a experiência adicional pode corrigir antes que a Aula 5.3 retire essa opção. Depois, estudaremos métodos projetados para um conjunto de dados fixo, seguidos por Decision Transformer e ILQL baseado em linguagem: duas maneiras diferentes de transformar trajetórias registradas em comportamento.

Não é necessário ter outra formação em RL clássico. Vamos partir das funções de valor, do bootstrapping e da distinção entre políticas de comportamento e alvo já desenvolvidos, introduzindo cada construção nova quando essas ferramentas conhecidas encontrarem uma limitação específica.

**Objetivos de aprendizagem.** Ao fim do módulo, você será capaz de:

1. escrever clonagem comportamental como máxima verossimilhança e declarar quando SFT no nível de token é um caso especial;
2. distinguir a distribuição de estados do especialista daquela induzida pela política aprendida;
3. derivar a perda exata num problema simples de corda bamba e explicar a dependência quadrática de pior caso em relação ao horizonte;
4. descrever agregação de dados pelo aprendiz (DAgger) sem confundir rótulos de ação do especialista com preferências ou recompensas escalares;
5. construir o alvo da rede Q profunda (DQN) e explicar os papéis distintos da memória de replay e da rede alvo;
6. calcular um alvo Double DQN e identificar a origem do viés de maximização;
7. distinguir RL off-line de aprendizado off-policy comum e de clonagem comportamental;
8. formular o problema de cobertura dos dados e provar um resultado simples de impossibilidade para uma ação não observada;
9. explicar aprendizado Q restrito ao lote (BCQ), gradiente determinístico de política profunda com atraso mais clonagem comportamental (TD3+BC), aprendizado Q conservador (CQL) e aprendizado Q implícito (IQL), sem alegar superioridade universal;
10. descrever Decision Transformer como modelo de sequência condicional e atualizar corretamente o retorno desejado restante;
11. separar SFT, RL off-line clássico, otimização direta por preferências (DPO), aprendizado Q implícito para linguagem (ILQL) e otimização on-line de política para LLMs.

---

![KeyDoorGrid com uma chave, porta trancada, armadilhas e um objetivo](assets/rl-for-llm/en/module-05/M5_keydoor_world_EN.png)

---

> **Percurso prático.** [Exercícios](/courses/rl-for-llm/module-05/exercises/), [questionários](/courses/rl-for-llm/module-05/tests/) e [prática executável](/courses/rl-for-llm/module-05/notebooks/) têm páginas separadas. Esta aula fornece uma explicação autossuficiente.

## Aula 5.1. Aprendizado por imitação e SFT

Começamos com registros que já especificam uma ação. Antes de estimar seu valor, precisamos entender o que um modelo aprende ao reproduzir as escolhas de outra pessoa — e o que muda quando as próprias escolhas do modelo determinam a entrada seguinte.

### Etapa 5.1.1 — Demonstrações em vez de recompensa

Comece com os dados fixos mais simples: um especialista mostrou o que fazer, mas não forneceu uma função de recompensa. Um conjunto de demonstrações contém pares

$$
D_E=\{(s_i,a_i)\}_{i=1}^{N},
$$

em que $s_i$ é um estado visitado pelo especialista e $a_i$ é a ação escolhida ali.

**BC** treina uma política parametrizada para prever a ação do especialista:

$$
\theta^*=\arg\max_\theta\sum_{(s,a)\in D_E}\log\pi_\theta(a\mid s).
$$

Isso é máxima verossimilhança comum. Com ações discretas, equivale a minimizar a entropia cruzada. Recompensa, funções de valor e equações de Bellman não aparecem no objetivo.

Agora traduza a notação para um LLM. Seja uma demonstração composta por um prompt $x$, uma resposta $y=(y_1,\ldots,y_T)$ e uma máscara $m_t$ igual a um apenas para tokens incluídos na perda. Então,

$$
\mathcal L_{\mathrm{SFT}}(\theta)
=-\sum_{(x,y)\in D_E}\sum_{t=1}^{T}m_t\log\pi_\theta(y_t\mid x,y_{<t}).
$$

Sob a abstração no nível de token $s_t=(x,y_{<t})$ e $a_t=y_t$, isso é BC em prefixos do especialista. A ressalva importa: a igualdade depende da unidade de ação, da construção do prefixo e da máscara. Se tokens de sistema, mensagens do usuário ou saídas de ferramentas também forem usados no treinamento, o objetivo continua sendo máxima verossimilhança, mas clona um processo mais amplo de geração de sequência.

![Clonagem comportamental e SFT no nível de token](assets/rl-for-llm/en/module-05/M5_bc_sft_bridge_EN.png)

A preparação das demonstrações, o empacotamento de sequências, as máscaras e o pipeline completo de SFT são desenvolvidos em *LLMs modernos*, Módulo 13, “Ajuste fino supervisionado e trabalho com dados” ([abrir módulo](/courses/modern-llms/module-13/)). Tokenização, tokens especiais e limites entre mensagens são abordados em *LLMs modernos*, Módulo 2, “Tokenização e embeddings” ([abrir módulo](/courses/modern-llms/module-02/)). As duas referências são opcionais aqui: o fato algorítmico necessário é mais restrito — o treinamento observa ações do demonstrador em estados gerados pelo demonstrador.

Para um tratamento mais profundo de log-verossimilhança negativa, entropia cruzada e divergência KL, consulte *Teoria da informação para ML*, Módulo 3, “Entropia cruzada e divergência KL” ([abrir módulo](/courses/information-theory-for-ml/module-03/)).

---

### Etapa 5.1.2 — Prefixos do conjunto de dados no treinamento, prefixos do modelo na geração

Durante o treinamento, um modelo de tokens recebe o prefixo anterior da demonstração. Isso é **teacher forcing**: o prefixo é aquele registrado no exemplo de treinamento, não necessariamente a única forma válida de expressar a resposta. Durante a geração, a próxima entrada contém os próprios tokens do modelo.

Seja $d_t^{\pi_E}(s)$ a distribuição de estados no instante $t$ sob o especialista e $d_t^{\pi_\theta}(s)$ a distribuição sob a política aprendida. Um erro padrão de BC é medido nos estados do especialista:

$$
\varepsilon_t
=\mathbb E_{s\sim d_t^{\pi_E}}
\left[\Pr_{a\sim\pi_\theta(\cdot\mid s)}\{a\ne\pi_E(s)\}\right].
$$

Aqui, o especialista fornece uma ação específica $\pi_E(s)$, então o erro conta discordâncias com aquela escolha. Em linguagem, discordar não significa automaticamente falhar na tarefa do usuário: outra formulação ou solução pode ser igualmente válida. A fórmula mede a reprodução da escolha do demonstrador, que deve ser distinguida da qualidade do comportamento resultante.

A qualidade na implantação, porém, depende dos estados visitados pela política aprendida: $s\sim d_t^{\pi_\theta}$.

Depois do primeiro erro, as duas distribuições podem divergir. A política entra num estado que raramente ocorreu nas demonstrações, comete um erro maior ali e se afasta ainda mais. Na previsão sequencial, isso é chamado **erro acumulado**; em modelagem autorregressiva, a divergência entre treinamento e geração costuma ser chamada **viés de exposição**.

É importante estabelecer um limite cuidadoso. A mudança de distribuição não prova que toda geração longa necessariamente falhará. O modelo pode generalizar para prefixos novos, e um erro pode ser recuperável. A afirmação precisa é:

> Um erro pequeno na distribuição de estados do especialista não garante, por si só, um erro pequeno na distribuição de estados induzida pela política aprendida.

Isso separa precisão preditiva de qualidade da política em malha fechada.

![Distribuições do especialista e do aprendiz e o ciclo DAgger](assets/rl-for-llm/en/module-05/M5_distribution_shift_EN.png)

---

### Etapa 5.1.3 — Corda bamba: cálculo exato do erro acumulado

Considere uma tarefa deliberadamente simples. O especialista sobrevive por $T$ passos e recebe $+1$ em cada passo bem-sucedido. Em cada passo anterior à falha, o imitador comete um erro de forma independente com probabilidade $\varepsilon$. Depois do primeiro erro, todas as recompensas seguintes são zero.

A probabilidade de receber a recompensa no passo $t$ é $(1-\varepsilon)^t$, então o retorno esperado é

$$
J_{\mathrm{BC}}(\varepsilon,T)=\sum_{t=1}^{T}(1-\varepsilon)^t.
$$

Para $\varepsilon>0$,

$$
J_{\mathrm{BC}}=
\frac{(1-\varepsilon)\left[1-(1-\varepsilon)^T\right]}{\varepsilon}.
$$

O especialista recebe $T$, portanto,

$$
\operatorname{Regret}(\varepsilon,T)=T-J_{\mathrm{BC}}(\varepsilon,T).
$$

Quando $\varepsilon T\ll1$, a expansão $(1-\varepsilon)^t=1-t\varepsilon+O(t^2\varepsilon^2)$ fornece

$$
\operatorname{Regret}(\varepsilon,T)
=\frac{\varepsilon T(T+1)}{2}+O(\varepsilon^2T^3).
$$

A dependência dominante é $O(\varepsilon T^2)$. Um erro inicial pode custar todo o sufixo restante, não apenas uma recompensa.

Essa não é uma lei universal para todo ambiente. Ela isola um mecanismo de pior caso numa tarefa irreversível. Erros recuperáveis podem custar menos; erros que levam a estados cada vez mais perigosos podem custar mais. Portanto, a pergunta prática não é apenas “qual é a precisão da política nas demonstrações?”, mas também “quanto custa um erro e a política consegue se recuperar dos estados que ela mesma cria?”.

---

### Etapa 5.1.4 — DAgger: rotule os estados visitados pelo aprendiz

A **agregação de dados pelo aprendiz** (DAgger) muda a distribuição de estados de treinamento.

1. Treine uma política inicial com demonstrações do especialista.
2. Execute a política atual, ou uma mistura da política atual com o especialista.
3. Colete os estados realmente visitados pelo aprendiz.
4. Peça ao especialista a ação correta em cada estado coletado.
5. Acrescente os novos pares $(s,\pi_E(s))$ ao conjunto de dados agregado e treine novamente.
6. Repita.

Em vez de um único problema supervisionado sob $d^{\pi_E}$, DAgger cria uma sequência de problemas cujos estados estão ligados ao comportamento do aprendiz. O artigo original reduz esse processo a aprendizado on-line com arrependimento sublinear. Com diferença limitada de custo-para-ir e baixo arrependimento médio do aprendiz subjacente, o custo adicional cresce como $O(T\varepsilon)$, em vez do limite padrão de pior caso $O(T^2\varepsilon)$ da BC ingênua.

Essa afirmação só tem significado junto com suas hipóteses. O limite do custo-para-ir, o arrependimento do aprendizado on-line, o número de iterações, a mistura especialista-aprendiz e a regra de seleção da política final entram no teorema. Uma rodada extra de DAgger não corrige automaticamente erros arbitrários de representação nem qualquer ambiente.

Na execução do curso, uma política BC inicial treinada com apenas quatro demonstrações de KeyDoorGrid resolveu 14 de 24 episódios de avaliação. Depois de uma rodada de DAgger que rotulou estados visitados pelo aprendiz, resolveu todos os 24 e manteve essa taxa em rodadas posteriores. Essa execução sintética com uma única semente ilustra o mecanismo; não é uma afirmação de desempenho externo. O protocolo exato está em `data/M5_experiment_protocol.json`.

O exemplo da corda bamba torna especialmente concreta uma hipótese. A afirmação linear no horizonte contém um limite para o custo de tomar uma ação errada e depois seguir o especialista. Se um erro destrói toda a rota restante, esse limite também pode crescer com $T$. DAgger não transforma automaticamente a perda quadrática resultante em linear. Rótulos adicionais ensinam o aprendiz a agir em mais estados que ele próprio visita; não tornam reversível um erro irreversível. Uma dependência mais favorável em relação ao horizonte exige que o custo de recuperação seja de fato controlado.

Isso também explica o lugar de DAgger no módulo. Ele não se restringe ao conjunto de dados fixo original: exige novas visitas a estados e novos rótulos do especialista. Enquanto esse acesso permanece disponível, podemos corrigir a distribuição das entradas de treinamento, além do preditor. O aprendizado off-line terá de prosseguir sem essa opção.

DAgger também não é o mesmo que aprendizado por reforço a partir de feedback humano (RLHF). DAgger pede a um especialista a **ação** a tomar num estado específico. RLHF obtém mais frequentemente uma comparação, avaliação ou preferência por **respostas completas**. Ambos coletam feedback sobre o comportamento produzido pela política atual, mas o sinal e o objetivo diferem.

---

### Etapa 5.1.5 — O que BC explica no pós-treinamento de LLMs e o que não explica

SFT no nível de token herda tanto os pontos fortes quanto as limitações da BC.

**O que faz bem:**

- transfere o estilo e o formato das demonstrações;
- introduz comportamento útil sem definir uma recompensa;
- usa um objetivo de verossimilhança estável e escalável;
- pode preservar o conhecimento do modelo-base quando dados e otimização são escolhidos com cuidado.

**Onde aparece a limitação:**

- os prefixos de treinamento vêm das demonstrações, enquanto os prefixos de geração vêm do próprio modelo;
- comportamentos de recuperação podem ser raros no conjunto de dados;
- ações igualmente plausíveis não são ordenadas por utilidade externa a menos que essa ordenação esteja representada nas demonstrações;
- BC ajusta a distribuição condicional de ações nos dados, em vez de maximizar uma recompensa especificada separadamente.

RL após SFT é, portanto, útil para mais do que mudança de distribuição. Pode aproveitar recompensas verificáveis, preferências, interação e exploração. Por outro lado, nem todo pipeline de pós-treinamento precisa começar por uma nova etapa de SFT: talvez um modelo-base já esteja suficientemente preparado para o sinal alvo.

Um limite útil é:

> BC pergunta: “O que o demonstrador faria neste estado?” RL pergunta: “Qual ação melhora o resultado esperado segundo a recompensa escolhida?”

As respostas podem coincidir, mas não precisam.

---

## Aula 5.2. DQN: Q-learning com uma rede neural

Resultados observados agora se juntam a estados e ações. Uma função de valor permite comparar consequências, e uma rede neural substitui a tabela. O buffer ainda pode receber transições novas; essa permissão será retirada na aula seguinte.

### Etapa 5.2.1 — De uma tabela Q a uma rede Q profunda

O [Módulo 2](/courses/rl-for-llm/module-02/) atualizou uma estimativa tabular por meio de

$$
Q(s_t,a_t)\leftarrow Q(s_t,a_t)+\alpha\left[r_{t+1}+\gamma\max_a Q(s_{t+1},a)-Q(s_t,a_t)\right].
$$

Uma tabela é inviável para imagens, observações longas ou espaços de estados enormes. Uma **rede Q profunda** (DQN) a substitui por $Q_\theta(s,a)$. Para um espaço discreto de ações, a rede normalmente mapeia um estado para um vetor de valores, um por ação.

Isso muda mais do que o formato de armazenamento. Uma atualização tabular afeta uma entrada; uma atualização neural altera parâmetros compartilhados e pode modificar previsões para muitos estados e ações. Esse acoplamento torna possível generalizar, mas também significa que ajustar uma transição pode mover estimativas em outros lugares.

Acompanhe uma transição registrada. A ação $a$ já foi tomada, a recompensa $r$ foi observada e o estado sucessor $s'$ foi armazenado. A rede principal prevê $Q_\theta(s,a)$ para a ação que realmente aparece no registro. Uma rede alvo separada fornece a estimativa de continuação. Para uma transição $(s,a,r,s',d)$, construímos

$$
y=r+\gamma(1-d)\max_{a'}Q_{\theta^-}(s',a'),
$$

em que $d=1$ apenas para uma transição terminal verdadeira e $\theta^-$ denota uma rede alvo separada. Então, minimizamos, por exemplo,

$$
\mathcal L_Q(\theta)=\mathbb E_D\left[\ell\bigl(Q_\theta(s,a)-y\bigr)\right].
$$

Para este passo de otimização, $y$ é um alvo numérico fixo. O gradiente altera a previsão $Q_\theta(s,a)$ da rede principal; ele não atravessa a rede alvo. A componente de recompensa é uma observação, enquanto a componente de continuação permanece uma previsão. Uma atualização posterior da rede alvo mudará os alvos de regressão futuros, não o alvo no meio deste passo.

Os valores atualizados influenciam as ações coletadas em seguida. A coleta costuma usar uma política $\varepsilon$-gulosa:

$$
a_t=\begin{cases}
\text{uma ação aleatória}, & \text{com probabilidade }\varepsilon,\\
\arg\max_a Q_\theta(s_t,a), & \text{caso contrário}.
\end{cases}
$$

Isso continua sendo Q-learning porque o alvo maximiza sobre a próxima ação, em vez de usar a ação realmente selecionada pela política de comportamento.

---

### Etapa 5.2.2 — Replay de experiências

Transições adjacentes são fortemente correlacionadas: quadros próximos se parecem e a política pode permanecer por muitos passos numa parte do ambiente. DQN armazena transições num **buffer de replay de experiências** e treina com minibatches amostrados aleatoriamente.

O buffer tem três papéis práticos:

1. uma transição pode ser reutilizada em várias atualizações;
2. embaralhar reduz a correlação de curto alcance dentro de um minibatch;
3. dados de várias versões recentes da política são misturados, tornando a atualização off-policy.

Replay não transforma DQN em RL off-line. DQN padrão continua interagindo com o ambiente e acrescenta transições novas, podendo eventualmente corrigir a falta de cobertura. RL off-line recebe um conjunto de dados fixo; uma ação ausente não pode ser tentada depois.

Amostragem aleatória tampouco torna as transições estritamente independentes e identicamente distribuídas. Elas ainda vêm de um mesmo sistema dinâmico e de um processo de coleta que muda. Replay apenas torna o fluxo de otimização menos correlacionado localmente.

---

### Etapa 5.2.3 — A rede alvo: um lado direito mais lento

Se a mesma rede fornecer $Q_\theta(s,a)$ e o alvo $r+\gamma\max_{a'}Q_\theta(s',a')$, cada atualização moverá os dois lados da equação. O aprendiz tentará alcançar um alvo que se move imediatamente junto com a previsão.

DQN mantém uma segunda rede $Q_{\theta^-}$. Seus parâmetros são copiados periodicamente,

$$
\theta^-\leftarrow\theta,
$$

ou atualizados por uma média móvel lenta. Ao longo de vários passos de otimização, o alvo muda mais lentamente que $Q_\theta(s,a)$.

![Fluxo de dados e duas redes no DQN](assets/rl-for-llm/en/module-05/M5_dqn_dataflow_EN.png)

A rede alvo do DQN e um modelo de referência de RLHF podem ser cópias congeladas, mas seus papéis matemáticos diferem.

- A rede alvo do DQN fornece um valor com bootstrap no lado direito de um alvo de Bellman e é atualizada periodicamente.
- A política de referência do RLHF define uma distância ou um termo de regularização, como uma penalidade de divergência KL, e não estima retornos futuros.

O padrão de engenharia compartilhado — uma cópia congelada — não torna idênticos os papéis matemáticos.

Um alvo mais lento não é necessariamente mais preciso. Se superestimar uma ação não observada, a rede alvo pode transmitir esse erro ao aprendiz de maneira bastante consistente. A interação on-line ainda oferece uma forma de testar a ação e coletar evidências corretivas. Um registro fixo remove essa rota. A rede alvo organiza a otimização; por si só, não estabelece que os dados sustentem os valores propagados.

---

### Etapa 5.2.4 — Viés de maximização e Double DQN

Suponha que duas ações tenham valores verdadeiros iguais, mas estimativas ruidosas:

$$
\widehat Q(a)=Q^*(a)+\eta_a,\qquad \mathbb E[\eta_a]=0.
$$

Mesmo que cada estimativa seja não enviesada, seu máximo costuma ser alto:

$$
\mathbb E\left[\max_a \widehat Q(a)\right]\ge\max_a Q^*(a).
$$

O máximo tende a selecionar a ação que recebeu ruído positivo favorável. O bootstrapping pode então propagar essa superestimação para trás.

**Double DQN** separa a seleção da ação de sua avaliação:

$$
a^*=\arg\max_{a'}Q_\theta(s',a'),
$$

$$
y_{\mathrm{Double}}=r+\gamma(1-d)Q_{\theta^-}(s',a^*).
$$

A rede on-line seleciona a ação e a rede alvo a avalia. Seus erros não são totalmente independentes, mas essa separação reduz a superestimação sistemática observada no DQN.

![Seleção e avaliação separadas no Double DQN](assets/rl-for-llm/en/module-05/M5_double_dqn_EN.png)

Double DQN não elimina todo tipo de viés. Subestimação, erros correlacionados e erros de aproximação continuam possíveis. Ele trata um mecanismo específico: usar o mesmo estimador ruidoso para escolher o máximo e avaliar esse máximo.

---

### Etapa 5.2.5 — A tríade mortal e os limites da analogia com LLMs

Métodos Q aproximados combinam:

- aproximação de função neural;
- bootstrapping a partir das próprias estimativas;
- dados off-policy coletados por outra política.

Essa combinação é conhecida como **tríade mortal** porque pode produzir divergência ou forte instabilidade. Não se deve inverter o slogan e concluir que “quaisquer dois elementos são sempre seguros”. A convergência ainda depende do algoritmo, da representação, da distribuição dos dados, dos tamanhos de passo e de outras hipóteses.

Uma abordagem baseada em valores para LLMs é matematicamente possível: um token é uma ação discreta e um prefixo é um estado. Porém, o espaço de ações é grande, estados quase nunca se repetem exatamente, recompensas muitas vezes só chegam depois de uma resposta inteira e já existe uma política pré-treinada forte. Por isso, costuma ser mais conveniente otimizar diretamente a política autorregressiva ou usá-la para restringir ações candidatas.

Essa é uma preferência de engenharia, não um teorema de impossibilidade. A Aula 5.5 apresenta ILQL, um método off-line baseado em valores para geração de texto.

O notebook implementa DQN e Double DQN com replay, uma rede alvo, coleta ε-gulosa, sinalizações separadas para término e truncamento e um aquecimento pequeno do replay com trajetórias guiadas por especialistas e ruído. Na execução fixada em `seed=5`, depois de 130 episódios, DQN resolveu 20 de 24 episódios de avaliação e Double DQN resolveu todos os 24. Isso verifica a mecânica de ponta a ponta e evidencia a diferença entre os alvos; não demonstra superioridade universal do Double DQN. Outra semente, composição do replay ou cronograma de exploração pode inverter a classificação.

---

## Aula 5.3. RL off-line: o que se aprende de um registro fixo

DAgger podia adquirir novos rótulos e um aprendiz Q on-line podia testar suas previsões por meio de outras interações. Agora o registro está fechado. Precisamos distinguir conclusões sustentadas pelos dados de melhorias que dependem de extrapolação não testada.

### Etapa 5.3.1 — Um conjunto fixo de transições

A restrição agora vale durante toda a otimização: nem uma atualização de valor nem uma mudança de política pode acrescentar transições novas. Em **aprendizado por reforço off-line** (RL off-line), recebemos

$$
D=\{(s_i,a_i,r_i,s'_i,d_i)\}_{i=1}^{N},
$$

coletadas por uma ou mais políticas de comportamento $\beta$. Nenhuma nova interação com o ambiente é permitida durante o treinamento. O objetivo ainda é construir uma política com alto retorno esperado.

| Configuração | Dados | Objetivo | Dados novos durante o treinamento? |
|---|---|---|---:|
| BC | estados e ações de demonstração | verossimilhança da ação do demonstrador | não é necessário |
| RL off-policy comum | transições e recompensas num buffer de replay | retorno | sim |
| RL off-line | transições e recompensas fixas | retorno | não |

RL off-line tenta melhorar além do comportamento médio registrado usando consequências das ações e estrutura de vários passos. Essa melhoria só é possível com cobertura suficiente e hipóteses apropriadas de generalização. Um rótulo de recompensa não transforma uma transição ausente numa observação.

---

### Etapa 5.3.2 — Impossibilidade sem cobertura: dois mundos, um conjunto de dados

Considere um estado e duas ações, $a_0$ e $a_1$. O registro contém mil ocorrências de $a_0$ com recompensa zero. A ação $a_1$ nunca aparece.

Pelo menos dois ambientes são compatíveis com os dados:

- **mundo A:** $r(a_1)=+1$;
- **mundo B:** $r(a_1)=-1$.

O conjunto observado é idêntico nos dois mundos. Qualquer algoritmo que só veja esse conjunto precisa retornar a mesma saída em ambos; portanto, não pode selecionar a ação ótima em A e evitar a ação nociva em B com uma garantia universal.

Isso não é uma falha de uma rede neural específica nem de capacidade computacional. É **não identificabilidade**: a resposta não está nas observações.

Numa tarefa sequencial, uma ação fora da cobertura é avaliada por generalização. Um máximo ou ator pode preferir uma superestimação, e o bootstrapping pode propagar o erro para estados anteriores.

![Suporte de dados fixos e erro de extrapolação](assets/rl-for-llm/en/module-05/M5_offline_support_EN.png)

Garantias teóricas, portanto, exigem hipóteses de cobertura. Em espaços de alta dimensão ou contínuos, cobertura não significa igualdade literal de estado; ela é expressa por razões de densidade, coeficientes de concentrabilidade, hipóteses de representação ou condições relacionadas.

---

### Etapa 5.3.3 — Erro de extrapolação e um ciclo que se reforça

Suponha que $Q_\theta$ seja treinada em ações registradas, mas que o alvo use $\max_{a'}Q_\theta(s',a')$.

O máximo também considera ações raras ou ausentes do conjunto de dados. Se uma delas for superestimada por acaso, ela entra no alvo:

$$
y=r+\gamma\max_{a'}Q_\theta(s',a').
$$

A nova política passa, então, a preferir essa ação não verificada. O ciclo é:

> cobertura fraca → erro de valor → seleção do erro pela maximização → bootstrapping → política mais confiante fora dos dados.

Trabalhos iniciais chamavam isso de **erro de extrapolação**. Uma descrição moderna mais ampla inclui mudança de distribuição entre os dados registrados e a política aprendida, incerteza nas estimativas de valor e o próprio operador de melhoria de política.

Regularização genérica mais forte não é uma solução universal. Ela pode encolher a função, mas não revelar qual ação não observada é boa. O método precisa restringir a melhoria, alterar valores de forma pessimista ou treinar apenas com ações do conjunto de dados.

---

### Etapa 5.3.4 — Quatro mecanismos para proteger contra ações fora dos dados

A mesma falha de extrapolação pode ser enfrentada em diferentes pontos do processo de aprendizado: restringir quais ações podem ser consideradas, tornar custoso afastar-se do comportamento registrado, alterar os próprios valores ou construir atualizações de valor sem consultar ações novas geradas pelo ator. As quatro abordagens a seguir são alternativas nesses pontos, não etapas de uma classificação.

#### 1. Restringir o conjunto de ações

O **aprendizado Q profundo restrito ao lote** (BCQ) aprende um modelo de ações semelhantes às do conjunto de dados e procura melhorias dentro desse conjunto apoiado. O ator não pode explorar livremente um valor Q de uma ação sobre a qual o modelo de valor não foi treinado.

A ordem importa: primeiro propõem-se candidatos admissíveis; depois, estimativas de valor são usadas para selecioná-los. Num espaço contínuo de ações, um candidato apoiado não precisa ser uma cópia exata de um vetor armazenado. Ele vem de um modelo aprendido, cuja generalização também pode ser imperfeita. A restrição reduz a liberdade para explorar a função de valor; não transforma o modelo de comportamento numa lista infalível de ações seguras.

#### 2. Acrescentar uma âncora comportamental

**TD3+BC** combina alto valor estimado com proximidade à ação registrada. Numa forma simplificada,

$$
\max_\phi\mathbb E_{(s,a)\sim D}
\left[\lambda Q_\theta(s,\pi_\phi(s))-\|\pi_\phi(s)-a\|_2^2\right].
$$

O primeiro termo melhora segundo $Q$; o segundo mantém a política próxima dos dados. Uma ação aparentemente valiosa, mas distante da escolha registrada, precisa oferecer benefício estimado suficiente para compensar a penalidade. Ao contrário de uma restrição rígida de candidatos, isso não necessariamente proíbe o afastamento: atribui-lhe um custo dentro do objetivo.

Aqui, a ação é um vetor numérico e $\pi_\phi(s)$ é a saída de um ator determinístico num problema de controle contínuo. A distância entre esses vetores tem significado especificado. A distância entre dois IDs de tokens não tem: índices vizinhos do vocabulário não precisam representar decisões parecidas. Uma âncora comportamental é uma ideia transferível; este termo específico de distância ao quadrado não é uma perda pronta para modelos de linguagem.

#### 3. Reduzir valores de ações sem suporte

O **aprendizado Q conservador** (CQL) intervém no aprendizado de valores. Em vez de apenas restringir a escolha final do ator, altera as estimativas nas quais essa escolha se baseará. Para ações discretas, uma forma é

$$
\mathcal L_{\mathrm{CQL}}
=
\mathcal L_{\mathrm{Bellman}}
+
\alpha\mathbb E_{s\sim D}
\left[
\log\sum_a e^{Q(s,a)}
-
\mathbb E_{a\sim D(\cdot\mid s)}Q(s,a)
\right].
$$

O termo de Bellman ainda exige que o valor de uma ação observada concorde com recompensa e continuação. A expressão adicional compara o conjunto de valores de ações num estado com os valores atribuídos às ações representadas no registro. Log-sum-exp é particularmente sensível a entradas grandes, então uma ação sem suporte e com valor Q inflado pode contribuir bastante para a penalidade. Subtrair a média das ações do conjunto de dados contrabalança essa pressão onde os dados de fato fornecem ações.

Para explicitar a direção, escreva a distribuição condicional das ações registradas como $p_D(a\mid s)$ e chame a penalidade entre colchetes de $C_s(Q)$. Tratando temporariamente os valores Q nesse estado como coordenadas separadas, temos

$$
\frac{\partial C_s}{\partial Q(s,a)}
=
\frac{e^{Q(s,a)}}{\sum_b e^{Q(s,b)}}-p_D(a\mid s).
$$

Para uma ação ausente dessa distribuição condicional dos dados, o segundo termo desaparece: ao minimizar, essa componente do gradiente empurra seu valor para baixo. Uma ação registrada com frequência recebe um termo compensatório que pode enfraquecer ou inverter essa direção. O que importa não é apenas se uma ação aparece, mas como sua frequência nos dados se compara à sua massa na softmax dos valores Q atuais. Essa softmax surge da derivada da penalidade; não precisa ser a política efetivamente implantada.

Um deslocamento comum oferece outra interpretação útil. Some a mesma constante a todos os valores de ação num estado. Log-sum-exp aumenta por essa constante, assim como a média sobre os dados. A diferença permanece igual. Portanto, a penalidade não simplesmente reduz todos os números. Ela altera valores relativos, enquanto recompensa e termo de Bellman ainda ajudam a determinar o nível absoluto.

Com uma rede neural, essas derivadas coordenadas se propagam por parâmetros compartilhados e se combinam com outras contribuições de gradiente. Elas não garantem que o valor previsto de toda ação sem suporte diminua depois de cada passo do otimizador. O cálculo explica a pressão fornecida por esse componente da perda, não uma garantia ponto a ponto sobre toda a trajetória de treinamento.

Sob suas hipóteses declaradas, a construção relevante na análise original fornece um limite inferior para o valor esperado da política. Isso não deve ser interpretado como certificação de que cada valor Q neural individual seja um limite inferior para dados e hiperparâmetros arbitrários. Conservadorismo excessivo também pode suprimir melhorias úteis: o coeficiente expressa uma troca substantiva, não apenas uma escala numérica conveniente.

#### 4. Evitar consultar ações fora dos dados durante o aprendizado de valor

O **aprendizado Q implícito** (IQL) muda a forma de construir o alvo de continuação. Um alvo de maximização comum consulta a função Q sobre ações seguintes possíveis, inclusive escolhas sem suporte nos dados. IQL busca melhoria entre valores sustentados pela distribuição de ações registradas, sem introduzir ações arbitrárias novas do ator no aprendizado de valor.

Para isso, usa uma função chamada $V(s)$, mas a letra familiar precisa de uma interpretação nova. Módulos anteriores usaram $V^\pi$ para a continuação esperada de uma política especificada. Aqui, a quantidade ajustada é um **expectil superior** dos valores das ações do conjunto de dados. Não devemos identificá-la automaticamente com aquela esperança de uma política fixa.

Para $u=Q(s,a)-V(s)$, usa-se

$$
L_2^\tau(u)=\left|\tau-\mathbf 1\{u<0\}\right|u^2,
\qquad \tfrac12<\tau<1.
$$

Mantenha a função Q fixa por um instante e considere um estado. Quando o valor Q de uma ação supera $V$, a previsão subestima esse valor e a discrepância quadrática recebe peso $\tau$. Quando o Q fica abaixo de $V$, a superestimação recebe o peso menor $1-\tau$. Para $\tau>1/2$, erros no lado superior exercem mais pressão, deslocando o valor ajustado acima da média comum. Para $\tau=1/2$, os dois lados receberiam o mesmo peso e a regressão pela média comum seria recuperada.

A quantidade pontual que a função de valor aprendida busca aproximar é

$$
V_\tau(s)
=\arg\min_v\,
\mathbb E_{a\sim D(\cdot\mid s)}
\left[L_2^\tau\bigl(Q(s,a)-v\bigr)\right].
$$

Num espaço de estados contínuo, não construímos uma lista separada de observações repetidas para cada estado exato. A rede aproxima essa relação condicional entre pares observados. O significado do alvo continua importante: a aleatoriedade aqui vem de sortear uma **ação da distribuição dos dados**, não de escolher a realização mais sortuda de uma transição do ambiente.

Um expectil não é um quantil. A perda quadrática equilibra magnitudes dos desvios, não apenas a massa de probabilidade acima e abaixo do ponto ajustado. Com $[z]_+=\max(z,0)$, derivar o objetivo em relação a $v$ fornece a condição de equilíbrio

$$
\tau\,\mathbb E_{a\sim D(\cdot\mid s)}[(Q(s,a)-v)_+]
=
(1-\tau)\,\mathbb E_{a\sim D(\cdot\mid s)}[(v-Q(s,a))_+].
$$

Os dois lados equilibram distâncias com pesos distintos. Assim, $\tau$ não instrui a reter a fração $\tau$ de ações melhores. Todos os pares registrados continuam participando; muda o custo de sua discrepância. Um expectil superior tampouco é o máximo exato para um $\tau<1$ arbitrário.

Volte agora a uma transição registrada $(s,a,r,s',d)$. Depois de ajustar $V$, treine $Q$ em direção a $r+\gamma V(s')$. Como antes, um término verdadeiro não tem continuação; portanto, o alvo com máscara terminal é $r+\gamma(1-d)V(s')$. A previsão à esquerda diz respeito a uma ação que aparece de fato no registro. O lado direito combina a recompensa observada com uma estimativa de continuação que favorece escolhas apoiadas de valor mais alto no estado sucessor.

A divisão de trabalho fica clara. A regressão por expectil desloca $V$ em direção aos valores melhores entre as ações registradas. A atualização de Q propaga essa continuação para trás por uma transição observada. Isso vai além de copiar o desempenho médio de cada trajetória: melhorias podem se propagar por uma sequência de estados. Ao mesmo tempo, a regressão Q não retém apenas recompensas ou estados sucessores sortudos; a regressão comum calcula a média da aleatoriedade observada das transições. Erros de aproximação e cobertura incompleta continuam possíveis.

Os valores aprendidos ainda não fornecem uma política explícita. IQL extrai uma por BC ponderada pela vantagem: uma diferença maior $Q(s,a)-V(s)$ produz um coeficiente maior,

$$
w(s,a)=\exp\!\left(\beta[Q(s,a)-V(s)]\right),
$$

normalmente com clipping dos pesos. Nesta expressão, $\beta>0$ é um escalar que controla a intensidade da reponderação, não o símbolo da política de comportamento usado na Etapa 5.3.1. Os coeficientes entram num objetivo de verossimilhança familiar:

$$
\max_\phi\,\mathbb E_{(s,a)\sim D}[w(s,a)\log\pi_\phi(a\mid s)].
$$

Durante a atualização da política, esses pesos são tratados como números já calculados. O alvo demonstrativo continua sendo a ação registrada; o que muda é a influência de cada exemplo. Uma diferença negativa de valor produz um peso **positivo e pequeno**, não um coeficiente REINFORCE negativo que inverte diretamente a direção de uma atualização por clonagem. As ações continuam competindo pela normalização da política, mas imitação ponderada e uma atualização de gradiente de política com sinal não devem ser confundidas.

O clipping impede que um peso muito grande domine a atualização; não estabelece que a estimativa de valor subjacente esteja correta. Da mesma forma, evitar consultas a ações fora dos dados durante o aprendizado de valor não é uma garantia rígida de que a política ajustada nunca emita uma ação não vista. A política também generaliza. IQL muda de onde vêm os alvos e como o comportamento é extraído; não elimina a incerteza de um conjunto de dados fixo.

![Famílias de métodos de RL off-line](assets/rl-for-llm/en/module-05/M5_offline_method_map_EN.png)

Agora podemos localizar precisamente as quatro abordagens. BCQ restringe candidatos. TD3+BC ancora as saídas do ator às ações registradas. CQL aplica pressão conservadora às estimativas de valor. IQL constrói melhorias por meio de uma estatística dos valores das ações do conjunto de dados e as transfere para uma política por imitação ponderada. A cautela compartilhada não as reduz a uma única equação: interfaces, vieses induzidos e hiperparâmetros diferem.

---

### Etapa 5.3.5 — Qualidade dos dados, avaliação e seleção de modelos

A qualidade dos dados de RL off-line não é determinada apenas pela quantidade de transições. Dois registros do mesmo tamanho podem sustentar alegações bem diferentes sobre melhoria de política. Entre os fatores relevantes estão:

- quais estados e ações têm cobertura;
- se o registro vem de uma única política ou de uma mistura;
- se trajetórias bem e malsucedidas estão representadas;
- se recompensas, sinalizações de término e ordem das transições são confiáveis;
- se a dinâmica da implantação corresponde à dinâmica da coleta;
- se o treinamento do avaliador pode ser separado da seleção de hiperparâmetros.

O **D4RL** foi introduzido como uma coleção comum de tarefas e registros fixos para RL off-line, incluindo demonstrações, misturas de políticas e dados multitarefa. Teve influência histórica, mas um resultado D4RL não certifica outro domínio: dinâmica, geometria da cobertura, escala da recompensa e custo de falha podem ser diferentes.

A seleção de modelos é particularmente difícil. Um erro de Bellman baixo em dados reservados não precisa implicar uma boa política: um estimador pode ajustar ações registradas com precisão e falhar nas ações selecionadas pela política melhorada. Uma ferramenta é a **avaliação Q ajustada** (FQE). Para uma política de avaliação fixa $\pi$, ela ajusta iterativamente alvos

$$
y_i^{\mathrm{FQE}}=r_i+\gamma(1-d_i)\sum_{a'}\pi(a'\mid s_i')\widehat Q_{\bar\phi}(s_i',a').
$$

Não há máximo sobre ações aqui: FQE avalia uma política escolhida, em vez de melhorá-la. Os parâmetros indicados por $\bar\phi$ permanecem fixos ao construir os alvos atuais, e a função Q ajustada é regredida em direção a esses valores. Cada recálculo consulta a continuação sob a mesma política de avaliação $\pi$.

Uma pontuação no nível da política também exige uma distribuição de estados iniciais $\rho_0$. Calculamos a média dos valores ajustados sobre as ações da política num estado inicial e, depois, sobre os próprios estados iniciais:

$$
\widehat J_{\mathrm{FQE}}(\pi)=\mathbb E_{s_0\sim\rho_0}\left[\sum_a\pi(a\mid s_0)\widehat Q(s_0,a)\right].
$$

Com uma coleção finita de estados iniciais, a esperança externa se torna uma média com os pesos declarados. Calcular a média sobre todos os estados do registro pode não estimar a mesma quantidade: um estado intermediário visitado com frequência não é, por isso, um ponto inicial frequente de uma tarefa nova. FQE primeiro ajusta valores de continuação e depois os usa para pontuar uma configuração de avaliação especificada. Ainda usa bootstrap a partir de um registro fixo. Cobertura fraca, poucos dados, erro de aproximação e mudança entre política e dados podem corromper a estimativa. FQE deve ser acompanhado de diagnósticos de cobertura, várias divisões de dados, verificações de sensibilidade a hiperparâmetros e — quando seguro — um simulador independente ou um teste on-line limitado.

![Métodos comparados num único registro fixo de KeyDoorGrid](assets/rl-for-llm/en/module-05/M5_offline_results_EN.png)

No experimento fixado do curso, um único registro de 80 trajetórias foi usado por BC, DQN off-line ingênuo, uma restrição de suporte no estilo de BCQ, CQL e IQL. Com `seed=41`, 16 épocas de treinamento e 24 episódios de avaliação, BC, o método no estilo de BCQ, CQL e IQL resolveram todos os episódios, enquanto DQN off-line ingênuo não resolveu nenhum e teve retorno médio $-2{,}175$. É uma falha concreta de extrapolação neste ambiente, não uma classificação universal de métodos. Na mesma execução, FQE atribuiu valores de estado inicial próximos de $-0{,}005$ e $-0{,}056$ a BC e IQL, embora a avaliação direta no simulador tenha dado às duas políticas aproximadamente $0{,}703$. Neste pequeno registro, o avaliador estava mal calibrado e separou políticas com o mesmo desempenho observado. O protocolo completo está em `data/M5_experiment_protocol.json`.

Treinar no registro, selecionar hiperparâmetros e testar diretamente o comportamento são três procedimentos distintos. Avaliar num simulador não torna o treinamento on-line: essas transições não precisam entrar no conjunto de treinamento. Mas escolher um coeficiente de regularização ou checkpoint com base nos resultados do simulador usa feedback ambiental adicional para seleção. Esse acesso deve ser relatado separadamente, e a verificação final independente deve permanecer distinta do ajuste.

O [Módulo 3](/courses/rl-for-llm/module-03/) avaliou políticas a partir de registros de um passo com propensões conhecidas da política de coleta. A configuração sequencial é mais difícil: erros de valor se propagam pelas transições, e uma política nova pode visitar outra parte do espaço de estados. Pessimismo não elimina a seleção de modelos. Pessimismo insuficiente permite explorar erros; pessimismo excessivo reduz a melhoria a uma clonagem comportamental medíocre.

---

## Aula 5.4. Decision Transformer: política como modelo condicional de trajetórias

Uma trajetória fixa pode carregar informação útil sobre recompensas sem exigir uma função Q explícita. Decision Transformer coloca essa informação na condição usada para prever uma ação. O ponto principal é acompanhar como o significado da condição muda entre treinamento e implantação.

### Etapa 5.4.1 — Incluir o retorno desejado na sequência

O **Decision Transformer** (DT) não constrói uma função Q explícita nem aplica gradiente de política. Ele representa uma trajetória como

$$
(G_1,s_1,a_1,G_2,s_2,a_2,\ldots,G_T,s_T,a_T),
$$

em que

$$
G_t=\sum_{k=t}^{T}r_k
$$

é o retorno a partir do instante atual para $\gamma=1$. Nesta notação local do DT, $r_t$ é a recompensa da ação $a_t$, em vez da convenção $r_{t+1}$ usada após $a_t$ nas aulas anteriores.

Na preparação do conjunto de dados, o futuro já virou passado registrado: a trajetória terminou. Portanto, suas recompensas reais podem ser somadas retrospectivamente. Aqui, $G_t$ não é uma solicitação do usuário nem uma previsão do modelo. Ele descreve a continuação de um exemplo armazenado. Estados e ações semelhantes podem ocorrer em trajetórias de qualidades diferentes; a condição numérica permite ao modelo distinguir esses registros.

O transformador causal prevê uma ação condicionada a esse retorno registrado e ao histórico disponível no ponto de decisão:

$$
\pi_\theta\left(a_t\mid G_{\le t},s_{\le t},a_{<t}\right).
$$

Ações discretas podem usar log-verossimilhança negativa; ações contínuas podem usar uma perda de regressão. A otimização se parece com modelagem supervisionada de sequências em trajetórias fixas. Ao prever $a_t$, o próprio rótulo da ação não está entre as ações disponíveis $a_{<t}$; o cálculo causal precisa preservar esse limite.

A condição de retorno revela o futuro? Durante o treinamento, ela descreve deliberadamente o resultado de uma continuação registrada; porém, o objeto aprendido é uma distribuição de ações **condicional**. Na implantação, ninguém fornece o resultado futuro desconhecido. Uma meta solicitada toma seu lugar. Portanto, prever bem ações em trajetórias rotuladas por retorno não prova que qualquer retorno solicitado possa ser alcançado.

Nesse sentido, DT é **aprendizado por imitação condicional**: copia ações enquanto recebe uma condição adicional sobre a qualidade da trajetória. Ele consegue distinguir comportamento em trajetórias de alto retorno daquele em trajetórias de baixo retorno.

---

### Etapa 5.4.2 — Atualizar a condição de retorno na implantação

Agora, substituímos o registro concluído por uma interação em andamento. Antes do episódio, escolhemos $G_1^{\mathrm{target}}$. O modelo recebe essa condição e o estado atual, depois seleciona uma ação. O **ambiente**, não o transformador, fornece o estado sucessor e a recompensa $r_t$. A condição é atualizada para a decisão seguinte. Sob a convenção sem desconto,

$$
G_{t+1}^{\mathrm{target}}=G_t^{\mathrm{target}}-r_t.
$$

Para a recorrência descontada

$$
G_t=r_t+\gamma G_{t+1},
$$

com $\gamma>0$,

$$
G_{t+1}^{\mathrm{target}}=\frac{G_t^{\mathrm{target}}-r_t}{\gamma}.
$$

O modelo vê quanta recompensa ainda falta obter, o estado atual e as ações anteriores. Subtrair o que foi recebido é uma forma contábil de atualizar o pedido restante, não um teste de viabilidade. Uma recompensa inesperada ou um estado sucessor desfavorável pode deixar uma condição fácil de calcular, mas impossível de satisfazer. O histórico registrado deve conter o que o ambiente realmente retornou, não a continuação que se esperava gerar.

![Treinamento e implantação do Decision Transformer](assets/rl-for-llm/en/module-05/M5_decision_transformer_EN.png)

O retorno desejado é uma condição, não uma promessa. Uma meta muito fora do intervalo de treinamento pede extrapolação ao modelo. Definir `target_return=1000` não cria um comportamento que o modelo nunca observou nem aprendeu a compor.

O notebook testa diretamente essa distinção. Um Decision Transformer é treinado em 120 trajetórias de KeyDoorGrid e implantado com condições iniciais $-0{,}5$, $0{,}2$, $0{,}7$ e $1{,}2$. Nos seis episódios de avaliação por condição, todos os cenários chegaram ao objetivo; o retorno médio ficou entre aproximadamente $0{,}66$ e $0{,}70$ e não aumentou monotonamente com o valor solicitado. O modelo aprendeu um comportamento bem-sucedido e robusto, mas a condição numérica não se tornou um controlador calibrado de retorno. É uma execução sintética, não uma comparação com implementações externas de DT.

---

### Etapa 5.4.3 — Como DT difere do Q-learning

Q-learning usa uma relação recursiva que envolve a melhor ação seguinte:

$$
Q(s,a)\approx r+\gamma\max_{a'}Q(s',a').
$$

DT não usa esse máximo nem uma função de valor explícita. Ele aprende uma distribuição de ações condicional a trajetórias.

Isso produz pontos fortes e modos de falha distintos:

- DT reutiliza mecanismos padrão de modelagem de sequências e pode se condicionar a históricos longos;
- métodos Q exploram explicitamente a recursão dinâmica local e podem combinar consequências estimadas das ações;
- DT depende da cobertura de combinações relevantes de estado, histórico e retorno;
- métodos Q dependem de bootstrapping estável e valores confiáveis para as ações candidatas.

Nenhum deles domina em todas as situações. O artigo original de DT relatou resultados competitivos em benchmarks off-line selecionados; isso é um resultado empírico de tarefas, arquiteturas e conjuntos de dados específicos.

---

### Etapa 5.4.4 — Combinar fragmentos de comportamento não é garantido

Suponha que uma trajetória mostre como ir de $A$ a $B$ e outra de $B$ a $C$. Podemos esperar que o modelo gere $A\to B\to C$, embora a trajetória completa não esteja no conjunto de dados.

Para que os fragmentos se componham, $B$ precisa identificar o mesmo estado relevante, não apenas uma observação parecida. Em KeyDoorGrid, a mesma célula com ou sem a chave pode permitir continuações diferentes. Se a representação juntar essas situações, a coincidência do símbolo $B$ não torna executável o segundo segmento.

A programação dinâmica torna essa composição explícita por meio de valores de estado. Um modelo de sequência pode aprendê-la por generalização de representações e atenção, mas seu objetivo supervisionado não oferece um teorema universal de composição para dados arbitrários.

A afirmação absoluta oposta também está errada: DT não é fundamentalmente incapaz de compor trajetórias novas. Sua capacidade depende da estrutura dos dados, da arquitetura, do comprimento do contexto, da escala e da otimização.

Um resumo preciso é:

> DT converte a melhoria de política em modelagem condicional de trajetórias; não remove o problema de cobertura, mas o expressa no espaço de sequências e condições de retorno.

---

### Etapa 5.4.5 — Por que a semelhança com LLMs é útil, mas limitada

DT e um LLM usam transformador causal e previsão autorregressiva. Portanto, ideias de engenharia como máscaras, representações posicionais, empacotamento de sequências, seleção de contexto e escalabilidade são transferidas naturalmente.

A analogia não estabelece uma linhagem direta do Decision Transformer a todo agente LLM, e um prompt de sistema não é automaticamente um retorno restante. A condição numérica de DT tem um significado definido para a trajetória e é atualizada a partir de recompensas observadas. Uma instrução textual pode expressar um objetivo, estilo ou restrição sem ser uma estimativa calibrada do retorno restante.

A conexão útil é que uma política complexa pode ser representada como modelo de sequência condicional. O limite é que uma boa geração condicional não substitui a dinâmica do ambiente, a cobertura dos dados ou uma recompensa alinhada ao objetivo real.

---

## Aula 5.5. Um mapa do pós-treinamento de LLMs com dados fixos

Voltamos aos modelos de linguagem com uma pergunta mais precisa: um registro textual fornece uma demonstração, uma preferência ou uma transição rotulada com recompensa? Seu papel no aprendizado depende dessa informação, não do fato de que os três casos podem ser armazenados como texto.

### Etapa 5.5.1 — Primeiro identifique o que foi registrado

A escolha do algoritmo começa pela unidade dos dados.

| Dados | Objetivo típico | Rollouts novos durante a otimização? | O que se aprende |
|---|---|---:|---|
| demonstrações $(x,y)$ | SFT / BC | não | ações do demonstrador em prefixos do demonstrador |
| transições $(s,a,r,s')$ | RL off-line clássico | não | consequências das ações e política que otimiza recompensa |
| pares $(x,y^+,y^-)$ | DPO e métodos relacionados | não | preferência relativa entre respostas |
| respostas novas com recompensa | PPO, RLOO, GRPO | sim | atualização a partir de rollouts da política atual |
| conjunto de candidatos sem atualização de pesos | Best-of-N, busca | não há treinamento | seleção de respostas no momento da inferência |

“Off-line” às vezes é usado de forma ampla para qualquer otimização num conjunto de dados fixo. Neste curso, **RL off-line clássico** significa um problema sequencial de transições e recompensas em que consequências de ações são estimadas e a política é melhorada sem interações adicionais.

---

### Etapa 5.5.2 — Por que DPO não deve simplesmente ser renomeado como RL off-line

A **otimização direta por preferências** (DPO) treina em pares de preferência fixos e não precisa gerar rollouts novos em cada passo de otimização. Nesse sentido amplo, é otimização de política off-line.

Ainda assim, sua formulação matemática difere do RL off-line clássico:

- os dados contêm comparações entre respostas completas, e não necessariamente transições rotuladas com recompensa;
- nenhuma função Q é treinada e não há bootstrapping de Bellman;
- o objetivo é derivado de uma formulação RLHF regularizada por KL e de um modelo de preferências pareadas;
- o treinamento se torna uma perda no estilo de classificação, com razões de verossimilhança sob as políticas atual e de referência.

Por isso, este curso chama DPO de **otimização direta por preferências em pares fixos**, e não de sinônimo de RL off-line clássico. A derivação completa está no [Módulo 8](/courses/rl-for-llm/module-08/). Para leitura complementar, *LLMs modernos*, Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)), situa DPO num pipeline moderno de LLM; *Teoria da informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)), desenvolve o ótimo variacional regularizado por KL.

---

### Etapa 5.5.3 — ILQL: RL off-line baseado em valores para linguagem

O **aprendizado Q implícito para linguagem** (ILQL) adapta ideias do IQL à geração de texto. Um prefixo é um estado, o próximo token é uma ação e trajetórias textuais fixas carregam recompensas ou pontuações de resultado.

O método aprende $Q$ e $V$ tratando conservadoramente ações fora dos dados; depois, usa vantagens para inclinar a geração em direção a tokens de valor maior. Diferentemente de SFT, a qualidade do exemplo afeta mais do que a frequência dos tokens, pois a recompensa distingue continuações preferidas. Diferentemente de DPO, funções de valor no nível de token e transições sequenciais continuam sendo objetos centrais.

Acompanhe uma resposta armazenada nessa construção. Cada prefixo e o próximo token registrado definem uma transição. A pontuação de resultado é atribuída no fim ou distribuída pela trajetória conforme a convenção de recompensa especificada. Q-learning relaciona um token registrado à recompensa e à continuação, enquanto V é ajustado por regressão de expectil. Com recompensa terminal, atualizações repetidas de valor podem propagar sua influência para prefixos anteriores. Isso não exige amostrar respostas contrafactuais em cada atualização, mas exige que transições e recompensas registradas representem a tarefa pretendida.

Ajustar valores ainda deixa a questão de extrair uma política. O ILQL original combina um modelo de linguagem comportamental com valores aprendidos no momento da decodificação: soma um $Q(s,a)-V(s)$ escalado à log-probabilidade comportamental do token e, depois, normaliza os escores modificados. Em forma compacta, é a reponderação exponencial já encontrada no IQL, agora aplicada à geração: $\pi(a\mid s)\propto\pi_{\mathrm{beh}}(a\mid s)\exp(\beta[Q(s,a)-V(s)])$.

Os dois componentes têm funções diferentes. O modelo comportamental fornece tokens plausíveis para o prefixo; o ajuste de valor muda sua atratividade relativa segundo a recompensa especificada. Como $V(s)$ é comum às ações candidatas, ele se cancela na normalização num estado fixo. Escrever o ajuste como $Q-V$ o conecta à diferença de valor familiar, sem criar um rótulo independente extra para cada token. Uma probabilidade softmax apenas não nula tampouco prova que uma ação tenha bom suporte nos dados. Aprendizado conservador de valores e restrições de seleção continuam sendo escolhas substantivas.

Essa via de decodificação não exige ajustar um ator separado com uma perda de clonagem ponderada. É diferente de destilar valores numa política nova e, então, usar diretamente essa política. O pipeline reduzido do curso abaixo contém as duas interfaces — ajuste de política ponderado pela vantagem e decodificação guiada por valor —, outro motivo para não apresentar seus resultados como reprodução exata do algoritmo ILQL original.

ILQL importa aqui como contraexemplo à afirmação de que métodos Q não se aplicam a LLMs. Eles se aplicam. A questão prática é se seu custo computacional, estabilidade de estimativa de valor e requisitos de recompensa superam objetivos mais diretos no contexto alvo.

A seção de linguagem do notebook constrói um pipeline off-line pequeno, mas real: registro fixo de respostas para várias classes de prompt, política comportamental, cabeças Q e V no nível de token, regressão de valor por expectil, aprendizado de política ponderado pela vantagem e decodificação restrita pelo suporte do modelo comportamental. A implementação é deliberadamente descrita como **inspirada em ILQL**. Ela reproduz a interface principal, não toda a arquitetura, escala ou todos os termos de perda do artigo original.

![De um registro textual fixo à orientação de valor em nível de token](assets/rl-for-llm/en/module-05/M5_language_ilql_EN.png)

Na execução sintética fixada, o sucesso de resposta exata nos dados registrados foi de aproximadamente $30{,}7\%$. BC puro produziu $33{,}3\%$ de respostas exatas pela política gulosa, a política ponderada pela vantagem produziu $100\%$ e a decodificação guiada por valor com suporte restrito produziu $83{,}3\%$. Esses números validam a mecânica sob uma recompensa conhecida; não são um benchmark de qualidade linguística nem demonstram que um objetivo inspirado em ILQL geralmente supere SFT.

---

### Etapa 5.5.4 — Uma âncora KL e o pessimismo resolvem problemas diferentes

RLHF costuma penalizar o afastamento de uma política de referência:

$$
\mathbb E[r(x,y)]-\beta D_{\mathrm{KL}}\left(\pi_\theta(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right).
$$

Um método de RL off-line pode, em vez disso, desconfiar de valores para ações com pouco suporte. Ambos expressam uma intuição de engenharia: mudanças bruscas para uma região desconhecida são arriscadas.

Seus mecanismos diferem:

- KL controla uma distribuição de política em relação a uma referência escolhida;
- CQL modifica estimativas de valor;
- BCQ restringe o conjunto de ações candidatas;
- IQL aprende valores a partir de ações do conjunto de dados e extrai uma política por clonagem ponderada.

KL pequena não prova que o modelo de recompensa esteja correto nem que estados importantes tenham cobertura. Uma função Q conservadora não valida a recompensa e pode se tornar pessimista demais. A analogia é útil como mapa de riscos, não como identidade entre objetivos.

A derivação variacional completa de uma política ancorada por KL está em *Teoria da informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)). Aqui, o ponto é a interface: KL atua sobre uma distribuição de política, enquanto métodos pessimistas alteram ações candidatas, estimativas de valor ou pesos de exemplos.

---

### Etapa 5.5.5 — Resumo do módulo

Agora podemos organizar os métodos pela fonte de dados e pelo mecanismo de melhoria.

1. **BC / SFT:** copiar ações do demonstrador em estados do demonstrador.
2. **DAgger:** acrescentar ações do especialista para estados visitados pela política atual.
3. **DQN:** coletar transições novas, reutilizá-las e fazer bootstrap de uma função Q.
4. **RL off-line:** melhorar a partir de transições e recompensas fixas, respeitando explicitamente a cobertura.
5. **Decision Transformer:** prever ações como parte de uma trajetória condicionada ao retorno restante desejado.
6. **DPO:** otimizar pares de preferência fixos sem uma função Q explícita.
7. **ILQL:** aprender valores em nível de token a partir de trajetórias textuais fixas com recompensa.

A conclusão central é:

> Fixar os dados não é um detalhe menor de implementação. Isso determina quais ações contrafactuais podem ser avaliadas, quais erros não podem ser corrigidos por experiência nova e quais formas de regularização fazem sentido.

O [Módulo 6](/courses/rl-for-llm/module-06/) volta diretamente à política de LLM: log-probabilidades de tokens, KL em relação a um modelo de referência, amostragem e objetivos no nível da sequência. A pergunta sobre a origem dos dados se tornará uma pergunta sobre probabilidades concretas: a log-probabilidade salva descreve a política que realmente selecionou o token?

---

## Percurso prático

A prática contém [20 tarefas principais](/courses/rl-for-llm/module-05/exercises/) e [12 questões adicionais de questionário](/courses/rl-for-llm/module-05/tests/). Soluções comentadas dos exercícios são reveladas quando solicitadas. O percurso principal cobre:

- perda BC/SFT mascarada e cálculo exato do erro acumulado;
- alvos DQN e Double DQN com a máscara terminal correta;
- diagnósticos de cobertura e ações sem suporte;
- CQL, regressão de expectil e pesos IQL;
- FQE e risco de seleção de modelo com registro fixo;
- retorno restante e a condição do Decision Transformer;
- orientação de valor em nível de token e limites da analogia com LLMs.

---

## Fontes e leituras adicionais

Estes artigos primários fundamentam as afirmações históricas e específicas dos algoritmos. Seus resultados teóricos mantêm as hipóteses declaradas. Os números de KeyDoorGrid relatados na aula são experimentos separados do curso, não reproduções de benchmarks externos.

1. [Ross, Gordon e Bagnell — DAgger](https://proceedings.mlr.press/v15/ross11a.html). Leia junto com a Etapa 5.1.4 para a redução a aprendizado on-line e suas hipóteses; o artigo não promete que uma rodada de agregação corrija qualquer tarefa.
2. [Mnih et al. — DQN](https://www.nature.com/articles/nature14236). Fonte para combinar uma rede Q profunda, replay e rede alvo. Resultados em Atari não se transferem automaticamente para KeyDoorGrid ou modelos de linguagem.
3. [van Hasselt, Guez e Silver — Double DQN](https://arxiv.org/abs/1509.06461). Fundamenta a separação entre seleção e avaliação da próxima ação e relata menor superestimação; não garante vitória em toda semente.
4. [Fujimoto, Meger e Precup — BCQ](https://arxiv.org/abs/1812.02900). Introduz seleção de ações restrita ao suporte e analisa erro de extrapolação em lotes fixos.
5. [Kumar et al. — CQL](https://arxiv.org/abs/2006.04779). Apresenta um objetivo Q conservador e propriedades teóricas sob hipóteses declaradas; escolher um coeficiente não torna automaticamente toda implementação neural um limite inferior.
6. [Kostrikov, Nair e Levine — IQL](https://arxiv.org/abs/2110.06169). Fonte para ajuste de valor por expectil, atualizações com ações do conjunto de dados e extração de política ponderada pela vantagem.
7. [Fu et al. — D4RL](https://arxiv.org/abs/2004.07219). Uma coleção historicamente importante de tarefas e conjuntos de dados de RL off-line; suas pontuações normalizadas não são uma escala universal de qualidade.
8. [Chen et al. — Decision Transformer](https://arxiv.org/abs/2106.01345). Introduz modelagem de trajetórias condicionada ao retorno. Os resultados de benchmark relatados não provam composição universal de trajetórias.
9. [Rafailov et al. — DPO](https://arxiv.org/abs/2305.18290). Fundamenta o objetivo no estilo de classificação para pares de preferência fixos e sua derivação regularizada por KL; DPO não é um método de Bellman.
10. [Snell et al. — ILQL](https://arxiv.org/abs/2206.11871). Fonte para valores no nível de token e geração de linguagem guiada por valor. A implementação do curso é reduzida e inspirada em ILQL, não reproduz todos os resultados do artigo.

11. [Fujimoto e Gu — TD3+BC](https://arxiv.org/abs/2106.06860). Fonte para o termo de clonagem comportamental do ator em controle contínuo. A distância de ação ao quadrado não pode ser transferida sem alterações para IDs de tokens.

**Aprofundamento cruzado opcional:** *LLMs modernos*, Módulo 2, “Tokenização e embeddings” ([abrir módulo](/courses/modern-llms/module-02/)), aborda tokens especiais e limites de mensagens; Módulo 13, “Ajuste fino supervisionado e trabalho com dados” ([abrir módulo](/courses/modern-llms/module-13/)), trata da preparação e mascaramento de demonstrações; Módulo 14, “Aprender com feedback: RLHF, DPO, RLOO e GRPO” ([abrir módulo](/courses/modern-llms/module-14/)), situa preferências fixas no pós-treinamento de LLMs; *Teoria da informação para ML*, Módulo 3, “Entropia cruzada e divergência KL” ([abrir módulo](/courses/information-theory-for-ml/module-03/)), desenvolve log-verossimilhança e entropia cruzada; Módulo 8, “Entropia máxima, modelos exponenciais e regularização por KL” ([abrir módulo](/courses/information-theory-for-ml/module-08/)), desenvolve a lógica variacional de uma âncora KL.
