# Módulo 11. RL para agentes LLM: ferramentas, ambientes e trajetórias longas

> **Versão do material:** 2026.23  
> **Revisão do texto explicativo:** 2026-10-27  
> **Recorte factual:** 2026-08-06  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — navegador e CPU; nível B — Colab T4 gratuito ou API paga para a execução opcional do modelo  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 10–12 horas, sem execução opcional do modelo

Nos módulos anteriores, muitas vezes era possível tratar uma resposta como uma trajetória completa: o modelo recebia um prompt, gerava texto e recebia uma recompensa. Para um agente, o limite da resposta já não é o limite da tarefa. O modelo chama uma ferramenta, observa o resultado, revisa seu plano, age de novo e só atinge ou perde o objetivo depois de vários turnos.

O **aprendizado por reforço para agentes LLM**, geralmente chamado de **aprendizado por reforço agentivo** ou **RL agentivo**, estuda esse regime. Uma política interage repetidamente com um ambiente externo, e o resultado depende não apenas da qualidade do texto, mas também da sequência de ações, observações, efeitos colaterais e regras de parada.

O objetivo prático do módulo é:

> **Projetar um agente treinável cujo estado, ações, máscara da perda, recompensa e registro de rollout descrevam o mesmo sistema real.**

Ao concluir o módulo, você será capaz de:

1. distinguir geração de uma resposta única de um episódio interativo;
2. formular uma tarefa de agente como MDP, POMDP ou modelo semimarkoviano;
3. separar estado oculto do ambiente, observação, histórico e memória externa;
4. separar tokens da política de mensagens do usuário e saídas de ferramentas;
5. construir uma máscara de perda correta para uma trajetória com vários turnos;
6. manter log-probabilidades de comportamento e versão da política para cada turno;
7. distinguir reduções de perda por trajetória, turno e token;
8. deduzir a identidade telescópica dos resíduos TD;
9. explicar o que uma recompensa de resultado fornece e o que ela não identifica sobre ações individuais;
10. projetar shaping baseado em potencial sem alterar a política ótima quando as hipóteses do teorema valem;
11. reconhecer ciclos, exploração da recompensa e falhas do verificador;
12. calcular a probabilidade de um grupo com recompensa binária ser informativo;
13. escolher uma faixa de dificuldade e o tamanho do grupo em vez de tentar consertar dados degenerados com a taxa de aprendizado;
14. distinguir métodos de treinamento de agentes em nível de trajetória, de sequência, com ramificação, com replay e offline;
15. especificar um contrato de ambiente reproduzível e seguro;
16. executar um agente sintético que usa ferramentas e treiná-lo em CPU.

A aula pode ser lida por conta própria: as definições, os exemplos e o raciocínio necessários são desenvolvidos no texto.

> **Roteiro de prática.** [Exercícios](/courses/rl-for-llm/module-11/exercises/), [questões de revisão](/courses/rl-for-llm/module-11/tests/) e [prática executável](/courses/rl-for-llm/module-11/notebooks/) são oferecidos separadamente. Não é necessário abrir esses materiais antes de ler a aula.

## Aula 11.1. Da resposta à interação com o ambiente

### Etapa 11.1.1 — O que muda quando o modelo começa a agir

Seja $x$ um prompt recebido por um LLM comum e $y$ sua resposta. Numa abstração de uma única interação, a resposta inteira pode ser tratada como uma ação:

$$y\sim\pi_\theta(\cdot\mid x).$$

Para um agente, uma ação produz uma nova observação que depende do estado do mundo:

$$a_t\sim\pi_\theta(\cdot\mid h_t),$$

$$s_{t+1}\sim P(\cdot\mid s_t,a_t),\qquad o_{t+1}\sim O(\cdot\mid s_{t+1}),$$

$$h_{t+1}=\operatorname{update}(h_t,a_t,o_{t+1}).$$

Aqui, $s_t$ é o estado do ambiente, $o_t$ é uma observação, $h_t$ é o histórico ou outro estado informacional disponível à política e $a_t$ é a ação do agente. Uma ação pode ser uma chamada estruturada de função, um comando de shell, um clique numa interface gráfica ou a resposta final ao usuário.

A distinção central é simples: **a política escolhe uma ação, mas não escolhe o resultado da ferramenta**. O comando `pytest` pertence ao agente; o relatório dos testes pertence ao ambiente. Uma consulta de busca pertence ao agente; os documentos retornados pertencem ao ambiente. Essa distinção determina o processo de decisão, a máscara de perda e quais log-probabilidades existem.

Historicamente, ReAct popularizou uma interface que intercala raciocínio e ação. Neste curso, ReAct é um padrão de interação útil, não a definição de RL agentivo. Um agente pode usar outro planejador, estado latente, memória externa ou controlador determinístico.

---

### Etapa 11.1.2 — Estado, observação, histórico e memória são objetos diferentes

Um agente implantado normalmente não observa o estado completo $s_t$. Um navegador expõe a página atual, um terminal expõe a saída do comando mais recente e uma API expõe somente campos selecionados. Isso se modela naturalmente como um **processo de decisão de Markov parcialmente observável** (POMDP).

Quatro níveis devem permanecer distintos:

1. **Estado do ambiente $s_t$.** Conteúdo do sistema de arquivos, linhas do banco de dados, abas abertas, permissões e variáveis ocultas do simulador.
2. **Observação $o_t$.** Texto, imagem, código de erro, fragmento do DOM ou saída de teste devolvida após uma ação.
3. **Histórico $h_t$.** Sequência de mensagens e ações apresentada à política no turno atual.
4. **Memória externa $m_t$.** Resumo mantido, tabela de fatos, base vetorial ou registro que o agente pode ler e atualizar.

Um histórico não é automaticamente um **estado de crença** bayesiano. É apenas a informação condicionante da política. Um estado de crença precisa representar uma distribuição sobre estados ocultos e ser atualizado de forma coerente com um modelo de observação. Um contexto textual comum não oferece essa garantia. Para um modelo de ambiente e uma distribuição inicial fixos, o histórico completo de ações, observações e recompensas pode ser, ele próprio, um estado informacional de Markov crescente. Uma crença resume esse histórico para previsão, sem necessariamente identificar o estado real do mundo. Uma janela de mensagens ou resumo que perdeu histórico relevante não tem essa garantia.

Duas consequências de engenharia decorrem disso:

- truncar ou resumir o contexto altera o estado de informação da política e pode remover um fato necessário mais tarde;
- adicionar memória externa altera o espaço de estados do agente. Escrever na memória passa a fazer parte da política ou de um controlador separado, e erros de recuperação viram parte da dinâmica do sistema.

**Extensão:** ReAct, Plan-and-Execute, CodeAct, chamadas de função, MCP e arquitetura de agentes de produção são desenvolvidos em *LLMs modernos*, Módulo 18, “Agentes e uso de ferramentas”. Aqui aparecem apenas como interfaces dentro de uma formulação de RL.

---

### Etapa 11.1.3 — Token, chamada de ferramenta e macroação

No nível do transformer, uma ação continua sendo o próximo token. O ambiente, porém, geralmente reage a uma chamada estruturada completa, não a cada token:

```json
{"name": "read_file", "arguments": {"path": "src/main.py"}}
```

É útil distinguir três escalas:

- **microação:** um token $y_k$;
- **turno do agente:** uma mensagem do assistente, possivelmente contendo raciocínio, chamada de ferramenta ou resposta final;
- **macroação:** operação completa do ambiente, com duração variável e resultado próprio.

Se uma macroação dura $\tau_t$ unidades de tempo-base, é natural um **processo de decisão semimarkoviano** (semi-MDP). Primeiro, defina a recompensa acumulada durante a macroação:

$$R_t^{(\tau_t)}=\sum_{j=1}^{\tau_t}\gamma^{j-1}r_{t,j}.$$

A continuação descontada usa então $\gamma^{\tau_t}$:

$$Q(s_t,a_t)=\mathbb E\left[R_t^{(\tau_t)}+\gamma^{\tau_t}V(s_{t+1})\mid s_t,a_t\right].$$

Para um agente LLM, isso vai além da notação. Uma chamada a calculadora, uma execução de testes que dura um minuto e a espera por uma resposta do usuário têm custos diferentes. Se o objetivo inclui latência ou custo de API, a duração da ação deve aparecer na recompensa, numa restrição ou num relatório explícito de custos.

Salvo indicação contrária, o restante do módulo usa um turno completo como um passo temporal. Um único fator $\gamma$ separa turnos adjacentes. É uma convenção de modelagem, não uma afirmação de que toda ferramenta leve o mesmo tempo. Se o desconto estiver ligado ao tempo decorrido, mantenha $\gamma^{\tau_t}$ e o retorno correspondente dentro da ação. Os dois relógios não devem ser misturados silenciosamente no mesmo objetivo.

Há outra sutileza. Várias strings podem denotar a mesma ação semântica. Duas strings JSON com espaços diferentes podem ser analisadas como a mesma chamada de função. A probabilidade daquela ação semântica é a soma das probabilidades de todas as strings que o analisador mapeia para ela. Perdas práticas costumam operar sobre a string amostrada; portanto, regras de serialização e análise fazem parte da definição da política de comportamento.

O registro deve preservar, consequentemente, o caminho entre o texto amostrado e a operação executada. Se um controlador corrige JSON malformado, o texto original continua sendo a ação amostrada pelo modelo; o reparo é outra transformação. Pontuar a string reparada e atribuir essa probabilidade à escolha original descreveria uma ação que o modelo não tomou.

---

### Etapa 11.1.4 — Sucesso, término, truncamento e falha de infraestrutura

Um ambiente com vários turnos deve distinguir pelo menos quatro causas de parada:

| Causa | Exemplo | Significado para o treinamento |
|---|---|---|
| sucesso | testes passam ou estado-alvo é alcançado | resultado terminal com recompensa positiva |
| falha da tarefa | o agente viola uma regra ou entra num estado errado irreversível | resultado terminal com recompensa especificada |
| truncamento técnico | um limite externo de tempo ou comprimento encerra a execução, mas não faz parte da tarefa | continuação desconhecida; pode ser necessário bootstrap ou exclusão |
| falha do ambiente | contêiner cai, API fica indisponível ou verificador falha | não é necessariamente erro da política; registrar estado separado |

O Módulo 2, “Estado, valor e equações de Bellman”, distinguiu `terminated` de `truncated`. Para agentes, essa distinção é ainda mais importante: um episódio custoso pode ser interrompido pela infraestrutura mesmo que a política ainda pudesse concluí-lo.

Não existe regra universal segundo a qual todas as trajetórias truncadas devam ser excluídas ou receber recompensa zero.

- Se o limite **faz parte da tarefa**, como “resolver em no máximo 15 chamadas”, excedê-lo é uma falha terminal real.
- Se o limite é imposto apenas pelo coletor de rollouts, recompensa zero confunde dificuldade da tarefa com comportamento ruim. Um crítico pode precisar de bootstrap; um método puramente em nível de trajetória precisa de política explícita de exclusão ou tratamento especial.
- Se o ambiente falhou, o registro deve carregar um estado de infraestrutura, em vez de se passar por falha da tarefa.

Essa contabilidade pertence ao contrato do ambiente, não a um script de análise improvisado.

---

### Etapa 11.1.5 — Um modelo formal mínimo de episódio de agente

Um episódio de agente pode ser registrado como

$$\tau=(s_0,h_0,a_0,o_1,r_1,s_1,h_1,a_1,o_2,r_2,\ldots,s_T).$$

A política não precisa observar $s_t$; ela age a partir do estado informacional $h_t$. O objetivo continua familiar:

$$J(\theta)=\mathbb E_{\tau\sim p_\theta}\left[\sum_{t=0}^{T-1}\gamma^t r_{t+1}\right].$$

A distribuição de trajetórias agora contém dinâmica e observações externas:

$$p_\theta(\tau)=\rho_0(s_0)\prod_{t=0}^{T-1}\pi_\theta(a_t\mid h_t)P(s_{t+1}\mid s_t,a_t)O(o_{t+1}\mid s_{t+1}).$$

Essa fatoração compacta trata a regra de recompensa e a atualização do histórico como mecanismos especificados e inclui a observação inicial na configuração inicial. Uma recompensa estocástica também acrescentaria sua lei condicional. A hipótese relevante é que esses mecanismos do ambiente não dependem dos parâmetros treináveis da política.

Para uma trajetória registrada, a diferenciação explícita de sua log-probabilidade deixa, portanto, os termos das ações da política. O ambiente não desapareceu do problema de aprendizado: suas respostas determinam contexto futuro, recompensas e continuações alcançáveis. Ao mudar suas escolhas, a política altera quais estados visita sem diferenciar através da implementação de um sistema de arquivos ou serviço de busca.

Uma descrição reproduzível exige mais que a frase “usamos RL agentivo”. Ela deve especificar:

- o que conta como ação;
- que objeto a política observa;
- quais mensagens são produzidas pelo ambiente;
- como o episódio termina;
- onde a recompensa é gerada;
- quais ações são irreversíveis;
- quais partes da trajetória entram na perda.

A próxima aula desenvolve o último item.

---

## Aula 11.2. Trajetórias, máscaras e construção da perda

### Etapa 11.2.1 — Quem gerou cada token

Uma transcrição de agente pode parecer uma sequência única:

```text
system → user → assistant(chamada de ferramenta) → ferramenta → assistant → ferramenta → assistant(final)
```

Para a política, essa sequência é heterogênea:

- segmentos `assistant` foram amostrados da política de comportamento;
- segmentos `tool`, `user` e `system` foram inseridos pelo ambiente ou template;
- JSON estruturado de chamada de ferramenta só é ação da política se o modelo realmente o gerou;
- tokens de serviço anexados depois da geração não devem ser automaticamente tratados como ações.

O critério decisivo é a proveniência do token, não o rótulo do papel:

> **Um token pertence ao objetivo de política considerado aqui quando a política de comportamento realmente o escolheu no contexto registrado e sua probabilidade de escolha está armazenada ou pode ser reproduzida exatamente.**

Se um controlador constrói JSON deterministicamente a partir de um comando latente do modelo, somente o comando latente é a ação aprendida. Se o controlador corrige ou reescreve uma ação, essa transformação pertence ao ambiente ou a uma política composta e deve ser registrada separadamente.

Tokens de raciocínio privados ou indisponíveis não podem ser inseridos numa atualização de RL depois do fato, a menos que seus identificadores e log-probabilidades de comportamento tenham sido registrados.

---

### Etapa 11.2.2 — Máscaras de tokens treináveis e diluição do sinal

Seja $m_k\in\{0,1\}$ um indicador de que o token $z_k$ é uma ação da política. Com uma vantagem $\widehat A$ para toda a trajetória, uma perda semelhante a REINFORCE pode ser escrita como

$$L(\theta)=-\frac1{\sum_km_k}\sum_km_k\widehat A\log\pi_\theta(z_k\mid z_{<k}).$$

O diagrama do original usa uma transcrição própria: 39 tokens de política em 269 tokens totais. O cálculo a seguir ilustra o mesmo efeito com números redondos; é um exemplo numérico separado, não um recálculo do diagrama.

A primeira pergunta respondida pela máscara é **quais escolhas pertencem à política**. Depois de `inspect`, a pista sobre a cor da porta vem do ambiente. Não há termo de perda da política que recompense o modelo por ter “gerado” essa cor. A escolha posterior da chave, porém, depende da pista e é uma ação treinável.

Mascarar a pista como alvo não impede a passagem de gradientes pelo seu processamento. Uma perda sobre a ação seguinte pode atualizar os parâmetros que convertem texto da ferramenta em contexto útil. **A máscara da perda exclui observações dos alvos de ação; a máscara de atenção controla quais informações o modelo pode ler.** Num passe causal comum, os tokens posteriores da política continuam atendendo à observação. Desconectar parte da computação ou reutilizar um cache desconectado seria uma decisão adicional de implementação, não consequência da máscara de perda.

Na expressão mostrada, a máscara também tem uma segunda função: especifica o denominador da média. Escolhemos a média sobre os tokens da política num episódio. Essa escolha é separada do requisito de excluir tokens do ambiente do numerador.

Suponha que a política tenha gerado 40 tokens e o ambiente acrescentado 290. Dividir pelo comprimento total 330, em vez de pelos 40 tokens da política, reduz a contribuição de cada token da política por um fator

$$\frac{330}{40}=8{,}25.$$

Neste episódio específico, a razão é constante. Entre episódios, o comprimento da saída da ferramenta muda. Dividir pela transcrição inteira, portanto, reduz o peso de episódios com observações prolixas, mesmo quando a política pouco controla essa prolixidade.

Uma máscara correta também não torna neutra a normalização restante. A log-probabilidade exata da trajetória contém uma **soma** das log-probabilidades das ações. Dividir cada episódio por sua própria contagem de tokens da política altera o peso relativo de trajetórias curtas e longas. A expressão é, portanto, descrita como semelhante a REINFORCE: ilustra mascaramento e uma redução, sem declarar essa redução como forma única do gradiente de política original. A Etapa 11.2.4 compara alternativas.

Excluir observações da perda da política não proíbe treinar um modelo do mundo. Esse treinamento é possível, mas constitui outro objetivo com outra interpretação. Não deve entrar no gradiente da política por causa de uma transcrição acidentalmente sem máscara.

---

### Etapa 11.2.3 — As log-probabilidades precisam ser capturadas em cada turno

Uma chamada de geração de resposta única pode retornar tokens e log-probabilidades numa operação. Um rollout de agente contém várias chamadas de geração, com observações do ambiente alterando o contexto entre elas.

Suponha que a chamada para selecionar a chave tenha recebido a mensagem completa sobre a cor da porta, mas a chamada posterior para abri-la tenha recebido somente um resumo produzido pelo controlador. O registro final pode conter ambos. Reexecutar o modelo sobre esse registro completo exporia a segunda ação a uma informação que não estava em sua entrada original. Isso calcularia outra probabilidade condicional, mesmo se o texto da ação fosse idêntico.

A reavaliação precisa reconstruir a **entrada real de cada chamada**: mensagens selecionadas, resumos, memória recuperada, templates de serviço e posições. Uma política recorrente também exige um registro de sua memória e de como ela foi obtida. Avaliar uma política nova normalmente significa reproduzir o processamento das entradas armazenadas; substituir por um vetor oculto antigo é outra aproximação.

Para cada token da política, o registro deve manter:

- identificador do token;
- posição e identificador do turno;
- log-probabilidade sob a política de comportamento;
- versão da política de comportamento;
- parâmetros de decodificação;
- contexto exato ou uma receita suficiente para reconstruí-lo.

A log-probabilidade de um turno ainda é a soma das log-probabilidades de seus tokens, mas o contexto condicionante deve ser inequívoco. Abaixo, $z_{<k}$ abrevia o contexto realmente disponível quando o token foi escolhido, não necessariamente o prefixo completo da transcrição arquivada. Uma notação mais explícita para o token $k$ no turno $t$ é

$$c_{t,k}=\operatorname{serialize}(h_t,z_{t,<k}),\qquad\log\pi_\theta(z_{t,k}\mid c_{t,k}).$$

Se o histórico for somente acrescentado e a serialização não mudar, um passe causal sobre a sequência combinada pode reproduzir todas essas entradas. Quando o contexto é encurtado ou rearranjado, os exemplos de treinamento precisam preservar as visões por turno correspondentes. Sob essa convenção, a fatoração comum fornece

$$\log\pi_{\mathrm{comportamento}}(a_t\mid h_t)=\sum_{k\in\mathcal I_t}\log\pi_{\mathrm{comportamento}}(z_k\mid z_{<k}).$$

Se o treinamento usa uma política nova $\pi_\theta$, a razão de sequência em nível de turno é

$$r_t^{\mathrm{seq}}=\exp\left(\sum_{k\in\mathcal I_t}[\log\pi_\theta(z_k\mid z_{<k})-\log\pi_{\mathrm{comportamento}}(z_k\mid z_{<k})]\right).$$

Dois erros comuns passam despercebidos:

- recalcular log-probabilidades de comportamento com outro modelo, tokenizador ou template de chat;
- usar probabilidades da softmax-base em vez da distribuição real de comportamento após temperatura, top-p, máscaras e outras transformações.

O Módulo 6 deste curso estabeleceu esse contrato para uma resposta. Um sistema de agente precisa satisfazê-lo em todos os turnos.

---

### Etapa 11.2.4 — Redução por trajetória, turno e token

Mesmo com termos idênticos de perda por token, o gradiente final depende da ordem das médias.

**Redução por token:**

$$L_{\mathrm{token}}=\frac{\sum_i\sum_{k\in\mathcal I_i}\ell_{i,k}}{\sum_i|\mathcal I_i|}.$$

**Redução por trajetória:**

$$L_{\mathrm{traj}}=\frac1B\sum_{i=1}^{B}\frac1{|\mathcal I_i|}\sum_{k\in\mathcal I_i}\ell_{i,k}.$$

**Redução por turno:**

$$L_{\mathrm{turno}}=\frac1{\sum_iT_i}\sum_i\sum_{t=1}^{T_i}\frac1{|\mathcal I_{i,t}|}\sum_{k\in\mathcal I_{i,t}}\ell_{i,t,k}.$$

Os três objetivos respondem a perguntas estatísticas diferentes. Aqui, peso significa coeficiente aritmético num termo de perda, não a norma do vetor de gradiente dos parâmetros resultante. Ações diferentes podem produzir gradientes de magnitudes e direções diferentes. Coeficientes totais iguais não forçam dois episódios a ter efeitos do mesmo tamanho nos parâmetros.

- Redução por token dá mais peso a respostas longas.
- Redução por trajetória dá o mesmo peso total a cada episódio.
- Redução por turno dá o mesmo peso a cada turno, embora episódios mais longos ainda contenham mais turnos.

Nenhuma redução é correta em qualquer contexto. A unidade estatística precisa ser declarada, e o denominador escolhido deve ser verificado para evitar incentivos indesejados a comprimento, brevidade ou chamadas excessivas de ferramentas.

---

### Etapa 11.2.5 — O contrato de rollout com vários turnos

Um registro mínimo de rollout deve responder a cinco perguntas:

1. o que a política fez;
2. o que o ambiente retornou;
3. qual versão da política escolheu cada ação;
4. por que o episódio parou;
5. se o estado inicial e a verificação podem ser reproduzidos.

Um contrato prático contém:

```text
task_id
trajectory_id
environment_id
environment_version
initial_state_id / reset_seed
policy_version per turn
token_ids
policy_mask
behavior_logprobs
turn_ids
action_text and parsed_action
observations
reward components
terminated / truncated / infra_error
stop_reason
wall-clock and tool latency
verifier_version
```

Uma transcrição textual sozinha é insuficiente. Mensagens aparentemente idênticas podem ter tokenizações diferentes; chamadas idênticas podem ser executadas em estados diferentes de um banco de dados; recompensas idênticas podem vir de versões diferentes do verificador.

Uma auditoria útil antes do treinamento reconstrói a partir do registro:

- o número de tokens treináveis;
- a log-probabilidade de cada turno;
- a causa da parada;
- a recompensa final;
- o checksum do snapshot do ambiente.

Se essas quantidades não puderem ser recuperadas, o rollout talvez sirva para uma demonstração, mas não para RL reproduzível.

---

## Aula 11.3. Atribuição de crédito em horizontes longos

### Etapa 11.3.1 — O que uma recompensa de resultado fornece

Comece com um episódio finito, sem desconto, $\gamma=1$, que recebe uma única recompensa de resultado $R(\tau)$. O estimador mais simples do gradiente da política é

$$\widehat g=R(\tau)\sum_{t=0}^{T-1}\nabla_\theta\log\pi_\theta(a_t\mid h_t).$$

Com amostragem on-policy, mecanismos fixos do ambiente e as condições usuais de diferenciação, este é um estimador não enviesado do gradiente do resultado esperado. Para um objetivo descontado, a mesma expressão vale quando $R(\tau)$ representa o retorno descontado completo; uma pontuação terminal sem desconto não pode substituí-lo silenciosamente. Trajetórias de uma política anterior exigem justificativa separada para sua distribuição de amostragem.

A mesma recompensa pode multiplicar legitimamente todas as ações. Diferentemente da redução ilustrativa da Etapa 11.2.2, este estimador não divide cada episódio pelo seu próprio comprimento. Suas principais dificuldades estão em outro lugar.

### Etapa 11.3.2 — Retornos por turno e resíduos TD

Quando o ambiente ou um crítico fornece informação nos limites entre turnos, ficam disponíveis os objetos conhecidos do Módulo 2, “Estado, valor e equações de Bellman”, e do Módulo 4, “Gradientes de política: de REINFORCE a PPO”.

O retorno a partir do turno $t$ é

$$G_t=\sum_{j=t}^{T-1}\gamma^{j-t}r_{j+1}.$$

Um **resíduo de diferença temporal** (resíduo TD) de um passo é

$$\delta_t=r_{t+1}+\gamma V(h_{t+1})-V(h_t).$$

Sem zerar prematuramente o valor terminal, os resíduos satisfazem

$$\sum_{t=0}^{T-1}\gamma^t\delta_t=G_0-V(h_0)+\gamma^TV(h_T).$$

A prova é curta: substitua $\delta_t$ e observe que cada termo intermediário $+\gamma^{t+1}V(h_{t+1})$ cancela o próximo $-\gamma^{t+1}V(h_{t+1})$.

Essa identidade é um excelente teste de implementação, mas não transforma $\delta_t$ num diagnóstico causal. Um resíduo pequeno pode resultar de erro do crítico, observação ruidosa, falha da ferramenta, estado oculto ou ação cujo valor só aparece muito depois.

Um sinal TD mede divergência entre a recompensa e estimativas de valor sucessivas. Não identifica automaticamente uma ação culpada.

---

### Etapa 11.3.3 — Feedback de processo e críticos retrospectivos

Três rotas comuns produzem feedback mais denso:

1. **Eventos intermediários verificáveis.** Um arquivo existe, um módulo de teste foi encontrado ou a chave correta foi recolhida. Esses eventos devem ser verificados pelo estado do mundo.
2. **Modelo de recompensa de processo** (PRM). Pontua um prefixo intermediário, mas seu significado depende da definição dos rótulos e da distribuição de treinamento.
3. **Crítico retrospectivo.** Depois do episódio, analisa a trajetória e atribui pontuações por turno ou transição.

Densidade não é verdade. Um modelo retrospectivo pode produzir uma história causal convincente e ainda estar errado. Um PRM pode aprender pistas de estilo. Um marco verificável pode ser explorado num ciclo.

A próxima pergunta é onde o novo número entra no aprendizado. Acrescentá-lo à recompensa, usá-lo como alvo supervisionado para um crítico e multiplicar por ele um gradiente de log-probabilidade da política são operações diferentes. A palavra “pontuação” não estabelece que otimizem o mesmo objetivo.

Um resultado concluído pode fornecer legitimamente um alvo de treinamento para um preditor condicionado ao estado atual. Mas uma pontuação retrospectiva calculada depois de observar a ação escolhida e suas consequências não é automaticamente uma linha de base independente da ação. Desconectar esse número remove uma derivada computacional; não remove sua dependência estatística da ação. Usá-lo numa atualização exige um argumento sobre o estimador, não apenas uma narrativa convincente do episódio.

Para cada sinal intermediário, pergunte:

- qual objeto está sendo estimado;
- quem produziu o rótulo;
- se pode ser verificado independentemente;
- se o valor depende da política de continuação atual;
- se o agente pode coletar a mesma recompensa repetidamente;
- se o sinal altera a política ótima original.

A última pergunta leva ao shaping baseado em potencial.

---

### Etapa 11.3.4 — Shaping de recompensa baseado em potencial

Uma recompensa ingênua, como “+0,1 por etapa que pareça útil”, costuma criar um ciclo: o agente repete a ação recompensada em vez de concluir a tarefa.

Um ponto de partida mais seguro é o **shaping de recompensa baseado em potencial**. Para uma função potencial $\Phi(s)$, acrescente

$$F(s_t,s_{t+1})=\gamma\Phi(s_{t+1})-\Phi(s_t),$$

$$r'_{t+1}=r_{t+1}+F(s_t,s_{t+1}).$$

O fragmento ilustrado no diagrama termina num estado com potencial diferente de zero. Tratar esse vértice como terminal verdadeiro exige uma convenção de fronteira — questão desenvolvida a seguir.

Os termos de shaping descontados se telescopam:

$$\sum_{t=0}^{T-1}\gamma^tF_t=-\Phi(s_0)+\gamma^T\Phi(s_T).$$

Por que esse cancelamento preserva a preferência entre políticas? Compare trajetórias completas com o mesmo estado inicial. Se **todo estado terminal verdadeiro tiver potencial zero**, o termo final desaparece independentemente do caminho tomado ou do número de turnos. Sob essa convenção episódica suficiente,

$$G'_0=G_0-\Phi(s_0),$$

$$V'^\pi(s)=V^\pi(s)-\Phi(s),\qquad Q'^\pi(s,a)=Q^\pi(s,a)-\Phi(s).$$

Toda ação a partir de um estado recebe o mesmo deslocamento no retorno esperado. O shaping, por si só, não torna uma ação preferível a outra. A mesma conclusão vale ao comparar políticas sob uma distribuição fixa de estados iniciais. Essa é a razão da invariância; não é uma capacidade especial do potencial de reconhecer boas ações.

Considere a tarefa da chave e da porta. O projetista pode atribuir maior potencial a etapas intermediárias selecionadas do progresso, mas não pode deixar um bônus arbitrário na fronteira terminal. Caso contrário, o agente otimizará a recompensa original mais o potencial restante. Um incremento de shaping negativo na transição final não é necessariamente erro: com potencial terminal zero, pode ser a correção que compensa bônus de progresso anteriores.

Um $\Phi(s_T)$ arbitrário faz o resíduo depender do resultado alcançado. Até a mesma constante não nula em todo terminal pode alterar preferências de duração quando $\gamma<1$ e os comprimentos dos episódios diferem, pois o resíduo contém $\gamma^T$. O tratamento das fronteiras faz parte da construção. Num problema descontínuo contínuo, o termo de cauda correspondente desaparece conforme o horizonte cresce se o potencial for limitado.

O truncamento do coletor é outra fronteira. Se o registro para enquanto a tarefa continua, zerar o potencial restante trata silenciosamente a interrupção como término da tarefa. Uma continuação com bootstrap precisa ser transformada de forma coerente com a recompensa moldada. Se o limite realmente define a tarefa, inclua-o no estado — por exemplo, como orçamento restante — e encerre explicitamente essa tarefa finita.

A afirmação clássica de invariância de política vem, portanto, com as seguintes condições:

- o termo de shaping tem exatamente a forma potencial, com o mesmo $\gamma$;
- o estado usado por $\Phi$ pertence à formulação de Markov;
- os termos de fronteira são tratados coerentemente: a convenção episódica suficiente acima define potencial zero em todos os resultados terminais; uma formulação contínua precisa de condições de cauda que desaparece;
- a recompensa e as regras de parada não são alteradas em outro lugar;
- sob observabilidade parcial, especifica-se o estado ou histórico de que o potencial depende e quais informações a política recebe. O telescopamento também funciona numa sequência de estados informacionais, mas transferir a invariância para a tarefa ainda exige fronteiras coerentes e uma classe de políticas admissíveis inalterada. Se a recompensa moldada for exposta à política e revelar informação oculta nova, o problema informacional também mudou.

Shaping baseado em potencial preserva a otimalidade sob as hipóteses do teorema. Não garante aprendizado mais rápido, aproximação de valor correta nem otimização de rede neural estável.

A semelhança com a identidade TD da Etapa 11.3.2 é útil para conferir a álgebra, mas os mecanismos fazem trabalhos diferentes. TD compara recompensas com previsões de continuação. Shaping altera as recompensas e controla o efeito dessa alteração no retorno completo. O potencial não precisa ser uma função de valor precisa para a identidade valer. Com macroações sensíveis à duração, o incremento correspondente é $\gamma^{\tau_t}\Phi(s_{t+1})-\Phi(s_t)$, não um único fator $\gamma$ independentemente do tempo decorrido.

[Grześ, *Reward Shaping in Episodic Reinforcement Learning*](https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf) examina em detalhe essa questão de fronteira episódica. A distinção necessária aqui é mais estreita: produzir feedback mais denso e preservar preferências entre caminhos completos são requisitos separados.

---

### Etapa 11.3.5 — Verifique o estado do mundo, não o texto convincente

Sempre que possível, a recompensa final de um agente deve depender do resultado no ambiente externo.

- Para tarefas de software: repositório modificado e resultados dos testes.
- Para tarefas de navegador: estado do banco de dados, carrinho ou publicação.
- Para tarefas de shell: conteúdo dos arquivos, códigos de saída e invariantes do sistema.
- Para tarefas conversacionais com ferramentas: operação concluída e conformidade com políticas, não apenas uma resposta final educada.

A frase “pronto” não prova conclusão. Inversamente, uma mensagem final desajeitada pode acompanhar um estado correto do mundo.

Um verificador prático deve retornar diagnósticos, não apenas um escalar:

```text
success
world_state_checks
format_checks
safety_checks
invalid_actions
resource_usage
infra_status
```

Crédito parcial útil se baseia em mudanças de estado monotônicas ou na primeira ocorrência. O primeiro login bem-sucedido pode ser recompensado uma vez; chamadas repetidas a `login` não deveriam receber pagamento repetido. Mesmo assim, o projetista precisa verificar se a recompensa parcial não reordena as preferências da tarefa pretendida.

A regra principal da aula é:

> **A recompensa deve descrever a mudança desejada no mundo; o texto do agente é apenas um dos meios possíveis para causá-la.**

---

## Aula 11.4. Exploração e otimização de política para agentes

### Etapa 11.4.1 — Quando um grupo de rollouts não contém sinal relativo

Suponha que $G$ trajetórias independentes sejam geradas para um prompt e que a recompensa seja binária. Se uma trajetória tiver probabilidade $p$ de sucesso, o grupo só contém sinal relativo quando inclui pelo menos um sucesso e uma falha.

Para um agente, “um prompt” precisa incluir uma descrição clara da instância da tarefa. Instruções idênticas podem começar com conteúdos diferentes de banco de dados, localizações de objetos ou cores de portas. Abaixo, $p$ se refere a uma instância declarada ou a uma distribuição fixa de instâncias da qual cada episódio começa independentemente. Se um estado inicial oculto for sorteado uma vez para todo o grupo, a independência precisa ser analisada condicionada àquele estado antes de calcular a média sobre estados. Cada execução também precisa de um ambiente isolado: um efeito colateral de uma tentativa não pode virar pista não registrada para outra.

A probabilidade de um grupo degenerado é

$$P_{\mathrm{deg}}=p^G+(1-p)^G.$$

A probabilidade de um grupo informativo é

$$P_{\mathrm{info}}=1-p^G-(1-p)^G.$$

Para $p=0{,}01$ e $G=8$,

$$P_{\mathrm{info}}\approx0{,}0773.$$

O número esperado de grupos necessários para observar uma comparação interna é, portanto, aproximadamente

$$\frac1{P_{\mathrm{info}}}\approx12{,}94.$$

Uma taxa de aprendizado maior não cria um sinal relativo de recompensa ausente: um coeficiente zero continua zero. Um termo KL separado ou objetivo auxiliar ainda pode ter gradiente diferente de zero. Maneiras mais diretas de obter uma comparação de recompensas incluem:

- aumentar o tamanho do grupo;
- selecionar tarefas de dificuldade intermediária;
- melhorar a política SFT inicial;
- alterar a decodificação para aumentar diversidade útil;
- acrescentar feedback parcial verificável;
- reproduzir dados ou usar dados offline com controles explícitos de mudança de distribuição;
- filtrar dinamicamente tarefas de variância zero.

---

### Etapa 11.4.2 — Faixas de dificuldade e filtragem dinâmica de tarefas

Tarefas com $p\approx0$ quase sempre produzem grupos de falhas; tarefas com $p\approx1$ produzem grupos de sucessos. Para tamanho de grupo fixo, observar ambos os resultados é mais provável entre esses extremos. Isso diz respeito a comparações internas não degeneradas, não é medida automática de valor de aprendizado ou transferência.

Isso cria uma **faixa de dificuldade**. Ela não é um conjunto de dados fixo: quando a política melhora, o prompt difícil de ontem pode ficar fácil.

Um protocolo dinâmico simples:

1. estimar o sucesso da política para cada família de tarefas;
2. manter contagens amostrais mínimas e intervalos de incerteza;
3. amostrar mais onde sucesso e falha ainda forem plausíveis;
4. manter algumas tarefas fáceis para monitorar esquecimento;
5. manter tarefas difíceis para detectar expansão da fronteira;
6. nunca descartar uma tarefa permanentemente depois de um grupo azarado.

A degeneração precisa ser calculada **condicionada ao prompt**. Uma taxa média global de sucesso de 0,5 pode esconder uma mistura de tarefas com $p=0{,}01$ e $p=0{,}99$; quase todos os grupos específicos de prompt continuam degenerados.

A amostragem dinâmica altera a distribuição de treinamento. Um relatório deve incluir:

- a distribuição original das tarefas;
- a distribuição amostrada dos rollouts;
- a regra ou probabilidade de amostragem;
- métricas num conjunto fixo de avaliação.

Caso contrário, melhoria dentro da faixa de treinamento pode ser confundida com progresso geral.

---

### Etapa 11.4.3 — Razões de probabilidade em nível de token e sequência

Para um turno, as razões por token são

$$r_{t,k}=\frac{\pi_\theta(z_{t,k}\mid h_t,z_{t,<k})}{\pi_{\mathrm{comportamento}}(z_{t,k}\mid h_t,z_{t,<k})},$$

enquanto uma razão de sequência é

$$r_t^{\mathrm{seq}}=\prod_kr_{t,k}.$$

Para uma trajetória inteira, o produto se estende pelos turnos. Em horizontes longos, ele fica numericamente e estatisticamente frágil: diferenças pequenas se multiplicam e pesos grandes raros dominam.

Por que as probabilidades das saídas das ferramentas não aparecem no produto? Compare a probabilidade da mesma trajetória registrada sob duas políticas, mantendo fixos a distribuição inicial, as transições e o mecanismo de observação. Os fatores do ambiente da Etapa 11.1.5 são idênticos e se cancelam. Sob a condição de suporte necessária,

$$\frac{p_\theta(\tau)}{p_{\mathrm{comportamento}}(\tau)}=\prod_{t=0}^{T-1}\frac{\pi_\theta(a_t\mid h_t)}{\pi_{\mathrm{comportamento}}(a_t\mid h_t)}=\prod_{t=0}^{T-1}r_t^{\mathrm{seq}}.$$

O cancelamento depende de um ambiente inalterado; não torna irrelevantes os resultados das ferramentas. Uma nova versão de banco de dados, ferramenta modificada ou verificador alterado pode mudar a tarefa. Razões de política sozinhas não corrigem essa substituição. Se as versões de comportamento diferirem entre turnos, cada denominador precisa descrever a escolha realmente feita naquele turno.

Métodos práticos fazem concessões diferentes: aplicar clipping às razões locais; agregar em nível de token, turno ou sequência; limitar a idade do rollout; reproduzir somente trajetórias selecionadas; acrescentar uma âncora de comportamento; ou substituir ponderação direta por importância por preferências offline. Essas escolhas não otimizam todas o mesmo estimador. Uma comparação precisa declarar onde a razão é calculada, qual denominador se usa, como o comprimento é normalizado, quantas atualizações cada rollout recebe, quão antiga pode ser a política de comportamento e que regra rejeita pesos extremos.

O Módulo 12 desenvolve atraso de política e pipelines assíncronos. Aqui, o ponto essencial é que trajetórias longas de agentes ampliam o problema off-policy.

---

### Etapa 11.4.4 — Ramificação após observações de ferramentas e ARPO

Regenerar uma trajetória completa gasta computação repetindo turnos iniciais idênticos. Uma alternativa é ramificar no ponto em que uma observação de ferramenta deixa incerta a próxima decisão. Se um prefixo compartilhado chega a $h_t$, gere continuações $a_t^{(1)},\ldots,a_t^{(K)}\sim\pi_\theta(\cdot\mid h_t)$.

Na tarefa da chave e da porta, o agente chamou `inspect` e recebeu a pista. Agora é possível comparar várias continuações sem repetir a inspeção inicial. Antes de ramificar, preserve **os dois lados da situação**: o mundo depois da inspeção e a informação a partir da qual a política agirá. Para um agente recorrente, isso inclui a memória que carrega a cor; para um LLM, inclui o contexto real e o estado do controlador.

Dê a cada ramo um ambiente restaurado separado: mesma cor oculta, chave carregada, estado da porta e orçamento restante da tarefa. A política escolhe uma continuação, o ambiente a executa e o verificador confere o resultado. Pegar a chave num ramo não pode alterar o mundo de outro. Um ambiente estocástico também precisa de protocolo explícito de aleatoriedade: um estado inicial compartilhado não exige que todos os resultados futuros sejam idênticos.

Isso produz comparações **após a mesma observação**. Copiar o texto da pista não basta. Num serviço real, mensagens idênticas podem ocultar arquivos, sessões ou operações concluídas diferentes. Se o estado relevante não puder ser restaurado, a ramificação pode servir num simulador, mas não num recurso ativo com efeitos irreversíveis.

Os resultados precisam então virar dados de aprendizado. Continuações distintas fornecem evidências sobre escolhas depois do ponto de ramificação. O prefixo compartilhado foi obtido uma vez; vários resultados descendentes não são repetições independentes que demonstram que a ação anterior deveria ter sido escolhida. Eles podem informar uma estimativa de valor de continuação, mas o peso estatístico do prefixo e a atribuição de vantagem precisam de regra explícita. Duplicá-lo em várias linhas de treinamento muda sua contribuição só porque mais ramos foram explorados.

O custo segue a mesma distinção. Chamadas anteriores foram executadas uma vez, mas snapshots, novas continuações e verificações ainda consomem recursos. Guardar o mesmo texto em várias linhas não significa que foi gerado repetidamente; economizar a geração do prefixo tampouco torna gratuita a execução dos ramos.

Esse projeto pode fornecer comparação mais local, mas levanta novas perguntas: quem escolhe o ponto de ramificação; se o estado do ambiente pode ser restaurado ali; se os ramos compartilham estado oculto; como contar o custo do prefixo comum; como atribuir crédito antes da ramificação; e se a seleção de ramos altera a distribuição de treinamento.

A **Otimização de Política Reforçada Agentiva** (ARPO) usa ramificação adaptativa sensível à incerteza depois da interação com ferramentas, junto de um mecanismo de atribuição de vantagem orientado a etapas. É um algoritmo específico de 2025, não um nome genérico para todo RL de agentes. ARPO distingue segmentos compartilhados dos específicos de cada ramo ao atribuir vantagens. A origem comum importa: tokens repetidos do prefixo não são novas escolhas independentes. É uma resposta concreta às perguntas acima, não garantia de crédito causalmente exato. Os detalhes estão no [algoritmo original](https://arxiv.org/html/2507.19849v1).

O Módulo 10 usou estrutura de busca semelhante para escolher uma resposta com pesos fixos. Aqui, os resultados dos ramos viram dados para alterar a política. Um snapshot e uma árvore podem parecer iguais nos dois sistemas, mas servem a propósitos diferentes: selecionar um resultado agora ou aprender como se comportar depois.

Outro método se chama **Otimização de Política de Replay Agentivo**, também abreviado ARPO. Ele reutiliza experiências bem-sucedidas ao treinar agentes de interface gráfica. A colisão de siglas é real; uma tabela ou primeira menção deve expandir o nome.

---

### Etapa 11.4.5 — Um mapa dos métodos contemporâneos de RL agentivo

Os métodos contemporâneos são mais fáceis de distinguir por três perguntas do que pela marca: **de onde vêm os estados**, **em que granularidade se constrói o sinal de aprendizado** e **quão próximos os dados estão da política atual**.

| Método ou linha | Dados | Unidade do sinal | Acréscimo | Principal limite |
|---|---|---|---|---|
| Search-R1 / ReTool | rollouts novos com vários turnos | resultado da tarefa | chamadas de busca ou interpretador e máscara de tokens do ambiente | ambiente verificável estreito, rollouts caros |
| RAGEN / StarPO | trajetórias novas | trajetória e estado | estabilização do ciclo interativo | sensibilidade ao ambiente e à filtragem |
| ARPO agentivo | trajetórias novas com ramificação | turno após ferramenta e resultado | ramificação sensível à incerteza | restauração correta do ambiente no ponto de ramificação |
| AT$^2$PO | árvore de continuações com vários turnos | turno | expansão da árvore e crédito por turno | busca altera distribuição de dados |
| TRACE | trajetórias novas longas | turno ou limite da ferramenta | atribuição mais densa | qualidade depende do estimador de estado |
| ARPO de replay / DSPO | trajetórias reproduzidas ou selecionadas | trajetória ou sequência | replay ou filtragem dinâmica | viés off-policy e distribuição alterada |
| Agent Lightning | rastros de agentes arbitrários | transições hierárquicas | execução desacoplada e camada de crédito | correção do rastro e decomposição |
| Agentic-DPO | estados de especialista e ações negativas | preferência de ação por estado | otimização offline | cobertura do especialista e qualidade das ações negativas |

Este mapa reflete fontes disponíveis em **6 de agosto de 2026** e não é uma classificação. Até “turno” pode significar mensagem do assistente, chamada de ferramenta, transição do ambiente ou nó da árvore. Uma comparação só é significativa depois de alinhar ambiente, modelo, orçamento, verificador e unidade de redução.

A escolha prática começa com uma pergunta: **o sistema consegue obter novos estados do mundo de forma segura e barata o bastante?** Se sim, RL on-line pode aprender com erros da política atual e visitar novos estados. Se não, replay e preferências offline custam menos, mas dependem mais da cobertura. Outra decisão é onde sinais exatos de resultado bastam, onde um crítico é aceitável e onde a ramificação realmente restaura o mesmo estado do ambiente.

---

## Aula 11.5. Ambientes, segurança e prática reproduzível

### Etapa 11.5.1 — Um ambiente de treinamento é mais rigoroso que um de demonstração

Um agente demonstrativo pode abrir um site ou executar um script uma vez. Um ambiente de treinamento precisa sobreviver a milhares de repetições e responder, em cada episódio: “que tarefa foi instanciada e em que estado começou?”

Propriedades mínimas:

1. **Reset:** retornar a um estado inicial conhecido.
2. **Versionamento:** registrar imagem do contêiner, dados, regras, ferramentas e verificador.
3. **Isolamento:** um rollout não alterar o estado inicial de outro.
4. **Sementes determinísticas quando possível:** registrar a aleatoriedade do ambiente.
5. **Verificação do estado do mundo:** conferir resultados por programa ou protocolo transparente.
6. **Observabilidade da infraestrutura:** manter latência, erros, novas tentativas e tempos esgotados.
7. **Limites de recursos:** impor limites explícitos de CPU, memória, rede, disco e chamadas.

Um benchmark não é automaticamente um ambiente de treinamento. Treinar exige também reset, interfaces de passo, execução segura e vazão adequada. Inversamente, um ambiente de treinamento não é automaticamente um benchmark justo: a política pode ter visto seus estados, regras ou verificador.

A documentação atual da TRL oferece estado por rollout via `environment_factory` e integrações como OpenEnv e Harbor. Isso é uma propriedade datada de uma biblioteca, não um requisito algorítmico; a API precisa ser verificada novamente antes do uso.

---

### Etapa 11.5.2 — Sandboxes, permissões e ações irreversíveis

O treinamento amplifica ações por meio de execuções repetidas. Privilégios de produção são, portanto, inseguros mesmo que uma demonstração parecesse inofensiva.

Um modelo básico de permissões inclui:

- nenhuma rede ou segredo externo por padrão;
- sistema de arquivos efêmero ou com snapshot;
- lista de permissão de ferramentas e argumentos;
- confirmação ou proibição de operações perigosas;
- limite de tempo e de saída em cada chamada;
- limites de processos filhos e consumo de recursos;
- registro imutável de efeitos colaterais;
- verificador isolado do agente.

Ações que não podem ser desfeitas por `reset` são especialmente perigosas: enviar mensagem, comprar um item, apagar objeto remoto, publicar conteúdo ou alterar uma conta. O treinamento deve substituí-las por simulador, modo sombra ou protocolo em duas fases “preparar → verificar → confirmar”.

Observações também podem ser adversariais. Uma página ou arquivo pode conter instruções que tentam sobrepor a tarefa do agente. A fronteira de confiança precisa, portanto, fazer parte do estado: conteúdo do ambiente é dado, não instrução de sistema.

Segurança não é apêndice do RL neste contexto. Ela define o espaço de ações permitido e, portanto, o próprio problema de otimização.

---

### Etapa 11.5.3 — Ambientes e benchmarks: o que realmente testam

Famílias diferentes de ambientes medem capacidades diferentes:

- **WebArena** avalia interação com aplicativos web reproduzíveis e verificações funcionais de resultado.
- **OSWorld** cobre controle multimodal de aplicativos reais de desktop e fluxos entre aplicativos.
- **$\tau$-bench** combina agente, usuário simulado, APIs e regras de domínio; o estado final do banco de dados é comparado a um estado-meta anotado.
- **SWE-bench e ambientes relacionados** exigem alterações em repositórios, execução de testes e verificação de patches.
- **Ambientes de busca e computação** expõem busca sequencial, Python ou chamadas de calculadora com verificação do resultado.

Uma pontuação de benchmark combina pelo menos qualidade do modelo-base, formato da observação, controlador e memória, parâmetros de decodificação, orçamento de ações, estabilidade do ambiente, comportamento do verificador e estratégia de novas tentativas.

Assim, “o agente melhorou num benchmark” não demonstra, por si só, que RL melhorou a política. Ablações devem comparar com SFT, prompting, Best-of-N, novas tentativas e mudanças de infraestrutura.

Uma hierarquia útil de avaliação separa:

- ambientes de treinamento;
- tarefas retidas em ambientes conhecidos;
- novos estados iniciais;
- novas ferramentas e esquemas;
- novas famílias de ambientes.

Quanto mais distante a avaliação fica do treinamento, mais transferência ela testa e mais difícil se torna atribuir erros.

---

### Etapa 11.5.4 — Prática: um agente com ferramenta da chave e da porta

O estado oculto do ambiente contém a cor da porta-alvo, se o cômodo foi inspecionado, a chave carregada, se a porta foi aberta e o orçamento restante da tarefa. A pista da cor só aparece depois de `inspect`; a política recorrente precisa mantê-la internamente nos turnos seguintes. As macroações disponíveis são:

```text
inspect
pickup_red
pickup_blue
open_red
open_blue
finish
```

O controlador usa uma **máscara de admissibilidade de ações por fase do estado** — por exemplo, não oferece `open_*` antes de pegar uma chave —, mas não revela a cor oculta. Um comando pode ser sintaticamente válido e indisponível na fase atual. A máscara remove ações sem sentido sem resolver a escolha semântica para a política.

A prática demonstra o ciclo completo:

1. `reset`, `step`, término da tarefa e truncamento do coletor;
2. rastros de ações/observações, versões da política e log-probabilidades de comportamento;
3. recompensa esparsa de resultado e shaping baseado em potencial;
4. política ator–crítico recorrente em PyTorch;
5. coleta on-policy de rollouts e atualizações baseadas em retorno;
6. avaliação gulosa separada em tarefas vermelhas e azuis;
7. verificação de que o termo potencial densifica o feedback e se telescopa num termo de fronteira.

O perfil de teste funciona em CPU. Os números pertencem ao ambiente sintético fixo do curso e não se transferem para LLMs reais. O perfil completo aumenta o número de execuções independentes. Um ramo opcional Qwen3-0.6B com `GRPOTrainer(environment_factory=...)` é fornecido como modelo de engenharia, vem desabilitado por padrão e não fundamenta alegações de qualidade.

O propósito não é chamar um pequeno agente recorrente de “LLM realista”. A parte realista é o **contrato**: observabilidade parcial, ações em vários turnos, estado do ambiente, proveniência de tokens, motivos de parada, versões da política e verificação reproduzível do resultado.

O verificador pode conhecer a cor verdadeira da porta e inspecionar o estado do mundo. Isso não dá à política atuante as mesmas informações. Somente observações e sinais declarados devem chegar a ela. Em particular, uma máscara dependente da cor oculta revelaria parte da solução, diferentemente de uma máscara baseada numa fase de tarefa conhecida publicamente. Projeto de recompensa e restauração de ramos exigem essa verificação da fronteira informacional.

---

### Etapa 11.5.5 — Protocolo final de experimento com agentes

Antes de executar RL com vários turnos, congele seis camadas.

**1. Tarefa e ambiente**

- distribuição dos estados iniciais;
- observações e variáveis ocultas;
- ações disponíveis;
- reset, versões e sementes;
- condições de sucesso e falha.

**2. Política de comportamento**

- modelo, tokenizador e template;
- ferramentas e serialização;
- decodificação;
- versão dos pesos em cada turno;
- controlador e memória.

**3. Registro de rollout**

- tokens, máscara e log-probabilidades;
- ações e observações;
- versões do ambiente;
- causas de parada;
- tempo, custo e erros.

**4. Recompensa e crédito**

- verificação final do estado do mundo;
- crédito parcial;
- shaping baseado em potencial;
- crítico ou PRM;
- tratamento de truncamento e falha de infraestrutura.

**5. Atualização**

- unidade de agrupamento;
- redução por token, turno ou trajetória;
- razões de probabilidade e clipping;
- reutilização dos dados;
- idade máxima da política de comportamento.

**6. Avaliação**

- sucesso e confiabilidade em tentativas repetidas;
- turnos e chamadas de ferramentas;
- custo e latência;
- falhas de infraestrutura;
- transferência para estados e ambientes retidos;
- auditoria de segurança e efeitos colaterais imprevistos.

A ideia central do módulo está completa:

> **RL agentivo não começa com um novo otimizador. Começa definindo onde termina a política, onde começa o ambiente e quais dados conectam uma ação a uma mudança no mundo.**

O Módulo 12 leva esse contrato a um pipeline distribuído: geração e treinamento passam a processos separados, introduzindo atrasos, versões de pesos, filas, controles de atualidade e custos de sistema.

---

## Fontes e status do recorte

As fontes primárias abaixo dão suporte às principais afirmações externas. Convenções de fórmulas e escopo da prática sintética são indicados nas etapas pertinentes; os materiais executáveis estão disponíveis pelos links de prática.

- [Kaelbling, Littman e Cassandra — *Planning and Acting in Partially Observable Stochastic Domains*](https://www.sciencedirect.com/science/article/pii/S000437029800023X) distingue estado oculto, observação e estado de crença; não transforma automaticamente a transcrição de um LLM num estado de crença exato.
- [Ng, Harada e Russell — *Policy Invariance Under Reward Transformations*](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf) apresenta o resultado de shaping baseado em potencial e suas condições; bônus arbitrários de progresso não herdam a garantia.
- [Grześ — *Reward Shaping in Episodic Reinforcement Learning*](https://www.ifaamas.org/Proceedings/aamas2017/pdfs/p565.pdf) examina potenciais terminais e o termo de fronteira em episódios finitos.
- [Spinning Up — *Introduction to Policy Optimization*](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) desenvolve gradientes de log de trajetória e hipóteses da subtração de linha de base.
- [ReAct](https://arxiv.org/abs/2210.03629), [Search-R1](https://arxiv.org/abs/2503.09516) e [ReTool](https://arxiv.org/abs/2504.11536) conectam a interface raciocínio–ação–observação ao treinamento com vários turnos, busca ou execução. Seus resultados empíricos continuam específicos dos ambientes e orçamentos relatados.
- [Agentic Reinforced Policy Optimization](https://arxiv.org/abs/2507.19849), [AT$^2$PO](https://arxiv.org/abs/2601.04767), [TRACE](https://arxiv.org/abs/2607.13988) e [ToolVerse](https://arxiv.org/abs/2607.15660) implementam formas diferentes de ramificação e atribuição por turno. Vocabulário compartilhado não implica definições idênticas de turno ou estimador idêntico.
- [Agent Lightning](https://arxiv.org/abs/2508.03680) e [Agentic-DPO](https://arxiv.org/abs/2607.10601) desacoplam, respectivamente, execução e treinamento e convertem estados de especialista em preferências de ação offline; nenhum elimina requisitos de correção do rastro ou cobertura.
- [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer), [OpenEnv](https://huggingface.co/docs/trl/openenv) e [Harbor](https://huggingface.co/docs/trl/harbor) documentam um contrato de engenharia datado para treinamento em ambiente com estado. Fixe a versão realmente instalada antes da execução.
- [WebArena](https://arxiv.org/abs/2307.13854), [OSWorld](https://arxiv.org/abs/2404.07972), [$\tau$-bench](https://arxiv.org/abs/2406.12045) e [SWE-bench](https://arxiv.org/abs/2310.06770) representam classes diferentes de ambiente. Uma pontuação final mistura modelo, controlador, orçamento, infraestrutura e verificador.

A pesquisa de métodos e software mantém recorte factual de **6 de agosto de 2026**. A revisão explicativa de **27 de outubro de 2026** esclarece mecanismos existentes sem atualizar a pesquisa inteira. Resultados de prática continuam sendo experimentos sintéticos do curso, não benchmarks externos.
