# Módulo 12. Infraestrutura de RL para LLMs: memória, rollouts e assincronia

> **Versão do material:** 2026.24  
> **Revisão do texto explicativo:** 2026-10-27  
> **Recorte factual:** 2026-08-06  
> **Idioma:** PT-BR  
> **Prática principal:** perfil A — navegador e CPU; perfil B — Colab T4 gratuito; perfil C — execução opcional com várias GPUs  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 10–12 horas, sem execução opcional do modelo

Os Módulos 8–11 desenvolveram objetivos, rollouts de grupo, recompensas verificáveis e trajetórias longas de agentes. O último tema é tratado diretamente em *RL para LLM*, Módulo 11, “RL para agentes LLM: ferramentas, ambientes e trajetórias longas” ([M11](/courses/rl-for-llm/module-11/)). A pergunta de engenharia agora é inevitável: **como transformar essas fórmulas num sistema que coleta dados, atualiza um modelo e preserva o significado da política de comportamento enquanto as informações passam entre programas?**

Acompanhe um rollout pela máquina. Ele começa como registro do escalonador, vira uma solicitação de inferência, acumula tokens e estado do cache KV, passa por um verificador, espera numa fila, entra num lote de treinamento, contribui para um gradiente e, por fim, precisa ser atribuível a uma versão publicada dos pesos. Perder uma máscara, versão da política, log-probabilidade real de comportamento ou proveniência da recompensa em qualquer fronteira altera o objeto estatístico, não apenas a qualidade do software.

O mesmo objetivo GRPO pode rodar como script sequencial numa GPU, pipeline com grupos separados de rollout e treinamento ou fila totalmente assíncrona. A mecânica algorítmica está desenvolvida em *RL para LLM*, Módulo 9, “RLVR e GRPO: recompensas verificáveis, estimativas relativas ao grupo e estabilidade” ([M9](/courses/rl-for-llm/module-09/)). Este módulo estuda a camada de sistemas: execuções diferentes criam picos de memória, distribuições de atraso e riscos de dados desatualizados ou atribuídos incorretamente diferentes.

A tarefa prática deste módulo é:

> **Projetar e medir um ciclo de RL em que geração, treinamento, sincronização de pesos, registro de rollouts e recuperação de falhas formem um único sistema auditável, com memória, vazão e desatualização controladas.**

Ao final do módulo, você será capaz de:

1. representar um ciclo de RL como fluxo de dados entre política, motor de rollout, verificador, treinador e armazenamento;
2. distinguir posicionamento colocalizado e desagregado;
3. separar sincronia algorítmica de posicionamento físico dos processos;
4. definir um contrato mínimo de rollout com versão da política de comportamento;
5. contabilizar parâmetros, gradientes e estado do Adam sem presumir uma contagem universal de bytes por parâmetro;
6. explicar o que Fully Sharded Data Parallel (FSDP) e Zero Redundancy Optimizer (ZeRO) particionam e quais picos permanecem;
7. estimar memória do cache chave–valor (KV) a partir da arquitetura e dos tokens retidos;
8. distinguir memória de treinamento, memória de geração e pico temporal da colocação conjunta;
9. calcular tempo sequencial e com sobreposição do pipeline;
10. medir perda de utilização por comprimento variável de conclusão e atrasos de trabalhadores;
11. declarar uma condição de primeira ordem para estabilidade da fila e introduzir contrapressão;
12. distinguir atraso de política de incompatibilidade treino–inferência;
13. calcular razões de probabilidade, estatísticas de clipping e tamanho efetivo da amostra (ESS);
14. escolher entre recalcular log-probabilidades, corrigir por importância e rejeitar dados desatualizados;
15. projetar sincronização atômica de pesos completos ou adaptadores;
16. definir um checkpoint completo de execução de RL e testar recuperação antes de uma falha;
17. rastrear um prompt por rollout, versão de pesos, recompensa, lote e passo do otimizador;
18. comparar TRL, verl, OpenRLHF, NeMo RL, PRIME-RL, SkyRL e AReaL por eixos arquiteturais, não por uma única classificação;
19. criar perfil de um pipeline sintético de RL em CPU e, opcionalmente, de um modelo aberto pequeno num Colab T4.

> **Roteiro de prática.** [Exercícios](/courses/rl-for-llm/module-12/exercises/), [questões de avaliação](/courses/rl-for-llm/module-12/tests/) e [prática executável](/courses/rl-for-llm/module-12/notebooks/) têm páginas separadas. A aula desenvolve as definições, exemplos e raciocínio necessários.

## Aula 12.1. O ciclo de RL como fluxo de dados

### Etapa 12.1.1 — Por que uma chamada `trainer.generate()` não basta

Comece pelo ciclo físico, não pelo nome de um framework. Uma atualização de RL on-line precisa:

1. selecionar um prompt ou estado do ambiente;
2. obter um ou mais rollouts da política de comportamento;
3. calcular recompensas e estado operacional;
4. recuperar máscaras e log-probabilidades;
5. montar um lote de treinamento;
6. calcular perda e gradientes;
7. atualizar os parâmetros;
8. disponibilizar a nova versão da política aos coletores de dados.

Um script pequeno pode desempenhar todos os papéis num único processo. Em escala, os papéis viram programas ou grupos de workers separados:

- um **escalonador de prompts** seleciona tarefas;
- um **motor de rollout** decodifica com eficiência;
- um **ambiente ou verificador** calcula resultados;
- um **treinador** executa passes forward e backward;
- um **serviço de sincronização** publica uma nova versão dos pesos;
- **armazenamento e telemetria** preservam experiências, métricas e checkpoints.

Essa decomposição não é um teorema. Ela aparece porque geração e treinamento têm perfis computacionais diferentes.

- Decodificação executa muitas etapas sequenciais curtas, enquanto a memória do cache KV acompanha a quantidade e o comprimento das sequências ativas.
- Treinamento se beneficia de lotes densos, ativações salvas, computação backward e coletivas de gradientes.

Um motor de inferência como vLLM ou SGLang e um treinador baseado em FSDP, DeepSpeed ou Megatron podem servir à mesma política e resolver problemas de sistema diferentes.

> **Limite.** Uma biblioteca de treinamento pode gerar texto e um motor de inferência pode executar uma passagem forward. Separar funções é escolha de engenharia, não resultado de impossibilidade. Um script sequencial numa GPU costuma ser o melhor controle por ter menos componentes móveis.

---

### Etapa 12.1.2 — O contrato entre funções importa mais que o formato da fila

Passar somente uma string de resposta entre dois processos é insuficiente para uma atualização correta da política. Um registro mínimo de rollout precisa responder pelo menos:

| Campo | Por que é necessário |
|---|---|
| `sample_id`, `prompt_id` | conectar prompt, grupo de respostas e diagnóstico posterior |
| identificadores de tokens | reconstruir as ações exatas da política |
| máscara de tokens da política | evitar treinamento em texto do ambiente ou template |
| log-probabilidades de comportamento | calcular razões de probabilidade ou testar concordância entre pilhas |
| `policy_version` | medir atraso de política |
| parâmetros de decodificação | reconstruir a distribuição real de comportamento |
| componentes da recompensa | separar resultado da tarefa de formato e custo |
| motivo de parada | distinguir token de fim de sequência (EOS), limites, falha da tarefa e falha de infraestrutura |
| versão do verificador | evitar misturar silenciosamente especificações de recompensa |
| timestamps | medir filas, rollout, verificação e treinamento |

Um registro pode ter esta forma:

```json
{
  "sample_id": "run42-p008-g03",
  "policy_version": 127,
  "prompt_tokens": [101, 42, 17],
  "response_tokens": [314, 159, 2],
  "policy_mask": [0, 0, 0, 1, 1, 1],
  "behavior_logprobs": [-0.31, -1.07, -0.22],
  "decoding": {"temperature": 0.8, "top_p": 1.0},
  "reward": {"correctness": 1.0, "format": 0.0},
  "stop_reason": "eos",
  "verifier_version": "arith-v4"
}
```

O contêiner físico não precisa ser JSON. Apache Arrow, Parquet, uma fila de mensagens ou objeto na memória podem funcionar. O importante é preservar a semântica.

Considere o registro marcado com versão 127. O treinador pode avançar enquanto ele espera na fila, mas o campo de versão não deve avançar junto com o treinador. Ele descreve uma escolha que já aconteceu. Tokens armazenados e probabilidades de comportamento preservam as condições dessa escolha; um modelo posterior pode pontuar as mesmas ações sem se tornar sua fonte original.

Para um agente com vários turnos, mantenha a entrada realmente fornecida a cada chamada ou informação suficiente para reconstruí-la. Uma transcrição final pode não bastar depois de um controlador encurtar o histórico ou inserir um resumo. Da mesma forma, a máscara da política exclui observações como alvos de predição de ações; não impede o modelo de lê-las e aprender a usá-las nas decisões posteriores.

O Módulo 11 introduziu proveniência de tokens numa trajetória com vários turnos. O requisito de sistemas é mais forte: **a proveniência precisa sobreviver à serialização, ao enfileiramento e à reinicialização do processo**. Se um registro não distingue tokens da política de observações do ambiente depois de recarregado, nenhum treinador consegue recuperar uma perda honesta.

---

### Etapa 12.1.3 — Posicionamento e sincronia são eixos independentes

A infraestrutura fica mais fácil de entender quando separam-se dois eixos frequentemente confundidos.

**Eixo 1 — posicionamento computacional.**

- **Colocação conjunta:** rollout e treinamento compartilham as mesmas unidades de processamento gráfico (GPUs). Na configuração considerada aqui, alternam fases, transferindo memória e computação de uma função para outra. Isso pode reduzir o número mínimo de dispositivos e simplificar a publicação de pesos, ao custo de alternar funções.
- **Desagregação:** motores de rollout e treinadores ocupam GPUs ou nós diferentes. O trabalho pode se sobrepor e os grupos escalar independentemente, mas o projeto acrescenta rede, transferência de pesos, filas e desatualização.

**Eixo 2 — ordem dos dados e atualizações.**

- **Modo síncrono:** o treinador espera um lote de rollouts definido, atualiza e inicia o próximo ciclo lógico.
- **Modo assíncrono:** coletores continuam produzindo enquanto o treinador atualiza; registros chegam de várias versões da política.

Os eixos são independentes. Alternar fases é uma forma comum de executar colocação conjunta, não uma lei de hardware que proíba trabalho concorrente. Configurações adequadas podem compartilhar um dispositivo simultaneamente, mas duas funções exigentes ainda competem por memória, largura de banda e computação. A configuração baseada em fases usada aqui deixa explícita a transferência de recursos; outros cronogramas precisam de medições próprias.

- Colocação conjunta costuma ser sequencial, mas preparação e buffering em CPU podem se sobrepor.
- Grupos desagregados podem continuar estritamente síncronos: o grupo de rollout cria um lote e depois espera treinamento e sincronização.
- Grupos desagregados também podem ser totalmente assíncronos, com fila limitada por idade.

Esse mapa evita a conclusão falsa de que “um servidor vLLM separado torna automaticamente o algoritmo assíncrono”. Um servidor fisicamente separado ainda pode participar de um protocolo rígido de barreira.

Para o primeiro experimento reproduzível, comece na configuração mais simples: um processo, um lote, uma versão da política. Cada complicação posterior deve ser justificada por um gargalo medido.

---

### Etapa 12.1.4 — A política de comportamento precisa de uma versão atômica de rollout

Suponha que o motor de rollout use a versão $v$ dos pesos, enquanto o treinador já chegou à versão $u$. Escreva a política real de comportamento como $\mu_v(y\mid x)$ e a política treinável atual como $\pi_u(y\mid x)$. Numa execução síncrona, $u=v$ quando começa a coleta, embora PPO possa atualizar a política atual em relação a uma política antiga congelada por várias épocas. Numa execução assíncrona, a diferença $L=u-v$ é o **atraso da política**.

Uma versão deve se referir a uma distribuição concreta de probabilidade, não apenas a um nome de arquivo. Há três regimes seguros:

1. **Uma versão por resposta completa.** Solicitações em andamento terminam com os pesos antigos e o motor troca atomicamente antes de aceitar novas solicitações.
2. **Uma versão por turno do agente.** Pode ser válido em episódios longos se o registro guardar a versão e as log-probabilidades de comportamento de cada ação.
3. **Registro da política exata de comportamento.** Se os pesos mudarem no meio de uma resposta completa, são necessárias versões e probabilidades por token, além de ordem de atualização inequívoca; a análise fica substancialmente mais difícil.

O primeiro regime costuma ser mais simples para respostas únicas. Agentes com vários turnos podem precisar do segundo.

> **Invariante:** um rollout não pode ser rotulado com uma versão se suas ações foram de fato amostradas de várias versões.

Atomicidade e atualidade são propriedades distintas. A atomicidade identifica o estado coerente do modelo usado numa decisão; a atualidade descreve quanto o treinamento avançou desde aquela decisão. Uma resposta antiga com proveniência exata continua sendo um objeto estatístico inteligível. Uma mistura de versões não registrada pode ser ambígua mesmo se a resposta acabou de terminar.

Atomicidade também inclui a decodificação. Temperatura, top-p, tokens proibidos e tratamento de EOS fazem parte da política de comportamento. Pesos idênticos com regras de decodificação diferentes definem distribuições diferentes.

---

### Etapa 12.1.5 — Meça uma linha de base sequencial antes de criar um sistema distribuído

Antes de escolher Ray, Kubernetes ou motor multiprocesso, meça um ciclo de controle sequencial. Para cada lote, registre:

- tempo de preparação do prompt;
- tempo de prefill;
- tempo de decodificação;
- tempo do verificador;
- recálculo de log-probabilidades;
- tempo de forward e backward;
- tempo do passo do otimizador;
- tempo de sincronização de pesos;
- contagens de tokens de entrada e saída;
- memória de pico.

O ciclo sequencial é

$$T_{\mathrm{seq}}=T_{\mathrm{rollout}}+T_{\mathrm{recompensa}}+T_{\mathrm{logp}}+T_{\mathrm{treino}}+T_{\mathrm{sincronização}}.$$

Isso é contabilização, não um modelo de desempenho de cluster. Responde à primeira pergunta: **qual etapa realmente domina esta configuração?**

“Geração é sempre o gargalo” é afirmação forte demais. Muitas vezes é verdade para rastros longos de raciocínio e poucas épocas de treinamento, mas pode falhar com saídas curtas, muitas épocas, crítico pesado, verificação lenta ou transferência de pesos cara.

A rota sintética central de CPU primeiro constrói esse perfil. Um ramo opcional separado pretende medir geração e uma passagem forward com teacher forcing num pequeno modelo aberto. Sua finalidade é estabelecer cronômetros e unidades significativas, não avaliar um cluster grande.

---

## Aula 12.2. Memória e vazão

### Etapa 12.2.1 — “Dezesseis bytes por parâmetro” é um perfil, não uma lei

Uma estimativa comum diz que o treinamento Adam em precisão mista precisa de cerca de 16 bytes por parâmetro. É útil como um cenário e perigosa como constante universal.

A memória do estado lógico do modelo é a soma das representações realmente armazenadas:

$$B_{\mathrm{estado}}=N(b_{\mathrm{parâmetro}}+b_{\mathrm{gradiente}}+b_{m_1}+b_{m_2}+b_{\mathrm{mestre}}),$$

onde $N$ é a quantidade de parâmetros e cada $b_*$ representa bytes por parâmetro do objeto correspondente.

Um perfil comum é:

| Componente | Tipo | Bytes por parâmetro |
|---|---:|---:|
| parâmetros de trabalho | bfloat16 | 2 |
| gradientes | bfloat16 | 2 |
| primeiro momento Adam | float32 | 4 |
| segundo momento Adam | float32 | 4 |
| cópia-mestre separada | float32 | 0 ou 4 |
| **Total** |  | **12 ou 16** |

A faixa existe porque as implementações diferem:

- algumas mantêm uma cópia-mestre float32 separada; outras tratam outro fragmento de alta precisão como estado canônico;
- gradientes podem ser bfloat16 ou float32;
- estados do otimizador podem ser quantizados, descarregados ou substituídos por outro otimizador;
- treinamento de adaptadores armazena estado do otimizador apenas para um subconjunto treinável pequeno.

O estado do modelo não é toda a memória do dispositivo. Ativações, buffers coletivos, logits, máscaras, cache KV, fragmentação do alocador e memória do ambiente também contam. Bytes por parâmetro são a primeira linha de um orçamento, não a resposta a “isso vai caber?”.

---

### Etapa 12.2.2 — Replicação, FSDP e ZeRO

Com Distributed Data Parallel (DDP), cada processo mantém uma réplica completa do modelo e dos estados do otimizador. Cada processo recebe exemplos diferentes e os gradientes são reduzidos entre réplicas.

Fully Sharded Data Parallel (FSDP) e Zero Redundancy Optimizer (ZeRO) reduzem a replicação dos estados do modelo. Nas formas mais completas, parâmetros, gradientes e estados do otimizador são particionados entre $D$ participantes de paralelismo de dados.

Uma estimativa de primeira ordem para a memória persistente é

$$B_{\mathrm{rank}}\approx\frac{B_{\mathrm{estado}}}{D}.$$

O sinal aproximado é essencial. Durante forward e backward, módulos podem ser reunidos temporariamente, buffers de comunicação são alocados e objetos grandes podem não se alinhar perfeitamente aos limites dos fragmentos. A memória de pico depende de limites dos fragmentos e do wrapping, maior módulo materializado, prefetch, checkpointing de ativações, micro-lotes concorrentes, cálculo de logits e backend de comunicação.

Assim, $B_{\mathrm{estado}}/D$ é uma verificação de ordem de grandeza, não substituto de um rastreamento de memória.

Acompanhe uma camada num cronograma totalmente fragmentado. Entre computações, cada rank possui um fragmento. Antes do uso da camada, os fragmentos necessários são reunidos para que cada rank compute seu próprio micro-lote. Os parâmetros materializados podem então ser liberados e, quando necessário, reunidos novamente para o backward. Gradientes são reduzidos e particionados, permitindo que cada rank atualize seu fragmento do otimizador.

A economia vem de não manter todas as cópias completas residentes o tempo todo. O preço é comunicação e materialização temporária. Prefetch pode esconder alguma comunicação atrás da computação, mas aumentar a quantidade de objetos simultaneamente vivos.

**Extensão:** DDP geral, FSDP/ZeRO, paralelismo de tensores e paralelismo de pipeline são desenvolvidos em *LLMs modernos*, Módulo 9, “Pré-treinamento: dados, leis de escala e otimizadores”. A preocupação adicional aqui é o motor de rollout e a movimentação de uma política entre layouts de treinamento e geração.

---

### Etapa 12.2.3 — Memória do motor: pesos e cache KV

Um motor de rollout normalmente não armazena gradientes nem estados do otimizador. Seus maiores componentes são:

1. pesos do modelo;
2. cache KV das sequências ativas;
3. espaços de trabalho e grafos temporários;
4. às vezes, várias versões de adaptadores ou pesos.

Para um transformer com $L$ camadas, $H_{kv}$ cabeças chave–valor, dimensão de cabeça $d_h$ e $N_{\mathrm{tok}}$ tokens retidos,

$$B_{\mathrm{KV}}=2LH_{kv}d_hN_{\mathrm{tok}}b,$$

onde o fator dois conta chaves e valores e $b$ é o número de bytes por elemento.

Considere $L=32$, $H_{kv}=8$, $d_h=128$ e $b=2$. Um token retido precisa

$$2\cdot32\cdot8\cdot128\cdot2=131072\ \text{bytes}=128\ \text{KiB}.$$

Sessenta e quatro sequências de 4096 tokens contêm 262144 tokens retidos e exigem exatamente 32 GiB de conteúdo útil de KV nesta arquitetura simplificada.

O exemplo conta uma cópia separada de K/V para cada token de cada sequência, sem fragmentação do cache ou sobrecarga de gerenciamento de blocos. Prefixos físicos compartilhados mudam essa contabilidade: conte o que realmente fica retido, em vez de cobrar o mesmo prefixo compartilhado uma vez por solicitação lógica. O conteúdo de cada representação K/V retida continua linear.

O tamanho do grupo GRPO especifica quantas respostas a comparação estatística precisa. O escalonador decide quantas executam simultaneamente. Lançar o grupo inteiro de uma vez aumenta a demanda de cache ativo; coletá-lo em várias ondas limita o pico, mas atrasa a conclusão do grupo. Respostas mais longas também ocupam páginas por mais tempo. Memória, tamanho do grupo e latência interagem, mas o tamanho do grupo sozinho não determina o pico.

PagedAttention reduz fragmentação no vLLM; RadixAttention no SGLang pode reutilizar prefixos comuns. Nenhum elimina o conteúdo linear das chaves e valores retidos.

---

### Etapa 12.2.4 — Colocação conjunta exige um registro de memória variável no tempo

Com desagregação, treinador e motor de rollout ocupam GPUs diferentes. A memória deles contribui para o total do cluster, mas não para o pico de um dispositivo.

Com colocação conjunta, o mesmo grupo de GPUs alterna funções. Somar simplesmente os máximos das duas fases é pessimista demais, pois alguns objetos podem dormir, ser descarregados ou liberados entre as fases. O objeto correto é uma linha do tempo.

Uma sequência típica:

1. **Rollout:** pesos no formato do motor e cache KV grande estão ativos; o estado do otimizador pode estar fragmentado, descarregado ou suspenso.
2. **Transição:** o cache KV é liberado ou reduzido e o estado do treinador fica ativo.
3. **Treinamento:** parâmetros, gradientes, estado do otimizador e ativações estão ativos; a maior parte do espaço de trabalho do motor é liberada.
4. **Sincronização:** a nova versão de pesos é transformada ou carregada na representação do motor.

O pico é

$$B_{\mathrm{pico}}=\max_t B(t),$$

incluindo buffers de transição.

A própria transferência pode determinar o pico. Uma representação antiga dos pesos ainda pode estar residente enquanto uma nova é carregada, com buffers de transferência ao lado das duas. Nem a soma dos picos de fase medidos separadamente nem o máximo deles sem considerar a transição substituem a linha do tempo real. O tempo de vida de um objeto importa tanto quanto seu tamanho.

LoRA altera duas partes do registro:

- gradientes e estados do otimizador existem apenas para adaptadores;
- os pesos-base continuam necessários em todo passe forward, e o motor de rollout precisa receber uma versão coerente do adaptador ou uma representação mesclada.

LoRA pode tornar prática a colocação conjunta, mas não faz desaparecer a memória do rollout. O caminho exato de atualização do adaptador continua sendo um recurso versionado da biblioteca.

---

### Etapa 12.2.5 — Vazão exige tokens e eventos, não uma contagem única de exemplos

“Exemplos por segundo” é uma comparação ruim quando prompts e conclusões têm comprimentos diferentes. Um relatório mínimo separa:

- tokens de entrada por segundo;
- tokens de saída por segundo;
- rollouts concluídos por segundo;
- resultados verificados por segundo;
- tokens de treinamento por segundo;
- passos do otimizador por hora;
- custo por atualização informativa.

Para rollout, separe prefill do tempo entre tokens na decodificação. Para treinamento, registre tanto **tokens ativos da política**, que carregam a perda, quanto o contexto realmente processado. Um relatório longo de ferramenta não é conjunto de ações da política, mas lê-lo ainda custa computação e memória. Um contador caracteriza a densidade do sinal de aprendizado; o outro ajuda a explicar o custo físico do passe.

Uma vazão genérica é

$$\text{vazão}=\frac{\text{trabalho útil}}{\text{tempo da etapa}}.$$

Mas trabalho útil depende da pergunta. Se 90% dos grupos têm recompensa igual, alta vazão de tokens de saída não implica alta vazão de sinal de aprendizado. Um painel de sistemas pode incluir

$$\text{grupos informativos/s}=\text{grupos/s}\times(1-\text{fração de grupos degenerados}).$$

Isso não é métrica de qualidade da tarefa. Explica por que hardware caro pode produzir muitos tokens, mas poucas vantagens relativas diferentes de zero.

---

## Aula 12.3. Pipelines, filas e atrasos

### Etapa 12.3.1 — Ciclo sequencial e pipeline sobreposto

Seja um lote lógico com duas etapas principais:

- rollout mais recompensa levam $G$ segundos;
- treinamento mais sincronização levam $T$ segundos.

O tempo de ciclo sequencial é

$$C_{\mathrm{seq}}=G+T.$$

Se as etapas ocupam recursos independentes e se sobrepõem, o período em regime estável depois de preencher o pipeline de duas etapas é

$$C_{\mathrm{pipeline}}=\max(G,T).$$

Para $n$ lotes, o tempo total ideal é

$$T_n=G+T+(n-1)\max(G,T).$$

O primeiro lote ainda percorre as duas etapas; a vazão só melhora num fluxo contínuo.

RL acrescenta uma dependência que um pipeline genérico de duas etapas pode esconder. Enquanto o treinador atualiza usando o primeiro lote, os novos pesos ainda não existem. Qual política gera o segundo lote nesse intervalo? Se cada resposta do segundo lote tiver de vir da política recém-atualizada, a geração precisa esperar. A sobreposição normalmente requer permissão para coletar sob uma versão anterior e uma regra explícita para usar esses dados depois.

A fórmula do período descreve um cronograma viável de recursos, não prova que ele preserve um protocolo de RL estritamente síncrono. O benefício vem junto de uma decisão de versionamento: algum trabalho futuro começa antes da publicação dos novos pesos. Idade do rollout, razões de probabilidade e limites de fila tornam essa decisão inspecionável. Aqui $G$ denota tempo de geração; na etapa seguinte a letra será reutilizada para tamanho do grupo.

O speedup de duas etapas se aproxima de dois apenas quando $G\approx T$. Se rollout leva 90 segundos e treinamento 10, o período cai de 100 para 90 segundos, apenas $1{,}11\times$. O treinador rápido passa a maior parte do tempo esperando dados.

O tamanho dos grupos deve, portanto, acompanhar taxas de etapa medidas, em vez de dividir igualmente as GPUs. Acrescente recursos à etapa que limita o período até aparecer outro gargalo — rede, verificador ou memória.

---

### Etapa 12.3.2 — O tempo médio esconde caudas lentas

Um método de grupo frequentemente espera $G$ respostas de um prompt. Com rollout paralelo, o tempo do grupo é o máximo:

$$T_{\mathrm{grupo}}=\max_{1\le i\le G}T_i.$$

Considere uma configuração estática com um worker igualmente capaz por rollout. Todos começam juntos e um worker concluído não recebe nova tarefa antes da barreira comum. Suponha que os oito rollouts levem $[4,4,5,5,5,6,6,20]$ segundos.

O modelo contabiliza 55 segundos-worker de trabalho, ou 55 segundos-GPU quando cada worker ocupa uma GPU. Oito workers permanecem reservados por 20 segundos; a utilização de tempo útil em relação a esse retângulo é

$$U=\frac{\sum_iT_i}{G\max_iT_i}=\frac{55}{160}\approx0{,}344.$$

Neste cronograma estático, uma conclusão longa deixa ociosa a maior parte dos recursos reservados. O cálculo não é conversão universal de latência de solicitação em segundos-GPU: um motor de batching compartilha o dispositivo entre sequências e pode substituir imediatamente trabalho concluído. A etapa seguinte muda exatamente essa hipótese de escalonamento.

Caudas longas vêm de comprimento da resposta, chamadas de ferramenta, tempos esgotados do ambiente, tamanho do prompt, novas tentativas e roteamento desigual. Soluções incluem agrupamento sensível a custo, batching contínuo, limites explícitos de turno/tempo, transmissão de rollouts concluídos e separação entre novas tentativas de infraestrutura e ações da política.

Truncar a cauda economiza tempo de parede, mas altera os dados. Se tarefas difíceis forem sistematicamente mais longas, removê-las sem critério enviesará o treinamento para casos fáceis. Regras de tempo esgotado e taxas de truncamento pertencem ao relatório do experimento.

Transmitir respostas concluídas não elimina o grupo estatístico. O treinador pode evitar esperar cada prompt num lote global e ainda respeitar a regra declarada de coleta das respostas usadas nas vantagens daquele prompt. Substituir um grupo planejado pelas respostas que terminaram primeiro é uma decisão de amostragem, não apenas transporte mais rápido. Identidade do grupo e motivos de membros ausentes precisam sobreviver à mudança de escalonamento.

---


### Etapa 12.3.3 — Batching contínuo e reutilização de prefixos

Um motor de inferência é valioso não apenas porque “consegue gerar”, mas porque escalona muitas solicitações com comprimentos diferentes.

**Batching contínuo** insere uma solicitação nova quando outra termina, em vez de esperar uma barreira de lote estático. Isso importa em RL porque os comprimentos das respostas têm caudas amplas.

PagedAttention gerencia o cache KV em blocos e reduz fragmentação. SGLang usa RadixAttention para reutilizar prefixos comuns. Em GRPO, várias respostas compartilham o mesmo prompt; portanto, a parte do prompt frequentemente pode ser computada uma vez ou compartilhada com eficiência.

A reutilização de prefixos tem limites exatos:

- tokens reais e parâmetros do modelo precisam coincidir;
- template de chat, prompt de sistema ou versão de política alterados invalidam o cache antigo;
- estado KV calculado sob pesos antigos não é o estado KV da política nova;
- num ambiente com vários turnos, as trajetórias deixam de compartilhar prefixo assim que suas observações divergem.

A publicação de pesos pode invalidar, portanto, o estado de cache aquecido. Sincronização frequente pode custar mais do que os bytes transferidos porque também destrói estado de decodificação reutilizável.

---

### Etapa 12.3.4 — Estabilidade da fila e contrapressão

Seja $\lambda$ a taxa média de carga que chega e $\mu$ a capacidade de serviço disponível enquanto há fila. Não são apenas dois contadores observados: numa execução estável, o treinador pode ficar ocioso parte do tempo, então chegadas e partidas reais de longo prazo coincidem. Para uma fila simples ilimitada com chegadas aleatórias, a condição de carga que oferece folga de serviço é

$$\lambda<\mu.$$

Use as mesmas unidades de trabalho e uma mistura de cargas compatível em ambos os lados. Rollouts por segundo não podem ser comparados diretamente a tokens por segundo. Mesmo uma desigualdade de carga corretamente declarada não promete esperas curtas: rajadas e trabalhos caros raros podem criar caudas longas. Evitar crescimento ilimitado e entregar dados suficientemente atuais são requisitos distintos.

Se a carga oferecida irrestrita excede persistentemente a capacidade, o trabalho pendente se acumula. Com $\lambda>\mu$, crescem a demanda de memória ou disco e o tempo de espera; atualizações contínuas do treinador também podem aumentar atraso de versão e rejeições de dados desatualizados.

A fila não pode crescer sem limite. **Contrapressão** desacelera workers, emite menos prompts ou altera prioridades temporariamente quando um limite é atingido. Os limites podem ser expressos em quantidade de rollouts, tokens, idade máxima em segundos, atraso máximo da política, memória total ou combinação dessas medidas.

Contar só registros é perigoso: um episódio com vários turnos pode ser centenas de vezes maior que uma conclusão curta de aritmética. Limites por tokens ou custo acompanham melhor o tamanho físico da fila.

Idade em segundos, atraso de versão e mudança de distribuição da política não são intercambiáveis. Um registro pode esperar muito enquanto um treinador parado mantém igual a diferença de versões; várias atualizações rápidas podem alterar bastante as probabilidades. Idade descreve espera, versões descrevem histórico de atualizações e razões de probabilidade sondam a consequência estatística. Um limite num contador não substitui todas as outras verificações.

O regime oposto também importa. Se $\lambda\ll\mu$, o treinador passa fome. Acrescentar workers de rollout nem sempre é a resposta; o verificador, comprimento do prompt ou pouca reutilização de prefixos pode ser a restrição real. Rastros por etapa precisam mostrar a espera em cada fronteira.

O simulador determinístico de eventos do módulo torna a troca visível. O perfil de teste de 120 segundos usa a mesma semente, oito workers de rollout, lotes de treinamento de 4096 tokens e um treinador nas três configurações. **Não é benchmark de framework**; é um modelo testado do contrato da fila.

| Perfil | Tokens de treino/s | Atraso médio, versões | ESS normalizado médio | Rollouts rejeitados | Tempo sob contrapressão |
|---|---:|---:|---:|---:|---:|
| sequencial | 566,64 | 0,000 | 1,0000 | 0 | 0,0 s |
| assíncrono limitado, sincronização em cada atualização | 1442,38 | 1,803 | 0,9798 | 74 | 18,6 s |
| sobreposição maior, sincronização a cada três atualizações | 1800,82 | 3,550 | 0,8804 | 0 | 52,8 s |

Neste modelo específico, maior sobreposição eleva a vazão enquanto aumenta o atraso e concentra pesos sintéticos de importância. A tabela não define frequência de sincronização universalmente ótima; os coeficientes foram escolhidos para expor o mecanismo. A conclusão defensável é mais estreita: vazão e atualidade precisam ser medidas em conjunto.

O limite de admissão se aplica ao **trabalho novo**. Não cancela solicitações já em andamento; a profundidade observada da fila pode exceder brevemente o limite enquanto terminam. Uma implementação que não declare essa regra pode fazer uma oscilação transitória normal parecer contador quebrado.

---

### Etapa 12.3.5 — Faça o perfil da linha do tempo antes de interpretar utilização da GPU

Utilização média da GPU não identifica um gargalo. Noventa por cento pode representar decodificação útil, conversão de pesos ou coletiva bloqueada dentro de um kernel ativo.

Um protocolo mínimo de perfil:

1. atribua um `trace_id` ao prompt, rollout e lote de treinamento;
2. registre início e fim de cada etapa;
3. meça tokens, além de registros;
4. separe espera na fila de tempo de computação;
5. registre versões da política e do verificador;
6. meça depois do aquecimento;
7. reporte mediana e quantis de cauda, não apenas média;
8. altere um parâmetro por experimento.

Nomes úteis de etapas:

```text
queue_wait
prefill
decode
verifier
logprob_recompute
forward_backward
optimizer_step
weight_sync
checkpoint
```

O gargalo é identificado então pelo caminho crítico. Se rollout representa 70% do tempo sequencial, mas já fica escondido atrás do treinamento, decodificação mais rápida pode não alterar o período. Se sincronização está em cada caminho crítico, nem um motor ideal resolve a vazão.

A prática sintética central constrói uma linha do tempo que distingue trabalho total, tempo de caminho crítico, utilização dos grupos e vazão em regime estável.

---

## Aula 12.4. Desatualização, incompatibilidade e sincronização de pesos

### Etapa 12.4.1 — Três políticas e duas incompatibilidades diferentes

Discussões sobre infraestrutura se beneficiam de distinguir três políticas. No ciclo síncrono simples, a política antiga tanto gerava respostas quanto fornecia o ponto fixo de comparação durante uma atualização. Processos separados permitem que essas funções divirjam. Distinguimos, portanto, a fonte das ações, a âncora fixa da etapa de otimização e o modelo que está sendo alterado. São funções matemáticas separadas, não exigência de manter outro LLM completo residente.

1. A **política de comportamento** $\mu_v$ realmente amostrou os tokens no motor de rollout.
2. A **política antiga** $\pi_{\mathrm{antiga}}$ é o denominador congelado de um objetivo tipo PPO dentro de uma atualização.
3. A **política atual** $\pi_\theta$ recebe o gradiente.

Uma política de referência separada $\pi_{\mathrm{ref}}$ pode fornecer regularização pela divergência de Kullback–Leibler (KL). Ela não substitui a política de comportamento.

Agora separe dois modos de falha.

**Atraso de política.** Seja $u$ a versão atual publicada e treinável, e $v$ a versão que gerou o rollout. A amostra está desatualizada quando $v<u$.

**Incompatibilidade treino–inferência (TIM).** Motor e treinador declaram a mesma versão de pesos, mas calculam probabilidades diferentes por causa de kernels ou ordem de redução diferentes, precisão ou quantização, layout de paralelismo de tensores, diferenças de template/máscara/EOS ou transformações de logits na decodificação.

Eles exigem diagnósticos diferentes. Atraso mede-se por versão e idade. TIM testa-se com **atraso zero**: logo após a sincronização, pontue a mesma sequência no motor e no treinador e compare as log-probabilidades por token.

Uma razão muito distante de um não pode ser automaticamente atribuída à desatualização. Inversamente, concordância exata entre pilhas não remove atraso de versão.

---

### Etapa 12.4.2 — Razões de probabilidade e tamanho efetivo da amostra

Para ação $a$ no estado $s$, a razão de importância é

$$w=\frac{\pi_\theta(a\mid s)}{\mu_v(a\mid s)}=\exp[\log\pi_\theta(a\mid s)-\log\mu_v(a\mid s)].$$

A razão só está definida onde a política de comportamento atribui probabilidade positiva: $\mu_v(a\mid s)>0$. Afirmações completas de amostragem por importância exigem suporte: a política-alvo não pode atribuir probabilidade positiva a ações que a política de comportamento jamais poderia produzir. Clipping numérico não reconstrói suporte ausente.

Para uma sequência autorregressiva completa,

$$w_{\mathrm{seq}}=\prod_{t=1}^{T}w_t,$$

ou, de forma mais estável,

$$\log w_{\mathrm{seq}}=\sum_{t=1}^{T}[\log\pi_\theta(y_t\mid x,y_{<t})-\log\mu_v(y_t\mid x,y_{<t})].$$

Pequenas diferenças por token se acumulam com o comprimento, portanto respostas longas são especialmente sensíveis a atraso e TIM.

Para pesos não negativos $w_1,\ldots,w_n$, o tamanho efetivo da amostra é

$$\operatorname{ESS}=\frac{(\sum_iw_i)^2}{\sum_iw_i^2}.$$

Pesos iguais dão ESS $n$; um registro dominante leva o valor para perto de um. ESS normalizado, $\operatorname{ESS}/n$, compara lotes de tamanhos diferentes.

Para ver o que a expressão mede, normalize os pesos para somar um. Desde que $\sum_jw_j>0$,

$$\widetilde w_i=\frac{w_i}{\sum_jw_j},\qquad\operatorname{ESS}=\frac1{\sum_i\widetilde w_i^2}.$$

Se a massa for dividida igualmente entre $m$ elementos, a soma dos quadrados das parcelas será $1/m$ e o ESS retornará $m$. Parcelas desiguais aumentam a concentração e reduzem o resultado. Assim, o ESS é uma contagem equivalente com pesos iguais segundo essa medida de concentração, não uma contagem literal de exemplos úteis. Um conjunto de pesos todos zero não pode ser normalizado e precisa de tratamento separado.

ESS não comprova uma atualização não enviesada. Multiplicar todos os pesos pela mesma constante o mantém inalterado, e pesos iguais não provam independência dos registros. Respostas ramificadas de um prefixo amostrado continuam relacionadas mesmo com pesos iguais. Declare se cada elemento $i$ é token, resposta ou trajetória completa.

Também distinga pesos brutos, pesos com clipping e pesos de registros mantidos depois de filtragem. ESS alto após filtragem não comprova boa cobertura do fluxo original. Valores antes e depois devem identificar suas contagens de amostra e fração rejeitada. Registre juntos atraso de política, média e máximo de $|\log w|$, fração de clipping, registros rejeitados, norma do gradiente e comprimento das respostas.

---

### Etapa 12.4.3 — Pesos idênticos não garantem probabilidades idênticas

Suponha que os pesos do treinador e do motor sejam idênticos byte a byte. Ainda assim, não se segue necessariamente que $\mu_v(y_t\mid h_t)=\pi_v(y_t\mid h_t)$.

A adição de ponto flutuante não é associativa. Forma do lote, paralelismo de tensores, kernels fundidos, quantização e implementação de softmax podem alterar logits levemente. Para softmax sem truncamento, um limite uniforme $\max_i|\Delta z_i|\le\epsilon$ implica $|\Delta\log p_i|\le2\epsilon$ para todo token; a raridade, por si só, não amplifica a mudança relativa. Ainda assim, diferenças pequenas podem acumular-se numa sequência longa e atravessar um limite top-k/top-p, alterando o suporte mantido.

A decodificação é uma fonte ainda mais direta. Se o motor aplica top-p e renormaliza o conjunto retido, a log-probabilidade de comportamento é a probabilidade **depois** do truncamento. A probabilidade da softmax sem truncamento não é a probabilidade de comportamento.

No recorte de 2026-08-06, a documentação oficial da TRL expõe um caminho experimental separado de Async GRPO e integração com vLLM, enquanto verl documenta correções para rollouts produzidos por outra pilha numérica ou política mais antiga. São contratos de implementação, não regras universais dos sistemas de RL. Pesquisas sobre TIM relatam que incompatibilidade numérica pode ser fator de instabilidade independente nas configurações estudadas; é um alerta empírico, não prova de que toda execução colapse.

Volte ao registro de versão 127. Suas ações já foram amostradas por $\mu_v$; outra passagem forward não pode mudar sua origem. O treinador responde a outra pergunta: que probabilidades um snapshot especificado do seu próprio modelo atribui às ações registradas? Quando esse snapshot é a $\pi_{\mathrm{antiga}}$ fixa, os valores resultantes definem o ponto de comparação da atualização. Ser calculados na pilha de treinamento não os transforma em probabilidades do gerador original.

No mesmo estado e ação, com denominadores positivos,

$$\frac{\pi_\theta(a\mid s)}{\mu_v(a\mid s)}=\frac{\pi_\theta(a\mid s)}{\pi_{\mathrm{antiga}}(a\mid s)}\frac{\pi_{\mathrm{antiga}}(a\mid s)}{\mu_v(a\mid s)}.$$

O primeiro fator compara a política em mudança com a âncora fixa da atualização. O segundo compara essa âncora com a fonte dos dados. Discrepâncias relevantes desaparecem quando as distribuições correspondentes coincidem, mas um primeiro fator igual a um na inicialização não remove a segunda incompatibilidade. Armazene as log-probabilidades de comportamento separadamente dos valores recalculados.

Esta é uma identidade para $s,a$ fixos, não prova geral de correção de uma perda por token. Numa resposta completa, a distribuição dos prefixos visitados também muda. Aplicar clipping ao produto não equivale a processar os fatores separadamente. Objetivo, condições de suporte e aproximação precisam ser especificados; reescrever um denominador não resolve o problema estatístico inteiro.

Três decisões complementares decorrem disso:

1. **Recalcular log-probabilidades no treinador.** Identifique o snapshot pontuado e a função de seus valores, mantendo as probabilidades de comportamento originais.
2. **Usar probabilidades reais do motor para correção explícita.** A unidade da razão, limites dos pesos e posição da correção determinam o estimador. Isso pode ser combinado com recálculo no treinador.
3. **Unificar kernels e configuração.** Pode reduzir incompatibilidade entre pilhas, mas talvez restrinja otimizações e não remove atraso temporal da versão.

Uma verificação de atraso zero também precisa comparar o mesmo objeto matemático: tokens, contexto real, máscaras e transformações de decodificação aplicadas de forma coerente. Mudanças deliberadas de temperatura ou top-p não são a mesma causa que divergência residual de ponto flutuante. Primeiro alinhe o significado da distribuição, depois meça a diferença restante e registre o protocolo.

---

### Etapa 12.4.4 — O que fazer com dados desatualizados

Assincronia não torna um rollout “errado” automaticamente. Ela muda o problema estatístico. As opções incluem impor atraso máximo $L_{\max}$; rejeitar registros mais antigos que um limiar; usar correção por importância com clipping ou máscara; reduzir atualizações por rollout; diminuir a taxa de aprendizado quando o ESS cai; reequilibrar grupos para a fila parar de crescer; ou voltar periodicamente a uma execução síncrona de controle.

Cada escolha tem um custo:

- rejeição melhora atualidade, mas desperdiça rollouts caros e pode favorecer episódios curtos;
- clipping controla variância, mas altera o estimador;
- razões de sequência completas são naturais para correção de trajetória, mas têm alta variância em respostas longas;
- razões por token são convenientes e comuns, mas não equivalem automaticamente à correção exata de sequência sob grande atraso.

Essas intervenções resolvem problemas diferentes. Um passo menor do otimizador pode desacelerar deriva futura da política; não reescreve as probabilidades de uma resposta existente. Uma fila curta reduz espera, não incompatibilidade numérica entre pilhas. Clipping de pesos limita contribuições grandes, mas não fornece ações ausentes do suporte de comportamento. Primeiro diagnostique a origem, depois escolha a intervenção e valide a qualidade independente da tarefa junto com o diagnóstico de sistemas.

AReaL e outros sistemas assíncronos relatam speedups em suas configurações e introduzem controles de atraso ou mecanismos off-policy específicos. Isso mostra que assincronia pode compensar; não define um atraso seguro universal.

Uma ordem experimental sólida:

1. obtenha uma linha de base síncrona estável;
2. habilite sobreposição com atraso medido;
3. meça ESS, clipping e qualidade;
4. aprofunde a fila somente enquanto os diagnósticos permanecerem aceitáveis e a avaliação independente preservar qualidade.

---

### Etapa 12.4.5 — A sincronização de pesos precisa ser atômica e mensurável

Pesos novos da política podem chegar ao motor de rollout por vários caminhos:

- **Snapshot completo:** reunir, salvar ou transferir e recarregar o modelo; simples, mas caro em tempo e memória de pico.
- **Transferência fragmentada:** converter diretamente o layout FSDP ou Megatron para o layout do motor e transmitir fragmentos por coletivas.
- **Atualização do adaptador:** transferir somente parâmetros LoRA quando o motor e a biblioteca suportarem um caminho coerente.
- **Colocação conjunta:** alternar funções nas mesmas GPUs e usar representação compartilhada ou conversível.

Todo caminho precisa de quatro propriedades:

1. **Identificador de versão:** o motor informa a versão que realmente serve.
2. **Atomicidade:** uma solicitação nova nunca vê mistura de tensores antigos e novos.
3. **Barreira de prontidão:** a versão só é considerada disponível quando todas as réplicas necessárias a carregaram.
4. **Verificação:** hashes de tensores ou logits de controle confirmam que a versão esperada está ativa.

Solicitações longas devem terminar sob pesos antigos ou registrar explicitamente a versão de cada ação. Atualizar pesos durante uma solicitação e atribuir uma única versão à resposta toda é inválido.

A documentação atual do verl descreve transferência de checkpoints e pesos entre backends de treinamento e rollout. OpenRLHF e NeMo RL documentam variantes colocalizadas ou sleep/wake. A documentação oficial do vLLM para transferência de pesos NCCL descreve sincronização multinó, protocolo de atualização em fases e exemplo de geração assíncrona com pausa durante a execução, sincronização de pesos, retomada e validação. São contratos mutáveis de engenharia, não padrões obrigatórios.

---

## Aula 12.5. Recuperação, observabilidade e escolha de framework

### Etapa 12.5.1 — Um checkpoint de RL é mais amplo que os pesos do modelo

Uma reinicialização correta exige mais que parâmetros da política. Um checkpoint mínimo contém parâmetros do modelo e adaptadores; estado do otimizador; escalonador da taxa de aprendizado; passo global e versão da política; estados do gerador de números aleatórios; cursor do conjunto de dados; estado do currículo ou escalonador de prompts; normalização de recompensa e vantagem; versões do tokenizador, template, verificador e ambiente; esquema do rollout; configuração de decodificação; metadados do layout distribuído.

Se uma fila contiver rollouts desatualizados, a recuperação precisa preservá-los junto das versões de comportamento ou descartá-los explicitamente. O mesmo vale para episódios de agente inacabados: salve o estado do ambiente ou reinicie e marque-os como perdidos.

Os pesos do motor não precisam necessariamente de checkpoint independente se forem reconstruídos deterministicamente a partir do checkpoint do treinador e da receita de sincronização. A receita — versão do motor, precisão, quantização e conversão de adaptador — ainda pertence ao manifesto.

Uma lista completa de arquivos legíveis ainda não é snapshot consistente. Pesos pós-atualização, momentos do otimizador pré-atualização e cursor de dados posterior podem ser artefatos válidos individualmente sem descreverem um mesmo instante da execução. A recuperação precisa identificar qual atualização foi confirmada, quais dados foram consumidos e quais continuam pendentes. Caso contrário, um número de passo plausível pode esconder trabalho duplicado ou ignorado.

Isso não é checkpointing de ativações da aula de memória. Checkpointing de ativações troca armazenamento de tensores intermediários por recálculo durante uma computação. Um checkpoint de recuperação preserva um estado coerente do modelo, otimizador e fluxo de dados entre processos interrompidos.

A frequência dos checkpoints equilibra dois custos. Se salvar leva $C$ unidades de tempo e aproximadamente $I$ unidades de trabalho útil separam os salvamentos, a frequência alta custa cerca de $C/I$. Num modelo estacionário simples, com falhas raras, a posição da falha nesse intervalo pode ser tratada como aproximadamente uniforme. Em média, perde-se metade do trabalho ainda não salvo, $I/2$. Com tempo médio entre falhas $M$, isso contribui aproximadamente $I/(2M)$.

A fração aproximada combinada de escrita e trabalho perdido é

$$H(I)\approx\frac{C}{I}+\frac{I}{2M},$$

com as três grandezas na mesma unidade temporal, $C>0$ e $M>0$. Esse modelo de primeira ordem supõe sobrecargas modestas e deixa fora custos de reinício e processos de falha mais complexos. Aumentar $I$ reduz a frequência de gravação, mas expõe mais trabalho não salvo. Um ótimo interior satisfaz

$$\frac{d}{dI}\left(\frac CI+\frac{I}{2M}\right)=-\frac{C}{I^2}+\frac1{2M}=0.$$

A segunda derivada é positiva para $I>0$, portanto o ponto resultante minimiza esse objetivo aproximado:

$$I^*=\sqrt{2CM}.$$

É uma ferramenta de orientação, não uma política completa. Escritas assíncronas, custos de reinício e falhas correlacionadas alteram o modelo.

---

### Etapa 12.5.2 — Um rastro precisa conectar os dados à atualização

Um painel mostra o que mudou; um rastro mostra por quais eventos um registro passou.

A cadeia mínima de identidade é:

```text
prompt_id
  -> rollout_id
  -> behavior_policy_version
  -> verifier_version
  -> training_batch_id
  -> optimizer_step
  -> resulting_policy_version
```

Famílias úteis de métricas:

**Dados:** comprimento do prompt e resposta; motivos de parada; fração de erros de infraestrutura; fração de grupos degenerados; distribuições de recompensa.

**Política:** KL à referência; entropia; log-probabilidades e razões; ESS; atraso de política.

**Sistema:** tokens por segundo por etapa; espera na fila; percentis 50, 95 e 99 da duração de rollout (p50/p95/p99); utilização dos grupos; tempo de sincronização; memória de pico; novas tentativas.

**Confiabilidade:** idade do último checkpoint bem-sucedido; tempo de gravação e restauração; rollouts perdidos; mudanças nas métricas após reinício.

Uma métrica sem proveniência de configuração costuma induzir a erro. Comprimento da conclusão mudando depois de alterar `max_new_tokens` não é dinâmica espontânea da política.

---

### Etapa 12.5.3 — A recuperação é testada por uma falha, não por um diretório

A existência de `checkpoint-1000` não demonstra que o treinamento possa continuar. Recuperação exige um teste rotineiro:

1. execute alguns passos e salve um checkpoint;
2. registre hash da configuração e uma pequena linha de base de métricas;
3. encerre deliberadamente um ou mais processos;
4. restaure treinador, motor de rollout e escalonador;
5. restaure ou descarte a fila conforme a política declarada;
6. execute um lote de controle;
7. confira perdas finitas, versão da política, tokenização e composição do lote;
8. compare estatísticas com uma faixa permitida.

Determinismo bit a bit costuma ser caro demais ou impossível depois de alterar a contagem de processos. O objetivo mais prático é preservar a semântica do experimento e evitar relatar otimizador frio, currículo reiniciado ou verificador alterado como continuação da mesma execução.

Teste pelo menos três falhas:

- um worker de rollout morre;
- o treinador morre depois de gravar um checkpoint;
- o verificador falha enquanto um lote está parcialmente gravado.

Um lote deve ser aceito como transação completa ou rejeitado. Um lote parcial com proveniência de recompensa desconhecida não pode entrar silenciosamente no treinamento.

O notebook executa três ramos de um experimento didático. O ramo ininterrupto e uma restauração completa — incluindo estado do gerador aleatório, cursor dos dados e versões dos componentes — produzem a mesma sequência de eventos. Um reinício apenas com os pesos diverge imediatamente. A igualdade exata é intencionalmente rigorosa neste exemplo de processo único. Uma execução distribuída não precisa ser determinística bit a bit, mas precisa preservar a semântica declarada e documentar fontes aceitáveis de divergência.

---

### Etapa 12.5.4 — Mapa de frameworks no recorte de 2026-08-06

O que segue é um mapa datado, não classificação. Recursos mudam rapidamente; confira documentação e exemplos da versão exata antes da execução.

| Pilha | Nível principal de abstração | Treinamento | Rollout e posicionamento | Assincronia e agentes | Perfil prático |
|---|---|---|---|---|---|
| TRL | treinadores prontos em torno do Transformers | Accelerate, DeepSpeed e integrações relacionadas | modos vLLM colocalizado ou servidor | Async GRPO experimental e integrações de ambiente na documentação atual | rota rápida de pesquisa e execuções pequenas ou médias |
| verl | fluxo de dados RL programável HybridFlow | caminhos FSDP/DTensor e Megatron | vLLM ou SGLang; layouts colocalizados e desagregados | receitas totalmente assíncronas e one-step-off, ciclo de agente, motor de checkpoint e correção de rollout | sistema flexível de grande escala com controle explícito de versões |
| OpenRLHF | orquestração de papéis com Ray | DeepSpeed ZeRO | vLLM e motor híbrido | treinamento assíncrono, rollouts parciais e interface de agente na versão atual | receitas distribuídas de RLHF/RLVR |
| NeMo RL | receitas distribuídas de pós-treinamento NVIDIA | DTensor ou Megatron Core | vLLM e vários caminhos de geração | Async GRPO documentado com correção por importância e integrações de ambiente | execuções grandes no ecossistema NVIDIA |
| PRIME-RL | fluxo de dados totalmente assíncrono segundo o projeto | FSDP2 e caminhos especializados | vLLM com geração desagregada | ênfase em treinamento totalmente assíncrono e longo | pilha moderna de engenharia; alegações do projeto exigem reprodução local |
| SkyRL | sistema modular de pilha completa | backends distribuídos suportados pelo projeto | vLLM e interface unificada de treino/rollout | camada de agente e despacho assíncrono | pesquisa de raciocínio e vários turnos |
| AReaL | sistema de pesquisa totalmente assíncrono | treinador distribuído próprio | workers de rollout em streaming | controles explícitos de atraso e mecanismos off-policy | estudo de benefícios e riscos da assincronia plena |

HybridFlow descreve RLHF como fluxo de dados distribuído no qual cada modelo lógico é um programa, com conversão de layout entre treinamento e geração. A receita assíncrona oficial do verl relata speedups medidos pelos autores de 2,35–2,67× em configurações Qwen2.5-7B declaradas, com 128 GPUs; AReaL relata até 2,57× em relação aos sistemas síncronos comparados. São resultados dos protocolos dos autores, não garantias para outro cluster, modelo ou distribuição de comprimentos.

A escolha de framework começa pelos requisitos:

- um nó ou vários;
- ajuste fino completo ou LoRA;
- rollouts de uma resposta ou com vários turnos;
- sincronia, atraso permitido e política da fila;
- FSDP, Megatron ou DeepSpeed;
- vLLM ou SGLang;
- requisitos de recuperação e telemetria;
- capacidade da equipe de depurar o nível de abstração escolhido.

---

### Etapa 12.5.5 — A infraestrutura faz parte do algoritmo

O módulo agora forma uma cadeia contínua:

1. a política de comportamento amostra tokens sob versão concreta dos pesos e regra de decodificação;
2. o rollout guarda tokens, máscaras, log-probabilidades, recompensa, motivos de parada e versões dos componentes;
3. a fila limita idade, volume e custo;
4. o treinador atualiza em relação à política de comportamento declarada e monitora razões de probabilidade;
5. a sincronização publica atomicamente uma nova versão;
6. um checkpoint preserva estado suficiente para continuar o mesmo experimento;
7. um rastro conecta uma conclusão individual a um passo do otimizador e de volta.

A conclusão central é:

> **Em RL on-line, a infraestrutura determina não apenas a velocidade de computação, mas também o significado estatístico dos dados. Filas, versões dos pesos, decodificação e sincronização fazem parte da especificação do algoritmo.**

Uma progressão conservadora para uma execução grande:

- estabelecer linha de base sequencial num processo;
- validar o contrato de rollout e log-probabilidades com atraso zero;
- construir registro de memória por componente e fase;
- medir caminhos críticos e latência de cauda;
- acrescentar sobreposição antes de assincronia completa;
- registrar atraso, TIM, ESS e fração de clipping;
- testar recuperação injetando uma falha;
- comparar pilhas na mesma tarefa e unidades de custo.

O próximo e último módulo de teoria é *RL para LLM*, Módulo 13, “Avaliação de sistemas de RL para LLMs: estatística, exploração da recompensa e segurança”. O contrato de infraestrutura estabelecido aqui informa de onde vieram os dados; o Módulo 13 pergunta se as conclusões extraídas deles são confiáveis.

---

## Fontes e leituras complementares

Os artigos primários e documentos oficiais abaixo dão suporte à exposição. Estimativas matemáticas declaram suas hipóteses nas etapas em que aparecem. A tabela do simulador de eventos e o teste de recuperação são experimentos sintéticos do curso, não medidas de desempenho dos frameworks listados.

- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054) — descrição primária de particionamento por etapas do estado do modelo; não substitui rastreamento de ativações e buffers temporários de uma execução concreta.
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) — artigo primário de PagedAttention e vLLM; speedups relatados pertencem às configurações do artigo.
- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104) — fonte de RadixAttention e reutilização de prefixos.
- [HybridFlow / verl](https://arxiv.org/abs/2409.19256) e [receita assíncrona oficial](https://verl.readthedocs.io/en/latest/advance/fully_async.html) — fluxo de dados de RL distribuído e resultados assíncronos datados, medidos pelos autores.
- [AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://arxiv.org/abs/2505.24298) — artigo primário sobre sistema RL totalmente assíncrono com controle explícito de atraso; ganhos numéricos são relatos dos autores.
- [Diagnosing Training–Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2605.14220) — análise de divergência de probabilidades entre pilhas de rollout e treinamento; não implica que toda diferença de kernel desestabilize o treinamento.
- [TRL: Asynchronous GRPO](https://huggingface.co/docs/trl/async_grpo_trainer), [verl: correção de rollout](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html), [NeMo RL: Async GRPO](https://docs.nvidia.com/nemo/rl/latest/guides/async-grpo.html), [OpenRLHF: treinamento de RL](https://openrlhf.readthedocs.io/en/latest/agent_training.html) e [vLLM: transferência de pesos NCCL](https://docs.vllm.ai/en/latest/training/weight_transfer/nccl/) — contratos mutáveis de software conferidos no recorte de 2026-08-06; fixe versões resolvidas antes da execução.
- [A First Order Approximation to the Optimum Checkpoint Interval](https://dl.acm.org/doi/10.1145/361147.361115) — fonte do intervalo didático de Young; falhas correlacionadas e armazenamento em camadas exigem modelos mais ricos.
- [PyTorch: Fully Sharded Data Parallel](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) — reunião de parâmetros, liberação de cópias materializadas e redução de gradientes fragmentados.
- [verl: formulações matemáticas de correção de rollout](https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html) — distinção entre comportamento real e política proximal fixa; configurações específicas dependem da versão.
- [NVIDIA: Multi-Process Service](https://docs.nvidia.com/deploy/mps/index.html) — exemplo de execução concorrente numa GPU, não recomendação para substituir o cronograma RL por fases.

A visão geral de sistemas mantém recorte factual de **6 de agosto de 2026**. Esta revisão explicativa, datada de **27 de outubro de 2026**, esclarece mecanismos existentes sem atualizar o mapa completo de frameworks nem afirmar que os experimentos foram executados novamente. Confira as interfaces de software contra as versões realmente escolhidas para a execução.
