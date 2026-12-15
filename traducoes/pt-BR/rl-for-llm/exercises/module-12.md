# Módulo 12 — Sistemas de treinamento RL em produção

## A. Questões conceituais

### A1. Papéis lógicos e processos
Em um experimento, um único processo alterna entre geração, cálculo da recompensa e atualização do otimizador. Em outro, quatro serviços executam essas operações.
1. Quais são os quatro papéis lógicos no ciclo de RL?
2. Eles precisam ser quatro processos separados?
3. Qual invariável dos dados deve ser mantida em qualquer arquitetura?
4. Por que uma resposta em texto e um número de recompensa não bastam como contrato de rollout?

**Resposta:** Treinador (perdas, gradientes e atualizações), mecanismo de rollout (amostragem e cache KV), verificador ou ambiente (resultado e estado operacional) e orquestrador (prompts, grupos, filas, versões e recuperação). Podem compartilhar processo ou GPU. Cada registro deve associar ações à política que as gerou e a recompensa à versão do verificador/ambiente. Também são necessários tokens, máscara, log-probabilidades da política de comportamento, versão, parâmetros de decodificação, motivo de parada e proveniência da recompensa.

### A2. Dois eixos independentes
Um sistema usa um servidor vLLM separado. O treinador pede um lote, espera que ele termine, treina, sincroniza pesos e só então pede o próximo lote.
1. A implantação é co-localizada ou desagregada? 2. O algoritmo é síncrono ou assíncrono? 3. Por que servidor separado não implica algoritmo assíncrono? 4. Dê exemplos de co-localização com buffer e desagregação com barreira rígida.

**Resposta:** A implantação é desagregada; o protocolo é síncrono, pois há barreira a cada lote. Assincronia depende da ordem de produção e consumo, não do endereço de rede. Exemplos: GPU alternando rollout e treino enquanto a CPU prepara dados; ou pool vLLM separado que espera o treino e a carga de pesos terminarem.

### A3. Perfil de memória
Uma pessoa afirma: “Adam sempre precisa de 16 bytes por parâmetro; não é preciso contabilizar mais nada”. Explique os componentes possíveis, quatro causas de variação, por que dividir a memória pelo número de participantes FSDP não dá o pico exato e o que LoRA altera ou não elimina.

**Resposta:** Um perfil comum soma 2 bytes para parâmetro bfloat16, 2 para gradiente, 8 para dois momentos Adam float32 e 4 para cópia mestre float32. Precisão, cópia mestre, otimizador, quantização, offload, adaptadores e sharding mudam o valor. O pico também inclui réplicas, buffers, ativações, logits, cache KV, fragmentação e fases de transferência. LoRA reduz estados treináveis, mas mantém pesos-base, ativações, cache KV e buffers.

### A4. Cache KV e comprimento do rollout
O grupo GRPO passa de 8 para 32 sequências ativas com o mesmo limite de conclusão. Como muda o cache útil? Por que a memória observada difere da fórmula linear? Cite mecanismos de redução de fragmentação/retrabalho e explique por que um prefixo em cache não pode ser reutilizado sem validação após mudar os pesos.

**Resposta:** O payload útil quadruplica se todas as sequências estiverem simultaneamente ativas. Conclusões antecipadas, comprimentos, páginas do alocador, paralelismo, reservas e prefixos compartilhados alteram a medição. PagedAttention reduz fragmentação; cache de prefixos/RadixAttention reutiliza prefixos. Chaves e valores dependem dos pesos, então cache da política antiga não representa automaticamente a nova.

### A5. Versão atômica da política
Uma conclusão longa começa na versão 120; no meio, o mecanismo carrega a versão 121. O log registra somente `policy_version=121` e o texto final. Identifique o problema, duas políticas seguras de atualização, os dados necessários caso a atualização no meio seja permitida e por que temperatura/top-p mudam a política de comportamento mesmo com pesos iguais.

**Resposta:** O registro representa mistura de duas políticas com denominador e replay ambíguos. Pode-se deixar as conclusões em andamento terminarem na versão 120 e usar a nova só para novos pedidos; ou registrar versão e log-probabilidades por ação. Atualização intermediária exige versões por token, probabilidades após transformações, ordem atômica e máscara. Temperatura, top-p e máscaras transformam a distribuição.

### A6. Defasagem e incompatibilidade
Logo após a sincronização, treinador e mecanismo têm os mesmos pesos, mas log-probabilidades diferem ligeiramente. Dez atualizações depois, há rollouts oito versões antigos. Nomeie os problemas, proponha controle para separá-los e explique por que ESS não prova ausência de viés.

**Resposta:** O primeiro é incompatibilidade treino-inferência (TIM); o segundo é defasagem de política. Compare as probabilidades dos mesmos tokens logo após sincronização com defasagem zero e varie a idade da versão separadamente. ESS mede concentração dos pesos, não valida denominador, máscaras, clipping nem estimador.

### A7. Fila e caudas longas
Workers produzem 14 milhões de tokens/minuto e o treinador consome 10 milhões; o p99 da duração do rollout é seis vezes a mediana. Qual condição de estabilidade falha? Defina backpressure e explique limites por contagem de registros versus tokens/custo, e o viés potencial ao remover os episódios mais lentos.

**Resposta:** Falha λ<μ. Backpressure pausa ou desacelera produtores quando a fila cresce. Registros têm comprimentos muito diferentes; tokens/custo acompanham melhor memória e computação. Episódios longos podem ser mais difíceis, portanto removê-los muda a distribuição.

### A8. Checkpoint e escolha de framework
Uma equipe salva só `model.safetensors`, zera o otimizador e troca a versão do verificador, mas chama isso de continuação do mesmo treino. Explique por quê não é, liste oito componentes de checkpoint completo, descreva um teste de recuperação e explique por que não se deve ordenar TRL, verl, OpenRLHF, NeMo RL, PRIME-RL, SkyRL e AReaL numa única escala sem especificar a tarefa.

**Resposta:** É uma nova execução inicializada com pesos antigos: estados de Adam, scheduler e contrato de recompensa mudaram. Um checkpoint pode incluir pesos/adaptadores, otimizador, scheduler, passo/versão, RNG, cursor de dados, currículo, normalização, tokenizer/template, versões de ambiente/verificador, decodificação, esquema do rollout e configuração distribuída. Teste salvando, encerrando processos, restaurando e verificando lote de controle, versões, tokens, perdas e estatísticas. Frameworks cobrem níveis e prioridades diferentes; a escolha depende de escala, sincronismo, ambiente, tolerância a falhas e equipe.

## B. Exercícios analíticos

### B1. Treino completo e adaptadores
Modelo com 7·10⁹ parâmetros: pesos e gradientes bfloat16, dois momentos Adam float32 e cópia mestre float32. Calcule bytes por parâmetro, memória lógica de treino em GB, pesos-base apenas e memória com LoRA de 20·10⁶ parâmetros treináveis. Por que nenhum valor é o pico de VRAM?

**Resposta:** 16 bytes/parâmetro; treino completo: 112 GB; pesos-base: 14 GB. LoRA: 14 + 0,32 = 14,32 GB. O pico inclui ativações, buffers, logits, cache KV, fragmentação, réplicas e transferências.

### B2. Cache KV
Use L=32, Hₖᵥ=8, dₕ=128 e b=2 bytes. Calcule bytes e KiB por token, memória de 64 sequências × 4096 tokens, GiB e payload local ideal com sharding KV uniforme entre quatro participantes.

**Resposta:** 2LHₖᵥdₕb = 131072 bytes = 128 KiB/token. Total: 34359738368 bytes = 32 GiB; 8 GiB por participante, sem páginas, alinhamento ou tensores temporários.

### B3. Pipeline sequencial e sobreposto
Geração/verificação leva G=90 s e treino/sincronização T=10 s. Calcule duração sequencial por lote, período ideal, tempo para 20 lotes nos dois casos, speedup total e assintótico; explique por que é bem menor que 2.

**Resposta:** 100 s por lote sequencial; período ideal 90 s; 20 lotes sequenciais = 2000 s; pipeline = 100+19·90 = 1810 s. Speedup total ≈1,105; assintótico 100/90≈1,111. O estágio de 90 s domina.

### B4. Rollout lento
Oito rollouts concorrentes duram [4,4,5,5,5,6,6,20] s. Calcule trabalho em GPU-s, duração do grupo síncrono, capacidade retangular, utilização e fração ociosa. Recalcule se o último rollout puder ser truncado em 8 s e explique o risco estatístico.

**Resposta:** Trabalho=55 GPU-s; grupo=20 s; capacidade=160 GPU-s; utilização=55/160=0,34375; ociosidade=0,65625. Truncando em 8 s, trabalho=43, capacidade=64, utilização=0,671875 e ociosidade=0,328125. Truncamento pode censurar episódios difíceis.

### B5. Razões de probabilidade e ESS
Para ℓ=(0, log 2, log 2, log 8), calcule pesos, ESS, ESS normalizada e efeito de limitar a última razão a log 2. O que isso revela e não prova?

**Resposta:** w=(1,2,2,8); soma=13, soma dos quadrados=73; ESS=169/73≈2,315; normalizada≈0,579. Pesos iguais dariam ESS=4. Com clipping, w=(1,2,2,2), ESS=49/13≈3,769, normalizada≈0,942. Diagnostica concentração, mas não prova correção do estimador.

### B6. Sincronização e checkpoints
Sincronização custa 8 s; custo aproximado por defasagem média é 1 s/atualização. Para K∈{1,2,4,8,16}, C(K)=8/K+(K−1)/2. Calcule e escolha K, defasagem máxima/média, sequência em 10 atualizações. Depois, com checkpoint C=120 s e MTBF M=86400 s, use intervalo ótimo √(2CM).

**Resposta:** C(K): 8, 4,5, 3,5, 4,5, 8; mínimo K=4. Ciclo de defasagem 0,1,2,3: máximo 3, média estacionária 1,5; em dez atualizações, 0,1,2,3,0,1,2,3,0,1, média 1,3. Intervalo ≈√20736000≈4553 s.

## C. Tarefas de programação

### C1. Memória de estados e cache KV
Implemente `model_state_bytes(total_parameters, trainable_parameters, parameter_bytes, gradient_bytes, optimizer_state_bytes, master_parameter_bytes)` e `kv_cache_bytes(num_sequences, tokens_per_sequence, num_layers, num_kv_heads, head_dim, element_bytes)`. Valide dimensões e `0 <= trainable_parameters <= total_parameters`. Reproduza os valores de B1 e B2.

**Resposta:** Memória de estados = parâmetros totais × bytes do parâmetro + parâmetros treináveis × (gradiente + estado do otimizador + cópia mestre). Cache KV = 2 × sequências × tokens × camadas × cabeças KV × dimensão da cabeça × bytes do elemento. Os resultados de referência são 112000000000, 14320000000 e 32·1024³ bytes.

### C2. Tempo de pipeline
Implemente `pipeline_report(rollout_seconds, train_seconds, batches)`, retornando `sequential_total`, `pipeline_total`, `period` e `speedup`. Para 90 s, 10 s e 20 lotes, resultados 2000 s e 1810 s. Um lote deve levar 100 s e ter speedup 1.

**Resposta:** Total sequencial = n(G+T); período=max(G,T); pipeline=G+T+(n−1)·período; speedup=sequencial/pipeline. Rejeite tempos e número de lotes inválidos.

### C3. Pesos de importância e ESS
Implemente `importance_weights(current_logprobs, behavior_logprobs, max_log_ratio=None)` e `effective_sample_size(weights, normalized=False)`. Exija vetores 1D não vazios e alinhados, log-probabilidades finitas e não positivas, pesos não negativos; erro se soma dos quadrados for zero. Clipping ocorre no espaço do log-ratio.

**Resposta:** Calcule `exp(current - behavior)`, limitando opcionalmente o log-ratio superior. ESS=(Σw)²/Σw²; versão normalizada divide pelo número de pesos. Valide as condições descritas.

### C4. Validação do contrato de rollout
Implemente `rollout_contract_errors(record)` para os campos `sample_id`, `prompt_id`, `policy_version`, `prompt_tokens`, `response_tokens`, `behavior_logprobs`, `decoding`, `reward`, `stop_reason`, `verifier_version`. Valide tipos, versões/tokens não negativos, log-probabilidades finitas e alinhamento. Compare com o registro multi-turno da tarefa C5 do módulo 11 e explique o mapeamento e o que permanece no log original.

**Resposta:** Projete uma única conclusão: tokens de prompt como contexto, tokens de resposta selecionados pela política e log-probabilidades alinhadas; versão numérica aponta para um registro de versões. Não converta silenciosamente strings. Recompensa e motivo de parada dependem de regras declaradas; mantenha no log original IDs de ambiente, ações, observações, proveniência dos tokens e sinalizadores da trajetória.

### C5. Sincronização periódica e checkpoints
Implemente `synchronization_schedule(sync_every, updates)` e `optimal_checkpoint_interval(checkpoint_seconds, mtbf_seconds)`. Reproduza B6 e verifique `sync_every=1`, `updates=1`. Para (4,10), a sequência é [0,1,2,3,0,1,2,3,0,1].

**Resposta:** A agenda é `[step % sync_every for step in range(updates)]`; intervalo ótimo é `sqrt(2 * checkpoint_seconds * mtbf_seconds)`. Valide inteiros positivos e tempos positivos.

### C6. Diagnóstico por medições
Implemente função que receba frações de ociosidade do treinador/rollout, fração do verificador e da sincronização, crescimento de fila, ESS normalizada e eventos OOM. Retorne hipóteses testáveis, valide intervalos e inclua caso neutro que retorne `['inspect a stage-level trace']`.

**Resposta:** Alto tempo ocioso do treinador sem crescimento positivo da fila sugere verificar rollout, verificador e entrada; verificador alto pede perfil do caminho crítico; sincronização alta pede medir transferência/conversão; ESS baixa pede separar defasagem de incompatibilidade; OOM pede medir picos por fase. Sem gargalo dominante, inspecione um trace por estágio.
