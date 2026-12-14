# Módulo 10. Caches KV e inferência eficiente

*Curso “LLMs modernos” · Aula do módulo 10 · edição 2026.10.25*

> **Sobre este módulo.** O módulo 9 terminou quando a execução de treinamento produziu um modelo. Isso é apenas o começo do problema de sistemas. Um modelo disponibilizado precisa responder a muitas solicitações simultâneas, cumprir metas de latência, reutilizar trabalho quando possível e acomodar tanto seus pesos quanto uma quantidade crescente de estado por solicitação em uma hierarquia de memória finita.
>
> O objeto central é o **cache KV**. Ele elimina a necessidade de recalcular todo o prefixo a cada passo autorregressivo, mas também cresce com o comprimento do contexto e a concorrência. Derivaremos seu tamanho a partir da geometria da atenção, o incluiremos em um modelo simples de largura de banda, identificaremos o ponto em que o processamento em lotes deixa de amortizar os pesos eficientemente e acompanharemos as consequências de engenharia: alocação paginada, reutilização de prefixos, armazenamento em camadas, separação de prefill e decode, quantização e remoção de entradas.
>
> Cada número dos exemplos resolvidos pertence a um cenário didático explícito. Um limite de largura de banda não é um benchmark, um resultado de fornecedor não é uma medição independente e o preço de uma API não é uma propriedade permanente do mecanismo subjacente. Manter essas categorias separadas faz parte da lição.
>
> **Conhecimentos úteis.** O módulo 5 apresenta os arranjos de atenção, o módulo 8 explica o estado recorrente e o módulo 9 introduz o custo de inferência ao longo do ciclo de vida. Aqui desenvolvemos o raciocínio de roofline: tanto a aritmética quanto a movimentação de dados limitam o tempo de execução. Com sobreposição ideal, o maior dos dois tempos fornece um limite inferior.

### Percursos de leitura
**Primeira leitura — acompanhe um token no sistema de atendimento.** Leia as §§1 e 3–9, a §11 até “Exemplos de implementação” e as principais conclusões da §20. Retorne aos parágrafos “Compressão” e “Camadas de armazenamento” e às partes da figura sobre camadas de armazenamento após as §§10 e 14–15. Acompanhe a cadeia do estado mantido até bytes, largura de banda, alocação e reutilização. Na §6, comece pela equação de vazão e pela tabela; deixe o refinamento de FLOPs para uma segunda leitura. Resolva E1 na [página de exercícios](/courses/modern-llms/module-10/exercises/) e confira E2 no [notebook do módulo](/courses/modern-llms/module-10/notebooks/).

**Segunda leitura — implemente e questione as premissas.** Acrescente o contexto histórico (§2), a aritmética refinada (§§6 e 9), a hierarquia de armazenamento (§10), o código (§12), o [notebook do módulo](/courses/modern-llms/module-10/notebooks/) e a compressão (§§14–15). Execute todas as células do notebook, incluindo formas inválidas, esgotamento de páginas e reversão além da janela mantida. Depois resolva E3 na [página de exercícios](/courses/modern-llms/module-10/exercises/) e execute as duas demonstrações de projeto.

**Consulta.** Consulte as §§16–17 ao registrar uma configuração de mecanismo/modelo, use os [testes](/courses/modern-llms/module-10/tests/) existentes para conferir seu entendimento e recorra aos [exercícios e projetos](/courses/modern-llms/module-10/exercises/) para praticar. Termos de APIs e suporte de conectores têm data de verificação; cada cálculo tem premissas explícitas.

---

## 1. Motivação: um token gerado é uma transação de memória

Durante o treinamento, milhares de tokens podem contribuir para grandes multiplicações de matrizes antes de ser necessário buscar novamente os pesos. A decodificação autorregressiva tem um perfil menos favorável. Cada sequência ativa solicita um novo token. Em um modelo denso com atenção completa, esse passo lê quase todos os pesos e as chaves e valores acumulados do contexto disponível. MoE e mecanismos de memória limitada leem subconjuntos diferentes, por isso a arquitetura precisa permanecer explícita nas estimativas. A quantidade de operações aritméticas por byte pode se tornar muito pequena mesmo em um acelerador com pico enorme de FLOP/s.

Por isso, a quantidade de parâmetros, sozinha, prevê mal o comportamento durante o atendimento. Dois modelos com quantidades semelhantes de parâmetros ativos podem armazenar volumes de histórico radicalmente diferentes. Um modelo convencional de atenção multicabeça mantém um vetor de chave e um de valor para cada cabeça em cada camada. GQA reduz o número de cabeças KV. MLA armazena uma representação latente comprimida. Arquiteturas híbridas podem combinar camadas de atenção completa com estado recorrente ou convolucional. Antes de estimar latência ou capacidade, precisamos fazer uma pergunta aparentemente trivial: **o que exatamente é mantido após cada token?**

Chamamos o processamento do prompt de **prefill** e a geração de um token por vez de **decode**. **HBM** é a memória de alta largura de banda do acelerador; **DRAM** é a memória principal da CPU. Um **objetivo de nível de serviço (SLO)** define uma meta, como um percentil superior de latência. A seção 5 relaciona esses termos ao tempo percebido pelo usuário.

A resposta afeta três grandezas ao mesmo tempo.

Primeiro, afeta a **capacidade**. Um cache modesto em 8K tokens pode superar o volume dos pesos em um milhão de tokens. Segundo, afeta a **largura de banda**. A decodificação precisa ler repetidamente o estado relevante, de modo que contextos maiores reduzem o limite de vazão imposto pela memória. Terceiro, afeta o **escalonamento**. Um servidor que mistura prompts longos e curtos, acertos de cache e saídas crescentes precisa de um gerenciador de memória, e não de um único tensor pré-alocado.

O restante do módulo acompanha essa cadeia. Começamos com bytes por token, transformamos esses bytes em um limite de velocidade e depois perguntamos o que uma infraestrutura de atendimento pode fazer diante do resultado.

## 2. A trajetória histórica: quatro gargalos sucessivos

![VIZ m10/01 — de um buffer local a uma plataforma de atendimento](assets/modern-llms/en/module-10/m10_01_timeline.svg)
*A trajetória da inferência: MQA reduz cabeças KV; GQA se torna um compromisso prático; Orca introduz escalonamento por iteração; PagedAttention traz alocação e compartilhamento por blocos; MLA comprime o estado de atenção armazenado; Mooncake, LMCache e sistemas posteriores com fases separadas transformam KV em um objeto de dados distribuído.*

A primeira onda mudou a **arquitetura**. Multi-Query Attention (MQA) mostrou que todas as cabeças de consulta podiam compartilhar um conjunto muito menor de cabeças de chave/valor. Grouped-Query Attention (GQA) manteve vários grupos KV e ofereceu um compromisso melhor entre qualidade e memória para muitos modelos densos. Multi-head Latent Attention (MLA) foi além ao armazenar uma representação latente a partir da qual as informações necessárias de chave/valor podem ser reconstruídas.

A segunda onda mudou o **escalonador**. Orca observou que as sequências de um lote não terminam juntas e que esperar a conclusão do lote inteiro desperdiça capacidade. Seu escalonamento por iteração permitiu mudar o conjunto ativo após cada passo de decodificação. O termo moderno *processamento contínuo em lotes* descreve essa família de escalonadores: solicitações concluídas saem, novas entram e a GPU continua realizando trabalho útil.

A terceira onda mudou o **alocador**. Sequências de comprimento variável tornam caros os buffers KV contíguos. PagedAttention tomou emprestada a ideia central da memória virtual: uma sequência lógica pode ser representada por uma tabela de blocos físicos de tamanho fixo. Isso reduz a fragmentação, permite compartilhamento com cópia na escrita e deixa o escalonador expandir sequências sem reservar antecipadamente seu comprimento máximo. vLLM tornou esse projeto amplamente acessível; RadixAttention do SGLang enfatizou a reutilização estruturada de prefixos comuns.

A quarta onda mudou o **escopo do cache**. Quando o estado KV se tornou suficientemente valioso, mantê-lo em um único processo deixou de ser suficiente. LMCache adicionou armazenamento externo e caminhos de transferência. Mooncake tratou memória da CPU, armazenamento local e recursos de rede como um pool global de KV. A separação de prefill e decode colocou as duas fases em grupos de trabalhadores diferentes e transformou a transferência de KV em uma operação explícita de sistemas. Em 2026, o estado do contexto havia se tornado um recurso distribuído de primeira classe, com suas próprias políticas de posicionamento, roteamento e ciclo de vida.

Nenhuma onda tornou as anteriores obsoletas. Um sistema atual de atendimento normalmente combina redução arquitetural, escalonamento por iteração, alocação paginada, reutilização de prefixos e uma hierarquia de memória. Cada mecanismo elimina um termo diferente do custo.

## 3. Uma ponte com sistemas clássicos: páginas, caches e filas

Três ideias mais antigas de sistemas fornecem um modelo mental útil.

**Memória virtual.** Um processo vê um espaço de endereçamento contíguo mesmo que as páginas físicas estejam espalhadas. PagedAttention aplica a mesma separação a uma sequência: posições lógicas de tokens são mapeadas para blocos KV de tamanho fixo, e os blocos não precisam ser adjacentes. Compartilhar um prefixo significa então compartilhar entradas da tabela de páginas; a cópia na escrita cria um bloco privado apenas quando uma ramificação diverge.

**Hierarquias de cache.** HBM é rápida e escassa, a DRAM da CPU é maior e mais lenta, o SSD local é ainda maior e o armazenamento remoto acrescenta custo de rede. A movimentação de KV entre esses níveis é governada pelas mesmas questões que aparecem em bancos de dados e sistemas operacionais: reutilização esperada, latência de transferência, política de remoção e momento de pré-busca. A característica incomum é o objeto armazenado: uma representação cujo custo de recálculo cresce com o comprimento do prefixo.

**Filas e separação de fases.** Prefill e decode exigem recursos diferentes do acelerador. Um prefill longo pode ocupar recursos de computação por um intervalo contíguo relativamente grande, enquanto o decode interativo consiste em muitos passos curtos e sensíveis à latência. Um sistema pode ter excelente vazão média e ainda violar objetivos de latência percebida pelo usuário porque as duas fases interferem uma na outra na cauda da distribuição. A vazão útil (*goodput*) — o trabalho concluído respeitando o objetivo de nível de serviço — é, portanto, mais informativa que a vazão bruta isolada.

Essas analogias não são apenas enfeites didáticos. Elas indicam quais controles esperar: tamanho de bloco, controle de admissão, disciplina de filas, chave de cache, tempo de vida, camada de posicionamento, pré-busca e contrapressão.

## 4. Formalismo e exemplo resolvido A: quantos bytes um token acrescenta?

Para MHA ou GQA convencionais, sejam:

- $L$ o número de camadas de atenção;
- $H_{kv}$ o número de cabeças KV por camada;
- $d_h$ a dimensão da cabeça;
- $b$ o número de bytes por escalar armazenado.

Cada token contribui com um vetor de chave e um vetor de valor em cada camada de atenção, portanto

$$
 b_{KV}=2L H_{kv}d_hb.
$$

O fator dois não é uma aproximação: corresponde ao par $K$ e $V$. O que *depende* da arquitetura é o objeto representado por $H_{kv}d_h$. MLA, variantes de atenção recorrente e modelos híbridos podem armazenar um latente ou vários tipos de estado em vez de cabeças comuns de chave/valor; esses casos exigem sua própria geometria.

Para bf16, $b=2$. As configurações didáticas produzem a seguinte sequência:

| Arquitetura | Configuração | Estado armazenado por token | Interpretação |
|---|---|---:|---|
| Equivalente 70B MHA | $L=80$, $H_{kv}=64$, $d_h=128$ | **2.560 KiB** | KV completo para cada cabeça de atenção |
| Llama-3.3-70B GQA | $L=80$, $H_{kv}=8$, $d_h=128$ | **320 KiB** | redução de oito vezes em relação ao equivalente MHA |
| Llama-3-8B GQA | $L=32$, $H_{kv}=8$, $d_h=128$ | **128 KiB** | geometria de referência para o exemplo de roofline |
| DeepSeek-V3 MLA | estado latente + RoPE específico do modelo | **68,625 KiB** | cálculo separado para MLA, não a fórmula de GQA |

Para MLA, use $b_{\mathrm{MLA}}=L(d_c+d_r)b$: com 61 camadas, um latente de 512 dimensões, 64 coordenadas posicionais e 2 bytes por escalar, o resultado é $61(512+64)2=70{,}272$ B = 68,625 KiB/token. Uma camada recorrente, por sua vez, mantém um estado fixo; ela não tem uma taxa constante de crescimento de KV por token. Um modelo híbrido precisa dos dois termos.

Em todos os exemplos, 8K = 8192, 32K = 32768, 128K = 131072 e 1M = 1.000.000 de tokens. Essas indicações de comprimento são distintas das unidades de memória. Para $B$ solicitações de mesmo comprimento, $M_{KV}=BNb_{KV}$.

As unidades importam. Dividir bytes por $2^{10}$ fornece KiB; ferramentas do acelerador e do sistema operacional muitas vezes informam capacidades binárias mesmo quando os nomes dos produtos usam “GB” decimal.

Considere agora a linha 70B GQA. Ela armazena 327.680 bytes por token. Com lote de tamanho um:

- 8.192 tokens exigem 2,5 GiB;
- 32.768 tokens exigem 10 GiB;
- 131.072 tokens exigem 40 GiB;
- 1.000.000 de tokens exigem 327,68 GB, ou cerca de 305,18 GiB.

O volume de pesos em bf16 de 70 bilhões de parâmetros é de aproximadamente 140 GB. O cache ultrapassa esse volume de pesos em

$$
N_{cross}=\frac{140\cdot 10^9}{327{,}680}\approx427{,}246\ \text{tokens}.
$$

Além desse ponto, uma *única* sequência carrega mais estado KV que os pesos do modelo. A concorrência multiplica novamente o cache. Essa é a aritmética por trás da afirmação de que servir contextos longos é um problema de memória.

![VIZ m10/02 — a escala de KV e o ponto de cruzamento com os pesos](assets/modern-llms/en/module-10/m10_02_kv_ladder.png)
*O painel superior compara KiB por token entre exemplos de MHA, GQA e MLA. O painel inferior mostra o cache GQA de 70B crescendo até ultrapassar o volume dos pesos em bf16.*

## 5. Uma solicitação, dois regimes computacionais

O balanço do cache mostra o que permanece depois que o texto é processado. Ele ainda não mostra como o acelerador usa seu tempo. Para fazer essa ligação, acompanhe uma solicitação em suas duas fases. Elas usam o mesmo modelo, mas fazem seus pesos e o estado armazenado realizar quantidades diferentes de trabalho.

Durante o **prefill**, o modelo processa o prompt e constrói seu estado. Muitas posições participam das operações matriciais ao mesmo tempo, de modo que o acelerador frequentemente consegue usar suas unidades de computação de forma eficiente. O usuário percebe essa fase pelo **tempo até o primeiro token (TTFT)**.

Durante o **decode**, o modelo acrescenta um token por sequência ativa em cada passo. Assim, cada solicitação fornece apenas uma nova posição sobre a qual amortizar a leitura dos pesos, enquanto a atenção também precisa ler o estado KV acumulado. Em lotes pequenos, a aritmética útil por byte costuma ser baixa o suficiente para que a largura de banda da memória se torne o recurso limitante. O usuário percebe o decode pela **latência entre tokens (ITL)** ou pela taxa correspondente do fluxo após o primeiro token.

A comparação necessária é a **intensidade aritmética**: operações realizadas por byte lido. Comparamos essa grandeza à razão entre a vazão aritmética máxima do acelerador e a largura de banda de sua memória. Se a carga oferecer poucas operações por byte, as unidades de computação poderiam terminar sua aritmética antes de a memória fornecer os dados necessários. A seção 6 transforma essa observação em um limite.

A distinção depende da carga de trabalho, não é absoluta. Prompts muito curtos podem não tornar o prefill inteiramente limitado pela computação; lotes grandes e kernels fundidos podem melhorar a utilização durante o decode; arquiteturas esparsas ou recorrentes alteram o tráfego de estado. Ainda assim, o modelo de dois regimes é uma primeira aproximação útil porque explica por que um prompt longo pode perturbar muitos fluxos de decode que, de outra forma, seriam regulares.

Um objetivo de nível de serviço pode restringir TTFT, ITL, um percentil de latência de ponta a ponta ou os três. Chat interativo, geração em lotes offline e geração de trajetórias de agentes atribuem pesos diferentes a essas métricas. O escalonador deve, portanto, maximizar o trabalho útil **sob as restrições escolhidas**, e não apenas apresentar a maior contagem agregada de tokens.

![VIZ m10/03 — dois regimes em uma solicitação](assets/modern-llms/en/module-10/m10_03_two_regimes.svg)
*Prefill constrói o estado do prompt com alta reutilização matricial; decode avança um token por vez e lê repetidamente os pesos mais KV. TTFT e ITL expõem as duas fases ao usuário.*

## 6. Exemplo resolvido B: o limite da largura de banda e o termo KV

Um cache pode caber confortavelmente e ainda assim ser caro de usar. Capacidade pergunta se os bytes podem permanecer residentes; largura de banda pergunta com que rapidez eles chegam à próxima computação. Uma região fixa da memória pode ser lida repetidamente sem crescer. Agora passamos da primeira pergunta para a segunda.

Considere um modelo bf16 de 8B com volume de pesos de 16 GB, a geometria acima de 128 KiB/token e largura de banda de memória de 3,35 TB/s, semelhante à de uma H100. Usaremos deliberadamente um modelo simples: um passo de decode lê os pesos uma vez e o estado KV residente uma vez. Ignorando a computação e todo o outro tráfego, o limite agregado de largura de banda é

$$
Q(B,N)\leq\frac{B\,BW}{W+B N b_{KV}},
$$

em que $B$ é o número de sequências ativas, $N$ o comprimento do contexto, $W$ os bytes dos pesos e $BW$ a largura de banda da memória. Para lote de tamanho um, isso se reduz a

$$
Q(1,N)\leq\frac{BW}{W+N b_{KV}}.
$$

O denominador conta bytes por passo segundo o padrão de acesso declarado; dividir a largura de banda por esse volume fornece passos por segundo. Cada passo produz um token para cada sequência ativa, o que explica o fator de lote no numerador. O tamanho armazenado se torna tráfego aqui porque assumimos explicitamente que todo o estado residente é lido uma vez por passo — não porque todo arranjo de cache necessariamente tenha esse padrão de acesso.

Com lote de tamanho um, os limites resultantes são:

| Contexto | Tráfego de cache por sequência | Limite com lote 1 |
|---:|---:|---:|
| 0 | 0 | **209,4 tok/s** |
| 8K | 1,0 GiB | **196,2 tok/s** |
| 128K | 16 GiB | **101,0 tok/s** |
| 1M | 122,1 GiB | **22,8 tok/s** |

Esses valores não são medições esperadas de tempo real. Eles omitem kernels, sincronização, tráfego de ativações, sobrecarga do escalonador e o fato de que nem toda implementação lê cada byte exatamente dessa maneira. Seu valor é diagnóstico: a equação mostra por que o limite cai à medida que o contexto cresce, embora os pesos não mudem.

A linha de contexto zero é uma referência apenas dos pesos, não um prompt utilizável. A linha de 1M exige 136,97 GiB para pesos mais KV, antes da reserva, e não cabe no dispositivo de 80 GiB pressuposto no exemplo de capacidade.

### Refinamento: o contexto também acrescenta FLOPs de atenção

Até aqui, a estimativa de largura de banda perguntou apenas quanto tempo leva para fornecer os dados. Um contexto mais longo também cria mais produtos escalares e acumulação de valores. Para identificar o recurso limitante, precisamos colocar lado a lado a aritmética e o tráfego do mesmo passo. Na expressão em lotes abaixo, cada sequência contribui com uma consulta nova, enquanto a leitura idealizada dos pesos é compartilhada pelo lote.

$$
 F_{\mathrm{decode}}\approx B(2P+4LH_qd_hN),\qquad
 I=\frac{F_{\mathrm{decode}}}{W+BNb_{KV}}.
$$

Aqui $P$ conta parâmetros e $H_q$ conta cabeças de consulta. A estimativa $2P$ cobre as projeções; o segundo termo conta QK e AV, com duas FLOPs por multiplicação e acumulação. $N$ conta as chaves visíveis à consulta atual, incluindo sua própria posição; o modelo não distingue a nova gravação KV das leituras posteriores. Softmax, normalização e operações auxiliares ficam de fora.

A intensidade aritmética $I$ mede operações por byte lido. Suponha pico de 990 TFLOP/s e largura de banda de 3,35 TB/s. A razão entre eles é o ponto de inflexão do roofline: a intensidade em que os tempos ideais de computação e memória coincidem. Abaixo dele, a memória leva mais tempo.

Para o exemplo de 8B com $B=1$, $L=32$, $H_q=32$, $d_h=128$ e $N=131072$, obtemos cerca de 84,7195 GFLOP por passo e 2,55334 FLOP/B. O ponto de inflexão do roofline é $990/3.35=295.522$ FLOP/B, cerca de 115,74 vezes maior. Considerar apenas $2P$ fornece 0,48222 FLOP/B e uma razão de 612,84: útil como **referência apenas das projeções**, mas incompleta como intensidade de decode. GQA reduz **cabeças KV** para armazenamento; a aritmética de atenção aqui usa **cabeças de consulta**.

Com sobreposição ideal, um passo leva pelo menos $\max(F/\mathrm{peak},\\,(W+BNb_{KV})/BW)$. Ambos os trabalhos precisam terminar: a aritmética e a entrega de suas entradas. Se houver sobreposição perfeita, o trabalho mais lento define o limite inferior. Somar os dois tempos descreveria, em vez disso, a execução serial sem sobreposição. Kernels reais acrescentam trabalho e tráfego, e uma execução concreta pode não alcançar sobreposição perfeita. O modelo identifica uma escala e um gargalo; ele não promete latência.

## 7. Economia dos lotes: quando amortizar os pesos deixa de contar toda a história

O processamento em lotes muda o que se obtém de uma passagem pelos pesos. Em vez de avançar uma sequência, o servidor avança várias, produzindo um token para cada uma no passo compartilhado. Isso pode elevar a vazão agregada sem reduzir o intervalo entre tokens para nenhum usuário individual.

Se o tráfego KV fosse zero, a vazão agregada cresceria inicialmente quase em linha reta com o tamanho do lote. Aqui, porém, cada sequência tem seu próprio estado de contexto; a reutilização de prefixos compartilhados fica para a §9. Os pesos são compartilhados entre solicitações, mas a leitura do histórico não. Por isso, o ganho desacelera à medida que o lote cresce.

Iguale o tráfego KV total ao volume dos pesos:

$$
B^*=\frac{W}{N b_{KV}}.
$$

Esse valor marca uma transição útil: abaixo de $B^*$, a leitura dos pesos domina o denominador; acima dele, o tráfego KV por solicitação controla cada vez mais o ganho. A igualdade identifica quais bytes dominam o passo, não quantas solicitações o dispositivo comporta nem quanta latência o usuário aceita.

No cenário didático, $B^*$ é aproximadamente 14,90 em 8K, 3,73 em 32K e 0,93 em 128K. Em 128K, uma sequência já traz aproximadamente tanto tráfego KV quanto os pesos. O processamento em lotes continua útil, mas deixa de se comportar como amortização gratuita dos pesos.

Com lote de 32 e contexto de 8K, o modelo prevê 2.128,7 tok/s, em vez dos 6.700 tok/s que seriam obtidos multiplicando por 32 o limite de lote unitário sem KV. A razão, cerca de 3,15×, é o “custo KV” neste cenário aritmético específico.

$Q$ é a vazão agregada. Com serviço igual, cada solicitação recebe $Q/B$: lote 32 fornece, portanto, 66,52 tok/s por solicitação, correspondendo a um passo ideal de 15,03 ms. O servidor conta todos os tokens que saem do lote; um usuário espera o próximo token de apenas uma sequência. Um tamanho de lote só é útil quando tanto esse intervalo percebido pelo usuário quanto a taxa agregada atendem ao objetivo de serviço.

Verifique a capacidade separadamente: o dispositivo hipotético de 80 GiB, descontados 16 GB de pesos e uma reserva de 8 GiB, comporta no máximo 57, 14 e 3 solicitações em 8K, 32K e 128K; não comporta nenhuma em 1M. A capacidade de 80 GiB é uma premissa didática explícita, não uma reinterpretação de toda especificação de H100.

![VIZ m10/04 — pontos de inflexão dos lotes conforme o contexto cresce](assets/modern-llms/en/module-10/m10_04_roofline_batch.png)
*Acima: o limite de largura de banda cai com o aumento do contexto. Abaixo: a vazão agregada cresce com o lote, mas a curva se dobra mais cedo nos contextos longos. Os losangos marcam tráfego KV igual ao dos pesos; os trechos pontilhados excedem a capacidade de memória declarada.*

## 8. PagedAttention: separar comprimento lógico de posicionamento físico

Um servidor ingênuo pode reservar um buffer KV contíguo por solicitação, dimensionado para o contexto máximo permitido. A política é simples e costuma desperdiçar memória. A maioria das solicitações termina antes do limite, as sequências crescem em ritmos diferentes e as regiões livres ficam fragmentadas. Pior: uma solicitação que precisa de mais um token pode não conseguir se expandir mesmo quando há memória suficiente em outro lugar.

PagedAttention substitui o buffer contíguo por uma tabela de blocos de tamanho fixo. As posições lógicas dos tokens continuam ordenadas, mas seus blocos físicos podem estar em qualquer lugar do pool. A solicitação recebe blocos à medida que cresce, não quando é admitida.

Nada disso encurta uma chave ou um valor individual. PagedAttention muda quando o espaço é alocado e onde é colocado, mantendo a representação de atenção escolhida. Sua economia difere da redução de cabeças KV do GQA ou do latente menor armazenado pelo MLA: aqui, menos bytes são reservados para trabalho que ainda não ocorreu.

O desperdício interno fica limitado à cauda não utilizada do último bloco. Com tamanho de bloco $P$, uma sequência desperdiça no máximo $P-1$ posições de token. Para contexto máximo de 32K, uma solicitação que contém atualmente 2K tokens desperdiçaria

$$
1-\frac{2{,}048}{32{,}768}=93.75\\%
$$

com reserva contígua integral. Essa sequência exata de 2048 tokens preenche páginas de 16 tokens sem desperdício. Considere outra carga: comprimentos médios de 2048, com restos uniformes módulo 16. A cauda não utilizada média é de 7,5 posições, portanto a razão entre posições não utilizadas esperadas e posições alocadas esperadas é aproximadamente

$$
\frac{(16-1)/2}{2048+(16-1)/2}\approx0.365\\%.
$$

Cada valor corresponde às próprias premissas. Eles não são medições universais do vLLM. O trabalho original sobre PagedAttention relatou desperdício de memória próximo de zero e melhorias de vazão de 2–4× sobre os sistemas comparados, mas o ganho obtido depende da distribuição de comprimentos, do tamanho do bloco, do escalonador e do hardware.

**Leia o denominador com atenção.** O cálculo para comprimentos variáveis divide as posições não utilizadas esperadas pelas posições alocadas esperadas; ele não calcula a média da fração de desperdício de cada solicitação. Dividir por 2048 mediria outra grandeza: a sobrecarga relativa à carga útil aproveitada (0,366%). A distinção vem da estatística relatada, não de um alocador diferente.

A alocação em blocos também permite **cópia na escrita** (*copy-on-write*). Duas ramificações podem apontar para os mesmos blocos completos do prefixo. Só é necessária uma cópia física quando uma ramificação precisa modificar um bloco parcial compartilhado. Isso importa para ramificações semelhantes a feixes (*beam search*), decodificação especulativa e qualquer fluxo de trabalho que bifurque um estado comum de conversa.

![VIZ m10/05 — páginas em vez de buffers contíguos](assets/modern-llms/en/module-10/m10_05_paged.svg)
*Sequências lógicas são mapeadas por tabelas de páginas para um pool de blocos compartilhado. O exemplo compara a reserva do comprimento máximo com a alocação sob demanda e mostra o compartilhamento de prefixos por cópia na escrita.*

## 9. Cache de prefixo: não reconstrua um início idêntico

Muitas solicitações começam com o mesmo material: uma instrução de sistema, um conjunto de demonstrações *few-shot*, um esquema de ferramenta, um documento longo ou um trecho anterior da conversa. Se a sequência de tokens e todas as configurações relevantes para a computação coincidirem, o estado KV correspondente pode ser construído uma vez e reutilizado.

A pergunta deixa de ser onde colocar o estado e passa a ser se é preciso construí-lo novamente. Na computação causal do módulo 3, o texto posterior não pode alterar as representações de um prefixo anterior idêntico. Portanto, o K/V de cada camada pode ser reutilizado. O novo sufixo ainda precisa construir suas próprias representações, e suas consultas de atenção ainda precisam consultar o prefixo armazenado.

É preciso distinguir estas duas coisas: evita-se reconstruir o início conhecido; não se evita calcular como a nova continuação usa esse início.

Considere 8192 tokens de entrada, dos quais 7680 já estão em cache e 512 ainda precisam ser processados. A estimativa apenas para projeções $2PN/\mathrm{peak}$ fornece 132,396 ms contra 8,275 ms, uma razão de 16. Reutilizar um prefixo não elimina a atenção das consultas do sufixo a esse prefixo. Com comprimento de sufixo $S$ e comprimento armazenado $C$, o custo da atenção causal é:

$$
 F_{\mathrm{prefill}}\approx 2PS+
 2LH_qd_h\big[(C+S)(C+S+1)-C(C+1)\big].
$$

A primeira consulta nova pode ver todas as posições armazenadas e a si própria. A seguinte também pode ver a primeira posição do sufixo, e cada consulta posterior ganha mais uma chave visível. Somando essas linhas crescentes, obtemos $\sum_{j=1}^{S}(C+j)=CS+S(S+1)/2$ pares consulta–chave permitidos.

O termo entre colchetes $(C+S)(C+S+1)-C(C+1)$ é **duas vezes** essa contagem: ele remove o trabalho já concluído de atenção interna ao prefixo do total causal da sequência completa. Cada par custa $4LH_qd_h$ FLOPs para QK e AV, restando o fator $2LH_qd_h$ quando aplicado ao termo entre colchetes. Softmax e sobrecarga continuam excluídos.

Para 32 camadas, 32 cabeças de consulta, dimensão 128 e 990 TFLOP/s, o prefill completo leva 150,168 ms e o sufixo com cache leva 10,427 ms: uma razão de **14,402**. O ganho é menor que a razão de comprimentos considerada apenas para projeções, porque o sufixo curto ainda presta atenção a um prefixo longo. Continuam sendo estimativas aritméticas. Transferência de KV, busca, filas e FLOP/s efetivamente alcançados determinam o TTFT observado.

APIs públicas agora expõem regras de cache para correspondência, retenção, gravações e leituras. A seção 16 traz o exemplo da OpenAI. O [Kimi K3](https://www.kimi.ai/blog/kimi-k3) também cobra separadamente por acertos de cache; a Moonshot informa mais de 90% de acertos em suas cargas de programação. Essa é uma observação específica de um serviço, não uma previsão para o tráfego de outro aplicativo.

A correspondência exata do prefixo leva a uma regra prática para organizar prompts: coloque primeiro instruções estáveis e documentos reutilizáveis e deixe o material específico da solicitação para o fim. A regra tem limites. Um provedor ou mecanismo pode calcular hashes dos blocos de outra forma, incluir configurações do modelo na chave do cache, impor comprimento mínimo ou tempo de vida (TTL), restringir o escopo de compartilhamento ou invalidar entradas quando imagens, ferramentas ou versões do modelo mudarem. A documentação pertinente precisa, portanto, ser lida como parte do contrato de atendimento.

A exigência de correspondência exata decorre do modelo, não apenas da implementação do cache. No módulo 3, cada posição adquiriu uma representação contextual; camadas posteriores projetaram essa representação em suas próprias chaves e valores. Assim, os mesmos IDs de tokens após contextos anteriores diferentes não precisam produzir o mesmo K/V. Comparar apenas o texto local do bloco não basta para identificar o estado a reutilizar.

A chave do cache precisa distinguir o modelo e seus adaptadores, a configuração posicional e o prefixo precedente; o escopo de compartilhamento é um contrato separado.

Mesmo com reutilização, há custo de leitura. Durante o decode posterior com atenção completa, as consultas ainda acessam o início armazenado. O tráfego KV contabilizado nas §§6–7 permanece mesmo quando o estado inicial veio de um acerto de cache. Cache de prefixo economiza a construção repetida; não torna gratuita a leitura de um histórico longo.

O cache de prefixo ajuda pouco quando a parte comum é pequena, a tokenização difere ou cada solicitação traz contexto próprio. Um cache local ao processo também é limitado pela memória e pelo tempo de vida desse processo. O próximo passo é tornar o estado portátil para além de uma única instância do mecanismo.

![VIZ m10/06 — a organização do prompt determina a reutilização](assets/modern-llms/en/module-10/m10_06_prefix.svg)
*Componentes estáveis do prompt formam um prefixo reutilizável; o material variável fica no fim. O diagrama mostra a redução aritmética de 8K para 512 e a exigência de correspondência exata.*

## 10. Posicionamento em camadas: quando a HBM é apenas o primeiro nível

Um prefixo útil pode sobreviver à solicitação que o criou. Quando aguarda uma possível reutilização em vez de participar do passo atual, mantê-lo na escassa HBM se torna uma decisão separada. O sistema pode liberá-lo e recalculá-lo mais tarde ou preservá-lo em outra camada e restaurá-lo quando necessário. A segunda opção cria uma hierarquia como

$$
\text{HBM}\rightarrow\text{DRAM da CPU}\rightarrow\text{SSD local}\rightarrow\text{armazenamento remoto}.
$$

Mover os dados para camadas mais distantes oferece mais armazenamento, mas acrescenta latência de transferência e custo de largura de banda. Para um bloco aguardando uma solicitação futura, a comparação relevante é o custo esperado de reconstruí-lo contra o custo de gravá-lo, mantê-lo e restaurá-lo. A probabilidade de reutilização importa porque uma computação economizada só tem valor se o bloco voltar a ser necessário.

O contexto ativo tem outro padrão de acesso. Se o decode com atenção completa precisa de um bloco em cada passo, uma camada de armazenamento mais lenta não elimina essa demanda. O caminho de transferência e qualquer sobreposição com a computação passam a fazer parte do limite de velocidade. Portanto, uma hierarquia precisa de uma política para decidir quais dados ficam próximos e quando os demais retornam; descarregar dados, por si só, não acelera o processo.

**LMCache** separa o armazenamento e a transferência de KV de um mecanismo específico de inferência. Uma implantação pode usar memória da CPU ou disco no mesmo nó, um servidor LMCache separado compartilhado por várias instâncias vLLM ou serviços externos como Redis/Valkey, Mooncake, armazenamento compatível com S3, NIXL ou GDS. Algumas configurações reutilizam prefixos exatos; CacheBlend estende a ideia a blocos selecionados que reaparecem em posições diferentes com recomputação parcial. Esse é um problema mais amplo que a reutilização exata da §9: o fragmento agora tem um contexto ao redor diferente e algum trabalho é necessário para reconciliá-lo com esse contexto. O método não torna K/V independente do histórico anterior. Ele combina trabalho retido com computação nova selecionada. A abstração importante é que KV se torna dado gerenciado, em vez de um tensor privado pertencente a um único kernel de atenção.

**Mooncake** aplica essa ideia na escala de uma plataforma distribuída. No sistema Kimi publicado, prefill e decode são separados, recursos ociosos de memória da CPU e de armazenamento formam um pool global de KV e um mecanismo de transferência move o estado pela rede. O escalonador considera objetivos de nível de serviço e pode rejeitar solicitações antecipadamente quando a capacidade disponível não puder atendê-los. No artigo FAST 2025, os autores relatam capacidade efetiva de atendimento 59–498% maior em seus experimentos guiados por rastros, mantendo os SLOs escolhidos, operação em milhares de nós e mais de 100 bilhões de tokens atendidos por dia. Esses resultados correspondem ao sistema e às cargas de trabalho dos autores, não são fatores genéricos para qualquer cluster.

O anúncio do CMX pela NVIDIA, em 16 de março de 2026, descreve uma camada de memória de contexto baseada em hardware e rede, construída em torno de BlueField-4 e Spectrum-X para o ecossistema Vera Rubin. A NVIDIA relata até 5× mais tokens por segundo e eficiência energética em comparação com um projeto de armazenamento convencional escolhido. Na data de referência do curso, esse número é uma projeção do fornecedor para uma plataforma futura específica, não um resultado H100 amplamente reproduzido.

O princípio de sistemas permanece estável mesmo quando os produtos mudam: um estado de contexto grande precisa de uma política explícita de posicionamento, um caminho de transferência e uma decisão sobre se buscar ou recalcular custa menos.

![VIZ m10/07 — uma hierarquia para o estado de contexto](assets/modern-llms/en/module-10/m10_07_tiered.svg)
*KV percorre HBM, memória da CPU, armazenamento local e armazenamento remoto. LMCache e Mooncake fornecem camadas de software; CMX representa uma extensão da mesma hierarquia orientada a hardware.*

## 11. Separação de prefill e decode: cada fase com seu próprio grupo

O posicionamento decide onde o estado reside; o escalonamento decide quando uma solicitação pode usar o acelerador. Volte às fases da §5. Um prefill longo em uma fila compartilhada pode atrasar fluxos de decode ativos mesmo quando seus estados já estão residentes. Esses usuários aguardam o próximo token de saída, não o processamento de seus próprios prompts.

Para isolar esse efeito de escalonamento, recuemos da estimativa da §9, que inclui atenção, para duas estimativas deliberadamente limitadas: prefill apenas de projeções em 132,396 ms e decode apenas de leitura dos pesos em 4,776 ms. A soma serial, 137,172 ms, limita o trabalho selecionado; não é uma previsão da interrupção. Restringimos a contabilidade para expor a ordem de execução, não encontramos uma forma mais rápida de realizar o mesmo cálculo completo.

O **prefill em blocos** permite ao escalonador inserir passos de decode entre segmentos do prompt. As projeções de 512 tokens levam 8,275 ms, então as duas estimativas selecionadas somam 13,051 ms. Blocos de mesmo tamanho não têm o mesmo custo quando a atenção é incluída: os blocos posteriores veem mais histórico. O notebook verifica que os 16 blocos somam todo o trabalho do prefill; a estimativa do último bloco, incluindo atenção, é de 10,427 ms.

O trabalho do prefill não desapareceu; foi dividido e intercalado para que o escalonador possa avançar outros fluxos entre segmentos do prompt. Ao contrário de um acerto de cache de prefixo, o particionamento não elimina trabalho já conhecido do cálculo. Seu benefício é outra distribuição do tempo de espera: uma resposta em andamento não precisa aguardar a conclusão do prompt novo inteiro.

Uma escolha adicional muda onde a computação ocorre, não apenas o tamanho dos segmentos: a **separação entre prefill e decode** atribui as fases a grupos distintos de trabalhadores. Trabalhadores de prefill podem ser configurados para grandes operações matriciais de prompts e vazão; trabalhadores de decode podem ser configurados para ITL baixo e largura de banda de memória. O estado KV é transferido entre os grupos após o prefill. Cada grupo pode usar um grau diferente de paralelismo tensorial, política de admissão e estratégia de processamento em lotes.

A separação tem custos. A transferência de KV entra no caminho crítico, o escalonador precisa saber onde cada bloco reside e a contrapressão da rede passa a fazer parte da admissão de solicitações. Para cargas pequenas ou prompts curtos, um único grupo com processamento contínuo em lotes e prefill em blocos pode ser mais simples e rápido.

### Exemplos de implementação

Em 11 de outubro de 2026, a documentação estável do vLLM ainda classifica o prefill separado como experimental, embora exponha vários conectores KV e ajuste independente de TTFT/ITL. NVIDIA Dynamo 1.0, lançado em 16 de março de 2026, orquestra vLLM, SGLang e TensorRT-LLM, usa NIXL para movimentação de dados e encaminha solicitações considerando a localidade de KV. A NVIDIA relata até 7× mais solicitações atendidas em Blackwell numa configuração específica de DeepSeek-R1 do SemiAnalysis InferenceX. Esse número pertence à infraestrutura e ao protocolo declarados; não é um multiplicador universal do benefício da separação de fases.

> **Conexão com a infraestrutura de RL.** Este módulo se concentra em inferência interativa e de serviços. Geração de trajetórias em grande escala, separação entre ator e aprendiz, defasagem da política e filas assíncronas são desenvolvidas em *RL para LLMs*, módulo 12. As mesmas primitivas de memória e escalonamento reaparecem ali sob outro perfil de carga.

![VIZ m10/08 — grupos separados para regimes separados](assets/modern-llms/en/module-10/m10_08_pd_disagg.svg)
*O grupo de prefill constrói o estado, a camada de transferência move KV e o grupo de decode avança os fluxos. O painel inferior compara a interferência monolítica com a execução em blocos no cenário didático.*

## 12. Código (nível 1): geometria, largura de banda e páginas privadas

Comece com três objetos pequenos. `KVGeometry` conta bytes; `decode_bandwidth_ceiling` retorna tokens agregados por segundo; `PagedKV` aloca páginas privadas à medida que uma sequência cresce. Ele **não compartilha prefixos**. `PagedKVPool` do notebook acrescenta contagens de referências, cópia na escrita e atomicidade diante de falha de alocação.

```python
"""Lecture-level geometry, bandwidth bound, and private page allocation."""
from dataclasses import dataclass, field
import math

def count(value, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"expected an integer >= {minimum}")
    return value

@dataclass(frozen=True)
class KVGeometry:
    attention_layers: int
    kv_heads: int
    head_dim: int
    bytes_per_element: int = 2

    def __post_init__(self):
        for value in (self.attention_layers, self.kv_heads, self.head_dim, self.bytes_per_element):
            count(value, 1)

    @property
    def bytes_per_token(self):
        return 2 * self.attention_layers * self.kv_heads * self.head_dim * self.bytes_per_element

def decode_bandwidth_ceiling(context_tokens, weight_bytes, geometry, bandwidth_Bps,
                             batch_size=1, kv_scale=1.0):
    """Aggregate tok/s, assuming one weight read and one KV read per step."""
    count(context_tokens); count(weight_bytes, 1); count(batch_size, 1)
    for value in (bandwidth_Bps, kv_scale):
        if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
            raise ValueError("bandwidth and scale must be positive and finite")
    kv = geometry.bytes_per_token * context_tokens * batch_size * kv_scale
    if not math.isclose(kv, round(kv), rel_tol=0, abs_tol=1e-9):
        raise ValueError("the scaled payload must contain an integer number of bytes")
    return batch_size * bandwidth_Bps / (weight_bytes + round(kv))

@dataclass
class PagedKV:
    """Private logical pages only; the notebook adds sharing and copy-on-write."""
    n_blocks: int
    block_size: int = 16
    free: list = field(init=False)
    tables: dict = field(default_factory=dict, init=False)
    lengths: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        count(self.n_blocks, 1); count(self.block_size, 1)
        self.free = list(range(self.n_blocks - 1, -1, -1))

    def append_to(self, seq_id, total_tokens):
        count(total_tokens)
        hash(seq_id)
        if total_tokens < self.lengths.get(seq_id, 0):
            raise ValueError("append_to cannot shorten a sequence")
        table = self.tables.get(seq_id, [])
        needed = (total_tokens + self.block_size - 1) // self.block_size - len(table)
        if needed > len(self.free):
            raise MemoryError("not enough free blocks")
        self.tables.setdefault(seq_id, table)
        table.extend(self.free.pop() for _ in range(needed))
        self.lengths[seq_id] = total_tokens

    def release(self, seq_id):
        self.free.extend(self.tables.pop(seq_id))
        del self.lengths[seq_id]

```

Confira que 2048 tokens preenchem exatamente 128 páginas de tamanho 16 e que uma falha de alocação deixa todas as tabelas inalteradas. O mesmo código mínimo está incorporado e é executado no notebook.

A próxima ponte armazena tensores K/V reais em uma janela limitada. Sua verificação de atenção usa uma consulta por vez; atenção com várias consultas em blocos precisa de sua própria máscara e acesso às posições anteriores. A reversão só é válida dentro do intervalo mantido e não recupera um prefixo removido. O avanço da janela nunca redefine as posições absolutas.

### NumPy → PyTorch · B17 — Cache KV limitado: anexação, janela e reversão

O cache armazena K/V junto com um intervalo de posições absolutas. Uma janela limitada remove fisicamente o prefixo antigo, enquanto a reversão trunca apenas o sufixo mantido.

```python
import numpy as np
import torch
import torch.nn.functional as F
```

#### 1. Implementação explícita em NumPy

```python
class NumpyKVCacheExplicit:

    def __init__(self, *, window: int | None = None) -> None:
        if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
            raise ValueError("window must be a positive integer or None")
        self.window = window
        self.k = self.v = None
        self.start_pos = self.next_pos = 0

    def append(self, k_new, v_new):
        k_new, v_new = np.asarray(k_new), np.asarray(v_new)
        if k_new.ndim != 4 or k_new.shape != v_new.shape or min(k_new.shape) <= 0:
            raise ValueError("K and V need the same non-empty [B,H,T,D] shape")
        if k_new.dtype != v_new.dtype or not np.issubdtype(k_new.dtype, np.floating):
            raise ValueError("K and V need the same floating dtype")
        if self.k is not None:
            if self.k.shape[:2] + self.k.shape[3:] != k_new.shape[:2] + k_new.shape[3:]:
                raise ValueError("cache geometry changed")
            if self.k.dtype != k_new.dtype:
                raise ValueError("cache dtype changed")
        # Validate first; keep old state intact if an input is rejected.
        k = k_new.copy() if self.k is None else np.concatenate([self.k, k_new], axis=-2)
        v = v_new.copy() if self.v is None else np.concatenate([self.v, v_new], axis=-2)
        drop = max(0, k.shape[-2] - self.window) if self.window is not None else 0
        # A slice alone retains its backing allocation. Make owned bounded copies.
        self.k = k[..., drop:, :].copy() if drop else k
        self.v = v[..., drop:, :].copy() if drop else v
        self.start_pos += drop
        self.next_pos += k_new.shape[-2]
        return self.k, self.v

    def truncate(self, absolute_end: int) -> None:
        if isinstance(absolute_end, bool) or not isinstance(absolute_end, int):
            raise ValueError("absolute_end must be an integer")
        if not self.start_pos <= absolute_end <= self.next_pos:
            raise ValueError("rollback lies outside the retained interval")
        keep = absolute_end - self.start_pos
        if self.k is not None:
            self.k = self.k[..., :keep, :].copy()
            self.v = self.v[..., :keep, :].copy()
        self.next_pos = absolute_end

    @property
    def positions(self):
        return np.arange(self.start_pos, self.next_pos, dtype=np.int64)
```

A implementação mínima do cache expõe três partes do estado: os tensores K/V mantidos, a posição absoluta do primeiro token mantido e a próxima posição para anexação. Depois da remoção, uma cópia própria libera a referência deste contêiner ao buffer de origem antigo; apenas criar uma fatia o manteria alocado.

#### 2. A mesma matemática com operações explícitas do PyTorch

```python
class TorchKVCacheExplicit:

    def __init__(self, *, window: int | None = None) -> None:
        if window is not None and (isinstance(window, bool) or not isinstance(window, int) or window <= 0):
            raise ValueError("window must be a positive integer or None")
        self.window = window
        self.k = self.v = None
        self.start_pos = self.next_pos = 0

    def append(self, k_new, v_new):
        if not isinstance(k_new, torch.Tensor) or not isinstance(v_new, torch.Tensor):
            raise TypeError("K and V must be tensors")
        if k_new.ndim != 4 or k_new.shape != v_new.shape or min(k_new.shape) <= 0:
            raise ValueError("K and V need the same non-empty [B,H,T,D] shape")
        if k_new.dtype != v_new.dtype or k_new.device != v_new.device or not k_new.is_floating_point():
            raise ValueError("K and V need the same floating dtype and device")
        if k_new.requires_grad or v_new.requires_grad:
            raise ValueError("this cache is for inference; detach inputs first")
        if self.k is not None:
            if self.k.shape[:2] + self.k.shape[3:] != k_new.shape[:2] + k_new.shape[3:]:
                raise ValueError("cache geometry changed")
            if self.k.dtype != k_new.dtype or self.k.device != k_new.device:
                raise ValueError("cache dtype or device changed")
        # Validate first; keep old state intact if an input is rejected.
        k = k_new.clone() if self.k is None else torch.cat([self.k, k_new], dim=-2)
        v = v_new.clone() if self.v is None else torch.cat([self.v, v_new], dim=-2)
        drop = max(0, k.shape[-2] - self.window) if self.window is not None else 0
        # A slice alone retains its backing allocation. Make owned bounded copies.
        self.k = k[..., drop:, :].clone() if drop else k
        self.v = v[..., drop:, :].clone() if drop else v
        self.start_pos += drop
        self.next_pos += k_new.shape[-2]
        return self.k, self.v

    def truncate(self, absolute_end: int) -> None:
        if isinstance(absolute_end, bool) or not isinstance(absolute_end, int):
            raise ValueError("absolute_end must be an integer")
        if not self.start_pos <= absolute_end <= self.next_pos:
            raise ValueError("rollback lies outside the retained interval")
        keep = absolute_end - self.start_pos
        if self.k is not None:
            self.k = self.k[..., :keep, :].clone()
            self.v = self.v[..., :keep, :].clone()
        self.next_pos = absolute_end

    @property
    def positions(self):
        device = self.k.device if self.k is not None else None
        return torch.arange(self.start_pos, self.next_pos, dtype=torch.long, device=device)
```

A versão com tensores valida tipo e dispositivo e então mantém a janela em memória própria. Este contêiner exclusivo para inferência rejeita entradas rastreadas para gradientes. Um mecanismo de atendimento normalmente usa páginas ou buffers pré-alocados; a concatenação temporária deste exemplo pode exceder o volume da janela final.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Anexação | `np.concatenate` | `torch.cat` |
| Janela física | fatia + cópia própria | fatia + clone |
| Posições absolutas | inteiros Python | inteiros Python e estado tensorial |
| Reversão | trunca o sufixo mantido | mesmo contrato |
| Alocação de armazenamento | contêiner de referências com cópia | mecanismos costumam usar buffer ou pool de blocos |

**Verificação executável de equivalência e casos extremos**

```python
np_cache = NumpyKVCacheExplicit(window=3); t_cache = TorchKVCacheExplicit(window=3)
for value in range(5):
    k_np = np.full((1,1,1,2), value, dtype=np.float64); v_np = k_np + 100
    np_cache.append(k_np, v_np); t_cache.append(torch.tensor(k_np), torch.tensor(v_np))
np.testing.assert_allclose(np_cache.k, t_cache.k.numpy())
np.testing.assert_array_equal(np_cache.positions, t_cache.positions.numpy())
assert (np_cache.start_pos, np_cache.next_pos) == (2,5)
np_cache.truncate(4); t_cache.truncate(4)
np.testing.assert_allclose(np_cache.k, t_cache.k.numpy())
rng = np.random.default_rng(17)
keys = rng.standard_normal((1,1,6,4)); values = rng.standard_normal((1,1,6,4)); queries = rng.standard_normal((1,1,6,4))
cache = TorchKVCacheExplicit(window=3)
for step in range(6):
    cache.append(torch.tensor(keys[..., step:step+1, :]), torch.tensor(values[..., step:step+1, :]))
    cached = F.scaled_dot_product_attention(torch.tensor(queries[..., step:step+1, :]), cache.k, cache.v)
    lo = max(0, step - 2)
    full = F.scaled_dot_product_attention(torch.tensor(queries[..., step:step+1, :]), torch.tensor(keys[..., lo:step+1, :]), torch.tensor(values[..., lo:step+1, :]))
    torch.testing.assert_close(cached, full)

# Rejected input must not mutate state; rollback cannot resurrect evicted tokens.
for cache_type, convert in ((NumpyKVCacheExplicit, np.asarray), (TorchKVCacheExplicit, torch.tensor)):
    c = cache_type(window=3)
    c.truncate(0)
    x = convert(np.ones((1,1,5,2), dtype=np.float64))
    c.append(x,x)
    assert (c.start_pos,c.next_pos) == (2,5)
    for bad in (-1,1,6,2.5,True):
        try: c.truncate(bad)
        except ValueError: pass
        else: raise AssertionError("invalid rollback accepted")
    assert (c.start_pos,c.next_pos) == (2,5)
    try: c.append(convert(np.zeros((1,2,1,2))),convert(np.zeros((1,2,1,2))))
    except ValueError: pass
    else: raise AssertionError("geometry change accepted")
    c.truncate(2)
    assert c.k.shape[-2] == 0
    c.append(convert(np.ones((1,1,1,2))),convert(np.ones((1,1,1,2))))
    assert (c.start_pos,c.next_pos) == (2,3)
    for window in (0,-1,2.5,True):
        try: cache_type(window=window)
        except ValueError: pass
        else: raise AssertionError("invalid window accepted")
a = NumpyKVCacheExplicit(window=3)
a.append(np.ones((1,1,10,2)),np.ones((1,1,10,2)))
assert a.k.flags.owndata and a.k.nbytes == 3*2*8
t = TorchKVCacheExplicit(window=3)
t.append(torch.ones(1,1,10,2),torch.ones(1,1,10,2))
assert t.k.untyped_storage().nbytes() == t.k.numel()*t.k.element_size()

print("B17 window, ownership, rollback, and invalid inputs: PASS")
```

Arquivo executável completo: `m10_cache_bridges.py`

## 14. Compressão I: a remoção determina qual histórico continua existindo

Quando nem mesmo uma hierarquia de memória permite manter todo o estado, o servidor pode conservar apenas um subconjunto das posições. Esta é a forma mais forte de compressão: depois que uma entrada KV é removida, recuperá-la exige recalcular o prefixo relevante.

**StreamingLLM** mantém um pequeno conjunto de tokens iniciais que funcionam como sumidouros de atenção, junto com uma janela deslizante recente. A regra é barata e previsível. **H2O** mantém tokens recentes e os mais acessados, com grande massa de atenção acumulada. **SnapKV** estima a importância dos tokens do prompt a partir de uma janela de observação. Ada-KV e PyramidKV distribuem um orçamento limitado de cache retido entre cabeças ou camadas.

**Selecionar páginas para leitura** é uma operação diferente. [QUEST](https://arxiv.org/html/2406.10774v2) mantém todas as entradas KV e usa a consulta atual junto com resumos das chaves para escolher páginas para atenção aproximada. Reduz o tráfego neste passo, não o histórico armazenado; uma página ignorada agora pode ser útil à consulta seguinte. É preciso avaliar tanto a sobrecarga da seleção quanto o erro de aproximação.

Nenhuma política é sempre a melhor. O notebook usa um exemplo determinístico de 16 posições com orçamento de oito. A regra simplificada de maior massa mantém $\\{0,1,2,5,7,8,14,15\\}$, enquanto uma regra posicional “quatro primeiras e quatro últimas” mantém $\\{0,1,2,3,12,13,14,15\\}$ e perde os itens mais acessados $\\{5,7,8\\}$. O exemplo não prova que H2O seja melhor em geral; demonstra a diferença entre decisões sensíveis ao conteúdo e decisões baseadas apenas na posição.

Resultados publicados em 2025–2026 acrescentam duas ressalvas. Cargas de raciocínio podem ser especialmente sensíveis à remoção, e a compressão pode alongar a cadeia de raciocínio gerada mesmo quando a precisão final é preservada. Outra linha de trabalho mostra que proteger as fronteiras estruturais do prompt pode importar tanto quanto a regra de pontuação. A avaliação precisa, portanto, incluir o formato real do prompt, decodificação longa e o custo total de tokens gerados — não apenas a precisão de recuperação em um benchmark curto.

A regra de maior massa do notebook classifica um vetor de pontuações fornecido. Ela não é H2O completo: não atualiza pontuações on-line nem mantém uma cota separada para tokens recentes. A demonstração de projeto mede **erro da saída de atenção**, em vez da norma do K/V mantido, e inclui uma mudança na consulta que torna a importância histórica enganosa.

## 15. Compressão II: quantização, baixo posto e ordem das operações

A remoção reduz o número de posições. A quantização mantém as posições, mas representa cada uma com menos bits.

**KIVI** usa quantização assimétrica de 2 bits: as chaves são quantizadas por canal e os valores por token. O artigo relata até 2,6× menos memória de pico incluindo os pesos, lotes até 4× maiores e vazão 2,35–3,47× maior nas cargas avaliadas. Esses fatores são menores que a razão bruta 16/2 porque o sistema ainda armazena pesos, escalas, metadados e uma janela residual de precisão total, além de pagar a sobrecarga dos kernels.

**TurboQuant** trata a compressão KV como quantização vetorial em fluxo. PolarQuant transforma vetores em uma representação adequada à quantização, enquanto QJL corrige estimativas de produtos escalares. O artigo relata um regime quase sem perdas em torno de 3,5 bits por canal e pequena degradação em 2,5 bits. Separadamente, o Google Research relata cálculo de logits de atenção até 8× mais rápido com chaves de quatro bits do que com chaves de 32 bits sem quantização em H100. Esse resultado diz respeito a uma operação, não à vazão do modelo inteiro.

O notebook faz uma pergunta mais simples: como o armazenamento ideal de três bits mudaria o limite de largura de banda? Escalonar o volume KV por $3/16$ reduz 128 KiB por token a 24 KiB. Em contexto de 128K, o limite sobe de cerca de 101 para **174 tokens/s**. Essa estimativa exclui metadados e sobrecarga dos kernels de quantização e não faz afirmações sobre a qualidade da saída; uso real de memória, velocidade e qualidade precisam ser medidos em conjunto.

Métodos de baixo posto alteram o tamanho da representação, em vez de apenas os bits por coordenada: os vetores armazenados podem estar próximos de um subespaço de menor dimensão. Essa é uma forma de compressão diferente, não uma garantia de qualidade inalterada do modelo. Pode ser atraente quando o custo de projeção e os kernels de reconstrução estão bem otimizados, mas o posto depende da carga e da camada.

Antes de escolher uma alavanca, pergunte quais decisões ainda estão abertas. A arquitetura pode ser escolhida ao projetar ou selecionar o modelo. Depois que o checkpoint está definido, não se pode simplesmente substituir a atenção convencional por GQA ou MLA por meio de uma opção do serviço: a execução precisa respeitar a estrutura dos pesos escolhidos. As opções restantes dizem respeito às representações aceitas e ao tratamento do estado que o modelo realmente produz.

Com esse limite em mente, a ordem prática das alavancas é útil:

1. **arquitetura** — reduzir o estado criado pelo modelo por meio de GQA, MLA ou outro mecanismo;
2. **quantização ou baixo posto** — manter as posições e reduzir os bytes por posição;
3. **posicionamento** — mover estado menos acessado para uma camada mais lenta;
4. **remoção** — eliminar posições apenas quando as alavancas anteriores forem insuficientes.

Essa ordem não é um teorema. É uma ordenação por risco: as etapas posteriores têm mais chance de tornar indisponíveis informações específicas de longo alcance.

> **Aprofundamento opcional.** O raciocínio de taxa-distorção e a distinção entre codificação com perdas e distorção orientada à tarefa são desenvolvidos em *Teoria da Informação para ML*, módulos 6–7. Este módulo usa apenas a consequência de engenharia: menos bits aumentam a capacidade ao custo de erro controlado na representação.

![VIZ m10/09 — a escala de compressão](assets/modern-llms/en/module-10/m10_09_compression.svg)
*Quatro alavancas diferentes atuam em quatro grandezas diferentes: arquitetura muda a definição do estado, quantização muda os bytes por coordenada, posicionamento muda o local e remoção muda o conjunto de posições mantidas.*

## 16. Mecanismos e contratos de cache: um mapa datado, não uma classificação permanente

O software de atendimento muda mais rápido que a aritmética. Um mapa útil, portanto, descreve responsabilidades em vez de declarar um único vencedor.

| Camada | Sistemas representativos | Responsabilidade principal |
|---|---|---|
| mecanismo de execução | vLLM, SGLang, TensorRT-LLM | kernels, processamento em lotes, KV paginado, execução específica do modelo |
| reutilização e transferência | LMCache, Mooncake Store, conectores NIXL | armazenamento externo de KV, movimentação e compartilhamento |
| orquestração | NVIDIA Dynamo e plataformas semelhantes | roteamento, localidade, admissão, implantação de vários mecanismos |
| contrato de API pública | OpenAI, Anthropic, Kimi e outros | semântica da chave de cache, duração, tamanho mínimo, cobrança |

vLLM combina gerenciamento paginado de KV, processamento contínuo em lotes, prefill em blocos, cache de prefixo, KV quantizado e prefill separado experimental. SGLang enfatiza RadixAttention, execução estruturada e reutilização agressiva. TensorRT-LLM integra-se estreitamente aos kernels e às ferramentas de implantação da NVIDIA. LMCache e Mooncake estendem o cache para além do processo de um mecanismo. Dynamo coordena vários mecanismos e transportes, em vez de substituí-los.

A camada de API pública merece atenção separada. Um provedor pode oferecer cache de prompt sem revelar seu alocador, cobrar gravações e leituras de maneiras diferentes e mudar o tempo de vida do cache ou a compatibilidade com modelos. Para uma análise de custos reproduzível, registre junto ao resultado o provedor, a versão do modelo, a data, as condições do cache e a tabela de preços.

Na verificação de 11 de outubro de 2026, o [guia de cache da OpenAI](https://developers.openai.com/api/docs/guides/prompt-caching) documenta limites explícitos, mínimo de 1024 tokens visíveis e duração de 30 minutos, renovada por gravações ou reutilização para GPT-5.6 e posteriores. Gravações custam 1,25 vez o preço base de entrada; leituras geralmente custam 0,1, ou 0,05 para GPT-6.1 Sol. Portanto, a fatura depende de gravações, leituras e tokens sem cache, não de um único desconto.

Estado híbrido acrescenta outro tipo de contrato. Na [implementação do Kimi K3 no vLLM](https://vllm.ai/blog/2026-07-27-k3), o estado MLA por token é associado a checkpoints KDA selecionados: o estado recorrente não pode ser armazenado em cache de modo barato a cada token. O layout e os metadados de transferência precisam preservar os dois componentes.

Para o [layout compatível com DeepSeek V4](https://vllm.ai/blog/2026-04-24-deepseek-v4), o vLLM fornece uma estimativa de 9,62 GiB em bf16 para 1M, combinando estado comprimido e local. Trata-se de uma estimativa de um layout específico, não de um número obtido inserindo a quantidade de cabeças KV na equação GQA. Registre quais componentes e qual convenção de comprimento de sequência a estimativa inclui.

## 17. Como ler o passaporte de inferência de um modelo

Antes de estimar a capacidade de atendimento, reúna um passaporte de inferência conciso.

**Arquitetura e estado**

- número de camadas de atenção;
- tipo de atenção por camada: MHA, GQA, MLA, esparsa, recorrente ou híbrida;
- cabeças KV, dimensão da cabeça, dimensões latentes e qualquer estado recorrente mantido;
- tipo de dado do cache ou esquema de quantização, tamanho dos grupos, escalas e janela residual.

**Execução e hardware**

- formato dos pesos e volume ocupado por eles;
- acelerador de destino, capacidade HBM, largura de banda da memória e interconexão;
- graus de paralelismo tensorial, em pipeline e de especialistas;
- kernels compatíveis e versão do mecanismo.

**Carga de trabalho e objetivos**

- distribuições de comprimentos de entrada e saída, em vez de um único máximo;
- concorrência e processo de chegada;
- distribuição de acertos de prefixo e escopo de compartilhamento;
- percentis dos SLOs de TTFT/ITL ou de ponta a ponta;
- perda de qualidade aceitável devido à compressão.

**Posicionamento e ciclo de vida**

- tamanho de bloco, chave do cache, tempo de vida e regras de invalidação;
- camadas HBM/CPU/SSD/remota e largura de banda de transferência;
- comportamento após reinicializações do mecanismo e mudanças de versão do modelo;
- controle de admissão e política de sobrecarga.

Só depois de conhecido esse passaporte uma fórmula como $2L H_{kv}d_hb$ se torna uma estimativa operacional. A indicação nominal de “contexto de 1M” não informa, por si só, concorrência, latência ou custo.

## 20. Principais conclusões e fontes

![VIZ m10/10 — inferência eficiente em uma página](assets/modern-llms/en/module-10/m10_10_cheatsheet.svg)
*O módulo em um diagrama: geometria KV, limite de largura de banda, pontos de inflexão dos lotes, alocação paginada, reutilização de prefixo, posicionamento em camadas, separação de fases e compressão.*

**A geometria KV vem primeiro.** Para atenção convencional,

$$
b_{KV}=2LH_{kv}d_hb.
$$

A sequência didática fornece 2.560, 320 e 128 KiB/token para as configurações MHA/GQA e 68,625 KiB/token para a geometria MLA separada. Um modelo híbrido exige inventário do estado realmente armazenado antes de qualquer cálculo de capacidade.

**O contexto reduz o limite imposto pela memória.** No modelo simplificado,

$$
Q(B,N)\leq\frac{B\,BW}{W+B N b_{KV}}.
$$

No cenário bf16 de 8B, a vazão com lote unitário cai de 209,4 tok/s sem KV para 101,0 em 128K e 22,8 em 1M. São limites aritméticos, não medições de um mecanismo específico.

**O retorno do processamento em lotes muda.** $B^*=W/(Nb_{KV})$ marca a escala em que o tráfego KV agregado alcança o volume dos pesos. Contextos mais longos deslocam o ponto de inflexão para lotes menores.

**Gerenciamento de memória e redução do estado são tarefas diferentes.** PagedAttention reduz o desperdício de alocação e permite compartilhamento. Cache de prefixo elimina o prefill repetido de inícios comuns exatos.

**Camadas de armazenamento (referência).** LMCache e Mooncake ampliam posicionamento e reutilização para além de um processo ou de uma camada de memória. A separação de prefill e decode isola a fase de decode sensível à latência do trabalho com prompts longos, ao custo de transporte KV explícito.

**Alavancas de compressão atuam em grandezas distintas.** Métodos arquiteturais mudam o estado de base, quantização muda os bytes por coordenada, camadas mudam a localização e remoção muda as posições que sobrevivem. Podem ser combinadas, mas diferem nos riscos operacionais e para a qualidade.

### Fontes primárias

- MQA: [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150)
- GQA: [*GQA: Training Generalized Multi-Query Transformer Models*](https://arxiv.org/abs/2305.13245)
- iteration-level scheduling / continuous batching: [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)
- PagedAttention and vLLM: [*Efficient Memory Management for Large Language Model Serving*](https://arxiv.org/abs/2309.06180) and [vLLM stable documentation](https://docs.vllm.ai/en/stable/)
- RadixAttention and SGLang: [SGLang](https://arxiv.org/abs/2312.07104)
- external and tiered KV: [LMCache repository](https://github.com/LMCache/LMCache), [LMCache/vLLM examples](https://docs.vllm.ai/en/latest/examples/disaggregated/lmcache/), and [Mooncake, FAST 2025](https://www.usenix.org/conference/fast25/presentation/qin)
- distributed orchestration: [NVIDIA Dynamo 1.0](https://developer.nvidia.com/blog/nvidia-dynamo-1-production-ready/) and [NVIDIA CMX](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/)
- public caching contracts: [OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching), [Anthropic prompt caching](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching), [Kimi K3](https://www.kimi.com/blog/kimi-k3), and [vLLM’s Kimi K3 serving note](https://vllm.ai/blog/2026-07-27-k3)
- hybrid state geometry: [DeepSeek V4 technical report](https://arxiv.org/abs/2606.19348) and [vLLM’s DeepSeek V4 serving note](https://vllm.ai/blog/2026-04-24-deepseek-v4)
- eviction: [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469), [reasoning benchmark](https://arxiv.org/abs/2512.12008), and [structural-protection study](https://arxiv.org/abs/2605.18053)
- quantization: [KIVI](https://arxiv.org/abs/2402.02750), [KVQuant](https://arxiv.org/abs/2401.18079), [TurboQuant](https://arxiv.org/abs/2504.19874), and [Google Research overview](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)


**A seguir.** O módulo 11 estuda quantização e decodificação especulativa: mover menos bytes por passo ou validar vários tokens em uma passagem do modelo-alvo. As restrições de formato de saída retornam no módulo 18, junto com ferramentas e agentes.

---

*Fontes e contratos de serviço verificados em 11 de outubro de 2026. Os números didáticos foram recalculados a partir do contrato numérico local; verifique o suporte do mecanismo e os preços da versão usada no experimento.*
