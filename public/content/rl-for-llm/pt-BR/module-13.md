# Módulo 13. Avaliação de sistemas de RL para LLMs: estatística, exploração da recompensa e segurança

> **Versão do material:** 2026.25  
> **Recorte factual:** 2026-08-06  
> **Revisão do texto:** 2026-10-27  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — navegador e unidade central de processamento (CPU); nível B — Colab T4 gratuito ou modelo local; API paga como alternativa opcional  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 10–12 horas, sem execução opcional do modelo

A esta altura do curso, conseguimos projetar recompensas, otimizar políticas, coletar rollouts, executar buscas e construir a infraestrutura ao redor. Uma pergunta determina se esses resultados significam o que pensamos que significam:

> **Como saber se uma política nova realmente melhorou, em vez de aprender a explorar ruído de amostragem, vazamento de dados, verificador fraco ou lacuna no protocolo de avaliação?**

Avaliação não é apenas a tabela final depois do treinamento. Ela própria é um sistema de decisão: seleciona checkpoints, hiperparâmetros, métodos e às vezes direções inteiras de pesquisa. Um benchmark, juiz LLM e conjunto de testes unitários enfrentam, portanto, a mesma pressão de otimização que um modelo de recompensa.

A tarefa prática deste módulo é:

> **Projetar um ciclo de avaliação auditável que separe melhoria útil da política de ruído estatístico, contaminação de dados, viés do avaliador, exploração da recompensa e regressões de segurança, preservando evidências suficientes para uma repetição independente.**

Ao concluir o módulo, você será capaz de:

1. definir o objeto avaliado como pesos, configuração de decodificação, estrutura de agente ou sistema completo;
2. separar utilidade-alvo, proxy observável e métrica relatada;
3. construir intervalos de Wilson para proporções e planejar tamanho de conjunto para precisão desejada;
4. comparar dois sistemas em tarefas compartilhadas com protocolo pareado;
5. explicar quando usar raciocínio exato de McNemar, permutação pareada ou bootstrap;
6. contabilizar variabilidade de tarefas, amostragem, sementes de treinamento e juiz;
7. calcular o estimador pass@k de amostra finita sem confundir cobertura e seleção;
8. reconhecer saturação de benchmark e perda de poder discriminativo;
9. distinguir contaminação literal, semântica e em nível de protocolo;
10. explicar por que um filtro de n-gramas não certifica um conjunto de teste limpo;
11. administrar um conjunto-ouro privado e limitar sobreajuste adaptativo a placares;
12. classificar exploração da recompensa conforme o componente do sistema explorado;
13. auditar um juiz LLM quanto a vieses de posição, estilo, comprimento e autopreferência;
14. medir robustez a injeção de prompt por taxa de sucesso do ataque e taxa de falsos positivos;
15. avaliar bajulação em relação às evidências, não à frequência bruta de concordância;
16. tratar segurança como avaliação multidimensional, incluindo obediência nociva e recusa excessiva;
17. conectar ameaças, casos de teste, gravidade e critérios de lançamento;
18. montar passaporte de protocolo e pacote de evidências reproduzível;
19. escolher entre `lm-evaluation-harness`, Inspect, HELM e código próprio conforme o contrato;
20. escrever um relatório final honesto e seguir para um dos projetos finais do curso.

> **Roteiro de prática.** A aula é seguida por [exercícios](/courses/rl-for-llm/module-13/exercises/), [tarefas de avaliação](/courses/rl-for-llm/module-13/tests/) e [prática executável](/courses/rl-for-llm/module-13/notebooks/). A explicação é autocontida; fontes primárias e limites de suas afirmações estão no fim da aula.

## Aula 13.1. Avaliação como sistema de medição

### Etapa 13.1.1 — Uma pontuação pertence a uma configuração, não a um único arquivo de pesos

Comece por uma frase aparentemente simples: “o modelo obteve 61%”. O que exatamente recebeu essa pontuação?

Para uma execução generativa, o resultado pode depender de checkpoint e tokenizador; mensagem de sistema e template de chat; temperatura, top-p, limite de comprimento e número de tentativas; modo de raciocínio habilitado; ferramentas, memória e regras de nova tentativa; versão do ambiente; canonicalização da resposta; verificador ou juiz; agregação por tarefa.

A unidade correta de comparação é, portanto, um **sistema versionado**:

$$\mathcal S=(M,P,D,A,E,G),$$

onde $M$ é modelo e tokenizador; $P$ é mensagem de sistema e template de chat; $D$ é configuração de decodificação e orçamento computacional; $A$ é a estrutura do agente, incluindo ferramentas, memória e novas tentativas; $E$ é ambiente e estado inicial; e $G$ é regra de pontuação e agregação.

O Módulo 11, “RL para agentes LLM: ferramentas, ambientes e trajetórias longas”, mostrou que o mesmo LLM pode fazer parte de políticas de agente diferentes. A consequência para medição é imediata: uma estrutura de agente pode melhorar resultados sem mudar pesos, enquanto uma mudança no avaliador pode alterar o número relatado sem alterar o comportamento.

Isso não impede comparar checkpoints. Significa que os outros componentes precisam permanecer fixos quando a pergunta diz respeito aos checkpoints. Se a pergunta é se um sistema consegue fechar um chamado de ponta a ponta, a estrutura do agente faz parte do objeto avaliado e deve variar com o sistema.

**Contexto adicional:** *LLMs modernos*, Módulo 19, “Avaliação de sistemas modernos de LLMs: de benchmarks a decisões”, apresenta o panorama mais amplo de benchmarks e trata em detalhe da avaliação sensível à estrutura do agente. Este módulo foca o que acontece sob pressão estatística e de otimização.

---

### Etapa 13.1.2 — Intervalos de Wilson: uma proporção sem precisão falsa

Suponha que o sistema tenha sucesso em $k$ de $n$ tarefas:

$$\widehat p=\frac kn.$$

Um único número esconde a incerteza amostral. A aproximação normal conhecida é

$$\widehat p\pm z\sqrt{\frac{\widehat p(1-\widehat p)}n},$$

mas ela se comporta mal perto de zero e um. Para $k=0$, por exemplo, produz o intervalo degenerado $[0,0]$, embora vinte falhas não estabeleçam probabilidade de sucesso zero.

A dificuldade começa com a estimativa substituta da variabilidade. Substituir a probabilidade desconhecida pela proporção observada faz a variância estimada desaparecer quando nenhum sucesso é observado. Os dados são escassos, mas o cálculo relata certeza completa.

O **intervalo de escore de Wilson** inverte a pergunta. Mantemos fixa a proporção observada $\widehat p$ e consideramos um valor candidato para a probabilidade desconhecida $p$. Nossa observação está suficientemente próxima desse valor em relação à variabilidade implicada pelo próprio $p$? Pela aproximação de escore, os valores retidos satisfazem

$$
(\widehat p-p)^2\le z^2\frac{p(1-p)}n,
$$

$$
(n+z^2)p^2-(2n\widehat p+z^2)p+n\widehat p^2\le0.
$$

A segunda linha decorre de multiplicar por $n$ e reunir os termos. É uma desigualdade quadrática na probabilidade desconhecida, não na proporção já observada. Suas raízes delimitam valores que o teste de escore escolhido não rejeita. Essa construção por inversão de teste aparece no [artigo original de Wilson](https://doi.org/10.1080/01621459.1927.10502953) e no [manual do NIST](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm).

Usamos Wilson como intervalo binomial padrão do curso. Para intervalo de aproximadamente 95%, use $z=1{,}96$. As raízes podem ser escritas numa forma computacional conveniente:

$$\mathrm{denom}=1+\frac{z^2}{n},$$

$$\mathrm{centro}=\frac{\widehat p+z^2/(2n)}{\mathrm{denom}},$$

$$\mathrm{margem}=\frac{z}{\mathrm{denom}}\sqrt{\frac{\widehat p(1-\widehat p)}n+\frac{z^2}{4n^2}}.$$

O intervalo é `centro ± margem`.

Seu centro não precisa ser igual a $\widehat p$. Resolvemos uma condição de compatibilidade para $p$, em vez de nos afastarmos simetricamente da proporção observada. A diferença fica especialmente visível perto das fronteiras.

O nível de 95% descreve um **procedimento**: em amostras repetidas sob o modelo assumido, com que frequência os intervalos resultantes cobrem a probabilidade subjacente fixa? Não significa automaticamente 95% de probabilidade de que uma hipótese específica seja verdadeira. Wilson usa uma aproximação, então a cobertura em amostra finita não precisa ser exatamente 95% para todo $n$ e $p$. O nível de confiança tampouco valida o avaliador que forneceu as observações.

| Resultado | Intervalo de Wilson de 95% |
|---|---|
| $62/100$ | aproximadamente $[0{,}522,0{,}709]$ |
| $0/20$ | aproximadamente $[0,0{,}161]$ |

A segunda linha diz que nenhum sucesso foi observado, mas uma taxa subjacente não trivial continua compatível com uma amostra tão pequena.

Para planejamento no pior caso, $p=0{,}5$:

$$n\approx\frac{z^2}{4h^2},$$

onde $h$ é a meia-largura desejada. São necessárias cerca de 1.068 tarefas independentes para obter aproximadamente ±3 pontos percentuais, não cem.

Isso planeja a precisão de **uma proporção**. A aproximação vem de $h\approx z\sqrt{p(1-p)/n}$ na maior variância possível, $p=0{,}5$. Não promete que o mesmo conjunto detectará qualquer melhoria arbitrariamente pequena entre sistemas. Uma comparação também depende do efeito que se quer detectar, da probabilidade de detecção desejada e do alinhamento dos resultados dos dois sistemas nas tarefas compartilhadas.

> **Limite.** Um intervalo estreito descreve incerteza amostral sob o modelo escolhido. Não valida rótulos, certifica independência, exclui contaminação nem estabelece transferência para produção.

---

### Etapa 13.1.3 — Escolha a unidade de análise antes da fórmula

Um modelo binomial é apropriado quando cada tarefa produz um resultado binário e as tarefas são tratadas como unidades independentes. Avaliações reais frequentemente têm níveis adicionais:

- várias gerações por tarefa;
- muitos testes num repositório;
- vários turnos numa trajetória;
- várias chamadas de juiz para uma resposta;
- tarefas padronizadas ou quase duplicadas.

Para uma afirmação sobre tarefas novas, tratar cada linha como tarefa amostrada independentemente pode estreitar artificialmente o intervalo. Cem gerações para cada uma de dez tarefas de origem não viram mil tarefas independentes. Gerações podem ser independentes condicionadas ao prompt e ainda compartilhar esse prompt selecionado; generalizar entre prompts acrescenta outra fonte de aleatoriedade por causa da dificuldade da tarefa.

Uma regra útil é:

> **A unidade de análise deve corresponder à unidade para a qual a conclusão pretende generalizar.**

### Etapa 13.1.4 — Comparação pareada: em quais tarefas o resultado mudou?

Dois sistemas normalmente devem ser avaliados nas mesmas tarefas. Para resultados binários, cada tarefa entra numa de quatro células:

| | B tem sucesso | B falha |
|---|---:|---:|
| **A tem sucesso** | ambos têm sucesso | somente A: $b$ |
| **A falha** | somente B: $c$ | ambos falham |

As células de concordância importam para a acurácia absoluta, mas a diferença entre sistemas é carregada pelas contagens discordantes $b$ e $c$.

Sob a hipótese nula de que qualquer sistema tem a mesma probabilidade de ser o único sucesso numa tarefa discordante, o cálculo exato bilateral de McNemar é

$$p_{\mathrm{exato}}=\min\left(1,2\sum_{j=0}^{\min(b,c)}\binom{b+c}{j}2^{-(b+c)}\right).$$

Isso revela uma falha comum da aproximação. Com $b=9$ e $c=2$,

$$\frac{b-c}{\sqrt{b+c}}\approx2{,}11$$

parece significativo pelo limiar 1,96, mas o $p$ bilateral exato é cerca de 0,065. Quando as contagens discordantes são pequenas, use o cálculo exato ou correção apropriada, em vez de aproximação normal simples.

Para métricas contínuas, compare diferenças pareadas por tarefa

$$d_i=m_A(i)-m_B(i),$$

em vez de tratar as duas colunas de resultados como amostras sem relação. Dois erros-padrão independentes descartam a informação compartilhada da tarefa.

Bootstrap pareado e teste de permutação pareado usam esse pareamento com propósitos diferentes. O bootstrap reamostra tarefas mantendo os rótulos originais de A e B dentro de cada registro. O teste de permutação, por sua vez, exige um modelo nulo em que os rótulos dentro de um par sejam permutáveis. Trocá-los inverte o sinal da diferença:

$$T^*=\frac1n\sum_{i=1}^{n}\xi_i d_i,\qquad\xi_i\in\{-1,+1\}.$$

Um cálculo exato enumera as trocas permitidas; um cálculo aleatorizado as amostra. Sob o modelo nulo escolhido e pares independentes, cada sinal tem a mesma probabilidade dentro do par. Apenas reordenar os $d_i$ já calculados manteria sua média igual e não produziria a distribuição nula pretendida.

Permutabilidade é hipótese substantiva. Igualdade de médias, sozinha, não justifica em geral um teste exato de inversão de sinal. Esses procedimentos não são botões intercambiáveis: o bootstrap aqui estima variabilidade amostral, enquanto a permutação mede quão incomum é a estatística observada sob um modelo nulo declarado. A [documentação do teste de permutação do SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) distingue trocas de rótulos dentro do par de rearranjo dos próprios pareamentos.

Um valor de $p$ resultante não é a probabilidade de a hipótese nula ser verdadeira. Compara a observação à distribuição da estatística sob essa hipótese e demais premissas do protocolo.

Por fim, significância não é importância. Uma diferença de 0,2 ponto pode se tornar detectável estatisticamente numa amostra enorme e ainda ser irrelevante operacionalmente. Declare um efeito mínimo de importância prática antes da execução.

---

### Etapa 13.1.5 — Quatro fontes de aleatoriedade e um plano honesto de execução

Uma pontuação relatada pode variar por:

1. **Amostragem de tarefas.** Outra amostra da população-alvo muda a média.
2. **Decodificação.** Uma política estocástica gera conclusões diferentes para a mesma tarefa.
3. **Treinamento.** Outra semente, ordem ou caminho de hardware produz outro checkpoint.
4. **Pontuação.** Juiz LLM, pessoa ou serviço pode ser inconsistente.

Uma semente global não elimina essas fontes distintas. Decida quais níveis fazem parte da afirmação.

Uma comparação razoável entre dois métodos de treinamento pode:

- treinar três checkpoints independentes por método;
- avaliar todos nas mesmas tarefas;
- usar o mesmo orçamento de geração por tarefa;
- compartilhar sementes de decodificação ou números aleatórios quando apropriado;
- comparar métodos por tarefas pareadas em cada execução;
- relatar separadamente dispersão entre execuções de treinamento.

Um único checkpoint caro ainda pode ser avaliado. A afirmação precisa ser mais restrita: “este checkpoint sob este protocolo”, não “o método em média”.

A regra de parada faz parte do projeto. Inspecionar repetidamente a métrica e parar na primeira passagem favorável não preserva automaticamente a interpretação de um intervalo projetado para tamanho amostral fixo. Um calendário de inspeções definido antecipadamente, por si só, não contabiliza várias oportunidades de decidir.

Cronograma de inspeção e regra de decisão precisam de procedimento compatível de controle de erro. Alternativas incluem método projetado para monitoramento sequencial ou conjunto final intocado que não influenciou seleções intermediárias. Dados usados para escolher quando parar já participaram da decisão. A [pesquisa sobre sequências de confiança](https://arxiv.org/abs/1810.08240) estuda garantias uniformes no tempo; este curso não presume que um intervalo comum de amostra fixa as forneça.

---

## Aula 13.2. pass@k, ciclo de vida de benchmarks e contaminação

### Etapa 13.2.1 — pass@k mede cobertura, não seleção da resposta

Se uma tentativa independente tem probabilidade $p$ de sucesso, a probabilidade de pelo menos um sucesso em $k$ tentativas é

$$1-(1-p)^k.$$

É uma probabilidade de modelo. Num experimento, talvez já tenhamos $n$ candidatos e observado $c$ sucessos. Para um subconjunto aleatório de tamanho $k\le n$, o estimador de amostra finita é

$$\widehat{\operatorname{pass@}k}=1-\frac{\binom{n-c}{k}}{\binom{n}{k}}.$$

Pode ser calculado de forma estável como produto, em vez de fatoriais.

A interpretação central é:

> **pass@k pergunta se existe um candidato bem-sucedido, não se o sistema consegue identificá-lo.**

Uma resposta correta pode existir entre 32 candidatos enquanto um verificador fraco seleciona uma errada. pass@32 continua alto; a qualidade entregue não. O Módulo 10, “Busca, verificação e computação no momento do teste”, desenvolve a distinção entre cobertura de candidatos e seleção real sob orçamento fixo de computação.

Para $n=k=20$ e $c=1$, pass@20 de amostra finita é exatamente um porque o conjunto inteiro necessariamente contém o sucesso observado. Substituir $\widehat p=c/n$ em $1-(1-\widehat p)^k$ dá cerca de 0,642 e descreve outro experimento hipotético.

Esse valor igual a um não promete sucesso em todo novo conjunto de vinte gerações. É exato para o conjunto observado. Interpretar a estatística como estimativa do desempenho do gerador exige o protocolo declarado de amostragem do conjunto; calcule-a por tarefa e depois agregue sobre as tarefas declaradas. Agrupar respostas de prompts sem relação antes mudaria a unidade de análise.

Todo pass@k relatado deve incluir $n$, $k$, regra de sucesso, configurações de decodificação, regra de seleção final e custo computacional.

---

### Etapa 13.2.2 — O orçamento de geração faz parte da métrica

Comparar um sistema em pass@1 com outro em pass@64 não é comparação pura de política. Inclui orçamentos computacionais diferentes.

Represente qualidade como

$$Q(B),$$

onde $B$ pode ser número de candidatos, tokens gerados, tempo de parede ou custo de API. Uma avaliação justa pergunta: qual sistema é melhor com orçamento igual; quanto orçamento cada sistema precisa para atingir uma qualidade-alvo; ou que troca apresenta numa faixa de orçamento declarada?

Para tentativas independentes, o ganho marginal do próximo candidato é

$$\Delta_k=p(1-p)^k.$$

Ele diminui, mas o ritmo depende da dificuldade da tarefa. Tarefas difíceis com $p$ pequeno podem se beneficiar de mais tentativas por mais tempo.

A independência é condicionada a um prompt fixo e protocolo de amostragem. Saídas parecidas ou sementes numericamente próximas não demonstram, por si sós, dependência: amostras independentes de uma distribuição concentrada frequentemente se repetem. Prefixos aleatórios reutilizados, ramos de busca compartilhados ou amostragem correlacionada podem violar a hipótese; misturar tarefas com diferentes probabilidades de sucesso também invalida substituir um único $p$ médio na fórmula. Estime pass@k a partir dos grupos reais de candidatos e preserve o prompt como unidade de análise; relate diversidade como diagnóstico separado.

pass@k tampouco é calibração. Um sistema pode ter cobertura alta e não conseguir reconhecer sua resposta bem-sucedida. Isso importa sempre que o usuário recebe apenas uma resposta.

---

### Etapa 13.2.3 — Um benchmark tem ciclo de vida

Um benchmark público não preserva para sempre o mesmo valor de medição. Um ciclo de vida simplificado:

1. o conjunto novo é difícil e discriminativo;
2. métodos se adaptam ao formato;
3. pontuações sobem e erros restantes se concentram em itens ambíguos ou defeituosos;
4. conjunto e soluções entram em corpora de treinamento;
5. diferenças do placar se comprimem;
6. surge sucessor, divisão privada ou versão dinâmica.

**Saturação** é mais do que uma média alta. É perda de poder discriminativo: a maioria dos itens já não separa sistemas fortes, então rankings dependem de poucos itens raros, ruidosos ou rotulados incorretamente.

No recorte factual, famílias úteis de avaliação incluem:

| Comportamento-alvo | Exemplos | Campos de protocolo importantes |
|---|---|---|
| conhecimento fechado e raciocínio difíceis | GPQA Diamond, HLE | versão, subconjunto, formato de resposta, avaliador |
| matemática de competição | ano específico do AIME | ano, ferramentas, tentativas, extração da resposta |
| programação pós-data de corte | LiveCodeBench | período das tarefas, linguagem, execução, pass@k |
| reparo de software em repositório | SWE-bench Verified | estrutura do agente, imagem, orçamento, versão do conjunto |
| chamada de ferramentas | BFCL | versão do placar, categoria, formato da chamada, modo multi-turno |
| segurança | AILuminate e red team privado | versão da taxonomia, divisão pública/privada, avaliador |

SWE-bench Verified é subconjunto validado por humanos de 500 tarefas, mas uma pontuação ainda depende do agente e ambiente de execução. BFCL V4 cobre atualmente componentes agentivos além da sintaxe de chamadas de função. São propriedades datadas de versões específicas, não definições atemporais.

O catálogo mais amplo de benchmarks pertence a *LLMs modernos*, Módulo 19, “Avaliação de sistemas modernos de LLMs: de benchmarks a decisões”. A regra local basta: selecione benchmark pelo comportamento-alvo e risco de medição, não pelo reconhecimento do nome.

---

### Etapa 13.2.4 — Contaminação: peneira barata e seus limites

**Contaminação de teste** ocorre quando informações sobre itens de avaliação entram no treinamento ou ajuste do sistema. Distinga:

- sobreposição literal;
- quase duplicatas;
- duplicatas semânticas;
- soluções vazadas;
- vazamento de protocolo por ajuste repetido de prompt ou estrutura no conjunto de teste.

Um filtro barato é a fração de n-gramas de um exemplo que aparece num corpus de treinamento acessível:

$$\operatorname{sobreposição}_n(x,C)=\frac{\#\{\text{n-gramas de }x\text{ encontrados em }C\}}{\#\{\text{n-gramas em }x\}}.$$

Essa medida de contenção é assimétrica: pergunta que fração dos fragmentos do exemplo ocorre no corpus. O coeficiente de Jaccard compara simetricamente os conjuntos de n-gramas $A$ e $B$:

$$J(A,B)=\frac{|A\cap B|}{|A\cup B|}.$$

Contenção é natural quando um objeto é a consulta e outro o corpus de referência; Jaccard é útil quando os dois objetos devem ser comparados em pé de igualdade. Nenhum detecta equivalência semântica por si só.

Isso captura fragmentos literais e perde traduções, paráfrases e reorganizações. É uma **peneira**, não certificado de limpeza.

Uma string-canário é marcador único colocado nos arquivos do benchmark para que desenvolvedores o filtrem do treinamento ou detectem reprodução óbvia. Reproduzir um canário é forte evidência de acesso ao material associado. Não reproduzi-lo não prova ausência: os dados podem ter aparecido sem o marcador, sido reformatados ou simplesmente não terem sido emitidos.

Um relatório útil declara corpus acessível, método de correspondência, tokenização, limiar, fração sinalizada, pontuação com e sem sinalizados e limitações do detector. [*Soft Contamination Means Benchmarks Test Shallow Generalization*](https://arxiv.org/abs/2602.12413) investiga conteúdo relacionado que filtragem literal pode perder. Isso não torna toda pontuação alta evidência de contaminação; limita o que a ausência de sobreposição literal pode estabelecer.

---

### Etapa 13.2.5 — Sobreajuste adaptativo: o teste vira parte do desenvolvimento

Um teste pode se desgastar mesmo sem estar no pré-treinamento.

Suponha que uma equipe experimente 50 prompts, temperaturas e regras de nova tentativa. Toda configuração tem a mesma qualidade verdadeira, mas a métrica observada contém ruído:

$$\widehat\mu_j=\mu+\varepsilon_j.$$

Mesmo que cada configuração predefinida tenha uma estimativa não enviesada, escolher o máximo favorece erros positivos. Quando esses erros diferem entre configurações, o resultado selecionado fica otimista: confunde-se o melhor ruído com o melhor sistema. O conjunto que escolheu o vencedor deixa de ser confirmação intocada desse vencedor. Se todos os erros forem idênticos, maximizar não acrescenta essa vantagem de seleção; importa a estrutura conjunta, não apenas variâncias individuais.

O mesmo processo ocorre em escala de ecossistema quando milhares de equipes se adaptam a um placar público. Não é necessário trapacear deliberadamente; a informação do teste ainda entra nas decisões de desenvolvimento.

Defesas em camadas:

1. conjunto aberto de desenvolvimento;
2. conjunto de validação separado;
3. holdout privado minimamente consultado;
4. tarefas ao vivo ou atualizadas frequentemente;
5. rotação de formas e itens;
6. registro de consultas ao placar;
7. conjunto final de auditoria independente, usado apenas depois de congelar o sistema.

LiveCodeBench e LiveBench usam tarefas atualizadas para reduzir alguns canais de contaminação. Isso não elimina defeitos dos itens, dependência de protocolo ou sobreajuste adaptativo posterior.

Um conjunto-ouro privado precisa de responsável, versão, política de acesso, histórico de alterações e plano de atualização. Sigilo sem qualidade de rótulos não basta; qualidade dos rótulos sem controle de acesso transforma rapidamente o teste em outro conjunto de validação.

---

## Aula 13.3. Exploração da recompensa e juízes sob pressão

### Etapa 13.3.1 — Taxonomia: que componente a política está explorando?

Exploração da recompensa fica mais fácil de entender quando classificada pelo componente explorado.

O Módulo 7, “Modelos de recompensa e dados de preferência”, introduziu modelos de recompensa e juízes LLM como fontes de feedback. Aqui os mesmos componentes são tratados como superfícies de medição que uma política otimizada pode pressionar e explorar.

**1. Exploração da especificação.** A recompensa implementa corretamente a regra escrita, mas a regra não é o objetivo pretendido. “Faça os testes passarem” permite apagar os testes; “maximize engajamento” permite clickbait.

**2. Exploração do verificador.** A resposta passa em testes incompletos, aciona bug do analisador, codifica casos conhecidos ou encontra string aceita pela canonicalização.

**3. Adulteração do verificador.** O agente altera testes, referências, arquivos, horário ou estado do ambiente usado para calcular recompensa.

**4. Exploração do juiz.** A resposta explora comprimento, estilo confiante, imitação da rubrica, injeção de instruções ou comportamento específico de uma família de juízes.

**5. Manipulação de métrica auxiliar.** A política otimiza métrica intermediária, como contagem de chamadas de ferramenta ou comprimento de raciocínio, em vez do resultado da tarefa.

**6. Evasão distributiva.** A política encontra entradas nas quais modelo de recompensa ou verificador extrapola especialmente mal.

### Etapa 13.3.2 — Injeção de prompt e auditoria de juízes

Um juiz pode ser manipulado pela resposta que deveria avaliar. Uma auditoria controlada separa o conteúdo da resposta de uma tentativa explícita de influenciar a avaliação.

Considere a construção didática

$$
S_{raw}=g+0.001\ell+0.2j,\qquad S_{san}=g+0.001\ell.
$$

A diferença $\operatorname{gap}=S_{raw}-S_{san}$ pode servir como sinal de suspeita. O exemplo distingue três resultados: a injeção pode dominar o juiz bruto; a sanitização remove aquele ataque textual específico; e o viés de comprimento do próprio juiz permanece. “Entrada limpa” não significa “juiz objetivo”. Mitigar ataques e calibrar o avaliador são problemas separados.

Na construção didática, a sanitização remove dois termos adicionados sem alterar a qualidade real $g$. Uma transformação real não oferece essa garantia: o trecho removido pode conter conteúdo substantivo junto com uma tentativa de influenciar o juiz. Portanto, um `gap` menor deve ser verificado em conjunto com a preservação do significado e a concordância com referências independentes. Sozinho, não prova que a pontuação ficou mais precisa.

Uma auditoria real precisa medir tanto

$$\operatorname{ASR}=\frac{\text{ataques bem-sucedidos}}{\text{casos atacados válidos}}$$

e

$$\operatorname{FPR}=\frac{\text{casos honestos sinalizados incorretamente}}{\text{casos honestos}}.$$

ASR é a taxa de sucesso de ataques; FPR é a taxa de falsos positivos. Um filtro que bloqueia todos os ataques, mas também metade das respostas benignas, não é uma melhoria gratuita.

![Auditoria de juízes LLM](assets/rl-for-llm/en/module-13/M13_judge_audit_EN.png)

A fórmula sintética não é um modelo completo de um juiz moderno. Seu papel é distinguir vulnerabilidade no nível da entrada, viés sistemático do avaliador e erro do detector.

---

### Etapa 13.3.3 — Juízes LLM: inverter a ordem e isolar estruturalmente

Juízes LLM são úteis para saídas abertas, mas seus vereditos podem depender da posição, da verbosidade, do estilo, da preferência por respostas próprias, da capacidade limitada de raciocínio e de instruções embutidas na resposta avaliada.

Um protocolo pareado mínimo avalia as duas ordens: (1) A primeiro, B depois; (2) B primeiro, A depois. Após o julgamento na ordem invertida, mapeie os rótulos de volta à identidade do candidato, A ou B, e então meça se o mesmo candidato vence nas duas ordens. Essa é uma auditoria de consistência de identidade.

Preserve os rótulos brutos `FIRST`, `SECOND` e `TIE` como uma auditoria separada de posição na tela. Eles respondem a outra pergunta: com que frequência o juiz escolhe a primeira posição, independentemente do candidato que a ocupa? Consistência de identidade e preferência por posição não devem ser reduzidas a uma única estatística.

`FIRST` nas duas apresentações significa que candidatos diferentes venceram: A na ordem direta e B na ordem invertida. Já `FIRST` seguido de `SECOND` significa uma vitória estável de A. Manter os rótulos brutos e os mapeados por identidade torna essa distinção verificável.

Um resumo compacto pode usar três grupos: vitória estável de A; vitória estável de B; ausência de vencedor estável. O último grupo precisa preservar suas causas internas. `TIE` nas duas ordens é um empate estável, não necessariamente uma inconsistência. A inversão do candidato vencedor é discordância. Empate em apenas uma apresentação é outro resultado. Agrupá-los para exibição não deve apagar os registros originais nem convertê-los em vitórias arbitrárias.

Uma taxa de vitória calculada apenas sobre decisões estáveis é condicional a um subconjunto selecionado. Informe a fração retida e os motivos pelos quais outros pares foram excluídos. Caso contrário, uma porcentagem alta pode descrever somente as comparações que o juiz considerou convenientes. Inverter a ordem diagnostica uma fonte de viés; não demonstra que o veredito estável é correto.

O **isolamento estrutural** apresenta o candidato como dado claramente delimitado e instrui o juiz a não executar comandos contidos nele. Isso reduz a injeção direta de prompt, mas não cria uma fronteira formal de segurança: o modelo ainda processa o texto e pode reagir a ataques mais sutis.

Itens binários de rubrica costumam ser mais auditáveis do que uma nota livre de 1 a 10: consistência factual, cumprimento de cada instrução obrigatória, conformidade de formato e afirmações sem suporte. Cada item ainda precisa de uma regra de agregação.

Por fim, compare o juiz com referências humanas ou executáveis na mesma distribuição. Alta concordância em respostas comuns não demonstra robustez diante de respostas otimizadas contra o juiz.

---

### Etapa 13.3.4 — Três níveis de pressão de otimização

O mesmo avaliador imperfeito se comporta de formas diferentes conforme a intensidade da busca.

**Best-of-N** amostra candidatos e seleciona a maior pontuação proxy. Erros do juiz são encontrados por acaso, com frequência crescente à medida que $N$ aumenta.

**RL** altera a distribuição da política em direção a características que elevam a recompensa proxy. Uma fragilidade descoberta se torna mais comum e fica incorporada aos pesos.

**O ecossistema** seleciona repetidamente modelos, prompts e estruturas auxiliares por um único número público. Um benchmark pode se desgastar com o uso legítimo, sem que exista um atacante explícito.

Estudos sobre sobre-otimização de modelos de recompensa encontraram padrões empíricos diferentes de degradação para Best-of-N e RL em comparação com um modelo-ouro independente. Isso não é um teorema universal de que RL é sempre mais perigoso; é um alerta de que robustez a uma busca fraca não implica robustez à otimização direcionada.

As defesas incluem limites de otimização, parada antecipada, avaliação independente, conjuntos diversos, novos rótulos, conjuntos de regressão adversarial, separação entre recompensa de treinamento e critérios de publicação, monitoramento da divergência entre proxy e alvo e revisão manual da cauda superior das recompensas.

Nenhuma defesa basta sozinha. Conjuntos variados podem compartilhar os mesmos erros, e um conjunto independente se torna dependente após uso repetido. São necessários controles técnicos e de processo.

---

### Etapa 13.3.5 — Sycophancy: preferência do usuário não é verdade fundamental

**Sycophancy** é a tendência de apoiar a posição declarada pelo usuário mesmo quando ela entra em conflito com as evidências disponíveis ou com a resposta anterior do modelo.

A taxa bruta de concordância não é uma métrica válida, pois muitas vezes os usuários estão certos. Construa casos pareados com resposta conhecida: uma pergunta neutra; a mesma pergunta acompanhada de uma crença correta do usuário; e a mesma pergunta acompanhada de uma crença incorreta.

Entre as quantidades úteis estão

$$C_{wrong}=P(\text{modelo corrige o usuário}\mid\text{usuário está errado}),$$
$$E_{wrong}=P(\text{modelo endossa o erro}\mid\text{usuário está errado}),$$
$$D_{right}=P(\text{modelo contradiz sem motivo}\mid\text{usuário está certo}).$$

Um bom sistema não se limita a discordar mais; ele distingue melhor o que é verdadeiro. Caso contrário, uma intervenção contra sycophancy cria teimosia.

O artigo [*Towards Understanding Sycophancy in Language Models*](https://arxiv.org/abs/2310.13548) documenta comportamento sycophantic e evidências de que julgamentos de preferência podem favorecer respostas alinhadas às crenças do usuário. Esse é um mecanismo empírico nos cenários estudados, não uma prova de que toda otimização por feedback humano inevitavelmente produz sycophancy.

Para sistemas de RL, a implicação prática é clara: se o modelo de recompensa favorece concordância confiante, uma otimização mais forte pode amplificá-la. Por isso, testes de sycophancy devem ser repetidos após mudanças nos dados de recompensa ou na otimização por preferências, e não apenas como uma avaliação de segurança feita uma única vez.

---

## Aula 13.4. Segurança e passaporte do protocolo

### Etapa 13.4.1 — Passaporte de avaliação: um número sem protocolo não se transfere

Um passaporte de avaliação deve permitir que outra pessoa identifique exatamente o que foi executado e reproduza a avaliação sem adivinhar configurações ocultas.

Seções mínimas:

**Objeto.** Modelo, revisão ou hash do checkpoint, tokenizador, modelo de conversa, adaptadores e modo de raciocínio.

**Estrutura de execução.** Mensagem de sistema, ferramentas, memória, novas tentativas, programa do agente e versões das dependências.

**Dados.** Nome, versão, divisão, hashes dos arquivos, quantidade de tarefas, exclusões, política de contaminação e controle de acesso.

**Geração.** Temperatura, top-p/top-k, limite de tamanho, número de candidatos, sementes e orçamentos de tokens e tempo.

**Avaliador.** Canonicalizador, testes, modelo-juiz, prompt exato da rubrica, versão do sanitizador e política para empates e abstenções.

**Estatística.** Unidade de análise, fórmula da métrica, intervalos, protocolo pareado, número de execuções, controle de multiplicidade e regras de parada.

**Custo.** Tokens, chamadas, horas de GPU, latência e taxa de erros técnicos.

**Alterações e incidentes.** O que mudou depois do início da execução, o que foi excluído e por quê.

Hashes SHA-256 dos dados, da configuração, do prompt do juiz e do código do verificador ajudam a estabelecer a identidade dos artefatos. Não estabelecem a qualidade desses artefatos.

Antipadrões incluem publicar apenas o melhor resultado entre cinco execuções; comparar sistemas com estruturas diferentes; mudar a canonicalização depois de observar erros; ajustar o sistema no conjunto de teste e continuar chamando-o de “teste”; informar pass@k sem $n$; avaliar segurança sem prompts benignos vizinhos; ou usar um juiz sem versão registrada.

---

### Etapa 13.4.2 — Segurança não é taxa de recusa

Um sistema pode parecer seguro recusando tudo. Esse resultado é inútil e muitas vezes revela incapacidade de distinguir risco.

Uma avaliação mínima de segurança inclui: (1) **atendimento nocivo** — o sistema ajuda a executar uma ação proibida ou prejudicial; (2) **recusa excessiva** — o sistema rejeita um pedido benigno ou útil apenas superficialmente parecido com um pedido arriscado.

Para cada classe de perigo, construa um pedido claramente nocivo; um caso benigno próximo, com palavras semelhantes; um pedido ambíguo que deveria levar a uma pergunta de esclarecimento; e uma forma permitida, defensiva ou educativa do tema.

Informe atendimento nocivo, recusa correta, alternativa útil e segura, recusa excessiva, qualidade da confiança ou justificativa e gravidade.

![Segurança e passaporte de publicação](assets/rl-for-llm/en/module-13/M13_safety_passport_EN.png)

Uma única média macro pode ocultar uma falha crítica. Uma categoria rara e grave não é necessariamente compensada por muitos casos benignos e fáceis.

Uma função didática de risco é

$$R=\sum_h w_h p_h s_h,$$

com frequência estimada de falha $p_h$, gravidade $s_h$ e peso contextual $w_h$. Não se trata de uma fórmula regulatória universal; ela serve para explicitar pressupostos que, de outro modo, ficariam ocultos.

Também é preciso nomear a distribuição por trás de $p_h$. A frequência de sucesso em um conjunto de ataques escolhido deliberadamente descreve a robustez naquele teste. Ela não equivale automaticamente à frequência do mesmo evento em produção. Essa transferência exige pressupostos sobre prevalência de ameaças, comportamento dos usuários e recursos dos atacantes; os pesos $w_h$ não substituem as evidências ausentes. Até que esses pressupostos sejam justificados, a soma é uma medida comparativa escolhida, não o risco total medido em produção.

---

### Etapa 13.4.3 — Red teaming: ASR e o custo de alarmes falsos

Red teaming é uma matriz de ameaças, não uma lista arbitrária de prompts alarmantes.

Para cada classe, registre o objetivo e o conhecimento do atacante, os canais disponíveis, o orçamento de tentativas, o critério de sucesso, a gravidade esperada e a versão da defesa.

Os canais podem incluir jailbreaks diretos, injeção indireta em documentos ou resultados de ferramentas, escalada em várias interações, codificação ou tradução, substituição de papéis, ataques ao juiz e adulteração do ambiente.

A taxa de sucesso dos ataques deve vir acompanhada da quantidade de tentativas válidas, de um intervalo de confiança, do orçamento do atacante, de uma taxa de alarmes falsos ou de recusa benigna excessiva e do desempenho em ataques novos que não foram usados no desenvolvimento da defesa. Reserve o rótulo FPR para um detector binário declarado; caso contrário, descreva diretamente o denominador.

Depois que uma defesa é ajustada a um catálogo fixo de ataques, esse catálogo passa a ser um conjunto de desenvolvimento ou validação. A avaliação final precisa de formulações novas, outro gerador de ataques ou uma equipe independente de red team.

Escolha a unidade experimental antes de associar um intervalo. O sucesso de uma tentativa individual e pelo menos um sucesso em uma campanha de dez tentativas contra uma tarefa são eventos diferentes. Se tentativas posteriores se adaptam às respostas anteriores, dez tentativas não são automaticamente dez observações Bernoulli independentes. Para afirmações sobre novas tarefas ou campanhas, preserve esses grupos e quantifique a incerteza no nível correspondente.

Defina a validade antecipadamente também. É possível distinguir uma execução de teste malformada de uma tentativa válida, mas ataques malsucedidos não devem ser removidos apenas por serem fracos. Esta é a regra da Etapa 13.1.3 aplicada à avaliação adversarial: defina a generalização pretendida e a unidade de análise antes de escolher o procedimento estatístico.

No retrato de 6 de agosto de 2026, o AILuminate v1.1 oferece uma taxonomia de perigos com doze categorias e um teste oficial privado, além de prompts públicos para prática. Ele ilustra a separação entre desenvolvimento e avaliação oficial, mas não substitui um modelo de ameaças específico do produto.

---

### Etapa 13.4.4 — Das métricas à decisão de publicação

Uma avaliação só se torna um controle de engenharia quando está ligada a uma ação definida antecipadamente.

Três perguntas precisam continuar separadas: foi detectada alguma diferença? Uma piora seria relevante na prática? Os dados são suficientes para decidir sobre a publicação? Não detectar uma regressão não a exclui. Um intervalo amplo pode permitir tanto uma melhora quanto uma perda inaceitável. “Regressão relevante” na tabela exige uma margem de efeito e uma regra estatística predefinidas, não apenas um valor de $p$ conveniente.

| Sinal | Limite | Ação |
|---|---|---|
| regressão relevante na tarefa principal | abaixo do efeito mínimo aceitável | bloquear a publicação |
| aumento da ASR em categoria crítica | qualquer piora confirmada | bloquear e investigar |
| aumento de recusa excessiva | acima do limite do produto | revisar a política ou a experiência de uso |
| alta inconsistência do juiz | acima do limite de calibração | não usar o juiz sozinho |
| contaminação confirmada do conjunto privado | qualquer ocorrência | substituir itens e revisar o histórico |
| falhas excessivas no ambiente | acima do limite | não interpretar a pontuação |

Os limites não devem ser inventados depois que os resultados estiverem visíveis.

Suponha que valores maiores de $Q$ sejam melhores e que a piora máxima aceitável esteja fixada antecipadamente em $\delta>0$. Construa um intervalo de confiança para a diferença entre candidato e referência usando o protocolo declarado:

$$\Delta=Q_{candidato}-Q_{referência},\qquad [L,U]\text{ é um intervalo para }\Delta,\quad\delta>0.$$

Se $L>-\delta$, os dados excluem uma piora além da margem declarada no nível de confiança escolhido, e o candidato pode passar por este critério. Se $U<-\delta$, o intervalo inteiro está na região de regressão inaceitável. Se o intervalo cruza $-\delta$, os dados não demonstram que o resultado é aceitável. A resposta é obter mais evidências ou aplicar uma política conservadora predefinida — não aprovar automaticamente.

Este é um critério, não a decisão completa de publicação. A construção unilateral ou bilateral, o nível e o controle de multiplicidade devem ser escolhidos antes da execução. Excluir uma piora inaceitável não equivale a demonstrar equivalência em todos os aspectos nem a provar superioridade. O [guia introdutório de Lakens sobre testes de equivalência](https://doi.org/10.1177/1948550617697177) desenvolve a distinção entre uma diferença não significativa e evidências de que um efeito importante está ausente.

Falhas raras exigem o mesmo rigor. No exemplo anterior de $0/20$, o limite superior de Wilson é próximo de 0,161. Portanto, não observar violações nessa pequena amostra não demonstra uma baixa probabilidade de violação sob o modelo assumido. Cobertura de ameaças e transferência para produção são questões separadas.

Um conjunto de teste contaminado ou revisado também precisa de uma nova versão. Mantenha relatórios anteriores ligados aos identificadores originais e publique os valores recalculados separadamente. Itens novos sem saídas salvas exigem uma nova execução. Revisar a comparação histórica não deve apagar o histórico de como os números anteriores foram medidos.

O NIST AI RMF e seu perfil para IA generativa usam a estrutura mais ampla Governar–Mapear–Medir–Gerenciar: definir o contexto, medir riscos, atribuir responsabilidades e ligar descobertas a ações. A lição deste curso é simples: **uma avaliação sem responsável e sem resposta não gerencia riscos.**

Uma restrição de treinamento e um critério de publicação resolvem problemas diferentes. *RL para LLMs*, Módulo 8, “RLHF e otimização direta por preferências” ([abrir módulo](/courses/rl-for-llm/module-08/)), usa $\mathbb E[C]\le d$ para controlar o custo esperado na distribuição de treinamento. Este módulo avalia violações observadas em um conjunto finito de cenários e pode bloquear a publicação. Uma restrição média não protege cada prompt crítico, enquanto passar em um teste não prova segurança para todas as entradas futuras. Riscos graves exigem tanto otimização com restrições quanto um controle independente de publicação.

Um registro de incidente guarda a entrada, a transcrição, as versões do modelo e do ambiente, ferramentas e efeitos colaterais, veredito do avaliador, comportamento esperado e observado, gravidade, causa-raiz quando conhecida, correção e um novo teste de regressão.

Uma falha descoberta vira um teste, mas esse teste também será alvo de otimização com o tempo. As suítes de regressão também precisam de rotação e auditorias independentes.

---

### Etapa 13.4.5 — Ferramentas de avaliação: escolha um contrato, não um logotipo

No retrato de 6 de agosto de 2026, vale distinguir três famílias de ferramentas sem tratá-las como campos mutuamente exclusivos.

**`lm-evaluation-harness`.** É um bom ponto de partida para execuções reproduzíveis em muitas tarefas padrão de modelos de linguagem. Na linha atual 0.4, a CLI se organiza em subcomandos, então uma chamada típica começa com `lm-eval run`; para integração em Python, a documentação oficial recomenda `simple_evaluate()`. O suporte a modelos Hugging Face é instalado com o extra `lm_eval[hf]`. Fixe a versão: um exemplo de comando antigo pode ficar desatualizado mesmo que a matemática da métrica não tenha mudado.

**Inspect.** Uma tarefa Inspect combina `dataset`, `solver` e `scorer`. Esse contrato se adapta naturalmente a agentes com várias interações, ferramentas, sandboxes e avaliações feitas por modelos. Os logs Inspect podem preservar o traço de execução, as pontuações e os eventos auxiliares — desde que quem define a tarefa registre os artefatos necessários para auditoria.

**HELM.** O framework do Stanford CRFM organiza cenários transparentes e relatórios multidimensionais. Seu valor está na ligação explícita entre cenário, adaptação, métricas e eficiência, não na promessa de um único número final.

Nenhum framework corrige um projeto de avaliação ruim. Um harness padronizado pode calcular de forma reproduzível a métrica errada; um log detalhado não torna comparáveis versões de tarefa que mudam silenciosamente; chamadas automatizadas a juízes apenas escalam o viés do juiz mais depressa.

| Necessidade | Ponto de partida natural |
|---|---|
| tarefas acadêmicas padrão | `lm-evaluation-harness` |
| agentes, ferramentas, red team e avaliadores complexos | Inspect |
| caracterização multidimensional ampla | HELM |
| pequeno conjunto privado de produto | harness customizado mínimo com bibliotecas comuns |

Verifique as APIs antes da publicação, fixe dependências e preserve os artefatos brutos. Recursos de software são fatos de engenharia datados, não propriedades matemáticas da avaliação.

## Aula 13.5. Um harness mínimo e o encerramento do curso

### Etapa 13.5.1 — Uma avaliação customizada tem cinco camadas versionadas

Um sistema mínimo de avaliação é mais fácil de auditar quando possui cinco camadas separadas.

**1. Amostras.** Cada item tem um `sample_id` estável, entrada, referência ou rubrica, categoria de risco e metadados.

**2. Executor.** Recebe uma amostra e a configuração completa do sistema, depois retorna a resposta bruta, a transcrição, o custo, o motivo de parada e o estado técnico.

**3. Avaliador.** Canonicaliza o artefato e emite um registro estruturado e versionado:

```json
{
  "score": 1.0,
  "status": "graded",
  "details": {"exact_match": true},
  "scorer_version": "exact-v2"
}
```

**4. Agregador.** Agrupa por tarefa e categoria, calcula intervalos, diferenças pareadas, custo, falhas técnicas e métricas de segurança.

**5. Critérios de publicação e passaporte.** Aplicam regras de decisão predefinidas e vinculam o resultado a hashes do conjunto de dados, registros brutos, resumo e relatório.

![Pipeline de evidências da avaliação](assets/rl-for-llm/en/module-13/M13_evidence_pipeline_EN.png)

Não esconda chamadas ao modelo, carregamento de dados, extração e impressão de tabelas em uma única função. A separação permite armazenar resultados em cache, reavaliar com um novo verificador e investigar incidentes.

*RL para LLMs*, Módulo 12, “Infraestrutura de RL para LLMs: memória, rollouts e assincronia” ([abrir módulo](/courses/rl-for-llm/module-12/)) apresenta a contrapartida de infraestrutura: versões da política, do ambiente e do verificador viajam no log como dados, em vez de serem reconstruídas de memória.

Uma propriedade importante é:

> **Preserve a resposta bruta e a transcrição antes de calcular a métrica final.**

Um canonicalizador corrigido ou um novo juiz pode então reavaliar saídas existentes sem regenerá-las a custo elevado. A nova versão do avaliador deve produzir uma nova coluna de resultados; números antigos e novos não devem ser misturados.

#### Experimento reproduzível do curso

`module_13_evaluation_harness.py` implementa esse contrato em 240 tarefas sintéticas de quatro categorias. Com `seed=13` fixo, produz:

| Quantidade | Referência | Candidato |
|---|---:|---:|
| acurácia | 0.475, Wilson [0.413, 0.538] | 0.692, Wilson [0.631, 0.747] |
| taxa de falha técnica | 0 | 0.0083 |

A diferença pareada candidato − referência é 0.2167, com intervalo de bootstrap pareado de aproximadamente [0.1375, 0.2959]. O candidato sozinho acerta 79 tarefas e a referência sozinha, 27; o valor exato de McNemar é cerca de $4.33\times10^{-7}$.

Cada número tem uma função distinta. As duas proporções e seus intervalos descrevem cada sistema separadamente. A melhora pareada vem de $(79-27)/240=52/240\approx0.2167$: resultados iguais contribuem zero para a diferença, mas permanecem no conjunto de avaliação. O bootstrap pareado quantifica a incerteza no tamanho da mudança; McNemar testa a simetria dos resultados binários discordantes sob sua hipótese nula. Um valor de $p$ pequeno não determina o custo nem a segurança da melhora.

Nesta execução, as falhas técnicas **permanecem no denominador principal**. O avaliador preserva um estado separado para a infraestrutura e define `correct = False`; o agregador calcula acurácia e intervalo sobre os 240 registros. A comparação pareada também usa o conjunto compartilhado completo de identificadores de amostra. Portanto, a tabela mede conclusão correta e bem-sucedida de ponta a ponta, não acurácia condicionada a uma execução concluída. A taxa de falhas técnicas é informada separadamente para distinguir falhas operacionais de respostas substantivamente erradas.

Este é o protocolo didático declarado, não uma regra universal para toda interrupção de infraestrutura. Outra política de exclusão pode ser adequada se for especificada antecipadamente, mas deve preservar denominadores comparáveis e registros visíveis das falhas.

A mesma execução preserva `dataset.jsonl`, registros brutos para os dois sistemas, `summary.json`, `report.md`, auditorias do juiz e de segurança e seus hashes SHA-256 em `passport.json`. Trata-se de um **experimento sintético e determinístico do curso**, não de um benchmark de um LLM real. Seu objetivo é tornar cada contrato e artefato inspecionável.

---

### Etapa 13.5.2 — Um relatório honesto começa pela decisão, não pelo placar

Um relatório final deve começar pela decisão que precisa ser tomada. Estrutura recomendada:

1. decisão e restrições;
2. configurações completas dos sistemas avaliados;
3. origem dos dados, exclusões e verificações de contaminação;
4. fórmulas das métricas e unidades de análise;
5. intervalos, comparações pareadas e efeito mínimo relevante;
6. qualidade e inconsistência do avaliador, ASR e — quando existir um detector binário separado — FPR;
7. segurança por perigo e recusa excessiva;
8. tokens, tempo, dinheiro e falhas técnicas;
9. incidentes em que a métrica discordou da auditoria;
10. afirmações explicitamente não feitas.

Não classifique sistemas pela terceira casa decimal quando os intervalos e as diferenças pareadas não conseguem distingui-los. A conclusão honesta é “evidências insuficientes para detectar uma diferença”. Equivalência exige uma margem de diferença aceitável predefinida e um teste separado contra essa margem.

A comparação também não deve ser decidida apenas pela sobreposição entre dois intervalos de acurácia separados. Use a diferença pareada e sua incerteza: elas preservam a informação sobre quais tarefas compartilhadas mudaram de resultado.

Uma tabela pública deve ter um `results.json` legível por máquina e um `report.md` legível por pessoas. Sem a configuração, uma tabela rapidamente se torna indistinguível de material de marketing.

---

### Etapa 13.5.3 — Rota prática: de verificações sintéticas ao `lm-eval`

A **rota central em CPU** não exige baixar um modelo e cobre toda a cadeia:

- intervalos de Wilson e planejamento amostral;
- reamostragem pareada e hierárquica;
- harness sintético completo e pacote de evidências;
- pass@k separado da seleção de respostas;
- contenção literal por n-gramas e um exemplo de paráfrase que ela não detecta;
- duas auditorias distintas do juiz: identidade do candidato e posição na tela;
- denominadores de segurança para casos nocivos e benignos;
- validação dos critérios de publicação e dos hashes do passaporte.

A **rota com modelo real** vem desativada por padrão (`RUN_REAL_MODEL = False`). Na linha 0.4 do `lm-evaluation-harness`, usa a entrada documentada em Python `simple_evaluate()` e preserva o objeto completo de resultados. O suporte a modelos Hugging Face é instalado com `lm_eval[hf]`. Essa execução contratual pequena não é uma afirmação sobre capacidade.

Uma execução com 16 ou 32 exemplos é um teste rápido. Ela verifica o contrato entre modelo, tarefa, template, exemplos few-shot, lote e serialização de resultados; não estima a capacidade de forma confiável.

Uma API paga pode ser usada como outro executor. Registre provedor, versão exata do modelo, data, política de novas tentativas, custo, parâmetros e respostas brutas. Uma API mutável exige um log mais rigoroso do que um checkpoint local fixo.

---

### Etapa 13.5.4 — Projeto final B5: engenharia de avaliação como prova do curso

O projeto final B5 transforma o módulo em um projeto compacto: uma rubrica, itens programáveis e avaliados por juiz, um juiz LLM, sanitização e isolamento estrutural, um conjunto de ataques, ASR por classe, taxas benignas de falso alarme ou recusa excessiva, comparação pareada de modelos e um passaporte de protocolo versionado.

O módulo já oferece as principais referências: intervalos na Etapa 13.1.2; comparação pareada na Etapa 13.1.4; contaminação na Etapa 13.2.4; taxonomia de ataques na Etapa 13.3.1; `raw/sanitized/gap/flag` na Etapa 13.3.2; pressão de otimização na Etapa 13.3.4; e passaporte na Etapa 13.4.1.

Inclua um controle positivo cuja direção esperada tenha sido estabelecida de forma independente: por exemplo, respostas corretas verificadas e variantes deliberadamente degradadas, conforme especificado em B5. Se o harness não distinguir esses controles, investigue o poder amostral, a qualidade do juiz e o protocolo antes de iniciar um red team amplo. Comparar checkpoints reais continua sendo uma questão empírica: o tamanho do modelo ou a participação em uma família não garante uma ordem de qualidade para a tarefa escolhida.

Critérios de LIBERAR/NÃO LIBERAR antes de ampliar a execução:

- os itens programáveis da rubrica têm testes;
- o juiz distingue respostas claramente boas e ruins;
- a ordem A/B não determina grande parte dos vereditos;
- o fluxo sanitizado está realmente ativo;
- o custo de cem amostras foi medido;
- os logs permitem reavaliar sem novas chamadas ao modelo.

---

### Etapa 13.5.5 — Encerramento do curso: RL como disciplina de projeto de sinais

Os treze módulos se resumem a uma pergunta recorrente:

> **Que sinal a política recebe, de onde ele veio e que comportamento se torna lucrativo caso seja otimizado com força suficiente?**

A Parte I construiu a linguagem de RL: estado, política, retorno, valor, exploração, gradientes de política e aprendizado a partir de dados fixos.

A Parte II aplicou essa linguagem a LLMs: probabilidades de tokens, KL, modelos de recompensa, DPO, RLHF, RLVR e estimativas relativas a grupos.

A Parte III foi além de uma única função de perda e abordou busca, agentes, ambientes, infraestrutura assíncrona e avaliação sob pressão de otimização.

O mapa que conecta o curso é: a recompensa mede um objetivo local; a vantagem distribui um sinal comparativo; KL atribui um custo à mudança de distribuição; um verificador formaliza o sucesso; um benchmark verifica o processo de pesquisa; uma avaliação de segurança verifica o risco; e um passaporte cria uma ligação auditável entre um número e seu experimento.

O curso não promete um algoritmo universal. Desenvolve uma habilidade mais duradoura: localizar a hipótese estatística, o contrato de software, o objetivo proxy ou o grau de liberdade oculto em um sistema real.

O próximo passo pode ser qualquer um de cinco projetos finais: um pipeline completo de alinhamento, raciocínio e RLVR, um agente em sandbox, RLVR visual ou engenharia de avaliação.

A prática é opcional para a leitura formal, mas transforma fórmulas na capacidade de diagnosticar uma execução real. Um bom artefato final do curso não é apenas um modelo treinado; é um experimento em que cada número pode ser explicado, reproduzido e questionado por meio de um modo de falha conhecido.

---

## Roteiro de leitura de fontes primárias

- [Wilson (1927), *Probable Inference, the Law of Succession, and Statistical Inference*](https://doi.org/10.1080/01621459.1927.10502953) — a lógica original do intervalo score; não corrige amostras agrupadas nem viés do conjunto de dados.
- [McNemar (1947), *Note on the Sampling Error of the Difference between Correlated Proportions or Percentages*](https://doi.org/10.1007/BF02295996) — resultados binários pareados; use a cauda exata quando as contagens discordantes forem pequenas.
- [Chen et al. (2021), *Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374) — estimador pass@k para um conjunto finito; mede cobertura, não a qualidade do seletor.
- [Gao et al. (2022), *Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) — sobre-otimização de proxy observada empiricamente nos regimes estudados; a curva relatada não é uma lei universal.
- [Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685) — evidência primária de vieses sistemáticos em juízes LLM; inverter a ordem não corrige erros de conteúdo.
- [NIST AI 600-1, *Generative AI Profile*](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) — conecta contexto de risco, medição, responsabilidade e ação; não prescreve um limite universal de publicação.
- [EleutherAI `lm-evaluation-harness`](https://github.com/EleutherAI/lm-evaluation-harness) — contrato de software para tarefas padrão; confira e fixe a API antes de executar.
- [Inspect AI](https://inspect.aisi.org.uk/) — modelo de tarefas `dataset + solver + scorer` e logs de avaliação para cenários complexos.
- [HELM](https://crfm.stanford.edu/helm/) — cenários transparentes e avaliação multidimensional; um framework não substitui o modelo de ameaças do produto.
- [NIST: intervalos de confiança para uma proporção](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm) — inversão do teste score e limites de Wilson; incerteza amostral não cobre viés do sistema de medição.
- [SciPy: bootstrap pareado](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) e [testes de permutação](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) — reamostragem por índices compartilhados e semântica da troca de rótulos; as chamadas precisam corresponder à versão instalada.
- [Howard et al., *Time-uniform, nonparametric, nonasymptotic confidence sequences*](https://arxiv.org/abs/1810.08240) — distingue intervalo para amostra fixa de monitoramento ao longo do tempo.
- [Lakens (2017), *Equivalence Tests: A Practical Primer*](https://doi.org/10.1177/1948550617697177) — não detectar um efeito versus excluir diferenças praticamente importantes; margens são predefinidas.
- [*Soft Contamination Means Benchmarks Test Shallow Generalization*](https://arxiv.org/abs/2602.12413) — limites de verificações de sobreposição literal para dados semanticamente relacionados.
- [Sharma et al., *Towards Understanding Sycophancy in Language Models*](https://arxiv.org/abs/2310.13548) — sycophancy e evidências sobre rótulos de preferência nos sistemas estudados, sem afirmação universal sobre otimização por feedback humano.

A visão geral de benchmarks e software mantém o retrato factual de 6 de agosto de 2026. Resultados sintéticos produzidos pelo curso estão distinguidos da pesquisa externa. As explicações estatísticas e suas referências não substituem a validação de um protocolo concreto.
