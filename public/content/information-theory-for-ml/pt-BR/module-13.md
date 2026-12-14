# Módulo 13. Raciocínio em LLMs: computação, busca e informação

> **Como ler este módulo.** Este é o módulo de síntese do curso. O percurso principal é §§13.1–13.10: o que muda quando um modelo recebe mais computação no momento da inferência; por que etapas intermediárias podem ajudar sem introduzir novos dados; como distribuir um orçamento entre uma trajetória longa, múltiplos candidatos e verificação; quando contexto e ferramentas realmente acrescentam informação; e como avaliar o sistema sem confundir qualidade com custo. §13.11 aprofunda o ganho de informação por etapa e expressividade sequencial. Pode ficar para uma segunda leitura.

## 13.1. O que muda quando um modelo “pensa por mais tempo”

Considere o mesmo modelo e a mesma instrução. No primeiro regime, o modelo emite imediatamente uma resposta curta. No segundo, escreve dezenas de etapas intermediárias antes de responder. No terceiro, constrói várias soluções, executa código, observa resultados de testes e seleciona um candidato.

Os pesos não mudaram. A instrução original também não. Ainda assim, o desempenho pode diferir bastante. O que a computação adicional realmente comprou?

A palavra *raciocínio* costuma ser usada para vários fenômenos ao mesmo tempo: uma tarefa com várias etapas, cadeia de pensamento visível, procedimento de busca, uso de ferramentas ou simplesmente uma resposta correta. Isso é impreciso demais para análise de engenharia. Vamos separar cinco objetos:

1. **Computação sequencial.** A tarefa exige operações dependentes: aritmética, construção de prova, depuração ou planejamento.
2. **Estado intermediário.** O modelo armazena resultados parciais numa cadeia de pensamento visível (CoT), num rascunho oculto ou noutro estado interno.
3. **Busca.** O sistema considera vários candidatos, ramifica, volta atrás ou realoca o orçamento computacional.
4. **Observação externa.** O sistema recebe resultado de busca, saída de código, teste, medição ou resposta do ambiente.
5. **Qualidade do resultado.** Uma métrica predefinida melhora: acurácia, `pass@k`, perda logarítmica, robustez ou custo da solução.

Esses objetos se relacionam, mas não são idênticos. Uma cadeia longa pode estar errada. Uma resposta correta não prova que a prosa visível foi o mecanismo causal. A busca pode melhorar uma resposta sem produzir uma trajetória elegante. Uma calculadora pode elevar bastante a acurácia sem trazer um fato novo sobre o mundo. Um sistema de recuperação, em contraste, pode fornecer informação ausente do enunciado.

![](assets/information-theory-for-ml/en/module-13/M13_big_picture_EN.png)

O prompting de cadeia de pensamento mostrou que demonstrações passo a passo podem melhorar bastante modelos de linguagem grandes em tarefas aritméticas, simbólicas e em algumas tarefas de senso comum. Mais tarde, a computação por consulta tornou-se um recurso de otimização explícito: o sistema pode gerar mais tokens, amostrar várias trajetórias, consultar um verificador ou interagir com um ambiente.

A pergunta central do módulo é, portanto:

> **O que a computação adicional compra: nova evidência, computação mais rica sobre evidência existente ou busca mais ampla por soluções possíveis?**

A resposta depende da arquitetura do sistema. Começamos por três regimes básicos.

## 13.2. Amortização, rascunhos e busca

O pré-treinamento pode ser visto como **amortização de computação**. Um enorme custo de treino compila regularidades estatísticas, fatos, heurísticas e fragmentos de algoritmos nos parâmetros. Na inferência, o modelo aplica essa estrutura acumulada a uma instrução nova.

### Uma resposta amortizada

No regime mais simples, o modelo recebe uma instrução e emite uma resposta diretamente: $q_\theta(a\mid x)$. A maior parte do trabalho já foi paga durante o treinamento. Isso é rápido, mas o orçamento computacional por instância é pequeno. Se o procedimento necessário não tiver sido compilado numa heurística confiável, o modelo pode aceitar cedo demais uma continuação localmente plausível.

### Um rascunho sequencial

Agora o modelo gera tokens intermediários $C_1,C_2,\ldots,C_k$ antes de produzir a resposta $A$:

$$q_\theta(c_{1:k},a\mid x)=\prod_{t=1}^{k}q_\theta(c_t\mid x,c_{<t})\;q_\theta(a\mid x,c_{1:k}).$$

Cada token fornece outra aplicação sequencial do modelo e outro lugar para registrar um resultado intermediário. Um rascunho pode, assim, aumentar a **profundidade computacional efetiva** do sistema sem mudar seus parâmetros.

A ressalva “pode” importa. Um token não é automaticamente uma operação útil. O modelo pode registrar corretamente um resultado parcial, repetir-se ou tomar um caminho ruim. O orçamento adicional cria oportunidade para trabalho; não garante que o trabalho seja valioso.

### Busca explícita e interação

No terceiro regime, o sistema considera alternativas e recebe feedback. Exemplos: consistência própria — amostrar várias trajetórias e votar nas respostas; melhor de $N$ — gerar candidatos e classificá-los com um verificador; busca em feixe ou árvore; Tree of Thoughts — ramificar, avaliar estados parciais e retroceder; chamadas a interpretador, calculadora ou suíte de testes; ciclo de agente com ação, observação e ação revisada.

![](assets/information-theory-for-ml/en/module-13/M13_compute_modes_EN.png)

Uma cadeia longa ainda não é um procedimento de busca. A busca começa quando o sistema preserva alternativas, compara-as, pode abandonar uma escolha inicial ou recebe um sinal do ambiente.

### Uma fronteira útil entre amortização e busca

Num extremo está o modelo que devolve imediatamente uma resposta aprendida. No outro, um sistema que explora um espaço novo de soluções para cada instrução. Entre eles há vários regimes: rascunho curto, poucas amostras, verificação local ou orçamento adaptativo.

Esse espectro é mais útil que uma analogia literal à indução de Solomonoff. O preditor universal do Módulo 10 mistura todas as explicações computáveis e tem garantias teóricas especiais. Um LLM comum não implementa essa mistura nem herda suas garantias. A distinção entre **heurística amortizada** e **computação dedicada à instância atual**, porém, é real e útil.

## 13.3. Por que tokens intermediários podem ajudar

A explicação mais direta é computacional. A geração autorregressiva permite que um modelo aplique repetidamente o mesmo bloco de rede enquanto carrega um estado crescente.

Considere a paridade de $n$ bits: $Y=X_1\oplus X_2\oplus\cdots\oplus X_n$. Um classificador linear no vetor de bits original não consegue resolver paridade. Um único bit de memória de trabalho basta:

$$S_0=0,\qquad S_t=S_{t-1}\oplus X_t.$$

Depois de $n$ etapas, $S_n=Y$.

![](assets/information-theory-for-ml/en/module-13/M13_serial_scratchpad_EN.png)

Nenhum dado novo foi acrescentado a $X$. O procedimento mudou: uma leitura única restrita foi substituída por um algoritmo sequencial.

> **Aqui os tokens adicionais funcionam como ciclos de relógio computacionais e memória de trabalho, não como novas observações.**

Isso é mais que analogia. Sob hipóteses computacionais cuidadosamente especificadas, resultados formais mostram que etapas intermediárias de CoT ampliam a classe de computações seriais disponíveis a um Transformer somente decodificador. Por exemplo, com restrições particulares de profundidade, precisão e tamanho de representação, $T$ etapas de CoT podem implementar circuitos sequenciais de tamanho da ordem de $T$. Não é um teorema universal sobre todo LLM moderno, mas sustenta o mecanismo: decodificação sequencial pode ampliar a expressividade computacional.

### Quando um rascunho longo tem maior chance de ajudar

O ganho é mais natural quando a tarefa se decompõe em subtarefas dependentes, exige reter valores intermediários, admite verificações locais, é sensível a uma escolha inicial de ramo ou contém um procedimento difícil de comprimir numa transição local única.

Numa pergunta factual simples, uma cadeia longa pode apenas elevar o custo e criar mais pontos de erro. A qualidade não precisa, portanto, crescer monotonicamente com a quantidade de tokens. O recurso relevante não é o volume de texto isolado, mas a computação útil realizada dentro dele.

## 13.4. Informação nova ou computação nova?

Podemos agora enunciar o resultado exato central do módulo.

Seja $(X,Y^*)\sim P$, em que $X$ é toda a tarefa disponível ao modelo e $Y^*$ é a resposta correta. Um modelo fixo constrói uma cadeia interna $C$ a partir de $X$ e de aleatoriedade privada $U$: $C=G_\theta(X,U)$, com $U\perp Y^*\mid X$. Então $Y^*\to X\to C$ forma uma cadeia de Markov condicional, e a desigualdade de processamento de dados implica

$$I(C;Y^*\mid X)=0.$$

Se o modelo for determinístico, $C=f_\theta(X)$ e a conclusão é ainda mais direta. Depois de conhecida a entrada completa, a cadeia é função dessa entrada. Ela pode ajudar o modelo a **calcular** uma resposta, mas não pode conter informação estatística adicional sobre $Y^*$ além daquela já presente em $X$.

### Demonstração breve

Pela definição de independência condicional, $P(C,Y^*\mid X)=P(C\mid X)P(Y^*\mid X)$. Logo, $C$ e $Y^*$ são condicionalmente independentes dado $X$, e sua informação mútua condicional é zero.

Em forma equivalente, $p(c\mid x,y^*)=p(c\mid x)$. As identidades restantes seguem da definição de informação mútua condicional e da regra da cadeia:

$$\boxed{H(Y^*\mid X,C)=H(Y^*\mid X),\qquad I(Y^*;X,C)=I(Y^*;X)}.$$

> **Uma cadeia gerada internamente não conta a um observador ideal nenhum fato novo sobre a resposta correta além da entrada completa. Ela reorganiza informação que já estava disponível.**

Por que um modelo real ainda pode ficar mais preciso? Porque um modelo real não é um observador Bayesiano ideal que calcula instantaneamente $P(Y^*\mid X)$. Sua saída é limitada pela arquitetura, profundidade e procedimento aprendido. Um rascunho muda o caminho computacional disponível e pode tornar a função-alvo mais acessível a uma leitura posterior.

Defina a perda logarítmica do modelo após $j$ etapas por

$$\mathcal L_j=\mathbb E[-\log q_{\theta,j}(Y^*\mid X,C_{\le j})].$$

Essa perda pode diminuir porque o modelo usa melhor seus resultados intermediários. É uma redução da **perda do modelo**, não da entropia-fonte $H(Y^*\mid X)$. Nem mesmo monotonicidade está garantida para um modelo particular: uma etapa intermediária ruim pode aumentar a perda.

### Quando informação nova realmente aparece

A conclusão muda se o sistema receber uma observação externa $O$:

$$I(Y^*;X,O)=I(Y^*;X)+I(Y^*;O\mid X).$$

- busca na web ou recuperação documental;
- saída de um interpretador ou calculadora;
- resultado de uma suíte de testes;
- leitura de sensor ou resposta de API;
- resultado de ação num ambiente.

A cadeia passa a depender de $(X,O)$, e $I(O;Y^*\mid X)$ pode ser positiva. Ainda assim, uma observação pode ser ruidosa, irrelevante ou enganosa. A distinção operacional é: **cálculo interno reprocessa a entrada; interação pode acrescentar evidência**.

Também há uma sutileza sobre respostas corretas. Se a cadeia final for determinística dado $X$, então $A$ também é, e $I(A;Y^*\mid X)=0$. Isso não significa que o modelo não possa dar a resposta correta — só significa que a informação correta estava em $X$ e nos parâmetros, não foi criada pelo rascunho.

## 13.5. O que pode ser medido ao longo de uma trajetória?

A frase “esta etapa acrescentou informação” pode se referir a várias quantidades diferentes. Se não forem separadas, pede-se que a mesma curva represente progresso computacional, confiança do modelo e incerteza verdadeira da tarefa.

### Ganho de informação verdadeiro

Se $S_j$ é um estado intermediário aleatório, então $I(Y^*;S_j\mid S_{j-1})$ mede a informação adicional sobre a resposta correta no novo estado, depois de conhecido o anterior. A quantidade só faz sentido depois que os estados e a distribuição sobre tarefas e trajetórias forem definidos.

Para o contexto interno completo $S_j=(X,C_{\le j})$, sem observações externas, $I(Y^*;C_j\mid X,C_{<j})=0$. Portanto, a afirmação literal de que cada token interno contribui novos bits sobre a resposta é falsa neste modelo.

### Melhoria num preditor auxiliar

Uma alternativa prática é treinar um preditor separado $g_j(y\mid s_j)$ para recuperar a resposta a partir do estado após a etapa $j$ e medir entropia cruzada em dados reservados: $\operatorname{CE}_j=\mathbb E[-\log g_j(Y^*\mid S_j)]$.

Se ela diminuir, o estado tornou-se **mais útil para a classe de preditores escolhida**. É um diagnóstico significativo: a resposta ficou mais fácil de extrair. Mas o resultado depende da capacidade, treinamento e calibração do preditor auxiliar. A seção 13.11 decompõe a quantidade exatamente em entropia condicional mais lacuna variacional.

### Entropia preditiva

Também se pode medir $H(q_\theta(\cdot\mid S_j))$. Isso responde a outra pergunta: quão concentrada está a distribuição preditiva do próprio modelo? Baixa entropia preditiva indica concentração, não correção. Uma resposta errada com confiança pode ter entropia muito baixa.

### Fidelidade e monitorabilidade

Uma cadeia visível também pode ajudar a inspecionar o sistema. É preciso separar duas propriedades:

- **Fidelidade.** Até que ponto as etapas escritas refletem a computação que de fato influenciou a resposta?
- **Monitorabilidade.** Um observador externo consegue inferir erros, engano, uso de dica ou violações de política a partir da cadeia?

As propriedades se relacionam, mas não são equivalentes. Uma cadeia pode descrever incompletamente o mecanismo causal e ainda expor um sinal útil para monitoramento. Inversamente, uma prosa polida pode ser um relato ruim de por que a resposta foi produzida.

![](assets/information-theory-for-ml/en/module-13/M13_faithfulness_EN.png)

Uma forma de testar essas propriedades é por intervenções: remover uma etapa; substituir um número intermediário; inserir uma conclusão falsa; parafrasear a explicação sem mudar seu conteúdo; ocultar uma parte do contexto citada pela cadeia.

Se a resposta não reagir a uma mudança materialmente importante, a cadeia pode ser explicação posterior — ou o sistema pode ter reconstruído a solução por outra rota. Uma intervenção isolada raramente resolve a questão. Precisamos de tarefas controladas, vários tipos de intervenção e comparação com verificações externas.

Trabalhos recentes também mostram que pressão direta de otimização contra um monitor de cadeia de pensamento pode reduzir seu valor diagnóstico: o sistema pode aprender a ocultar a intenção indesejada sem abandonar o comportamento. Isso não torna inútil monitorar cadeias. A conclusão mais precisa é que **monitorabilidade é uma propriedade separada do sistema, que precisa ser medida, não presumida a partir de alta acurácia na tarefa**.

## 13.6. Uma trajetória longa ou vários candidatos?

O orçamento adicional pode ser gasto de maneiras diferentes: aprofundar uma trajetória, gerar muitas soluções independentes ou construir uma árvore com avaliação intermediária. A melhor escolha depende da estrutura dos erros.

### Votação entre várias trajetórias

Suponha que cada tentativa independente esteja correta com probabilidade $p$. Para $N$ ímpar, a probabilidade de maioria correta é

$$P_{\mathrm{maj}}(N,p)=\sum_{r=(N+1)/2}^{N}{N\choose r}p^r(1-p)^{N-r}.$$

Se $p>1/2$ e os erros forem realmente independentes, a maioria torna-se cada vez mais confiável. Se $p<1/2$, a votação amplifica o erro sistemático.

Consistência própria aplica ideia relacionada: amostrar caminhos de raciocínio diversos e escolher a resposta final mais frequente. Empiricamente, isso melhora muitas tarefas de várias etapas. A independência, porém, é uma hipótese forte. Se toda trajetória repetir o mesmo modelo errado, o número efetivo de tentativas independentes fica perto de um.

### Melhor de $N$ com verificador ideal

Suponha que cada candidato esteja correto com probabilidade $p$ e um verificador ideal reconheça a correção. O procedimento tem sucesso quando pelo menos um dos $N$ candidatos está correto:

$$\boxed{P_{\mathrm{oracle}}(N)=1-(1-p)^N}.$$

A fórmula mede a **cobertura do gerador**: a busca produziu uma resposta válida?

### Verificador imperfeito

Um verificador real atribui um escore $v(x,c)$ e seleciona o máximo. O resultado passa a depender de dois componentes: o gerador precisa incluir uma resposta correta; e o verificador precisa classificá-la acima das incorretas.

Quando $N$ cresce, o primeiro componente melhora e o segundo pode piorar. Uma amostra maior contém mais soluções corretas, mas também mais candidatos incorretos raros que exploram uma fraqueza do escore.

É útil relatar duas quantidades: **oracle pass@N** — havia candidato correto? — e **selected pass@N** — o verificador real o selecionou? A diferença mede o custo da seleção imperfeita.

![](assets/information-theory-for-ml/en/module-13/M13_sampling_verification_EN.png)

### Verificar pode ser mais fácil que construir — mas nem sempre

Algumas saídas são baratas de verificar: executar programa em testes, substituir uma raiz numa equação ou pedir a um assistente de provas que verifique um certificado. Nesses cenários, uma busca ampla é especialmente útil.

Não há um teorema universal de que verificar seja sempre mais fácil que gerar. Testes podem estar incompletos, especificações podem ser ambíguas e avaliar texto aberto pode ser tão difícil quanto produzi-lo. Analogias da teoria da complexidade podem sugerir caminhos, mas não substituem a análise do verificador real.

## 13.7. Aprendizado em contexto: quando o contexto realmente traz evidência

Cadeias intermediárias e demonstrações no prompt são ambas texto na janela de contexto, mas seus papéis informacionais diferem.

Seja $Z$ uma tarefa latente, convenção de rotulagem ou regra; sejam demonstrações $D=\{(x_i,y_i)\}_{i=1}^{m}$ condicionalmente independentes dado $Z$, cada uma com lei $p(x,y\mid z)$. Então $p(z\mid D)\propto p(z)\prod_{i=1}^{m}p(x_i,y_i\mid z)$.

Seja o novo par $(x_{m+1},y_{m+1})$ condicionalmente independente de $D$ dado $Z$, com a mesma lei. A nova entrada também pode trazer evidência sobre a tarefa, então a previsão é

$$p(y_{m+1}\mid x_{m+1},D)=\int p(y_{m+1}\mid x_{m+1},z)\,p(z\mid x_{m+1},D)\,dz.$$

Aqui, $p(z\mid x_{m+1},D)\propto p(x_{m+1}\mid z)p(z\mid D)$. Se a nova entrada não trouxer informação sobre $Z$ dado $D$, a posterior simplifica-se para $p(z\mid D)$. Essa condição precisa ser declarada, não presumida para uma distribuição arbitrária $p(x,y\mid z)$.

Se as demonstrações dependerem da tarefa latente, então $I(Z;D)>0$. Elas realmente informam o sistema sobre a regra vigente. Um rascunho interno construído depois de observar o prompt completo tem outro papel: organiza a computação sobre o contexto disponível.

![](assets/information-theory-for-ml/en/module-13/M13_icl_bayesian_EN.png)

Em ambientes generativos especiais, o aprendizado em contexto pode ser derivado como inferência Bayesiana implícita sobre um conceito latente. Um resultado é provado para misturas de modelos de Markov ocultos sob uma estrutura especificada para documentos de pré-treinamento. Trabalhos sobre cabeças de indução oferecem outro quadro mecanístico para copiar e continuar padrões.

O limite importa. Esses modelos especiais não implicam que um LLM arbitrário armazene explicitamente uma posterior exata, que todo prompt tenha sido gerado de uma mistura de tarefas ou que todo comportamento ICL seja ótimo segundo Bayes. O modelo de tarefa latente ainda oferece uma pergunta útil: **qual variável ficou mais identificável depois das demonstrações e quais observações mudaram o estado de conhecimento?**

## 13.8. Como modelos de raciocínio são treinados

Capacidades modernas de múltiplas etapas costumam resultar de vários ciclos que interagem. Convém separar imitação, procedimentos de gerar e filtrar, e otimização com feedback.

### 1. Imitar trajetórias boas

No treinamento supervisionado, o modelo vê pares de tarefas e soluções trabalhadas e maximiza sua verossimilhança. Aprende formato, decomposições comuns e transições locais.

O sinal é denso, mas herda a qualidade das demonstrações. O modelo pode aprender rituais desnecessários, atalhos frágeis ou erros convincentemente escritos.

### 2. Gerar, verificar e treinar novamente

Um ciclo comum é: gerar várias trajetórias; verificar respostas finais ou etapas intermediárias; reter exemplos bem-sucedidos; ajustar o modelo com os dados filtrados; repetir.

STaR é um exemplo inicial desse padrão de bootstrapping: o modelo gera justificativas, mantém as que levam a respostas corretas e aprende com elas. Amostragem por rejeição, destilação e conjuntos sintéticos de raciocínio usam mecanismos relacionados.

Surge imediatamente um risco sistemático: a filtragem só pode recompensar aquilo que consegue verificar. Se a checagem observa somente a resposta final, trajetórias com justificativas intermediárias incorretas, mas resultado correto por acaso, podem entrar no conjunto de treino.

### 3. Feedback de resultado e de processo

**Recompensas de resultado** avaliam o fim: os testes passaram? O resultado numérico coincidiu? Uma condição formal foi satisfeita? Esse sinal escala bem em domínios com verificação automática barata e sustenta o aprendizado por reforço com recompensas verificáveis (RLVR).

**Supervisão de processo** avalia transições intermediárias. Pode localizar erros e treinar um modelo de recompensa de processo, mas exige rótulos mais caros ou verificador automatizado confiável.

Trabalhos sobre verificadores matemáticos e supervisão passo a passo mostram que selecionar candidatos e supervisionar etapas pode melhorar bastante o desempenho nos contextos respectivos. DeepSeek-R1 demonstrou, por sua vez, que aprendizado por reforço em grande escala com resultados verificáveis pode suscitar estratégias longas de checagem e revisão; o pipeline de treinamento completo depois usou etapas adicionais, entre outras razões, para melhorar legibilidade e estabilidade do comportamento.

![](assets/information-theory-for-ml/en/module-13/M13_training_feedback_EN.png)

### Onde entra Goodhart

Quando um escore vira alvo de otimização, o sistema procura maneiras de aumentá-lo. Modos de falha incluem explorar um verificador fraco; passar em testes incompletos; produzir cadeias longas porém vazias; imitar o estilo de uma derivação correta sem conteúdo confiável; ocultar comportamento indesejado de um monitor.

A regularização KL em relação a uma política de referência pode limitar a deriva distributiva, como discutido no Módulo 8. Não é certificado PAC-Bayes e não garante trajetória verdadeira: os objetos aleatórios, operações de média e hipóteses dos teoremas são distintos.

> **Gerador, verificador e fonte de recompensa formam um único sistema. Nenhum componente pode ser avaliado sem considerar os erros dos outros dois.**

## 13.9. Como avaliar um sistema de raciocínio

Um único número final de acurácia esconde demais. Dois sistemas podem obter o mesmo escore, enquanto um usa dez vezes mais tokens. Um gerador pode quase sempre incluir a resposta, mas seu verificador selecioná-la errado repetidamente. Uma cadeia visível pode ajudar o monitoramento e representar mal a computação causal.

Precisamos de uma fronteira entre qualidade e custo.

### Qualidade da resposta

- `pass@1` e `pass@k`;
- acurácia após seleção do verificador;
- perda logarítmica e calibração, quando há probabilidades;
- robustez a paráfrases, números alterados e variantes contrafactuais.

### Custo computacional

- número de tokens intermediários;
- número de trajetórias;
- FLOPs, latência e custo monetário;
- número de chamadas de ferramentas;
- memória máxima e paralelismo permitido.

### Cobertura da busca e qualidade de seleção

- oracle pass@N;
- selected pass@N;
- correlação dos erros entre trajetórias;
- calibração e robustez do verificador;
- orçamento a partir do qual amostragem adicional deixa de compensar.

### Fidelidade e monitorabilidade

- sensibilidade da resposta a intervenções na cadeia;
- capacidade de localizar a primeira etapa errada;
- concordância com verificações formais;
- capacidade de um monitor independente detectar violações conhecidas;
- se essa capacidade sobrevive à otimização contra o próprio monitor.

### Generalização

- novos modelos de tarefa, não apenas números novos;
- proteção contra contaminação do benchmark;
- transferência a comprimentos e níveis de dificuldade diferentes;
- domínios com verificação automática mais fraca;
- cenários de agente sob mudança de distribuição.

### Orçamentos adaptativos

Seja $Q(B)$ a qualidade sob orçamento computacional $B$. Importa não só o melhor ponto, mas o formato da curva $B\mapsto Q(B)$. Instruções fáceis podem ser resolvidas quase imediatamente. Tarefas de dificuldade média podem se beneficiar de várias amostras ou trajetória mais longa. Para tarefas fora da cobertura atual do modelo, computação adicional pode apenas produzir muitas variantes do mesmo erro.

Um estudo de escalonamento de computação ótima no tempo de teste constatou que a melhor forma de gastar computação de inferência depende fortemente da dificuldade do prompt. Na configuração estudada, alocação adaptativa foi mais de quatro vezes mais eficiente que uma linha de base melhor de $N$; num subconjunto, um modelo menor com mais computação de inferência superou um modelo com catorze vezes mais parâmetros ao mesmo número de FLOPs.

![](assets/information-theory-for-ml/en/module-13/M13_evaluation_frontier_EN.png)

Isso não é uma lei de que computação de inferência sempre vence escalonamento de modelo. O resultado exige cobertura não nula do gerador, verificador útil e regra apropriada para alocar orçamento. Uma comparação justa fixa o protocolo completo de busca, verificação e parada — não apenas o modelo-base.

## 13.10. O que foi provado, o que foi observado e o que segue como hipótese

A pesquisa sobre raciocínio torna especialmente fácil transformar uma imagem útil numa suposta lei. Por isso, classificamos as afirmações conforme seu status.

### Resultados exatos sob modelos declarados

- Se uma cadeia interna for gerada apenas a partir da entrada completa e de aleatoriedade independente, então $I(Y^*;C\mid X)=0$.
- Sob tentativas independentes, a acurácia de maioria tem a forma binomial apresentada acima.
- Com verificador ideal, $P_{\mathrm{oracle}}(N)=1-(1-p)^N$.
- Demonstrações podem conter informação sobre uma tarefa latente.
- Sob hipóteses especiais, etapas sequenciais de CoT aumentam a expressividade computacional de Transformers.

### Constatações empíricas

- Prompting passo a passo melhora várias tarefas de múltiplas etapas.
- Computação adicional em tempo de teste pode produzir grandes ganhos, mas dependem da tarefa e estratégia.
- Verificadores e supervisão de processo ajudam em alguns domínios com resultados verificáveis.
- Cadeias visíveis nem sempre relatam fielmente o mecanismo causal.
- Cadeias podem apoiar o monitoramento, mas esse valor é sensível à pressão de otimização.

### Perspectivas de pesquisa

- raciocínio como troca entre amortização e busca;
- comprimento da trajetória como aproximação à dificuldade computacional;
- ganho de informação por etapa como medida universal de qualidade do raciocínio;
- LLM como aproximação finita de um preditor universal.

O último grupo é valioso quando leva a um modelo testável. Torna-se perigoso quando o domínio da analogia desaparece da afirmação.

## 13.11. Aprofundamento matemático: ganho de informação por etapa

> **Opcional numa primeira leitura.** Agora especificamos quando a redução da entropia cruzada pode ser relacionada à informação mútua condicional e por que a definição de estado altera a interpretação.

### Estados arbitrários e encaixados

Para $S_{j-1}$ e $S_j$ arbitrários,

$$I(Y;S_j\mid S_{j-1})=H(Y\mid S_{j-1})-H(Y\mid S_{j-1},S_j),$$

$$I(Y;S_{j-1}\mid S_j)=H(Y\mid S_j)-H(Y\mid S_{j-1},S_j).$$

Subtraindo, obtemos a identidade exata

$$\boxed{H(Y\mid S_{j-1})-H(Y\mid S_j)=I(Y;S_j\mid S_{j-1})-I(Y;S_{j-1}\mid S_j)}.$$

Logo, a redução da entropia condicional entre dois estados arbitrários é um **saldo líquido**: informação relevante recém-disponível menos informação relevante perdida quando o estado antigo é substituído.

Se o estado antigo puder ser recuperado do novo, então $I(Y;S_{j-1}\mid S_j)=0$, e temos $I(Y;S_j\mid S_{j-1})=H(Y\mid S_{j-1})-H(Y\mid S_j)$. A condição de encaixe não pode ser omitida silenciosamente.

### Uma etapa interna seguida por observação externa

Suponha que na etapa $j$ o sistema primeiro construa um estado interno $C_j$ e depois receba uma observação externa $O_j$. Seja $H_j=(H_{j-1},C_j,O_j)$ o histórico completo. Se $C_j$ for gerado de $H_{j-1}$ e de aleatoriedade independente, então $I(Y;C_j\mid H_{j-1})=0$. Pela regra da cadeia,

$$I(Y;C_j,O_j\mid H_{j-1})=I(Y;O_j\mid H_{j-1},C_j).$$

Na contabilidade informacional completa, o novo sinal chegou por $O_j$. A etapa interna pode determinar **qual observação solicitar**, tornando-a mais valiosa, mas não criou por si só um fato externo.

### Entropia cruzada de um preditor auxiliar

Se $g_j(y\mid s_j)$ prevê a resposta a partir do estado $S_j$, sua entropia cruzada esperada é $\operatorname{CE}_j=\mathbb E[-\log g_j(Y\mid S_j)]$. Ela se decompõe como $\operatorname{CE}_j=H(Y\mid S_j)+\Delta_j$, onde

$$\Delta_j=\mathbb E_{S_j}D_{\mathrm{KL}}(P(\cdot\mid S_j)\|g_j(\cdot\mid S_j))\ge0$$

é a lacuna variacional.

Para estados arbitrários,

$$\operatorname{CE}_{j-1}-\operatorname{CE}_j=I(Y;S_j\mid S_{j-1})-I(Y;S_{j-1}\mid S_j)+\Delta_{j-1}-\Delta_j.$$

Uma diferença de entropia cruzada equivale à informação mútua condicional somente sob duas condições adicionais: o estado antigo pode ser recuperado do novo; e as lacunas preditivas são iguais, desprezíveis ou controladas separadamente. A entropia preditiva de um único modelo não estabelece nenhuma das condições.

### Por que um estado de trabalho pode ficar “mais informativo”

Resta uma sutileza. Se a atualização for $S_j=F(S_{j-1},U_j)$, com $U_j\perp Y\mid S_{j-1}$, e não receber $X$ nem dados externos, a desigualdade de processamento de dados dá $I(Y;S_j)\le I(Y;S_{j-1})$. A informação não pode aumentar.

Num LLM, porém, cada etapa costuma prestar atenção novamente ao prompt original: $S_j=F(S_{j-1},X,U_j)$. Um estado de trabalho comprimido $S_j$ pode então ter mais informação mútua com $Y$ do que $S_{j-1}$: extraiu outro aspecto relevante de $X$. O par completo $(X,C_{\le j})$, contudo, continua carregando no máximo a informação sobre $Y$ que já estava em $X$.

Esta é a distinção correta: **a acessibilidade a um estado ou leitor restrito pode aumentar; a informação total na entrada completa mais a cadeia interna não aumenta sem observação externa**.

### Expressividade sequencial

A teoria da informação pergunta de onde veio a evidência. A teoria da computação pergunta quais funções podem ser implementadas sob um orçamento. Sob hipóteses particulares de precisão e tamanho de representação, um Transformer de profundidade fixa sem CoT fica restrito a uma classe de computações paralelas, enquanto $T$ etapas sequenciais podem realizar circuitos de tamanho da ordem de $T$. As duas linguagens se complementam: informação mútua contabiliza evidência disponível; expressividade computacional contabiliza a capacidade de transformá-la numa resposta.

## 13.13. Conclusão: informação não é computação

O curso começou separando informação e significado. Termina com uma distinção relacionada, mas nova: **informação e computação não são a mesma coisa**.

Um sistema pode receber todos os dados necessários e ainda falhar ao calcular a resposta. Pode transformar corretamente dados conhecidos sem aprender um fato novo. Pode recuperar evidência nova e integrá-la mal. E pode produzir uma explicação persuasiva que só parcialmente reflete o mecanismo causal por trás da resposta.

Um sistema de raciocínio deve, portanto, ser analisado em vários eixos: parâmetros fornecem competência amortizada; tokens intermediários fornecem profundidade sequencial e memória de trabalho; amostragem de candidatos fornece amplitude de busca; um verificador fornece uma regra de seleção; ferramentas e ambientes podem fornecer computação ou observações novas; a métrica define o que o sistema é treinado para contar como sucesso.

A teoria da informação tem aqui seu melhor papel. Não promete uma definição mágica de inteligência; força-nos a identificar variáveis aleatórias, fontes de dados, dependências condicionais e custos de erro. A teoria da computação acrescenta quais procedimentos estão disponíveis. A metodologia experimental pergunta se o mecanismo proposto sobrevive além de um benchmark.

> **Tokens extras não são automaticamente conhecimento extra. Com mais frequência, oferecem tempo adicional, memória de trabalho, amplitude de busca e oportunidades de checagem.**

Essa separação nos permite discutir sistemas modernos de raciocínio sem cair em nenhum extremo: reduzi-los a “apenas o próximo token” ou tratar uma cadeia longa como prova de compreensão.

## Fontes principais

1. J. Wei et al., [*Chain-of-Thought Prompting Elicits Reasoning in Large Language Models*](https://arxiv.org/abs/2201.11903), 2022.
2. X. Wang et al., [*Self-Consistency Improves Chain of Thought Reasoning in Language Models*](https://arxiv.org/abs/2203.11171), 2022.
3. K. Cobbe et al., [*Training Verifiers to Solve Math Word Problems*](https://arxiv.org/abs/2110.14168), 2021.
4. S. Yao et al., [*Tree of Thoughts: Deliberate Problem Solving with Large Language Models*](https://arxiv.org/abs/2305.10601), 2023.
5. H. Lightman et al., [*Let’s Verify Step by Step*](https://arxiv.org/abs/2305.20050), 2023.
6. C. Snell et al., [*Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters*](https://arxiv.org/abs/2408.03314), 2024.
7. J.-F. Ton, M. F. Taufiq e Y. Liu, [*Understanding Chain-of-Thought in LLMs through Information Theory*](https://arxiv.org/abs/2411.11984), 2024.
8. T. Lanham et al., [*Measuring Faithfulness in Chain-of-Thought Reasoning*](https://arxiv.org/abs/2307.13702), 2023.
9. Y. Chen et al., [*Reasoning Models Don’t Always Say What They Think*](https://arxiv.org/abs/2505.05410), 2025.
10. B. Baker et al., [*Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation*](https://arxiv.org/abs/2503.11926), 2025.
11. Z. Li et al., [*Chain of Thought Empowers Transformers to Solve Inherently Serial Problems*](https://arxiv.org/abs/2402.12875), 2024.
12. S. M. Xie et al., [*An Explanation of In-context Learning as Implicit Bayesian Inference*](https://arxiv.org/abs/2111.02080), 2021.
13. C. Olsson et al., [*In-context Learning and Induction Heads*](https://arxiv.org/abs/2209.11895), 2022.
14. E. Zelikman et al., [*STaR: Bootstrapping Reasoning With Reasoning*](https://arxiv.org/abs/2203.14465), 2022.
15. DeepSeek-AI, [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948), 2025.
