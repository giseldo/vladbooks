# Módulo 1. Introdução

> **Como ler este módulo.** A primeira leitura obrigatória abrange as seções 1.1–1.4. A seção 1.3 usa fórmulas como uma breve ponte da probabilidade à entropia e à entropia cruzada; a seção 1.4 explica o percurso do curso. As seções de visão geral e referências seguintes não precisam ser lidas em sequência. As seções 1.9–1.10 preservam a derivação rigorosa completa da entropia de Shannon para uma segunda leitura, de preferência após o Módulo 2 ou 4.

> **Três cursos, um programa.** “Teoria da Informação para ML: de PLN e LLMs a visão computacional e RL” fornece a base matemática da série. Dois cursos complementares independentes desenvolvem os temas aplicados: “LLMs Modernos” aborda arquitetura, treinamento, inferência e avaliação de modelos de linguagem atuais; “Aprendizado por Reforço para LLMs” desenvolve treinamento por feedback, RLVR e sistemas agênticos. Cada curso pode ser feito de forma independente: as referências cruzadas oferecem aprofundamento opcional, sem substituir explicações necessárias para prosseguir.

## 1.1. Informação e significado: por que não são a mesma coisa

Em 1948, Claude Shannon não estava apenas desenvolvendo uma teoria da transmissão por fios telegráficos. Ele construía uma linguagem comum para fontes, códigos e canais ruidosos. A pergunta de engenharia era quase provocativamente simples: **qual é o menor recurso necessário para transmitir uma mensagem com confiabilidade?** Para respondê-la, era preciso medir a incerteza antes de a mensagem chegar.

Comecemos pela intuição. A afirmação “amanhã o sol nascerá em Paris” quase não altera nossas expectativas. “Um tornado atingirá Paris amanhã”, caso se confirme, as altera profundamente. O segundo evento não precisa ser mais valioso, profundo ou significativo. Ele simplesmente é muito menos provável segundo o modelo de mundo escolhido e, por isso, mais surpreendente.

Esta é a primeira ideia não trivial do curso: ***informação e significado não são a mesma coisa***. Shannon deliberadamente deixou a semântica fora dos limites do problema de engenharia. À primeira vista, isso parece abandonar a parte interessante. Na prática, a restrição tornou a matemática possível: em vez de debater o valor de uma mensagem, obtivemos probabilidades, códigos, limites de compressão e capacidade de canal.

Hoje esse passo parece natural, mas foi conceitualmente radical. Nyquist e Hartley já haviam relacionado comunicação ao número de mensagens distinguíveis e a uma escala logarítmica. Shannon acrescentou fontes probabilísticas, probabilidades desiguais de mensagens, sequências longas e ruído, reunindo tudo numa única teoria.

Tenha essa escolha em mente. Um modelo de linguagem probabilístico pode ser convertido em compressor sem perdas, e sua log-verossimilhança negativa se relaciona ao comprimento do código. Mas comprimir bem um texto não equivale a compreendê-lo; uma perda baixa não certifica a veracidade; e “entropia da linguagem” só se torna expressão precisa depois de especificarmos o modelo de fonte e o regime de sequências longas relevante. **A estrutura de Shannon é poderosa não por medir tudo, mas por medir uma camada do problema com precisão incomum.**

### Três perguntas que basta distinguir em palavras, por enquanto

Mais adiante, introduziremos três quantidades próximas, mas distintas: o quanto surpreende este resultado observado em particular; quanta incerteza a fonte tem, em média, antes da observação; e quanto observar uma variável reduz, em média, a incerteza sobre outra.

Na linguagem comum, as três podem ser chamadas de “informação”. Na matemática, tornam-se objetos diferentes: surpresa (ou informação própria), entropia e informação mútua. As fórmulas aparecerão quando começarem a explicar algo: as duas primeiras no Módulo 2 e a terceira no Módulo 5. Por enquanto, importa mais distinguir as perguntas do que memorizar a notação.

## 1.2. A estrutura de Shannon: pontos fortes e limitações

A estrutura de Shannon é útil justamente porque responde a uma família restrita de perguntas. Primeiro veremos o que essa restrição nos oferece e, em seguida, delimitaremos com precisão o alcance das afirmações.

### Onde a estrutura de Shannon é produtiva

**Treinamento de modelos de linguagem.** A entropia cruzada define uma tarefa clara: a distribuição do modelo deve atribuir alta probabilidade às continuações observadas. Isso torna entropia cruzada, perplexidade e bits por token medidas significativas, e faz da conexão entre predição e compressão uma construção matemática, não uma metáfora. O objetivo em si, porém, não inclui um teste separado de veracidade factual ou compreensão. Isso não implica que um modelo seja incapaz de aprender representações úteis; significa que esse comportamento não é garantido apenas pela função de perda.

**Compressão de imagens e áudio.** JPEG, MP3 e codecs neurais modernos podem ser vistos como diferentes maneiras de trocar taxa de bits por uma distorção aceitável. Um codec prático não precisa estar exatamente na fronteira teórica $R(D)$, e a medida de distorção já codifica quais erros consideramos importantes. Ainda assim, teoria da taxa-distorção é a linguagem adequada para expressar essa troca. O Módulo 9 reutiliza essa ideia para quantizar pesos e ativações de redes neurais.

**Aprendizado de representações por gargalo de informação.** O Gargalo de Informação formula uma pergunta normativa: quanta informação sobre a entrada uma representação $T$ deve reter para não perder informação relevante para um alvo $Y$? É uma formulação poderosa quando as variáveis e o codificador estocástico estão explícitos. Ela não explica automaticamente toda rede profunda determinística; em modelos contínuos, a informação mútua pode ser difícil de definir e ainda mais difícil de estimar.

### Onde a estrutura de Shannon é insuficiente

**Alucinações de LLMs.** O treinamento por entropia cruzada ensina o modelo a reproduzir uma distribuição de continuações textuais. Ele não verifica cada afirmação em relação ao mundo externo. Portanto, entropia cruzada baixa, por si só, não garante confiabilidade factual. Recuperação de informação, ferramentas, verificação e feedback externo acrescentam sinais ausentes no treinamento puro por verossimilhança.

**Reward hacking e lei de Goodhart.** Uma recompensa proxy é útil enquanto permanece alinhada ao objetivo real na região visitada pela política. Uma otimização forte pode levar o sistema a uma região em que essa relação muda. A regularização por KL no RLHF cobra pela distância em relação a uma política de referência e, assim, cria uma região de confiança distributiva. Esse é um mecanismo importante, não um certificado de que a proxy se tornou o objetivo verdadeiro.

**Raciocínio, fatos e causalidade.** Um modelo probabilístico pode armazenar fatos em seus parâmetros e executar cálculos complexos; portanto, dizer que “modelos estatísticos não raciocinam” é simplista demais. A limitação precisa é mais restrita: o treinamento por verossimilhança, sozinho, não garante correção causal, execução exata de algoritmos ou extrapolação estável para além da distribuição de treinamento.

### Comentário adicional

O limite não se resume ao slogan “a teoria da informação ignora o significado”. Quantidades de Shannon são definidas em relação a uma fonte probabilística e a um canal. O significado muitas vezes exige também um mundo externo, os objetivos do receptor, uma estrutura causal e um critério para ações bem-sucedidas.

A teoria da informação algorítmica, no Módulo 10, muda o foco para comprimento de programas, computabilidade e predição universal. Ela amplia o mapa, mas não fornece uma teoria completa da semântica. Isso não é uma falha da estrutura. É rigor intelectual: saiba o que a fórmula mede e até onde vai sua promessa.

## 1.3. Por que aparecem logaritmos: uma breve ponte para a entropia

> **Apenas um passo matemático.** O objetivo é enxergar o mecanismo, não memorizar uma fórmula de antemão. O Módulo 2 apresenta a entropia sistematicamente; as seções 1.9–1.10 trazem a derivação axiomática completa.

Comecemos por uma pergunta natural: **como medir a surpresa de um único evento?** Se um evento tem probabilidade $p$, escrevamos sua surpresa como $s(p)$. Se dois eventos são independentes, a probabilidade conjunta é $pq$. Saber os dois deve somar suas contribuições informacionais:

$$s(pq)=s(p)+s(q).$$

Essa exigência transforma produtos de probabilidades em somas de informação. Essa é exatamente a função de um logaritmo. Sob condições usuais de regularidade, como continuidade e aumento da surpresa quando a probabilidade diminui,

$$s(p)=-c\log p,$$

em que a constante positiva $c$ e a base do logaritmo determinam a unidade.

Na base 2, um evento de probabilidade $1/2$ tem surpresa de 1 bit, e um evento de probabilidade $1/8$ tem surpresa de 3 bits. Dois lançamentos independentes de uma moeda equilibrada produzem quatro sequências equiprováveis e 2 bits: um para cada escolha. O logaritmo não é decorativo; ele expressa a exigência de que etapas independentes se somem.

Para uma fonte uniforme com $n$ resultados, cada resultado tem probabilidade $1/n$ e surpresa $-\log_2(1/n)=\log_2n$. Essa já é a resposta de Hartley: o número de alternativas equiprováveis é medido em escala logarítmica. Uma fonte não uniforme exige mais um passo: calcular a surpresa média usando as probabilidades dos próprios resultados:

$$H(P)=\mathbb E_{X\sim P}[-\log_2 P(X)]=-\sum_x P(x)\log_2P(x).$$

Esta é a fórmula de Shannon, desenvolvida em detalhe no Módulo 2. Aqui ela aparece como resposta a duas exigências: resultados raros devem ser mais surpreendentes, e etapas independentes devem contribuir de forma aditiva.

### Por que isso aparece imediatamente em aprendizado de máquina

Um modelo autorregressivo fatoriza a probabilidade de uma sequência em probabilidades condicionais:

$$q(x_{1:T})=\prod_{t=1}^T q(x_t\mid x_{<t}).$$

Aplicar o logaritmo transforma o produto numa soma:

$$-\log_2 q(x_{1:T})=\sum_{t=1}^T -\log_2 q(x_t\mid x_{<t}).$$

Para uma sequência observada, essa quantidade é a **log-verossimilhança negativa** (NLL, na sigla em inglês). Calcular sua média num conjunto de dados dá a entropia cruzada empírica entre os dados e o modelo. Por isso, NLL e entropia cruzada aparecem lado a lado na prática de ML, embora uma denomine a perda de uma observação ou conjunto e a outra, uma esperança ou média empírica.

As contribuições de NLL por token se somam para formar a perda da sequência. A mesma soma dá o comprimento de código ideal quando as probabilidades preditivas são fornecidas a um codificador de entropia. Um arquivo físico inclui a sobrecarga do codificador, e um sistema completo talvez também contabilize o armazenamento ou a transmissão do modelo, mas a conexão entre previsão e comprimento de código já é exata.

![](assets/information-theory-for-ml/en/module-01/M1_axiom_log_EN.png)

### Onde termina a derivação breve

A aditividade nos deu a forma logarítmica da surpresa e $\log n$ para uma fonte uniforme. Isso ainda não basta para determinar a fórmula de Shannon em toda distribuição não uniforme: as entropias de Rényi também são aditivas para produtos independentes e também valem $\log n$ na distribuição uniforme.

A derivação completa precisa de uma ideia mais forte. Se uma escolha ocorre em duas etapas, a incerteza total deve ser igual à incerteza da primeira etapa mais a incerteza condicional média da segunda. Essa regra de agrupamento ponderado é a ponte entre o caso uniforme e $-\sum p_i\log p_i$. As seções 1.9–1.10 constroem essa ponte; na primeira leitura, basta entender por que ela é necessária.

## 1.4. Estrutura do curso e como lê-lo

### Percurso principal e segunda leitura

Cada módulo tem um **percurso principal de ML** e aprofundamentos matemáticos claramente marcados. O percurso principal começa com um problema reconhecível, introduz a matemática mínima necessária e retorna a modelos, dados ou treinamento. Um aprofundamento preserva uma prova completa, condições mais gerais e contraexemplos, mas não é um exame de admissão.

A separação já funciona neste módulo. Para prosseguir, basta distinguir probabilidade, surpresa e significado; entender o alcance da estrutura de Shannon; e acompanhar o mecanismo logarítmico breve da seção 1.3. A derivação completa da entropia é valiosa, mas é melhor lê-la como uma segunda camada, depois que a entropia já se tornou um objeto familiar de trabalho.

### Terminologia

A versão em inglês usa diretamente a terminologia profissional padrão. Na versão russa, o equivalente em inglês importante aparece na primeira ocorrência, enquanto o texto explicativo permanece predominantemente em russo. Nomes de métodos, APIs e abreviações estabelecidas — softmax, logits, teacher forcing, ELBO, InfoNCE, RLHF, DPO e PyTorch — mantêm suas formas padrão nas duas versões.

Por essa mesma razão, a versão russa deste módulo contém uma nota adicional sobre as palavras *выпуклая* e *вогнутая*, cujos sentidos cotidianos em russo induzem a leitura oposta de convexa e côncava. O inglês não precisa dessa nota, então as duas versões do Módulo 1 diferem por uma seção e a numeração posterior fica deslocada em uma unidade. Todos os outros módulos têm numeração idêntica nos dois idiomas.

### Formato típico de um módulo

Um módulo começa com uma pergunta: por que precisamos desse novo conceito? Em seguida vêm a intuição, o modelo formal e a equação principal. Uma prova curta permanece no texto principal quando revela o mecanismo; um argumento técnico longo vai para um aprofundamento. Depois examinamos um exemplo clássico, uma aplicação direta em ML, os limites da interpretação e um exercício ou cálculo para verificar a compreensão.

A ordem importa. KL, informação mútua ou MaxEnt podem facilmente virar uma coleção de símbolos. É muito mais útil entender qual pergunta de engenharia produziu a fórmula, o que ela garante e qual erro de raciocínio ajuda a evitar.

O ritmo é deliberadamente flexível. Um módulo pode levar uma noite ou uma semana. O percurso principal M1–M9 já forma uma camada prática autossuficiente; M10–M13 acrescentam teoria avançada e temas de fronteira; M14–M15 são especializações opcionais.

> **O percurso obrigatório do Módulo 1 termina aqui.** Continue com o Módulo 2. Se for útil, consulte rapidamente a seção 1.5 como mapa do curso; volte às referências quando precisar; e abra as seções 1.9–1.10 quando quiser acompanhar o mecanismo matemático completo.

## 1.5. Programa do curso: visão geral

O curso está organizado em quatro círculos concêntricos, do núcleo da teoria clássica de Shannon às extensões modernas em ML.

**Núcleo da linguagem (Módulos 2–3 e 5).** Entropia, entropia cruzada, divergência KL e informação mútua são as medidas fundamentais sobre as quais o restante se apoia. O Módulo 4, mais técnico, funciona como uma rede de segurança: desigualdade de Jensen e ferramentas relacionadas, sem as quais os módulos posteriores ficam desnecessariamente difíceis.

**Teoria clássica de Shannon (Módulos 6–7).** Teoremas de codificação de fontes e canais. Aqui a teoria encontra a realidade da engenharia: compressão e comunicação. Esta é a raiz histórica do tema e também o ponto em que as conexões com ML moderno começam a surgir — a hipótese de que compressão pode testar inteligência, o contexto como recurso limitado, a atenção como possível analogia de canal. São perspectivas e heurísticas, não corolários diretos dos teoremas de Shannon.

**Princípios de inferência (Módulos 8–9).** MaxEnt, Gargalo de Informação e taxa-distorção. Aqui a teoria da informação se torna uma estrutura normativa para construir sistemas. Softmax surge como solução de um problema de “pontuação esperada mais regularização por entropia”; o ótimo de RLHF regularizado por KL tem forma de Gibbs em relação à política de referência; um VAE admite interpretações por taxa-distorção e Gargalo de Informação. Cada afirmação exige um problema de otimização explicitamente definido — sem ele, analogias atraentes tornam-se excessivamente fortes.

**Extensões (Módulos 10–13).** Teoria da informação algorítmica; divergências $f$ e caracterizações variacionais; generalização em termos de informação (limites PAC-Bayes e de IM); e um módulo de fronteira sobre raciocínio em LLMs. Esses tópicos vão além da engenharia clássica de comunicações e mostram até onde a linguagem da teoria da informação alcança no ML moderno — às vezes como teorema exato, às vezes como modelo de pesquisa.

**Módulos bônus (opcionais).** Dois módulos adicionais ampliam o curso lateralmente em relação ao percurso principal:

- **Módulo 14 — Teoria da informação em visão computacional.** Codecs neurais de imagem como continuação do Módulo 6 para fontes contínuas; ligações entre modelos de difusão, estimação, identidades de score e I–MMSE; métodos contrastivos, de autodestilação e reconstrução mascarada em visão computacional; perdas perceptuais e métricas distributivas. Nem todos esses métodos maximizam informação mútua, e LPIPS, SSIM e FID não são divergências da teoria da informação: o módulo separa teoremas diretos de interpretações úteis.
- **Módulo 15 — Geometria da informação.** Informação de Fisher como métrica riemanniana numa variedade estatística, gradientes naturais e aproximação quadrática local da KL pela matriz de Fisher. A própria KL não é uma distância riemanniana. Este módulo aprofunda os Módulos 3, 4 e 11. *Público-alvo:* profissionais de ML que trabalham com RL, fluxos normalizantes ou regimes delicados de otimização nos quais o gradiente descendente comum sofre com parametrizações mal condicionadas.

**Três níveis de profundidade.** O curso foi concebido para que **você possa parar ao fim de qualquer um dos três níveis** e ainda tenha uma visão coerente e autossuficiente:

- *Nível 1 — ferramentas básicas (M1–M9).* Suficiente para quem trabalha com ML: entropia, KL/entropia cruzada, informação mútua, teoremas de codificação de fontes e canais de Shannon, MaxEnt e Gargalo de Informação/ELBO/taxa-distorção. Ao terminar M9, você entende o significado informacional da entropia cruzada, da perplexidade, da âncora KL no RLHF, do ELBO em VAEs e das interpretações de IM para alguns objetivos contrastivos. Esta é a base prática completa.
- *Nível 2 — teoria avançada (M10–M12).* Teoria da informação algorítmica (Kolmogorov, Solomonoff, AIXI), divergências $f$ e caracterizações variacionais, PAC-Bayes e limites de generalização por informação mútua. É a camada teórica avançada acima do Nível 1, para leitores da pesquisa atual e quem pretende realizá-la.
- *Nível 3 — projeto final e temas especiais (M13 + M14, M15).* Raciocínio em LLMs como síntese do curso (M13). Os Módulos bônus 14 (visão computacional) e 15 (geometria da informação) aprofundam o conteúdo para públicos específicos.

Os percursos recomendados estão detalhados na seção 1.7.

![](assets/information-theory-for-ml/en/module-01/M1_course_map_EN.png)

**O programa detalhado e a lista completa de leituras** estão reunidos nas seções de referência 1.7–1.8. As referências estão agrupadas por função — textos-base, fontes de provas, obras especializadas e artigos originais — e são mais úteis quando um tema específico desperta interesse ou dificuldade.

## 1.6. Literatura: por onde começar

O curso não está rigidamente vinculado a um único livro-texto. Fontes diferentes cumprem papéis diferentes.

**[Polyanskiy e Wu, *Information Theory: From Coding to Learning* (2025)](https://www.cambridge.org/highereducation/books/information-theory/CFF2F02ED54398148B7D8AA26E55B2BC)** é a referência moderna central. A ligação entre teoria da informação e aprendizado está no centro do livro desde a primeira página, em sintonia com o espírito deste curso.

**[MacKay, *Information Theory, Inference, and Learning Algorithms* (2003)](https://www.inference.org.uk/itprnn/book.pdf)** é o clássico voltado a ML. Está disponível gratuitamente no site do autor e continua excepcional em intuição e perspectiva bayesiana.

**[Cover e Thomas, *Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X)** é a referência para provas cuidadosas quando Polyanskiy–Wu ou MacKay são concisos demais.

Murphy, [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) e [*Probabilistic Machine Learning: Advanced Topics*](https://probml.github.io/book2), faz a ponte entre nossos módulos e o ML probabilístico contemporâneo em sentido amplo.

Referências especializadas — [Tsybakov](https://link.springer.com/book/10.1007/b13794) para métodos não paramétricos, [Yamanishi](https://link.springer.com/book/10.1007/978-981-99-1790-7) para MDL, [Jurafsky–Martin](https://web.stanford.edu/~jurafsky/slp3/) para PLN, [MIT VisionBook](https://visionbook.mit.edu/) para visão computacional e [Amari](https://link.springer.com/book/10.1007/978-4-431-55978-8) para geometria da informação — aparecem na seção 1.8 junto a trabalhos originais de [Shannon](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), [Tishby](https://arxiv.org/abs/physics/0004057), [Hutter](https://www.hutter1.net/ai/uaibook.htm) e referências em russo. Não tente ler tudo de antemão; é muito mais eficaz consultar uma fonte quando surgir interesse ou dificuldade.

## 1.7. Referência: programa detalhado do curso

Esta subseção descreve cada módulo em detalhe. **Não faz parte do percurso obrigatório da primeira leitura**: volte a ela ao longo do curso para lembrar o que vem a seguir ou por que um assunto se distribui por vários módulos.

### Programa

![](assets/information-theory-for-ml/en/module-01/M1_course_map_EN.png)

**Módulo 1. Introdução.** Informação versus significado: Shannon separou deliberadamente questões semânticas da teoria de engenharia da comunicação, decisão que se tornou tanto um ponto forte fundamental quanto uma limitação natural da teoria. O percurso principal explica por que uma medida aditiva de surpresa deve ser logarítmica e relaciona esse fato à NLL em modelos autorregressivos. As seções opcionais 1.9–1.10 apresentam a derivação axiomática completa, da fonte uniforme ao agrupamento ponderado e à continuidade, até a fórmula de Shannon.

**Módulo 2. Entropia.** $H(X)=\mathbb{E}[-\log p(X)]$ como surpresa esperada. Propriedades: não negatividade, concavidade e máximo na distribuição uniforme. Entropia conjunta e condicional; regra da cadeia $H(X,Y)=H(X)+H(Y\mid X)$. *Clássico:* moedas equilibradas e enviesadas; experimento de adivinhação de Shannon para o inglês e sua estimativa, na ordem de 0,6–1,3 bits por caractere, naquele protocolo experimental específico. *ML/LLM:* entropia da distribuição de saída como medida de dispersão — diferente de calibração ou incerteza epistêmica; como pós-treinamento, decodificação e temperatura alteram a entropia, sem afirmar universalmente que todo modelo ajustado a instruções tem entropia menor do que seu modelo-base correspondente.

**Módulo 3. Entropia cruzada e divergência KL.** Diferença entre a entropia da fonte e o comprimento esperado de um código construído com outro modelo. Definições de $H(P,Q)$ e $D_{\mathrm{KL}}(P\|Q)$; identidade $H(P,Q)=H(P)+D_{\mathrm{KL}}(P\|Q)$; desigualdade de Gibbs. Assimetria da KL e efeitos conhecidos de cobrir ou buscar modos, que surgem sob famílias de aproximação restritas — efeitos de configurações comuns de otimização, não propriedades absolutas de todo algoritmo. *ML/LLM:* log-verossimilhança negativa empírica estima entropia cruzada; se CE está em bits, $\mathrm{PPL}=2^{\mathrm{CE}}$; em nats, $\mathrm{PPL}=e^{\mathrm{CE}}$; em geral, $\mathrm{PPL}=b^{\mathrm{CE}_b}$. Papel da política de referência e da regularização KL no RLHF do tipo PPO e na derivação de DPO.

**Módulo 4. Desigualdade de Jensen: ferramentas compactas para ML.** O percurso principal cobre Jensen, condições de igualdade, desigualdade log-soma, convexidade da KL, duas formas de ensemble e derivação do ELBO. É um módulo técnico, mas cada fórmula se liga a um problema reconhecível de ML. Assuntos posteriores não são antecipados: estatísticas suficientes ficam no Módulo 8; IWAE, no 9; Donsker–Varadhan e $f$-GAN, no 11; PAC-Bayes, no 12.

**Módulo 5. Informação mútua.** $I(X;Y)$ como diferença de entropias, divergência KL entre a distribuição conjunta e o produto das marginais, e redução esperada da incerteza. Desigualdade de Processamento de Dados. No cenário padrão, $I(X;Y)=0$ se e somente se $X$ e $Y$ são independentes, enquanto correlação zero descarta apenas dependência linear. *ML:* InfoNCE como objetivo contrastivo e, sob o esquema de amostragem apropriado, limite inferior para IM; Gargalo de Informação; MINE e a dificuldade de estimar IM em alta dimensão. Interpretações da atenção como troca de informação ou de conexões residuais via SDPI serão explicitamente identificadas como perspectivas de pesquisa, não como consequências da DPI.

**Módulo 6. Codificação de fontes.** Desigualdade de Kraft e dois níveis do teorema de codificação de fontes. Para um código de prefixo binário ótimo de um símbolo de alfabeto finito, com entropia em bits, $H(X)\le L^*<H(X)+1$. Em blocos longos de uma fonte estacionária ergódica, o comprimento médio por símbolo pode se aproximar da taxa de entropia. Codificação de Huffman e aritmética, AEP e conjuntos típicos. *ML/LLM:* correspondência operacional exata entre previsão probabilística e compressão sem perdas por codificação de entropia, incluindo a sobrecarga finita; resultados de Delétang et al. como demonstração marcante, com a ressalva de que as taxas publicadas não incluem o custo de armazenamento dos parâmetros do modelo. Leis de escala podem descrever a entropia cruzada se aproximando de algum limite, mas identificá-lo com a “entropia verdadeira da linguagem” requer pressupostos adicionais. Bits por caractere e por byte são unidades independentes do tokenizador úteis, mas não as únicas legítimas.

**Módulo 7. Canais e capacidade de canal.** Para um canal discreto sem memória, capacidade $C=\max_{p(x)}I(X;Y)$. Teorema de codificação de canal, BSC, BEC, canal gaussiano e fórmula de Shannon–Hartley. *ML/LLM:* janela de contexto, estados ocultos e atenção podem ser discutidos como fluxo limitado de informação, mas isso é uma analogia de modelagem: a arquitetura Transformer não se torna um canal discreto de Shannon sem especificar entradas, ruído, restrições e critério de transmissão.


**Módulo 8. Princípio da máxima entropia.** Princípio de Jaynes: entre distribuições que satisfazem as restrições declaradas, escolha a de maior entropia. Sob restrições lineares de esperança, a solução — quando existe — tem forma exponencial. Há conexão com famílias exponenciais, mas não identidade com o teorema de Pitman–Koopman–Darmois: sob condições de regularidade, esse teorema caracteriza famílias i.i.d. que admitem estatística suficiente de dimensão fixa. Em famílias exponenciais regulares, a máxima verossimilhança produz correspondência de momentos quando existe uma solução finita no interior. A softmax satisfaz a fórmula variacional exata, quando $H(q)=-\sum_i q_i\ln q_i$ é medida em nats e $\tau>0$:

$$\operatorname{softmax}(z/\tau)=\arg\max_{q\in\Delta}\left\{\mathbb{E}_{i\sim q}[z_i]+\tau H(q)\right\}.$$

Na otimização irrestrita sobre políticas cujo suporte está contido no da política de referência, o problema

$$\max_\pi\;\mathbb{E}_{y\sim\pi(\cdot\mid x)}[r(x,y)]-\beta D_{\mathrm{KL}}\!\left(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\right)$$

para $\beta>0$ e constante de normalização finita tem solução $\pi^*(y\mid x)\propto\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}$. Esta é uma afirmação exata sobre o problema de otimização especificado; sua relação com efeitos de Goodhart é uma interpretação útil de engenharia, não um teorema separado de MaxEnt.

**Módulo 9. Gargalo de Informação, ELBO e taxa-distorção.** Princípio do IB, teoria da taxa-distorção e objetivos variacionais. O ELBO de um VAE se decompõe naturalmente em um termo de distorção/reconstrução e um termo de taxa/KL; sua relação com o IB variacional é real, mas depende de quais variáveis são definidas como entrada, representação e alvo. *ML:* aprendizado de representações auto-supervisionado, quantização de pesos e ativações e debate sobre interpretações do IB na dinâmica de treinamento de redes neurais. *Além do núcleo clássico:* para $Y=\sqrt{\mathsf{snr}}X+N$, onde $N\sim\mathcal N(0,1)$ é independente de $X$, $\mathbb E[X^2]<\infty$ e a informação mútua é medida em nats,

$$\frac{d}{d\mathsf{snr}}I(X;Y)=\frac12\operatorname{mmse}(\mathsf{snr});$$

quando a informação é medida em bits, o lado direito recebe também o fator $1/\ln2$. I–MMSE, identidades de Tweedie/score e denoising fazem pontes importantes com modelos de difusão, mas score matching não decorre apenas da identidade I–MMSE.

**Módulo 10. Teoria da informação algorítmica.** Complexidade de Kolmogorov, teorema da invariância e incomputabilidade; semimedida universal inferiormente semicomputável de Solomonoff e seu preditor associado; AIXI como agente idealizado e incomputável. *ML/LLM:* MDL, navalha de Occam e uma analogia cautelosa entre um LLM e uma aproximação computável da predição universal — analogia, não teorema estabelecido por Hutter sobre LLMs concretos. Princípio de Landauer, informação preditiva e princípio da energia livre podem ser discutidos em temas próximos, mas o FEP vem da inferência variacional e da física estatística, não é consequência direta da complexidade de Kolmogorov.

**Módulo 11. Divergências $f$ e caracterizações variacionais.** A classe de divergências $f$ inclui KL, variação total, $\chi^2$, Hellinger ao quadrado e Jensen–Shannon. A divergência de Rényi deve ser tratada separadamente: numa ordem fixa, ela se relaciona por transformação logarítmica monótona à divergência $f$ correspondente, do tipo Hellinger/potência, mas em geral não é ela própria uma divergência $f$. Donsker–Varadhan para KL, princípio variacional de Gibbs, desigualdade de Pinsker e outras relações. *ML:* a GAN minimax original, com discriminador ótimo no cenário idealizado, relaciona-se à divergência JS; f-GAN estende a construção às divergências $f$; MINE usa a representação DV.

**Módulo 12. Generalização na teoria da informação.** PAC-Bayes e limites pela informação mútua entre a amostra e a saída do algoritmo de aprendizado. Esses limites podem depender dos dados e do algoritmo e, por isso, são conceitualmente mais sutis do que uma contagem grosseira de parâmetros, mas muitas vezes são difíceis de calcular ou numericamente vazios para redes profundas. A razão pela qual LLMs generalizam bem apesar da superparametrização continua sendo uma questão aberta; MDL, planura e limites informacionais oferecem explicações parciais diferentes, não uma teoria concluída.

**Módulo 13. Raciocínio em LLMs pela teoria da informação (fronteira).** Módulo de síntese em que canais, gargalos, compressão e busca algorítmica são usados como modelos de pesquisa sobre raciocínio. Cadeias de pensamento podem ser modeladas como processo computacional sequencial com estado intermediário, mas não devem ser identificadas sem prova com “usos repetidos de um canal”, nem sua profundidade tratada como aproximação direta da busca de Solomonoff. A seção de fronteira inclui Ton, Taufiq e Liu, “Understanding Chain-of-Thought in LLMs through Information Theory” (arXiv 2024; ICML 2025) e outros trabalhos recentes; é especialmente importante separar teoremas, resultados empíricos e hipóteses.

### Módulos bônus (opcionais)

Dois módulos adicionais se afastam do percurso principal. Foram escritos para poderem ser pulados, lidos fora de ordem numérica ou escolhidos conforme o interesse. Dependem do núcleo M1–M13; o núcleo, por sua vez, não depende deles.

**Módulo 14. Teoria da informação em visão computacional (bônus).** Compressão neural de imagens tem ligação direta com taxa-distorção e modelos de entropia aprendidos. Para modelos generativos, I–MMSE, denoising e identidades de score são úteis. É preciso distinguir métodos de representação: SimCLR, MoCo e CLIP usam objetivos contrastivos; DINO é autodestilação sem rótulos; MAE reconstrói pixels mascarados. É possível compará-los por lentes informacionais, mas não declarar que todos maximizam IM sem derivação adicional. LPIPS é uma distância aprendida entre características perceptuais; SSIM é um índice de similaridade estrutural; FID é a distância de Wasserstein-2 ao quadrado entre aproximações gaussianas das distribuições de características, em geral características Inception. Nenhuma delas é divergência $f$ ou “divergência da teoria da informação” no sentido padrão. MSE é adequada a objetivos de erro quadrático/PSNR, embora muitas vezes se correlacione mal com a qualidade perceptual humana.

**Módulo 15. Geometria da informação (bônus).** Distribuições como pontos de uma variedade estatística, matriz de informação de Fisher $G(\theta)$ como métrica riemanniana e gradiente natural

$$\widetilde\nabla_\theta L=G(\theta)^{-1}\nabla_\theta L.$$

Essa expressão pressupõe $G$ não singular numa parametrização regular; no caso singular, é preciso trabalhar no espaço identificável (seção 15.3).

KL não é métrica nem distância riemanniana, mas para parâmetros próximos e sob condições de regularidade,

$$D_{\mathrm{KL}}(p_\theta\|p_{\theta+d\theta})=\frac12d\theta^\top G(\theta)d\theta+o(\|d\theta\|^2).$$

Famílias exponenciais regulares têm uma estrutura duplamente plana em relação a um par de conexões afins duais; isso não significa que a métrica de Fisher–Rao tenha curvatura nula em todos os sentidos. TRPO resolve aproximadamente um problema substituto com restrição KL e tem relação estreita com métodos de gradiente natural, mas não é “o gradiente natural exato”. O clipping do PPO é uma heurística prática e não garante uma região de confiança estrita. K-FAC aproxima a curvatura de Fisher/Gauss–Newton sob hipóteses específicas; Shampoo é um pré-condicionador estruturado da família AdaGrad de matriz completa e métodos inspirados em segunda ordem, não simplesmente outra aproximação de Fisher.

### Percursos recomendados pelo curso

O curso permite **escolher a profundidade** adequada aos seus objetivos e ao tempo disponível. Cada percurso abaixo é autossuficiente e oferece uma visão coerente naquele nível.

**Percurso básico — M1–M9 (aproximadamente 30–40 horas).** Ferramentas informacionais para a prática. Abrange as construções principais que aparecem repetidamente em entropia cruzada, perplexidade, regularização KL, ELBO, objetivos contrastivos e taxa-distorção. M9 é um ponto natural para parar com uma visão completa e autossuficiente. Indicado a profissionais de ML que querem as bases matemáticas dos métodos cotidianos sem avançar ainda profundamente na teoria de pesquisa.

**Curso central completo — M1–M13 (aproximadamente 60–80 horas).** Acrescenta teoria avançada ao percurso básico: M10 sobre teoria algorítmica da informação; M11 sobre divergências $f$ e caracterizações variacionais; M12 sobre PAC-Bayes e limites de generalização por IM; e o projeto final M13 sobre raciocínio em LLMs. Destina-se a leitores da pesquisa atual em ML teórico e a quem pretende conduzir sua própria pesquisa.

**Curso completo com foco em visão computacional — M1–M9 + M14 + partes centrais de M11.** Percurso básico mais o módulo bônus de visão: codecs neurais, difusão via I–MMSE, métodos contrastivos em visão e perdas perceptuais. As seções 11.4–11.5 sobre f-GAN e MINE são necessárias porque aparecem diretamente em M14. Indicado a profissionais de visão computacional que querem fundamentos informacionais direcionados à sua área.

**Curso completo com foco teórico — M1–M13 + M15.** Curso central completo mais o bônus de geometria da informação. Indicado a profissionais de ML que trabalham com RL (gradientes naturais de política), fluxos normalizantes e otimização delicada, em que o gradiente descendente comum enfrenta parametrizações mal condicionadas.

**Observações.** Os Módulos bônus 14 e 15 não são necessários para o percurso principal. Podem ser feitos em qualquer ordem depois de M13 ou escolhidos conforme o interesse. Se quiser fazer ambos, a ordem não importa; são independentes.

## 1.8. Referência: lista de leituras completa e comentada

### Materiais

O curso não está rigidamente vinculado a um único livro-texto. As fontes estão agrupadas conforme a função que cumprem.

**Base moderna: rigor matemático com apresentação contemporânea.**

- Polyanskiy e Wu, [*Information Theory: From Coding to Learning*](https://www.cambridge.org/highereducation/books/information-theory/CFF2F02ED54398148B7D8AA26E55B2BC) (2025) — principal referência moderna para provas rigorosas e para a conexão entre codificação e aprendizado.
- MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itprnn/book.pdf) (2003) — clássico que desenvolve teoria da informação junto com inferência bayesiana e aprendizado de máquina. Está disponível gratuitamente no site do autor e é excelente para intuição.

**Provas clássicas e material de referência.**

- Cover e Thomas, [*Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X), 2.ª ed. (2006) — referência canônica para provas cuidadosas.
- Csiszár e Körner, [*Information Theory: Coding Theorems for Discrete Memoryless Systems*](https://www.cambridge.org/core/books/information-theory/A441D8792B877693D6F91E8D61B53F42) — tratamento aprofundado do aspecto combinatório da área.

**Complemento de ML probabilístico.**

- Murphy, [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) e [*Probabilistic Machine Learning: Advanced Topics*](https://probml.github.io/book2) (2022, 2023) — ponte moderna padrão entre este curso e o ML probabilístico em sentido amplo.

**Referências especializadas.**

- Tsybakov, [*Introduction to Nonparametric Estimation*](https://link.springer.com/book/10.1007/b13794) (2009) — limites inferiores informacionais usando Fano, Le Cam e Assouad.
- Yamanishi, [*Learning with the Minimum Description Length Principle*](https://link.springer.com/book/10.1007/978-981-99-1790-7) (2023) — tratamento mais aprofundado de MDL.
- Jurafsky e Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/), 3.ª ed., manuscrito on-line (2026) — referência da área de PLN.

**Prática e código.**

- Zhang, Lipton, Li e Smola, [*Dive into Deep Learning*](https://d2l.ai/) — material prático em Python sobre entropia, entropia cruzada e divergência KL.

**Quantização de modelos (para o Módulo 9).**

- Frantar et al., [*GPTQ*](https://arxiv.org/abs/2210.17323) (ICLR 2023); Lin et al., [*AWQ*](https://arxiv.org/abs/2306.00978) (MLSys 2024); Xiao et al., [*SmoothQuant*](https://arxiv.org/abs/2211.10438) (ICML 2023) — métodos de quantização pós-treinamento para implantação de LLMs. Ilustram a troca de engenharia entre tamanho, velocidade e erro, mas não são consequências diretas do teorema taxa-distorção.

**Visão computacional (para o Módulo 14).**

- Torralba, Isola e Freeman, [*Foundations of Computer Vision*](https://visionbook.mit.edu/) (MIT VisionBook, 2024) — introdução geral moderna à visão computacional.
- Ballé, Laparra e Simoncelli, [*End-to-end Optimized Image Compression*](https://arxiv.org/abs/1611.01704) (2017), e Ballé et al., [*Variational Image Compression with a Scale Hyperprior*](https://arxiv.org/abs/1802.01436) (2018) — trabalhos fundamentais sobre codecs neurais.
- Blau e Michaeli, [*Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff*](https://arxiv.org/abs/1901.07821) (2019) — base teórica da seção 14.4.
- Mentzer et al., [*High-Fidelity Generative Image Compression*](https://arxiv.org/abs/2006.09965) (HiFiC, 2020) — codec perceptual prático.
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (CLIP, 2021) — base da seção 14.5; cabe uma interpretação via IB, mas não é a afirmação principal do artigo.
- Chen et al., [*A Simple Framework for Contrastive Learning*](https://arxiv.org/abs/2002.05709) (SimCLR); He et al., [*Momentum Contrast*](https://arxiv.org/abs/1911.05722) (MoCo); Grill et al., [*Bootstrap Your Own Latent*](https://arxiv.org/abs/2006.07733) (BYOL); Caron et al., [*Emerging Properties in Self-Supervised Vision Transformers*](https://arxiv.org/abs/2104.14294) (DINO); Oquab et al., [*DINOv2*](https://arxiv.org/abs/2304.07193); He et al., [*Masked Autoencoders Are Scalable Vision Learners*](https://arxiv.org/abs/2111.06377) (MAE) — principais famílias de aprendizado auto-supervisionado discutidas na seção 14.6.

**Geometria da informação, aprendizado por reforço e fluxos generativos (para o Módulo 15).**

- Amari, [*Information Geometry and Its Applications*](https://link.springer.com/book/10.1007/978-4-431-55978-8) (Springer, 2016) — referência básica em livro para o Módulo 15.
- Amari, [*Natural Gradient Works Efficiently in Learning*](https://doi.org/10.1162/089976698300017746) (1998) — artigo fundamental sobre gradiente natural.
- Schulman et al., [*Trust Region Policy Optimization*](https://arxiv.org/abs/1502.05477) (2015) e [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347) (2017) — base da seção 15.5.
- Kakade, [*A Natural Policy Gradient*](https://proceedings.neurips.cc/paper/2001/hash/4b86abe48d358ecf194c56c69108433e-Abstract.html) (2001) — transição entre gradiente natural e RL.
- Haarnoja et al., [*Soft Actor-Critic*](https://arxiv.org/abs/1801.01290) (2018) — aprendizado por reforço de máxima entropia.
- Martens e Grosse, [*Optimizing Neural Networks with Kronecker-factored Approximate Curvature*](https://arxiv.org/abs/1503.05671) (K-FAC, 2015); Gupta, Koren e Singer, [*Shampoo*](https://arxiv.org/abs/1802.09568) (2018); Anil et al., [*Scalable Second-Order Optimization for Deep Learning*](https://arxiv.org/abs/2002.09018) (2020) — pré-condicionamento estruturado e aproximações de curvatura.
- Lipman et al., [*Flow Matching for Generative Modeling*](https://arxiv.org/abs/2210.02747); Liu et al., [*Flow Straight and Fast*](https://arxiv.org/abs/2209.03003); Song et al., [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456) — base das seções 15.6–15.7.
- Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155) (InstructGPT); Rafailov et al., [*Direct Preference Optimization*](https://arxiv.org/abs/2305.18290) — projeto final sobre RLHF/DPO.

**Recursos em russo.**

- Vereshchagin, Uspensky e Shen, [*Kolmogorov Complexity and Algorithmic Randomness*](https://old.mccme.ru/free-books/shen/kolmbook.pdf) (edição russa, MCCME, 2013) — tratamento fundamental de teoria da informação algorítmica.
- Vyugin, [*Mathematical Foundations of Machine Learning and Prediction*](https://biblio.mccme.ru/node/6074) (edição russa, MCCME, 2022) — livro moderno sobre PAC-Bayes e aprendizado on-line.
- Manual da Escola de Análise de Dados Yandex: [*Entropy and the Exponential Family*](https://education.yandex.ru/handbook/ml/article/entropiya-i-semejstvo-eksponencialnyh-raspredelenij) — complemento útil em russo para o Módulo 8.

**Raciocínio na fronteira da pesquisa.**

- Ton, Taufiq e Liu, [*Understanding Chain-of-Thought in LLMs through Information Theory*](https://proceedings.mlr.press/v267/ton25a.html) (ICML 2025) — análise informacional de etapas de cadeia de pensamento.

**Artigos originais que vale ler na íntegra.**

- Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948) — um dos grandes artigos científicos do século XX e surpreendentemente acessível.
- Tishby, Pereira e Bialek, [*The Information Bottleneck Method*](https://arxiv.org/abs/physics/0004057) (1999) — fundamento do Módulo 9.
- Belghazi et al., [*MINE: Mutual Information Neural Estimation*](https://arxiv.org/abs/1801.04062) (2018) — estimação variacional neural de IM.
- Delétang et al., [*Language Modeling Is Compression*](https://arxiv.org/abs/2309.10668) (ICLR 2024) — ponte direta entre teoria da informação e modelos de linguagem modernos.
- Hutter, [*Universal Artificial Intelligence*](https://www.hutter1.net/ai/uaibook.htm) (2005) — fundamento do Módulo 10.
- Guo, Shamai e Verdú, [*Mutual Information and Minimum Mean-Square Error in Gaussian Channels*](https://arxiv.org/abs/cs/0412108) (2005) — identidade I–MMSE e sua conexão com difusão.
- Amari, [*Natural Gradient Works Efficiently in Learning*](https://doi.org/10.1162/089976698300017746) (1998) — artigo fundamental sobre gradiente natural.

**Para intuição.**

- [Gravações das aulas de MacKay em Cambridge](https://www.youtube.com/playlist?list=PLruBu5BI5n4aFpG32iMbdWoRVAA-Vcso6).
- [Explicação visual de entropia do 3Blue1Brown usando Wordle](https://www.3blue1brown.com/lessons/wordle/).

## 1.9. Aprofundamento matemático opcional I: a fonte uniforme

> **Segunda leitura.** Nenhum módulo posterior exige que você memorize os detalhes desta prova. O objetivo é mostrar que o logaritmo não foi adivinhado a partir de uma fórmula atraente: ele é imposto pela consistência de escolhas em várias etapas.

Defina

$$f(n):=H\!\left(\frac1n,\ldots,\frac1n\right)$$

como a incerteza de uma escolha uniforme entre $n$ alternativas. Precisamos de dois requisitos.

**Monotonicidade.** Aumentar a quantidade de alternativas equiprováveis não deve reduzir a incerteza.

**Consistência de uma escolha em duas etapas.** Escolher um entre $mk$ resultados equiprováveis pode ser descrito como escolher um entre $m$ grupos equiprováveis e, em seguida, um entre $k$ elementos do grupo escolhido. Portanto,

$$f(mk)=f(m)+f(k).$$

Agora podemos provar o resultado preciso.

**Teorema.** Se $f:\mathbb N\to\mathbb R$ é não decrescente e

$$f(mk)=f(m)+f(k)$$

para todos $m,k\ge1$, então existe uma constante $c\ge0$ tal que

$$f(n)=c\ln n.$$

**Prova.** Tome $m=k=1$:

$$f(1)=f(1)+f(1),$$

portanto $f(1)=0$. Pela monotonicidade, $f(n)\ge0$ para todo $n\ge1$.

Há um pequeno detalhe importante nesta demonstração. Os axiomas permitem a solução degenerada $f\equiv0$, correspondente a $c=0$. Se a solução não for degenerada, existe algum $a\ge2$ para o qual $f(a)>0$. Fixemos um desses valores de $a$.

A equação funcional implica, por indução, que para todo inteiro $r\ge0$,

$$f(u^r)=r f(u).$$

Agora fixemos qualquer $n\ge2$. Para cada $r\ge1$, definimos

$$s_r=\left\lfloor r\log_a n\right\rfloor.$$

Então

$$a^{s_r}\le n^r<a^{s_r+1}.$$

Como $f$ é não decrescente,

$$f(a^{s_r})\le f(n^r)\le f(a^{s_r+1}).$$

Usando a identidade das potências,

$$s_r f(a)\le r f(n)\le(s_r+1)f(a).$$

Podemos dividir por $r f(a)$, pois $r>0$ e $f(a)>0$:

$$\frac{s_r}{r}\le\frac{f(n)}{f(a)}\le\frac{s_r+1}{r}.\tag{1}$$

A definição de $s_r$ também dá

$$\frac{s_r}{r}\le\log_a n<\frac{s_r+1}{r}.\tag{2}$$

Tanto $f(n)/f(a)$ quanto $\log_a n$ pertencem a um intervalo de comprimento $1/r$. Logo,

$$\left|\frac{f(n)}{f(a)}-\log_a n\right|\le\frac1r.$$

O lado esquerdo não depende de $r$, enquanto a desigualdade vale para todo $r$. Fazendo $r\to\infty$, obtemos

$$\frac{f(n)}{f(a)}=\log_a n.$$

Portanto,

$$f(n)=f(a)\log_a n=\frac{f(a)}{\ln a}\ln n=c\ln n.$$

No caso não degenerado, $c>0$; incluindo $f\equiv0$, temos $c\ge0$. $\blacksquare$

### O que exatamente provamos?

Obtivemos a forma logarítmica **somente para distribuições uniformes**. Não usamos continuidade: a função continua definida nos números naturais. Estender o resultado a probabilidades arbitrárias exige agrupamento ponderado, um requisito substancialmente mais forte do que a simples aditividade para fontes independentes.

## 1.10. Aprofundamento matemático opcional II: do agrupamento à entropia de Shannon

> **Segunda leitura.** Esta seção completa a derivação. A ideia central importa mais que a técnica: a incerteza de uma escolha em várias etapas deve se decompor como o custo esperado de percorrer uma árvore de decisão.

Considere uma função $H(p_1,\ldots,p_k)$ sobre vetores de probabilidade finitos. Renomear os resultados não altera o valor; resultados de probabilidade zero podem ser removidos; e $H$ é contínua no simplex.

O requisito central é o **agrupamento ponderado**. Suponha que primeiro escolhemos o grupo $i$ com probabilidade $p_i$ e, dentro dele, o resultado $j$ com probabilidade condicional $q_{j\mid i}$. Então

$$
H\bigl(p_iq_{j\mid i}:i,j\bigr)=H(p_1,\ldots,p_m)+\sum_{i=1}^m p_iH(q_{1\mid i},\ldots,q_{k_i\mid i}).
$$

Esta é a regra da cadeia finita: incerteza da primeira etapa mais a incerteza média da segunda.

### Etapa 1. Probabilidades racionais

Seja $p_i=n_i/N$, em que os $n_i$ são inteiros positivos e $N=\sum_i n_i$. Imagine $N$ microresultados equiprováveis, agrupados em blocos de tamanhos $n_1,\ldots,n_k$. É possível escolher o mesmo microresultado de duas maneiras.

Escolher diretamente entre os $N$ resultados custa $f(N)$. Escolher primeiro um grupo e depois um elemento dentro dele custa

$$H(p_1,\ldots,p_k)+\sum_{i=1}^k p_i f(n_i).$$

O agrupamento ponderado iguala as duas descrições:

$$f(N)=H(p_1,\ldots,p_k)+\sum_i p_i f(n_i).$$

Substituindo o resultado da seção 1.9, $f(n)=c\ln n$:

$$
\begin{aligned}
H(p_1,\ldots,p_k)
&=c\ln N-c\sum_i p_i\ln n_i\\
&=-c\sum_i p_i\ln\frac{n_i}{N}\\
&=-c\sum_i p_i\ln p_i.
\end{aligned}
$$

A fórmula de Shannon vale agora para toda distribuição com probabilidades racionais.

### Etapa 2. Probabilidades arbitrárias

Pontos racionais são densos no simplex de probabilidades. Pela continuidade, a fórmula se estende a probabilidades reais arbitrárias:

$$H(p_1,\ldots,p_k)=-c\sum_i p_i\ln p_i,$$

com a convenção $0\ln0:=0$.

Os axiomas ainda permitem a medida nula $H\equiv0$. Uma normalização a exclui e escolhe a unidade. Exigir

$$H\!\left(\frac12,\frac12\right)=1\ \text{bit}$$

fixa $c=1/\ln2$ e resulta na expressão conhecida

$$H(p_1,\ldots,p_k)=-\sum_i p_i\log_2p_i.$$


### Por que a aditividade para fontes independentes não basta

É fácil chegar a uma conclusão forte demais. Entropias de Rényi

$$H_\alpha(P)=\frac{1}{1-\alpha}\log\sum_i p_i^\alpha,\qquad \alpha>0,\ \alpha\ne1,$$

também são aditivas para distribuições independentes e também valem $\log n$ na distribuição uniforme. Portanto, uma escala logarítmica e a aditividade de produtos não determinam, por si sós, a entropia de Shannon. O que a determina é o agrupamento **ponderado**: a incerteza da segunda etapa recebe peso igual à probabilidade de alcançar cada ramo.

### O contraexemplo, passo a passo

Vale a pena ver o contraexemplo concretamente, pois é fácil aceitar a afirmação qualitativa sem perceber sua precisão. Considere a entropia de Rényi de ordem 2:

$$H_2(P)=-\log_2\sum_i p_i^2.$$

**Ela tem valor logarítmico para uma fonte uniforme.** Para $U_n=(1/n,\ldots,1/n)$,

$$\sum_{i=1}^n\left(\frac1n\right)^2=\frac1n,$$

logo

$$H_2(U_n)=-\log_2\frac1n=\log_2n.$$

**Ela é aditiva em produtos independentes.** Para $P=(p_i)$ e $Q=(q_j)$ independentes,

$$
\begin{aligned}
H_2(P\otimes Q)
&=-\log_2\sum_{i,j}(p_iq_j)^2\\
&=-\log_2\left(\sum_i p_i^2\right)\left(\sum_j q_j^2\right)\\
&=H_2(P)+H_2(Q).
\end{aligned}
$$

**Ainda assim, o agrupamento ponderado falha.** Seja

$$P=\left(\frac12,\frac14,\frac14\right).$$

Calculando diretamente,

$$H_2(P)=-\log_2\frac38=\log_2\frac83\approx1.415.$$

Agora descrevemos a mesma escolha em duas etapas: primeiro o grupo $\{1\}$ ou $\{2,3\}$, com probabilidades $(1/2,1/2)$; depois o resultado dentro do grupo escolhido. O lado direito no estilo Shannon seria

$$H_2\!\left(\frac12,\frac12\right)+\frac12H_2(1)+\frac12H_2\!\left(\frac12,\frac12\right)=1+0+\frac12=1.5.$$

Os valores discordam: 1,415 contra 1,5. Assim, $H_2$ passa nos dois testes mais fracos e falha na identidade de agrupamento, exatamente por isso a derivação acima precisava do axioma mais forte. Observe também o que isso **não** contradiz: as seções 1.9–1.10 nunca afirmaram que escala logarítmica e aditividade de produtos fossem suficientes. São consequências necessárias dos axiomas, e $H_2$ mostra que, sozinhas, não bastam.

A fórmula foi derivada, não postulada nem adivinhada. A escolha em várias etapas impõe o logaritmo no caso uniforme; o agrupamento o transfere a probabilidades racionais; a continuidade cobre o simplex real; e a normalização seleciona os bits.
