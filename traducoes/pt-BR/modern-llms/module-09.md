

# Módulo 9. Pré-treinamento: dados, leis de escala e otimizadores

*Curso “Modern LLMs” · Aula do Módulo 9 · edição 2026.10.25*

> **Sobre este módulo.** Os módulos anteriores montaram a máquina: tokenização, mecanismos posicionais, atenção, blocos Transformer, roteamento de mistura de especialistas e ramos arquiteturais alternativos. Um modelo com esses componentes ainda é apenas um sistema dinâmico não treinado. O pré-treinamento é a etapa em que arquitetura, dados, otimização, precisão numérica e topologia do cluster precisam funcionar juntos durante meses sem um botão barato de reinicialização.
>
> Acompanharemos três decisões que pertencem à mesma execução de treinamento. **Quais dados o modelo deve ver?** **Como um orçamento fixo de computação deve ser dividido entre parâmetros e tokens?** **Quais escolhas de otimização e sistemas podem conduzir a execução por trilhões de tokens sem instabilidade?** O caminho matemático começa com $C\approx6ND$, deriva o ótimo analítico de um ajuste específico no estilo Chinchilla, mede o custo de se afastar desse ótimo e acrescenta a inferência ao objetivo de ciclo de vida. O caminho prático cobre curadoria de dados, Muon, MuonClip, transferência no estilo µP e a contabilidade de memória por trás de ZeRO/FSDP. Usamos esses mecanismos para ler relatórios de grandes treinamentos e suas restrições de recursos. Implementar um ambiente de treinamento distribuído ou kernels de GPU exige outro curso.
>
> O módulo distingue álgebra exata dentro de um modelo assumido de ajuste empírico, resultados relatados por fornecedores e conclusões mais amplas. Essa distinção importa ainda mais na fronteira da escala, onde um número memorável pode circular mais que as condições em que foi medido.
>
> **Base útil.** Os Módulos 3 e 6 explicam o cálculo e o bloco decodificador; os Módulos 5 e 7 fornecem o contexto de atenção e paralelismo de especialistas. Para as estimativas de computação aqui, distinga trabalho em FLOP de vazão em FLOP/s: sua razão fornece tempo de computação. Utilização dos dispositivos, comunicação e movimentação de dados reduzem a vazão sustentada abaixo do pico do hardware. O Módulo 10 desenvolve o modelo roofline mais completo.

### Caminhos de leitura

- **Primeira leitura:** leia as seções 1–3 e 5 para compreender o problema e o fluxo de dados. Na seção 4, concentre-se nas variáveis e na fórmula final de alocação; continue pelas seções 6–11 e 15, depois tente Q1–Q7 nos [testes do módulo](/courses/modern-llms/module-09/tests/) e os [exercícios E1–E3](/courses/modern-llms/module-09/exercises/). Retorne à Q8 após ler os perfis de execução na seção 17.
- **Segunda leitura:** percorra a derivação da seção 4, o código da seção 12 e os [notebooks do módulo](/courses/modern-llms/module-09/notebooks/). Prossiga com transferência de hiperparâmetros (seção 14), precisão (seção 16) e relatórios selecionados de execução (seção 17).
- **Consulta:** use a seção 4 para equações, as seções 10–11 para a mecânica dos otimizadores, a seção 15 para contabilidade de estado e a seção 20 para fontes. Os relatórios de execução podem ser lidos independentemente.

O pré-treinamento constrói um modelo base a partir de uma grande mistura de dados, geralmente por previsão do próximo token. O treinamento posterior que molda seu comportamento é uma etapa separada.

---

## 1. Motivação: três escolhas irreversíveis

Imagine que o código do modelo tenha passado em testes de pequena escala e que um grande cluster tenha sido reservado por vários meses. “Treinar o modelo” agora se decompõe em uma sequência de escolhas cujos erros são caros de maneiras diferentes.

A primeira escolha é a **distribuição de treinamento**. A web não chega como um livro didático. Ela contém páginas duplicadas, fragmentos de navegação, spam gerado, codificações quebradas, informações privadas e documentos gramaticais, mas quase inúteis como sinal de aprendizado. Um corpus, portanto, não é algo encontrado; é algo produzido por extração, filtragem, deduplicação, pontuação, verificações de política e desenho da mistura.

A segunda escolha é a **alocação de computação**. Com um orçamento fixo de FLOP, é possível treinar um modelo maior com menos tokens ou um modelo menor por mais tempo. Nenhum extremo é automaticamente atraente. Poucos parâmetros impõem uma penalidade de capacidade; poucos tokens deixam capacidade subutilizada. Leis de escala transformam esse compromisso em um problema empírico de otimização, mas o objetivo precisa ser declarado cuidadosamente. Chinchilla busca a menor perda ajustada para um orçamento fixo de treinamento. Uma equipe de produto pode se importar, em vez disso, com o custo total do ciclo de vida depois que o modelo gerou trilhões de tokens.

A terceira escolha é a **regra de atualização e seu ambiente numérico**. Uma breve instabilidade em um experimento pequeno custa minutos. Uma divergência após dez trilhões de tokens pode custar dias de tempo de cluster, recuperação de checkpoint e depuração investigativa. Portanto, geometria do otimizador, cronograma da taxa de aprendizado, política de precisão e monitoramento formam um único sistema de controle, não quatro detalhes independentes de implementação.

As escolhas interagem. A qualidade dos dados muda a curva de escala observada. A razão escolhida entre parâmetros e tokens muda o custo futuro de atendimento. O otimizador determina se o horizonte planejado de tokens pode ser alcançado. Uma boa receita de pré-treinamento não é um conjunto de técnicas individualmente boas; é um projeto coerente cujas hipóteses concordam.

## 2. O percurso histórico: o objetivo continuou se ampliando

![VIZ m9/01 — a ampliação do objetivo de pré-treinamento](assets/modern-llms/en/module-09/m9_01_timeline.svg)
*Das leis de potência empíricas de Kaplan ao equilíbrio ótimo de computação de Chinchilla, alocação sensível à inferência, fluxos de dados reproduzíveis, Muon/MuonClip, pré-treinamento em baixa precisão e relatórios públicos de execução de 2026.*

A história moderna começa com uma pergunta mais estreita que a proposta neste módulo. Kaplan et al. mostraram em 2020 que a perda de modelos de linguagem seguia tendências suaves de lei de potência nas faixas de modelo, dados e computação que estudaram. Seu regime ajustado incentivava o crescimento de parâmetros mais rápido que o de tokens e correspondia às intuições de projeto da era GPT-3: modelos muito grandes treinados em corpus que hoje parecem relativamente pequenos.

Chinchilla revisitou a alocação em 2022 com uma varredura experimental mais ampla. Sua mensagem prática central era que muitos modelos grandes haviam sido pouco treinados em dados. Sob um orçamento fixo de computação de treinamento, a quantidade de parâmetros e a quantidade de tokens deveriam crescer de maneira muito mais equilibrada. “Cerca de vinte tokens por parâmetro” tornou-se um recurso mnemônico conveniente para a faixa estudada, embora nem o artigo nem a matemática o tenham tornado uma constante eterna.

A expansão seguinte acrescentou a **implantação**. Um modelo é treinado uma vez, mas pode ser chamado bilhões de vezes. Se duas configurações alcançam qualidade comparável, um modelo menor treinado por mais tempo pode gastar mais computação inicialmente e compensá-la por meio de inferência mais barata. Essa perspectiva de ciclo de vida explica por que uma execução como Llama 3 8B em mais de 15T de tokens pode fazer sentido econômico mesmo estando muito além do lado rico em dados de um ajuste histórico ótimo em computação.

Ao mesmo tempo, o símbolo $D$ deixou de parecer uma pilha intercambiável de tokens. FineWeb, FineWeb-Edu, DCLM, Nemotron-CC e corpus multilíngues posteriores como FineWeb2 tornaram a própria construção dos dados um objeto reproduzível de pesquisa. A pergunta mudou de “quanto texto da web?” para “quais documentos, com quais filtros, pesos de mistura, proveniência e ciclo de avaliação?”.

A otimização se tornou mais visível à medida que as execuções cresceram. AdamW permaneceu uma opção padrão forte, mas métodos sensíveis a matrizes como Muon apareceram em pilhas públicas de treinamento de fronteira. Kimi K2 documentou MuonClip e uma execução de 15,5T de tokens sem picos de perda. DeepSeek V4 relatou Muon junto com mHC e atenção híbrida. Kimi K3 ampliou essa linha com tratamento por cabeça dentro do otimizador. Esses exemplos não estabelecem um vencedor universal; estabelecem que a otimização geométrica de matrizes se tornou operacional na escala de trilhões de parâmetros.

A infraestrutura evoluiu em paralelo. ZeRO e FSDP reduziram o estado replicado, paralelismo em múltiplos eixos se tornou comum, FP8 apareceu em pré-treinamento público de grande escala e a NVIDIA documentou pré-treinamento NVFP4 no Nemotron 3. O padrão histórico, portanto, não é uma sequência de substituições por algoritmos únicos. O objetivo se ampliou: prever perda, alocar computação, contabilizar inferência, selecionar dados, preservar estabilidade numérica e mapear todo o estado para um cluster.

## 3. Três ideias clássicas escondidas no pré-treinamento de fronteira

A escala é nova; grande parte da lógica não é.

### Uma lei empírica é um modelo de um regime

Uma relação como:

$$
y(x)=a x^{-\alpha}+b
$$

tem uma forma exata de linha reta após subtrair o piso: para $a>0$ e $x>0$, $\log(y-b)=\log a-\alpha\log x$. Plotar o próprio $\log y$ só é aproximadamente linear onde $a x^{-\alpha}$ domina $b$. Ajustar essa relação pode condensar muitos experimentos em poucos coeficientes. Esse é o atrativo das leis de escala. É também o perigo. Um ajuste só é tão universal quanto as arquiteturas, os tokenizadores, os conjuntos de dados, os formatos numéricos e a faixa de escala que o sustentam. Kaplan e Chinchilla lembram que uma linha suave pode mudar quando o regime experimental muda.

Um uso responsável de uma lei de escala tem, portanto, três camadas: ajustar a região observada, otimizar a função ajustada e identificar qualquer extrapolação além da região observada. A segunda etapa pode ser matemática exata enquanto a terceira continua sendo ciência incerta.

### Construção de corpus é teoria de amostragem em escala industrial

O aprendizado de máquina clássico já nos ensinou a inspecionar duplicatas, valores discrepantes, valores ausentes, desequilíbrio de classes e contaminação entre treino e teste. O pré-treinamento em escala da web encontra as mesmas categorias com documentos em vez de linhas e bilhões em vez de milhares de exemplos.

A escala muda os algoritmos. A comparação de documentos par a par é impossível, portanto a busca por quase duplicatas usa shingles, assinaturas MinHash e hashing sensível à localidade. Rótulos humanos de qualidade não podem cobrir o corpus, então um pequeno conjunto rotulado treina um classificador mais barato que pontua o restante. Pesos de domínio se assemelham à amostragem estratificada ou por importância, exceto que o objetivo é um modelo de base de uso geral, não um único rótulo-alvo fixo.

### Otimizadores exploram geometrias diferentes

É útil separar três famílias em vez de colocar todo método em uma única escada de “Hessiana aproximada”.

- **Métodos de primeira ordem com histórico de gradiente**, como AdamW e Lion, adaptam atualizações de maneiras diferentes: AdamW as reescala por estimativas de momentos, enquanto Lion usa o sinal de uma atualização baseada em momento.
- **Métodos de pré-condicionamento ou orientados à curvatura**, como Shampoo, SOAP e Sophia, constroem aproximações mais ricas da geometria local.
- **Métodos geométricos matriciais**, representados aqui por Muon, transformam uma atualização de momento usando o fato de que muitos parâmetros são matrizes.

Muon não constrói explicitamente uma Hessiana. Sua operação prática é mais fácil de compreender por valores singulares: ela transforma uma atualização matricial altamente anisotrópica em outra com espectro muito mais estreito. Esse é o mecanismo que derivaremos na seção 10.

> **Aprofundamento opcional.** Entropia cruzada, divergência KL, comprimento de codificação e os limites de interpretar perda como “informação aprendida” são desenvolvidos em *Information Theory for ML*. O presente módulo é independente e usa entropia cruzada apenas como objetivo medido de pré-treinamento.

Os cálculos usam entropia cruzada média em nats por token. Insira $N$ e $D$ como contagens, não como números medidos em bilhões. Os sufixos B e T das tabelas significam $10^9$ e $10^{12}$. Valores de perda de tokenizadores diferentes não são diretamente comparáveis.

## 4. Formalismo: computação, superfície de perda ajustada e seu ótimo analítico

Começamos com uma aproximação para modelo denso. Sejam:

- $N$ a quantidade de parâmetros;
- $D$ a quantidade de tokens de treinamento;
- $C$ a contagem total de operações de ponto flutuante.

Uma estimativa comum de primeira ordem é:

$$
C\approx6ND.
$$

A intuição é de aproximadamente $2N$ operações por token na passagem direta e outras $4N$ na passagem reversa. Essa não é uma identidade contábil para toda arquitetura. Atenção em contexto longo, especialistas esparsos, embeddings, checkpoints, recálculo e trabalho do otimizador acrescentam termos específicos ao modelo e ao sistema. A aproximação é útil porque expõe o compromisso dominante entre parâmetros e tokens.

Considere o seguinte ajuste arredondado no estilo Chinchilla:

$$
L(N,D)=E+\frac{A}{N^{\alpha}}+\frac{B}{D^{\beta}},
$$

com:

$$
E=1.69,\quad A=406.4,\quad B=410.7,\quad \alpha=0.34,\quad \beta=0.28.
$$

Os termos têm uma interpretação simples. $E$ é o piso irredutível ajustado. $A/N^{\alpha}$ é a penalidade de capacidade. $B/D^{\beta}$ é a penalidade de dados.

Com $C$ fixo, elimine $D$:

$$
D=\frac{C}{6N}.
$$

A perda ao longo da curva de mesma computação é:

$$
L_C(N)=E+A N^{-\alpha}+B\left(\frac{C}{6}\right)^{-\beta}N^{\beta}.
$$

A primeira penalidade cai com $N$. A segunda aumenta porque um modelo maior deixa menos tokens sob o orçamento fixo. Diferenciar fornece:

$$
\frac{dL_C}{dN}=-\alpha A N^{-\alpha-1}+\beta B\left(\frac{C}{6}\right)^{-\beta}N^{\beta-1}.
$$

Iguale a derivada a zero:

$$
\alpha A N^{-\alpha-1}=\beta B\left(\frac{C}{6}\right)^{-\beta}N^{\beta-1}.
$$

Logo:

$$
N^*=\left[\frac{\alpha A}{\beta B}\left(\frac{C}{6}\right)^\beta\right]^{\frac{1}{\alpha+\beta}},
\qquad
D^*=\frac{C}{6N^*}.
$$

O asterisco denota o ótimo exato **desta função ajustada e arredondada sob a hipótese $C=6ND$**. A álgebra é exata dentro do modelo; o próprio modelo é empírico.

Os expoentes de escala seguem imediatamente:

$$
N^*\propto C^{\frac{\beta}{\alpha+\beta}},
\qquad
D^*\propto C^{\frac{\alpha}{\alpha+\beta}}.
$$

Como $\alpha>\beta$ nessa parametrização, a quantidade ótima de tokens cresce um pouco mais rápido que a quantidade ótima de parâmetros, e:

$$
\frac{D^*}{N^*}\propto C^{\frac{\alpha-\beta}{\alpha+\beta}}
$$

aumenta gradualmente com o orçamento. A conhecida razão de vinte tokens, portanto, não é um invariante matemático desse ajuste.

## 5. De páginas brutas da web a uma distribuição de treinamento

Chamar um corpus de “conjunto de dados” pode fazer parecer que se trata de um arquivo estático. Na prática, ele é a saída de um longo fluxo de decisões. Acompanhe uma página hipotética por esse fluxo.

### 5.1 Extrair o documento e identificar sua língua

O texto útil deve ser separado de menus, banners de consentimento, anúncios, navegação repetida e rodapés. Um identificador de língua então estima qual língua ou quais línguas o documento contém. Um único limiar global raramente é adequado para um corpus multilíngue porque a qualidade do classificador, o sistema de escrita e o comprimento típico dos documentos diferem entre línguas. FineWeb2 ilustra por que a calibração por língua importa quando o objetivo vai muito além do inglês.

### 5.2 Remover resíduos estruturais evidentes

Heurísticas identificam documentos que são analisados com sucesso, mas não se parecem com prosa ou código úteis: sequências repetidas de caracteres, listas de palavras-chave, marcação malformada, comprimentos anômalos de palavras, repetição excessiva de n-gramas ou páginas dominadas por conteúdo padronizado. Fluxos no estilo Gopher usam muitas dessas regras.

Os limiares são escolhas de engenharia, não constantes universais. Uma regra de repetição que funciona para prosa da web pode destruir código-fonte ou dados tabulares. Fluxos maduros, portanto, avaliam filtros por meio de treinamento de modelos pequenos e métricas de tarefas posteriores, em vez de apenas limpeza visual.

### 5.3 Deduplicar entre documentos

Um *shingle* é uma pequena sequência de palavras ou tokens adjacentes. Para conjuntos de shingles $A$ e $B$, a similaridade de Jaccard é $J(A,B)=|A\cap B|/|A\cup B|$. MinHash comprime os conjuntos preservando aproximadamente essa similaridade; hashing sensível à localidade (LSH) encontra correspondências prováveis sem uma varredura exaustiva de todos os pares. A detecção de candidatas ainda precisa de uma política de retenção.

Licenças, notícias sindicadas, documentação espelhada, modelos de comércio eletrônico e artigos copiados podem aparecer em milhares de domínios. A repetição desperdiça massa de treinamento e aumenta a chance de contaminação de benchmarks.

A comparação de todos os pares é inviável. Documentos são representados por conjuntos de shingles, comprimidos em assinaturas MinHash e agrupados por hashing sensível à localidade. Candidatas quase duplicadas podem então ser comparadas com mais cuidado, e cada grupo pode manter o representante mais completo ou de maior qualidade.

### 5.4 Estimar o valor de aprendizado com um modelo

Heurísticas reconhecem resíduos melhor do que reconhecem valor educacional. Um padrão comum é rotular uma amostra administrável com pessoas ou um modelo mais forte, treinar um classificador mais barato e aplicá-lo em escala.

FineWeb-Edu é um exemplo claro. Llama 3 70B pontuou o valor educacional de cerca de 460.000 documentos; esses rótulos treinaram um classificador escalável usado no conjunto maior. A parcela educacional resultante contém cerca de 1,3T de tokens, em comparação com aproximadamente 15T no FineWeb completo. O LLM atua como um professor caro para um filtro mais barato, não como gerador do corpus.

### 5.5 Aplicar políticas de segurança, privacidade e legais

Qualidade e admissibilidade são eixos diferentes. Endereços de e-mail, números de telefone, identificadores e outras informações pessoalmente identificáveis (PII) podem ser detectados com expressões regulares e sistemas de reconhecimento de entidades nomeadas (NER). Categorias de toxicidade ou de política exigem classificadores e uma decisão explícita de governança. Um documento de alta qualidade pode ser excluído por razões de política; um documento inofensivo ainda pode ser inútil para treinamento.

### 5.6 Construir a mistura e seu cronograma

Uma coleção limpa de documentos ainda não define a distribuição vista pelo modelo. A equipe precisa escolher o peso relativo de código, matemática, ciência, texto de conversação, livros e línguas. A mistura pode mudar ao longo da execução: cobertura ampla no início e depois dados de maior qualidade ou direcionados a domínios durante uma fase tardia de *annealing*.

Vários artefatos públicos não devem ser comparados como se fossem o mesmo objeto:

- **FineWeb** contém cerca de 15T de tokens de texto filtrado da web em inglês; **FineWeb-Edu** é um subconjunto educacional de aproximadamente 1,3T de tokens.
- **FineWeb2** estende a abordagem a mais de mil línguas e relata cerca de 20 TB de texto / aproximadamente cinco bilhões de documentos; a contagem de tokens depende do tokenizador.
- **Nemotron-CC** é publicado como uma família que totaliza cerca de 6,3T de tokens e inclui classificação de qualidade mais reescrita sintética de parte do corpus.
- **DCLM** é um benchmark e um conjunto padronizado de candidatas de aproximadamente 240T de tokens para comparar estratégias de seleção de dados. DCLM-Baseline usou 2,6T de tokens de treinamento. O conjunto de candidatas e a quantidade de tokens de uma execução são campos diferentes de um perfil.

Código, matemática, documentos científicos e dados multimodais geralmente exigem ramos especializados: extração sensível ao analisador, verificações de licença, execução ou verificação formal, deduplicação perceptual e alinhamento imagem–texto.

Até agora, as verificações diziam respeito aos documentos: o que contêm, se são úteis e se podem entrar no corpus. O procedimento que produz a coleção merece inspeção separada. Uma saída de aparência confiável não estabelece, por si só, que o código que carregou e transformou os dados era seguro para execução.

O sistema de pré-processamento também é uma cadeia de suprimentos de software. Carregadores de conjuntos de dados e ferramentas de conversão executam código e podem acessar armazenamento externo. Um incidente do Hugging Face em julho de 2026 demonstrou que um caminho de processamento de dados poderia se tornar um caminho de intrusão. Imagens imutáveis, carregadores em lista de permissão, saída de rede restrita, isolamento de segredos, versões fixadas e revisão de configuração pertencem, portanto, à engenharia de corpus tanto quanto filtros de qualidade.

![VIZ m9/02 — um corpus é um fluxo de processamento](assets/modern-llms/en/module-09/m9_02_pipeline.svg)
*Extração e identificação de língua → heurísticas → remoção de quase duplicatas → pontuação de qualidade baseada em modelo → verificações de privacidade/política → mistura de domínios. O diagrama distingue um conjunto de candidatas da contagem de tokens de uma execução específica.*

## 6. Exemplo resolvido A: dois orçamentos e o custo de um recurso mnemônico

Depois de acompanhar a construção do corpus, volte ao problema de alocação. O orçamento de treinamento é fixo; a pergunta é como dividi-lo entre tamanho do modelo e apresentações de tokens. A expressão analítica da seção 4 e a regra popular $D=20N$ respondem de maneiras diferentes. Vamos compará-las explicitamente.

Se impusermos $D=20N$ e combinarmos isso com $C=6ND$, então:

$$
C=120N^2,
\qquad
N=\sqrt{\frac{C}{120}},
\qquad
D=20N.
$$

A aritmética é internamente consistente, mas a razão de tokens por parâmetro foi fixada antes da otimização. A superfície de perda ajustada não impõe essa razão; ela produz uma a partir de seus coeficientes e do orçamento selecionado.

| Orçamento de treinamento $C$ | $N^*$ analítico | $D^*$ analítico | $D^*/N^*$ | $D=20N$ imposto: $N$, $D$ |
|---|---:|---:|---:|---:|
| $7.23\cdot10^{23}$ FLOP | **35,7B** | **3,38T** | 94,7 | 77,6B, 1,55T |
| $2.6\cdot10^{24}$ FLOP | **63,6B** | **6,82T** | 107,2 | 147,2B, 2,94T |

O primeiro orçamento é o valor arredondado de $6ND$ do cenário didático 8,03B/15T. O segundo é um orçamento FLOP ilustrativo separado; não é uma estimativa de tempo de execução em hardware.

A diferença não é evidência de uma nova razão “correta” de cem tokens por parâmetro. É evidência de que três objetos não devem ser confundidos:

1. uma regra prática conveniente;
2. o ótimo de um ajuste arredondado de 2022;
3. o ponto de projeto selecionado para uma nova arquitetura e uma nova mistura de dados.

Uma equipe real constrói suas próprias curvas de mesma computação com modelos de aproximação e seu próprio corpus. A calculadora de forma fechada continua valiosa porque torna o raciocínio transparente e detecta erros aritméticos. Ela não substitui esses experimentos.

## 7. O vale isoFLOP e o custo ajustado de um treinamento longo

Com $C$ fixo, cada quantidade de parâmetros determina exatamente uma quantidade de tokens, $D=C/(6N)$. Podemos, portanto, traçar a perda ajustada ao longo de uma curva isoFLOP unidimensional.

À esquerda, o modelo é pequeno e o termo de capacidade $A/N^\alpha$ domina. À direita, o modelo é grande, mas recebe dados insuficientes, portanto o termo de dados domina. Entre eles há um vale amplo.

![VIZ m9/03 — vales de mesma computação](assets/modern-llms/en/module-09/m9_03_isoflop.png)
*Curvas isoFLOP para dois orçamentos. O ótimo analítico, a regra imposta de 20 tokens e o ponto 8,03B/15T aparecem na mesma superfície ajustada.*

A forma do vale importa para o projeto do ciclo de vida. Mover-se para um modelo menor e mais tokens pode acrescentar relativamente pouca perda ajustada enquanto reduz a quantidade ativa de parâmetros — e, portanto, o custo de cada futuro token de decode denso.

Considere:

$$
N=8.03\cdot10^9,
\qquad
D=15\cdot10^{12}.
$$

Sob a aproximação densa:

$$
C=6ND=7.227\cdot10^{23}\ \text{FLOP}.
$$

Isso corresponde a cerca de 1.868 tokens de treinamento por parâmetro. O ótimo analítico do mesmo ajuste no mesmo orçamento é:

$$
N^*=35.663\text{B},
\qquad
D^*=3.377\text{T}.
$$

As perdas ajustadas são:

$$
L(8.03\text{B},15\text{T})=1.948310,
$$

e:

$$
L(N^*,D^*)=1.922505.
$$

Calcular a diferença antes de arredondar as perdas fornece:

$$
\Delta L\approx0.025804.
$$

Esse número é um contrafactual dentro do ajuste selecionado. Não é uma penalidade medida do Llama 3 8B e não afirma que a equipe real “pagou 0,0258 de perda”. A arquitetura, a mistura de dados e a receita de treinamento diferem dos experimentos por trás dos coeficientes. O cálculo diz apenas: se tomarmos essa superfície ajustada literalmente, passar de 35,7B/3,38T para 8,03B/15T aumenta a perda ajustada em 0,0258 enquanto torna o modelo cerca de 4,4 vezes menor.

Essa troca não pode ser julgada apenas pelo treinamento. O modelo menor continua economizando computação após o lançamento. Na comparação recém-concluída, porém, ambas as configurações gastaram a mesma quantidade em treinamento. Para perguntar quando o pré-treinamento extra se paga, precisamos mudar o que é mantido igual: a próxima seção fixa o alvo ajustado e permite que os custos de treinamento sejam diferentes.

## 8. Alocação sensível à inferência: quando o modelo menor compensa seu treinamento?

Antes, mantivemos constante a computação de treinamento e comparamos as perdas ajustadas que ela poderia comprar. Agora mantenha o alvo constante e compare quanto custa alcançá-lo. As duas configurações podem gastar quantidades diferentes durante o treinamento, e a implantação acrescentará custos ao total acumulado de cada uma. A superfície ajustada não mudou; a comparação mudou.

Use o valor de 8,03B/15T:

$$
L_t=1.948310.
$$

Um modelo de 70B alcança o mesmo valor ajustado após resolver:

$$
L(70\text{B},D_{70})=L_t.
$$

O resultado é:

$$
D_{70}=1.094026\cdot10^{12}\ \text{tokens}.
$$

Seu custo de treinamento é:

$$
C_{70}=6\cdot70\text{B}\cdot D_{70}=4.59491\cdot10^{23}\ \text{FLOP}.
$$

Dentro desse modelo, a configuração de 70B atinge o alvo com cerca de 36% menos computação de treinamento que a configuração 8,03B/15T. Se o modelo fosse treinado uma vez e nunca usado em atendimento, o modelo maior venceria essa comparação.

Agora acrescente o decode denso. Aproxime um token gerado por $2N$ FLOP. O modelo menor gastou adicionalmente:

$$
\Delta C=C_8-C_{70}=2.63209\cdot10^{23}\ \text{FLOP}
$$

durante o treinamento. O modelo maior gasta adicionalmente:

$$
2(N_{70}-N_8)
$$

em cada token gerado. O volume de equilíbrio é:

$$
T^*=\frac{\Delta C}{2(N_{70}-N_8)}
=2.12368\cdot10^{12}\ \text{generated tokens}.
$$

Acima de aproximadamente 2,12T de tokens gerados, a configuração de 8,03B se torna mais barata na soma da computação de treinamento com essa estimativa simples de decode denso.

Aqui, “compensa” significa um cruzamento na contagem de operações sob o modelo de custo declarado. Ainda não convertemos essa contagem em uma conta ou latência de atendimento. Isso depende de quão eficientemente cada sistema executa o trabalho e movimenta seus dados.

![VIZ m9/04 — o cruzamento do ciclo de vida e a barreira de dados](assets/modern-llms/en/module-09/m9_04_inference_wall.png)
*Computação de ciclo de vida para duas configurações com igual perda ajustada e a demanda de tokens implícita ao extrapolar o ajuste selecionado para orçamentos maiores.*

A simplificação omite formação de lotes, largura de banda de memória, cache KV, quantização, decodificação especulativa e a possibilidade de que perda média igual não signifique utilidade igual na tarefa. O ponto é metodológico: **o ótimo de computação de treinamento e o ótimo de custo do produto não precisam coincidir**.

O escalonamento sensível à inferência não refuta Chinchilla. Ele muda o objetivo de “minimizar a perda ajustada sob um orçamento de treinamento” para “minimizar o custo do ciclo de vida sob uma meta de qualidade e um volume esperado de uso”.

## 9. A barreira de dados: contagens de tokens deixam de ser intercambiáveis

A seção 5 perguntou como construir um corpus utilizável. A pergunta agora é até onde esse material pode sustentar uma execução de treinamento. A quantidade de texto único e o número de apresentações de tokens são grandezas diferentes: repetir um documento acrescenta trabalho de treinamento sem acrescentar outro documento à coleção. O que importa é quanto sinal útil a próxima exposição fornece.

Extrapolar o ótimo ajustado produz cerca de 14,3T de tokens em $C=10^{25}$ e cerca de 50,4T em $C=10^{26}$. Essas não são previsões de uma receita de fronteira. Ilustram uma tensão estrutural: a computação pode crescer mais rápido que a oferta de dados de alta qualidade, suficientemente independentes e legalmente utilizáveis.

Um token bruto, um token filtrado e um token que fornece sinal de aprendizado realmente novo não são a mesma grandeza. Dez cópias do mesmo artigo aumentam o contador literal em dez, mas contribuem muito menos que dez observações independentes. Uma reescrita superficial muda a forma externa sem necessariamente mudar a informação subjacente.

Várias respostas tratam partes diferentes do problema.

### Otimizar a mistura em vez de tratá-la como fixa

DoReMi trata pesos de domínio como variáveis ajustáveis. Um modelo de aproximação estima quais domínios sofrem a maior perda excedente em relação a uma referência, e a mistura é ajustada de acordo. O método não descobre uma mistura universal objetiva: seu resultado depende da divisão de domínios, do modelo de aproximação e do alvo de avaliação. Ele transforma parte da curadoria em um ciclo reproduzível de otimização.

### Reutilizar os melhores dados, mas acompanhar retornos decrescentes

Épocas repetidas ainda podem ajudar quando os dados são escassos, especialmente em subconjuntos de alta qualidade. O valor marginal cai, porém, porque exposições posteriores se parecem com as anteriores. É útil, portanto, distinguir apresentações literais de tokens de dados novos efetivos.

Muitas receitas combinam repetição com um cronograma: cobertura ampla primeiro e depois uma fase tardia de alta qualidade ou específica de domínio. Isso se aproxima mais do projeto de currículo que de repetir cegamente todo o corpus.

### Transformar documentos em sinal de treinamento mais denso

Dados sintéticos podem transformar uma página fraca em uma explicação estruturada, um problema de código verificado, um diálogo ou uma reescrita limpa. O benefício depende de verificação e diversidade. Texto gerado por modelo também pode amplificar os erros, o estilo e os pontos cegos do professor; “sintético” não é sinônimo de “alta qualidade”.

Para código e matemática, saídas executáveis ou formalmente verificáveis são especialmente valiosas. Elas associam um canal de verificação ao exemplo gerado em vez de depender apenas de plausibilidade linguística.

### Acrescentar trajetórias de raciocínio com cuidado

Trajetórias de raciocínio podem fornecer supervisão intermediária e mostrar como uma solução se desenvolve. Também podem ser longas, persuasivas e erradas. A unidade útil não é “uma cadeia de pensamento” em abstrato, mas uma trajetória cujo resultado ou cujas etapas intermediárias possam ser verificados.

> **Conexão com RL.** Esta seção trata trajetórias de raciocínio como dados. Sua geração por RLVR/GRPO, recompensas verificáveis e grandes sistemas de rollout é desenvolvida em *RL for LLM*, Módulos 9–10. A perspectiva de teoria da informação sobre sinal de raciocínio é desenvolvida em *Information Theory for ML*, Módulo 13.

### Uma nota sobre modelos de linguagem por difusão

Um modelo de linguagem por difusão mascarada pode revisitar o mesmo documento sob máscaras diferentes e, assim, resolver um problema diferente de reconstrução condicional em cada exposição. Isso pode criar supervisão mais variada que repetir a mesma fatoração da esquerda para a direita. Não garante superioridade em todo regime com dados limitados; a utilidade depende do objetivo, da arquitetura e de as novas máscaras imporem restrições informativas.

A “barreira de dados” não é uma data em que a internet acaba. É uma queda gradual no valor marginal do próximo token e um aumento no custo de limpá-lo, licenciá-lo, verificá-lo e programar seu uso.

O notebook concretiza a repetição. Uma execução de 15T de tokens com participação de 15% de matemática aloca 2,25T de apresentações de tokens à matemática. Um conjunto único de 0,4T de tokens recebe, portanto, $2.25/0.4=5.625$ épocas efetivas. Isso mede reutilização média, não a chegada de 5,625 novos corpus.

## 10. Muon: mudar o espectro de uma atualização matricial

O tamanho do modelo, a mistura de dados e o horizonte de treinamento já foram escolhidos. Passe desse planejamento para um único passo de treinamento. As grandezas que mudam aqui são os valores dos pesos, não o número de parâmetros nem a quantidade planejada de tokens. A superfície ajustada na §4 comparava execuções de treinamento; agora, o gradiente vem da perda de uma rede específica em seu lote atual. Escolher uma execução e atualizar seus pesos são problemas de otimização diferentes.

AdamW continua sendo uma referência sólida e bem compreendida. Sua vantagem prática é a adaptação por coordenada: parâmetros com históricos de gradientes diferentes recebem tamanhos de passo efetivos diferentes.

A taxa de aprendizado $\eta_t$ controla o tamanho geral do passo. O momentum mantém um histórico de gradientes com decaimento, suavizando as mudanças de direção. O decaimento de pesos reduz os próprios parâmetros. AdamW aplica essa redução separadamente do escalonamento adaptativo do gradiente, de modo que adicionar uma penalidade L2 à perda geralmente produz uma atualização diferente.

**Segunda leitura: acompanhe um passo do AdamW**

Denote os parâmetros por $\theta_{t-1}$ e o gradiente da perda por $g_t$. Inicialize duas médias móveis em $m_0=v_0=0$, com coeficientes de decaimento $\beta_1,\beta_2\in[0,1)$. Todas as operações são por coordenada:

$$
m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,
$$
$$
\hat m_t=\frac{m_t}{1-\beta_1^t},\qquad\hat v_t=\frac{v_t}{1-\beta_2^t},
$$
$$
\theta_t=(1-\eta_t\lambda)\theta_{t-1}-\eta_t\frac{\hat m_t}{\sqrt{\hat v_t}+\varepsilon}.
$$

Os acentos circunflexos corrigem o efeito de inicializar as médias em zero. Aqui, $\lambda\ge0$ controla o decaimento de pesos e $\varepsilon>0$ mantém o denominador positivo. Esta é a convenção comum de API em que o decaimento é multiplicado pela taxa de aprendizado atual.

Para $\theta_0=(1,-2)$, $g_1=(0.2,-0.4)$, $\eta_1=0.01$, $\lambda=0.1$, $\beta_1=0.9$, $\beta_2=0.999$ e $\varepsilon=10^{-8}$, o primeiro resultado é aproximadamente $(0.989,-1.988)$. O decaimento sozinho fornece $(0.999,-1.998)$; o termo adaptativo contribui com aproximadamente $(-0.01,+0.01)$. O notebook acompanha mais um passo depois que o gradiente muda de sinal, revelando o papel do histórico. [AdamW](https://arxiv.org/abs/1711.05101).

AdamW adapta o passo coordenada por coordenada. Muitos parâmetros de Transformers também têm uma estrutura matricial natural: uma projeção de atenção ou de MLP mapeia um espaço de características em outro. Seu gradiente e sua atualização acumulada têm a mesma forma. Vistos como matrizes, eles revelam não apenas o tamanho de cada elemento, mas também a intensidade com que a atualização atua em diferentes direções.

Alguns valores singulares grandes e muitos pequenos significam que boa parte dessa ação está concentrada em um subespaço estreito. Multiplicar toda a atualização por um único escalar muda seu tamanho geral sem mudar esse desequilíbrio. Muon, por sua vez, transforma as intensidades relativas das direções singulares da atualização.

O objeto a ser transformado é primeiro construído a partir do histórico de gradientes. Muon começa com uma atualização semelhante ao momentum:

$$
M_t=\mu M_{t-1}+g_t.
$$

Essa etapa produz uma atualização preparada, não uma nova matriz de pesos. É a atualização que será transformada; os próprios pesos do modelo não precisam se tornar ortogonais. O alvo matemático é um fator polar, que separa as direções dos vetores singulares de suas magnitudes originais. Para um parâmetro bidimensional, Muon aproxima esse fator:

$$
O\approx(MM^\top)^{-1/2}M.
$$

Aqui, $M$ é a matriz de atualização e SVD significa decomposição em valores singulares. Antes de tratar a expressão como uma receita computacional, verifique seu domínio. A raiz quadrada inversa usual exige posto de linha completo; uma matriz mais alta que larga produz $MM^\top$ singular. Em geral, a raiz quadrada da pseudoinversa mantém as direções nulas em zero, sem inventar uma atualização nelas. A expressão $UV^\top$ abaixo usa a SVD compacta no subespaço singular não nulo. O código transpõe entradas mais altas que largas para que a matriz de Gram tenha apenas $\min(m,n)\times\min(m,n)$ elementos. Isso mantém o trabalho matricial no lado menor de uma atualização retangular.

A SVD facilita a visualização da mudança pretendida. Se $M=U\Sigma V^\top$, o fator polar ideal é $UV^\top$. As direções correspondentes de entrada e saída permanecem, enquanto os valores singulares não nulos são substituídos por uns.

Isso não é uma redução uniforme de todos os elementos. Direções que antes atuavam com intensidades muito diferentes passam a ter a mesma intensidade na transformação ideal. Na prática, Muon aproxima essa ideia reduzindo a dispersão dos valores singulares, tornando a atualização mais isotrópica em seu subespaço não nulo. A magnitude geral do passo continua sendo uma escolha separada do otimizador.

Tenha em vista a sequência completa: preparar uma atualização a partir do histórico de gradientes, transformar sua geometria matricial e então usá-la para alterar os pesos. A equação de momentum isola a primeira etapa. Uma implementação completa também escolhe a normalização do momentum, uma combinação opcional de Nesterov, o escalonamento do passo conforme a forma e o decaimento de pesos. O notebook começa com uma matriz de atualização já preparada. GEMM significa multiplicação de matrizes; as cinco iterações abaixo executam a etapa de transformação, não o passo completo do otimizador.

A questão restante é computacional: como aproximar essa transformação sem pagar o custo de uma SVD completa de cada matriz grande a cada passo? Muon usa um pequeno número de iterações matriciais de Newton–Schulz implementadas por meio de GEMM. A SVD explica o alvo; não precisa ser executada literalmente dentro do laço de treinamento. O exemplo didático usa os coeficientes quínticos

$$
(a,b,c)=(3.4445,-4.7750,2.0315)
$$

e, após normalizar a matriz, a seguinte iteração interna:

$$
X_{k+1}=aX_k+b(X_kX_k^\top)X_k+c(X_kX_k^\top)^2X_k.
$$

Para a matriz fixa de $64\times32$ do notebook, a dispersão inicial dos valores singulares é cerca de 5,1 ($13.81/2.70$). Depois de cinco iterações quínticas, o espectro fica aproximadamente em $[0.682,1.133]$.

Esse não é um fator ortogonal exato. $\|O^\top O-I\|$ permanece diferente de zero. Três iterações cúbicas clássicas adicionais podem levar a faixa a aproximadamente $[0.998968,1.0]$, mas a exatidão custa mais trabalho de GEMM. Um otimizador precisa de uma transformação geométrica útil, não de um resultado perfeito de álgebra linear numérica.

Duas avaliações devem, portanto, permanecer separadas. Podemos medir o quanto o algoritmo interno se aproxima do fator polar dessa matriz. Saber se a atualização resultante melhora o treinamento do modelo é uma questão empírica sobre a execução. Resolver o primeiro problema com mais precisão não responde, por si só, ao segundo.

![VIZ m9/05 — achatamento do espectro da atualização](assets/modern-llms/en/module-09/m9_05_muon.svg)
*Atualização com momentum → cinco iterações quínticas de Newton–Schulz → uma faixa de valores singulares muito mais estreita. O quadro interno contrasta a aproximação prática com uma ortogonalização quase exata.*

Chamar Muon de “segunda ordem” pode mais obscurecer do que esclarecer. Algumas análises o relacionam a uma geometria semelhante à de Newton, mas o algoritmo prático não constrói uma Hessiana. A afirmação segura é mais restrita: Muon aproveita a estrutura matricial da atualização e altera seu espectro.

Receitas públicas em grande escala costumam ser híbridas. Matrizes grandes podem usar Muon, enquanto embeddings, parâmetros de normalização, vieses e outros tensores continuam usando Adam ou AdamW. Assim, “o otimizador do modelo” pode significar uma política por classe de parâmetro, em vez de uma regra de atualização aplicada em toda parte.

## 11. MuonClip: corrigir nos parâmetros a origem de logits de atenção instáveis

A normalização espectral da atualização não impede toda instabilidade. Durante o escalonamento do Kimi K2, os desenvolvedores observaram cabeças de atenção cujos logits de consulta–chave cresciam ao longo do tempo. Quando o crescimento de $QK^\top$ produz grandes diferenças entre as pontuações das chaves em uma linha, o softmax se concentra em pouquíssimas posições. É essa escala relativa, e não um deslocamento comum de todos os logits, que altera a concentração. No modo de falha relatado, o comportamento instável de uma cabeça podia evoluir para um pico de perda.

O módulo 6 distinguiu a normalização de consultas e chaves de uma transformação dos logits já calculados a partir delas. Ambas atuam na computação direta, mas sobre objetos diferentes. Agora consideramos outro ponto de intervenção: os parâmetros que gerarão consultas e chaves nos passos posteriores.

Limitar um logit na passagem direta não reescala por si só as matrizes $W_Q$ e $W_K$ que geraram a pontuação sem limite. Isso ainda pode afetar o aprendizado posterior pelos gradientes; simplesmente atua por outro mecanismo. QK-Clip usa uma estatística observada da cabeça para reescalar os parâmetros de projeção após a atualização do otimizador quando o limiar é ultrapassado. A distinção está em onde e quando a intervenção atua, não em uma classificação universal dos métodos.

Seja $m_h$ o maior logit de atenção positivo, não mascarado e escalonado da cabeça $h$, limitado inferiormente a zero, e seja $\tau$ o limiar. Defina

$$
\gamma_h=\begin{cases}1,&m_h\le\tau,\\ \tau/m_h,&m_h>\tau.\end{cases}.
$$

Em seguida, aplique

$$
W_Q^{(h)}\leftarrow\gamma_h^\alpha W_Q^{(h)},
\qquad
W_K^{(h)}\leftarrow\gamma_h^{1-\alpha}W_K^{(h)}.
$$

O produto das duas escalas é $\gamma_h$, de modo que o logit bilinear é reduzido pelo fator necessário. Com divisão simétrica, $\alpha=0.5$, ambas as matrizes recebem $\sqrt{\gamma_h}$.

Para máximos das cabeças

$$
(45,120,260,80)
$$

e $\tau=100$,

$$
\gamma=(1,0.833,0.385,1).
$$

As escalas simétricas são aproximadamente

$$
(1,0.913,0.620,1),
$$

e os máximos corrigidos passam a ser

$$
(45,100,100,80).
$$

Para as mesmas entradas, as duas cabeças que ultrapassaram o limite retornam ao limiar nesse modelo bilinear simplificado. Um novo lote pode ultrapassá-lo novamente. Chaves compartilhadas em GQA também impedem tratar cada par de cabeças Q/K como reescalonável de forma independente.

![VIZ m9/06 — limitar a causa, não apenas o sintoma](assets/modern-llms/en/module-09/m9_06_qkclip.svg)
*Máximos das cabeças → $\gamma$ → reescalonamento simétrico de $W_Q$ e $W_K$ → máximos corrigidos. A faixa inferior contrasta a correção dos parâmetros com o corte de logits em uma única passagem.*

Os próximos passos do otimizador podem voltar a aumentar os pesos, então QK-Clip faz parte de um ciclo de monitoramento, e não é uma vacina permanente. O relatório do Kimi K2 associa o mecanismo ao MuonClip e relata 15,5T de tokens de pré-treinamento sem picos de perda. Esse é o resultado de uma execução documentada, não um teorema de que MuonClip evita divergência em toda arquitetura.

O exemplo didático usa uma parametrização $QK^\top$ comum, semelhante à de MHA. O Kimi K2 usa MLA, em que o caminho real de corte é mais elaborado. O exemplo simplificado mantém o argumento essencial de escalonamento bilinear suficientemente visível para ser verificado à mão.

## 12. Código (nível 1): pequenas funções que expõem suas premissas

A maioria das equações deste módulo cabe em poucas linhas de Python. Essa brevidade só é útil se a implementação preservar o domínio da matemática. Uma contagem negativa de tokens não deve produzir silenciosamente um número complexo; uma matriz nula não deve passar por uma rotina de fator polar como se fosse uma atualização comum.

A primeira função abaixo valida entradas escalares positivas. `ScalingLaw` mantém os coeficientes ajustados e a convenção de computação $C=\kappa ND$ em um único objeto. `newton_schulz` aceita matrizes mais altas que largas e mais largas que altas e explicita a convenção de transposição. `qk_clip_scales` calcula a intervenção sem alterar os parâmetros do modelo, o que permite testar a aritmética independentemente.

```python
"""Minimal mechanisms embedded verbatim in the lecture and notebook."""
from dataclasses import dataclass
import math
from numbers import Real
import numpy as np

def positive(name, value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a real number")
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value

@dataclass(frozen=True)
class ScalingLaw:
    E: float = 1.69
    A: float = 406.4
    B: float = 410.7
    alpha: float = 0.34
    beta: float = 0.28
    kappa: float = 6.0

    def __post_init__(self):
        for name in ("A", "B", "alpha", "beta", "kappa"):
            object.__setattr__(self, name, positive(name, getattr(self, name)))
        if isinstance(self.E, (bool, np.bool_)) or not isinstance(self.E, Real):
            raise ValueError("E must be a real number")
        if not math.isfinite(self.E) or self.E < 0:
            raise ValueError("E must be finite and non-negative")
        object.__setattr__(self, "E", float(self.E))

    def loss(self, N, D):
        N, D = positive("N", N), positive("D", D)
        return self.E + self.A * N**(-self.alpha) + self.B * D**(-self.beta)

    def optimal_split(self, C):
        C = positive("C", C)
        N = (
            (self.alpha * self.A) / (self.beta * self.B)
            * (C / self.kappa) ** self.beta
        ) ** (1 / (self.alpha + self.beta))
        return N, C / (self.kappa * N)

def newton_schulz(G, quintic_steps=5):
    """Trace a rectangular polar-factor approximation."""
    X = np.asarray(G, dtype=np.float64)
    if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
        raise ValueError("G must be a finite non-empty matrix")
    if isinstance(quintic_steps, bool) or not isinstance(quintic_steps, int) or quintic_steps < 0:
        raise ValueError("quintic_steps must be a non-negative integer")
    scale = np.max(np.abs(X))
    if scale == 0:
        raise ValueError("G must not be all zeros")
    transposed = X.shape[0] > X.shape[1]
    X = (X.T if transposed else X) / scale
    X /= np.linalg.norm(X, ord="fro")
    for _ in range(quintic_steps):
        XXt = X @ X.T
        X = 3.4445 * X - 4.7750 * XXt @ X + 2.0315 * XXt @ XXt @ X
    return X.T if transposed else X

def qk_clip_scales(max_logits, tau=100.0, split=0.5):
    """Return gamma and Q/K scales for one monitoring step."""
    maxima = np.asarray(max_logits, dtype=np.float64)
    if maxima.ndim != 1 or maxima.size == 0 or not np.isfinite(maxima).all():
        raise ValueError("max_logits must be a finite vector")
    if np.any(maxima < 0) or not 0 <= split <= 1:
        raise ValueError("maxima must be non-negative and split must lie in [0, 1]")
    tau = positive("tau", tau)
    gamma = np.ones_like(maxima)
    over = maxima > tau
    gamma[over] = tau / maxima[over]
    q_scale = gamma**split
    k_scale = gamma**(1 - split)
    return gamma, q_scale, k_scale, maxima * q_scale * k_scale

```
Essas são ferramentas básicas de diagnóstico, não implementações de otimizadores para produção. Uma implementação completa de Muon precisa de grupos de parâmetros, buffers de momentum, decaimento de pesos, estado distribuído, precisão mista e uma política para tensores que devem continuar no AdamW. Uma implementação completa de QK-Clip precisa coletar as estatísticas apropriadas à parametrização de atenção do modelo e aplicar as escalas aos parâmetros reais.

Um detalhe temporal também importa. As escalas Q/K retornadas corrigem o estado observado no passo atual de monitoramento. Atualizações posteriores do otimizador podem voltar a aumentar os pesos. QK-Clip, portanto, pertence a um ciclo de feedback: observar, intervir quando necessário e continuar observando.

## 14. μP e MetaP: tornar informativa a otimização em modelos pequenos

Modelos pequenos já cumpriram um propósito neste capítulo: tornar acessível estimar como a qualidade muda com a escala. Depois de escolhida uma escala, resta outra questão. Um pequeno experimento também pode identificar configurações de treinamento que continuem úteis para o modelo maior? Prever um resultado entre escalas e transferir uma configuração de hiperparâmetros são ferramentas relacionadas de planejamento, mas não são a mesma tarefa.

Suponha que o modelo alvo tenha 100B de parâmetros e que a taxa de aprendizado ainda seja desconhecida. Uma busca que seria rotineira em um modelo substituto de 100M seria financeiramente absurda na escala alvo. O plano óbvio é ajustar o modelo pequeno e reutilizar o resultado. A parametrização padrão torna esse plano pouco confiável, pois a largura altera as escalas de ativação e de gradiente, assim como o tamanho relativo das atualizações entre classes de parâmetros.

A **Parametrização de Atualização Máxima (μP)** aborda esse problema de transferência escolhendo regras de inicialização e de taxa de aprendizado dependentes da largura que preservam uma dinâmica de treinamento limite não trivial à medida que a largura cresce. Quando o modelo substituto e o alvo pertencem a uma família μP construída corretamente, hiperparâmetros úteis podem ser transferidos entre larguras muito melhor do que na parametrização padrão.

A expressão “construída corretamente” concentra boa parte do trabalho de engenharia. Os dois modelos devem compartilhar a estrutura arquitetural relevante, os tensores devem ser classificados nos tipos corretos de parâmetros e cada tipo deve seguir sua regra de escalonamento prescrita. A transferência não autoriza ajustar um Transformer denso pequeno qualquer e copiar todos os valores para um MoE com estrutura diferente.

Ainda assim, o benefício é substancial. Uma busca ampla pode ocorrer em modelos substitutos baratos; a execução na escala alvo passa a validar a transferência em vez de exigir uma nova busca em grade. Leis de escala e μP respondem a perguntas diferentes no mesmo ciclo de planejamento. As leis de escala estimam quanto de modelo e de dados adquirir. Esquemas como μP reduzem o custo de descobrir como treinar a configuração escolhida.

A Meta descreveu **MetaP**, no relato público sobre o Llama 4, como uma técnica de transferência relacionada para grandezas críticas, como taxas de aprendizado por camada e escalas de inicialização, diante de mudanças na largura, profundidade, tamanho do lote e número de tokens de treinamento. A descrição pública é menos formal que a teoria de μP; portanto, é mais seguro tratar MetaP como um método com objetivo de engenharia próximo, e não como sinônimo de μP.

## 15. Paralelismo: acomodar o estado de treinamento antes de otimizar a comunicação

Um otimizador não é apenas uma regra para calcular uma atualização; ele também cria objetos que precisam ser mantidos entre passos. As estimativas de momentos na §10 persistem para que o próximo gradiente seja interpretado à luz dos anteriores. Junto delas estão os parâmetros, os gradientes e, em alguns esquemas de precisão mista, uma cópia mestre dos pesos com precisão maior.

Fazer os pesos caberem para inferência é, portanto, um problema diferente de acomodar o estado de treinamento. Comece com uma contabilidade deliberadamente simples do AdamW em precisão mista:

- parâmetro bf16: 2 bytes;
- gradiente bf16: 2 bytes;
- parâmetro mestre fp32: 4 bytes;
- primeiro momento $m$: 4 bytes;
- segundo momento $v$: 4 bytes.

São **16 bytes por parâmetro**, antes de ativações, buffers temporários, áreas de trabalho de comunicação, fragmentação do alocador ou preparação de checkpoints. Um modelo de 7B requer, portanto,

$$
7\cdot10^9\cdot16
=112\cdot10^9\ \text{bytes}
=112\ \text{GB}
\approx104.31\ \text{GiB}
$$

por processo de paralelismo de dados totalmente replicado. Adicionar GPUs aumenta a vazão agregada, mas não reduz esse volume replicado.

Um processo distribuído é chamado de **rank**; o exemplo associa um rank a um dispositivo. **ZeRO** significa Zero Redundancy Optimizer; **FSDP**, Fully Sharded Data Parallel, designa implementações que distribuem parâmetros, gradientes e estado do otimizador. Uma receita que armazena gradientes em fp32 precisa de uma contabilidade de bytes diferente da política de 16 bytes usada aqui.

### ZeRO e FSDP: particionar o estado duplicado

Todo processo precisa manter permanentemente uma cópia completa de cada array? Uma operação precisa acessar suas entradas, mas isso não exige que todo o estado de treinamento permaneça replicado em cada dispositivo. O particionamento divide a responsabilidade pelo armazenamento entre processos e fornece as partes necessárias por comunicação quando elas são solicitadas.

ZeRO elimina a duplicação em etapas: primeiro o estado do otimizador, depois os gradientes e então os parâmetros. Em uma divisão idealizada de ZeRO-3 entre 64 ranks, os 112 GB listados tornam-se

$$
\frac{112}{64}=1.75\ \text{GB}\approx1.63\ \text{GiB per rank}.
$$

Esse é um limite inferior para o estado enumerado, não uma promessa sobre o pico de memória do dispositivo. O treinamento real ainda precisa de ativações, janelas de parâmetros reunidos, buffers de comunicação e espaço de trabalho. Ainda assim, a aritmética captura a ideia central: o grupo de paralelismo de dados se torna um recurso de memória, não apenas de vazão.

### Paralelismo tensorial: dividir as matrizes de uma camada

Quando uma camada é grande demais ou sua computação precisa ser distribuída, o paralelismo tensorial particiona projeções por linhas ou colunas e combina resultados parciais com comunicação coletiva. Ele é mais atraente dentro de um nó ou de outro domínio com largura de banda de interconexão muito alta. Em uma rede mais lenta, a latência e o tráfego das operações coletivas podem superar a economia de computação.

### Paralelismo em pipeline: dividir a rede pela profundidade

O paralelismo em pipeline atribui grupos de camadas a estágios. Seu custo característico é o tempo ocioso enquanto o pipeline é preenchido e esvaziado. Para estágios 1F1B equilibrados (uma passagem direta, uma reversa), omitindo o tempo de comunicação, a fração de bolha é

$$
f=\frac{p-1}{m+p-1},
$$

em que $p$ é o número de estágios e $m$ o número de microlotes. Com $p=8$ e $m=32$,

$$
f=\frac{7}{39}=17.9\%.
$$

Aumentar a quantidade de microlotes para 128 fornece

$$
f=\frac{7}{135}=5.2\%.
$$

Mais microlotes amortizam o preenchimento e o esvaziamento do pipeline. Com tamanho de microlote local fixo, eles também aumentam o lote global por passo do otimizador. Em 1F1B, o número de conjuntos de ativações simultaneamente mantidos é limitado pela profundidade do pipeline depois que se atinge o regime estável; ele não precisa crescer linearmente com o número de microlotes. O GPipe, que acumula todas as passagens diretas antes das reversas, tem requisitos diferentes de armazenamento de ativações.

### Paralelismo de especialistas: distribuir capacidade esparsa

MoE acrescenta um problema diferente de particionamento. O conjunto completo de parâmetros é grande, mas apenas um subconjunto de especialistas é ativado para um token. O paralelismo de especialistas distribui especialistas entre dispositivos e encaminha a eles as representações dos tokens. Seu recurso limitante pode ser a comunicação todos-para-todos e o equilíbrio de carga, e não apenas o tamanho das matrizes.

Execuções de fronteira combinam esses eixos: particionamento de dados ou FSDP, paralelismo tensorial, paralelismo em pipeline, paralelismo de contexto para sequências longas e paralelismo de especialistas para MoE. A combinação correta depende da topologia. Um plano de paralelismo eficiente em uma ilha NVSwitch pode ficar limitado pela comunicação quando as mesmas operações coletivas atravessam racks.

![VIZ m9/07 — quatro maneiras de particionar uma execução de treinamento](assets/modern-llms/en/module-09/m9_07_parallelism.svg)
*A sequência de memória e paralelismo: estado AdamW replicado, ZeRO-3/64 ideal, particionamento tensorial, um pipeline com sua bolha 1F1B, distribuição de especialistas e uma configuração combinada em escala de fronteira.*

O treinamento distribuído merece um curso próprio. O próximo nível inclui posicionamento sensível à topologia, paralelismo de contexto, escalonamentos de pipeline bidirecionais, comportamento de NCCL/RCCL, checkpoints assíncronos, recuperação de falhas, corrupção silenciosa de dados e resposta elástica a falhas de nós. A aritmética apresentada basta para ler um passaporte de treinamento e entender por que uma execução combina várias formas de paralelismo; ela não substitui a operação de um cluster de 10.000 GPUs.

## 16. Quatro direções do pré-treinamento contemporâneo

Agora podemos recolocar os mecanismos na linha do tempo de uma execução de treinamento. A seção 5 acompanhou a construção do corpus; a §9 examinou o valor de exposições adicionais. Esta seção pergunta quando a mistura, o comprimento do contexto, o sinal de aprendizado e a política numérica devem mudar à medida que a execução avança. É uma visão coordenada das escolhas já apresentadas.

Uma lista de técnicas isoladas esconde o padrão mais amplo. Sistemas recentes de pré-treinamento vêm mudando quatro partes do problema: a programação dos dados, o caminho para contextos longos, a densidade do sinal de aprendizado e a representação numérica da execução.

### 16.1. Os dados são programados, não apenas amostrados

Uma mistura de treinamento já não é necessariamente fixa do primeiro ao último token. As equipes podem mudar os pesos dos domínios, aumentar a proporção de material submetido a filtros rigorosos perto do fim ou usar um modelo substituto para otimizar a mistura. Currículo e annealing transformam a ordem em um hiperparâmetro.

DoReMi transforma os próprios pesos dos domínios em um problema de otimização. Material sintético semelhante a livros didáticos e documentos da web reescritos procuram melhorar a qualidade de uma fonte bruta limitada, em vez de apenas ampliá-la. Traços de raciocínio e material formal também podem aparecer antes do pós-treinamento, moldando o modelo base para tipos de estrutura posteriormente reforçados por SFT ou RL.

### 16.2. Contexto longo costuma ser uma capacidade adquirida em etapas

Treinar toda a execução base com sequências extremamente longas é caro e pode desperdiçar computação antes que o modelo aprenda sintaxe básica, conhecimento e dependências locais. Um padrão comum é uma fase base com contexto menor seguida de treinamento continuado ou extensão especializada em comprimentos maiores. A Meta descreve Scout como pré-treinado e pós-treinado em 256K antes de generalizar para 10M; um limite final de contexto não significa que todos os exemplos de pré-treinamento usaram esse comprimento. A receita exata depende da arquitetura de atenção e do esquema posicional, mas a motivação econômica permanece: pagar o custo do contexto longo quando o modelo puder se beneficiar dele.

### 16.3. Uma passagem direta pode carregar um alvo mais denso

A previsão de múltiplos tokens adiciona cabeças auxiliares que preveem vários tokens futuros, aumentando a supervisão extraída de cada estado oculto e podendo apoiar a decodificação especulativa posteriormente. A Meta relata a codestilação de Maverick a partir de Behemoth. A destilação também ocorre mais cedo no ciclo de vida: um membro maior da família pode moldar outro menor durante ou próximo do pré-treinamento, em vez de servir apenas como professor no pós-treinamento.

Esses métodos não criam informação do nada. Eles mudam a intensidade e o momento em que a informação disponível restringe o modelo.

### 16.4. O formato numérico passou a fazer parte do algoritmo

FP8 consolidou o treinamento em baixa precisão como escolha comum de sistemas no hardware da geração Hopper. NVFP4 da geração Blackwell reduz ainda mais a precisão e, por isso, exige controle mais rigoroso de escalonamento, calibração, acumulação e valores extremos. Uma execução pública como a do Nemotron 3 Ultra é valiosa não apenas por nomear um formato de quatro bits, mas porque seu relatório documenta tanto a receita quanto os modos de falha numérica encontrados durante a execução.

Um resultado em baixa precisão deve ser lido com três perguntas: quais tensores usam o formato, onde ocorre a acumulação e se o ganho relatado é uma medição de vazão em uma configuração especificada ou apenas um argumento sobre armazenamento ou contagem de operações. A precisão agora faz parte do projeto do otimizador e dos kernels, não é um detalhe de serialização acrescentado depois do treinamento.

![VIZ m9/08 — quatro direções além de um plano simples de leis de escala](assets/modern-llms/en/module-09/m9_08_trends.svg)
*Quatro mudanças coordenadas: dados programados, extensão de contexto em etapas, sinais de aprendizado mais densos e formatos numéricos tratados como parte do algoritmo de treinamento.*

## 17. Passaportes de treinamento: como ler evidências públicas

O anúncio de um modelo informa o que pode ser usado. Um passaporte de treinamento informa o que foi efetivamente aprendido com a execução. Um passaporte útil registra, no mínimo, os parâmetros totais e ativos, a quantidade e a mistura de tokens, a política de otimização, o formato numérico, a programação do contexto, o paralelismo, as intervenções de estabilidade e a situação das evidências.

Os exemplos abaixo não são um ranking. Eles ilustram diferentes graus de transparência e diferentes respostas às três perguntas que abriram o módulo.

### Kimi K2: estabilidade do otimizador na escala de trilhões de parâmetros

O Kimi K2 tem 1T de parâmetros totais e 32B de parâmetros ativos. Seu relatório técnico descreve uma execução de pré-treinamento com 15,5T de tokens e MuonClip e relata ausência de picos de perda. A evidência importa porque relaciona um otimizador orientado a matrizes e um mecanismo explícito de controle dos logits de atenção a uma execução documentada de grande porte.

A afirmação deve permanecer restrita a essa execução. Ela não estabelece que MuonClip garanta estabilidade para toda arquitetura, mistura de dados ou infraestrutura de hardware.

### Nemotron 3 Ultra: baixa precisão com registro de falhas

O Nemotron 3 Ultra informa 550B de parâmetros totais, 55B ativos e 20T de tokens de texto. Sua escolha de sistemas característica é o pré-treinamento em NVFP4. O relatório também discute incidentes numéricos e os controles usados para recuperar a execução ou evitá-los.

O relatório descreve escalonamento bidimensional por blocos, arredondamento estocástico, transformadas aleatórias de Hadamard e operações sensíveis mantidas em precisão mais alta. Ramificações em BF16 nos marcos de 5T, 10T e 16T de tokens apresentaram diferença relativa média de perda de treinamento inferior a 0,4%. Por volta de 8T, reduzir a acumulação local do gradiente de saída de FP32 para BF16 causou instabilidade; voltar a um estado anterior e restaurar FP32 estabilizou a execução. A segunda divergência, perto de 16T, não foi resolvida pela mudança de tudo para BF16; sua causa permaneceu indeterminada, e antecipar o decaimento da taxa de aprendizado mitigou o problema.

Esse registro de falhas é cientificamente útil. Uma curva final de perda bem acabada, sozinha, não informa ao engenheiro quais tensores eram sensíveis, como o escalonamento foi administrado ou em que pontos o treinamento de quatro bits diferiu de uma receita em FP8.

### DeepSeek V4: uma infraestrutura, várias inovações interligadas

O primeiro relatório técnico do DeepSeek V4 descreve o modelo Pro com 1,6T de parâmetros totais e 49B ativos e um modelo Flash menor com 284B totais e 13B ativos. A família combina atenção híbrida, conexões residuais mHC, Muon e mais de 32T de tokens de treinamento. mHC (Manifold-Constrained Hyper-Connections) estende um fluxo residual em canais que interagem e impõe restrições às matrizes que os misturam. A estrutura do politopo de Birkhoff restringe a mistura a uma forma duplamente estocástica, ajudando a controlar a amplificação do sinal; um componente estável em uma arquitetura não estabelece sua transferência para todas as outras famílias. O módulo 6 apresenta os fundamentos dos caminhos residuais.

A lição aqui é o acoplamento: geometria da atenção, transporte residual, comportamento do otimizador e escala dos dados fazem parte de um mesmo sistema, em vez de serem escolhas independentes.

A primeira versão do relatório é datada de 26 de abril de 2026. O NIST CAISI publicou uma avaliação do DeepSeek V4 Pro em 1º de maio de 2026. As duas fontes respondem a perguntas diferentes: o relatório técnico documenta a arquitetura e a execução dos desenvolvedores; a avaliação externa estuda o comportamento do modelo segundo seu próprio protocolo.

### Kimi K3: escala, contexto longo e um MoE mais estruturado

O Kimi K3 foi lançado com relatório técnico e pesos completos em 27 de julho de 2026. O modelo tem 2,8T de parâmetros totais e 104B ativos, aceita contexto de 1M de tokens e usa componentes arquiteturais que incluem Kimi Delta Attention, Attention Residuals e um projeto Stable LatentMoE com 16 especialistas ativos entre 896. O relatório também descreve Muon por cabeça e uma melhora na eficiência de escala em relação ao K2, segundo os desenvolvedores.

O ganho relatado é de cerca de 2,5× na comparação de escala dos desenvolvedores com o K2. O K3 também separa a otimização do pré-treinamento da quantização no pós-treinamento: o QAT começa durante o SFT com pesos MXFP4 e ativações MXFP8. Quantile Balancing controla a carga dos especialistas. Essas são intervenções diferentes, não consequências de uma única escolha de otimizador.

O ganho de escala é um resultado relatado pelos desenvolvedores do modelo. É uma evidência valiosa sobre seu programa de treinamento, mas não uma lei universal medida de forma independente.

### Qwen3.8-Max: pesos disponíveis para download, evidências incompletas sobre o treinamento

Em 11 de outubro de 2026, tanto a API Max quanto os [pesos de texto Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) estão disponíveis. O checkpoint usa a licença `qwen3.8-max` e informa 2,4T de parâmetros totais, 95B de parâmetros ativos e contexto de 1M de tokens. O produto de API e o modelo de texto disponível para download têm conjuntos de recursos diferentes.

Um cartão de modelo ainda deixa lacunas substanciais em um relato reproduzível do treinamento: a mistura de dados, as políticas de otimizador e precisão, a programação do contexto e o histórico de estabilidade precisam de evidências próprias. Os benchmarks dos desenvolvedores descrevem resultados sem isolar a contribuição de cada escolha de pré-treinamento. Acesso, licença e transparência do treinamento devem ser registrados separadamente.

### Inkling: escala multimodal e política híbrida de otimização

A Thinking Machines Lab informa 975B de parâmetros totais e 41B ativos para o Inkling e 45T de tokens de treinamento multimodal. O relato publicado descreve Muon para matrizes grandes e Adam para as demais classes de parâmetros, com o decaimento de pesos acoplado ao quadrado da taxa de aprendizado.

Esse é um exemplo concreto de política de otimização por classe de parâmetros. “Treinado com Muon” não significa que todo tensor do modelo receba a mesma regra de atualização.

### Llama 4 Behemoth: evidências de infraestrutura de um modelo ainda em desenvolvimento

O anúncio do Llama 4 pela Meta descreveu Behemoth como um modelo em fase de treinamento, e não como um lançamento público concluído. O relato de infraestrutura informa treinamento em FP8 em 32K GPUs a 390 TFLOP/s por GPU e uma mistura superior a 30T de tokens. Ele é, portanto, útil como evidência sobre infraestrutura de treinamento e MetaP, mas não como passaporte de um modelo aberto concluído.

![VIZ m9/09 — passaportes selecionados de execuções de treinamento](assets/modern-llms/en/module-09/m9_09_run_passports.svg)
*Sete casos públicos comparados por escala, dados, otimizador ou método numérico, transparência e situação do lançamento. O objetivo é ler as evidências, não classificar a qualidade dos modelos.*

Um bom hábito de leitura é separar cinco verbos: **medido**, **derivado**, **relatado**, **lançado** e **planejado**. Muitas contradições aparentes desaparecem quando cada frase usa o termo correto.

## 20. Principais conclusões e fontes

![VIZ m9/10 — um mapa compacto das decisões de pré-treinamento](assets/modern-llms/en/module-09/m9_10_cheatsheet.svg)
*O módulo em uma página: lei de escala ajustada, divisão analítica, ponto de equilíbrio que considera a inferência, pipeline e barreira de dados, Muon e QK-Clip, memória do estado de treinamento, paralelismo e passaportes de execuções públicas.*

Um plano de pré-treinamento é uma decisão conjunta sobre **dados**, **escala** e **otimização**.

Com a lei ajustada

$$
L=E+\frac{A}{N^\alpha}+\frac{B}{D^\beta},
\qquad C\approx6ND,
$$

a divisão analítica é

$$
N^*=\left[\frac{\alpha A}{\beta B}
\left(\frac{C}{6}\right)^\beta\right]^{1/(\alpha+\beta)},
\qquad
D^*=\frac{C}{6N^*}.
$$

O ótimo é matematicamente exato para a aproximação escolhida. Sua confiabilidade empírica depende da faixa de ajuste, do regime de dados e do objetivo otimizado.

O planejamento que considera a inferência muda esse objetivo. O cenário didático de 8,03B/15T tem perda ajustada 0,025804 acima do ótimo com o mesmo orçamento, mas custo de decodificação densa muito menor. Na comparação com um modelo de 70B sob perda ajustada igual, o ponto de equilíbrio da computação total ocorre em $2.12368\cdot10^{12}$ tokens gerados.

A quantidade de tokens, sozinha, não descreve um corpus. Extração, identificação de idioma, limpeza heurística, remoção de quase duplicatas, avaliação de qualidade baseada em modelos, filtragem de dados pessoais e conforme políticas, mistura de domínios e programação determinam o significado de $D$. À medida que dados independentes de alta qualidade se tornam mais difíceis de adquirir, procedência e valor marginal importam mais que mais uma manchete sobre trilhões de tokens indiferenciados.

Muon trata grandes atualizações como matrizes e remodela seu espectro singular por uma curta sequência de Newton–Schulz. QK-Clip complementa essa geometria corrigindo, nos parâmetros, as fontes de logits de atenção excessivos. Ambos os mecanismos só são úteis quando descritos com suas grandezas monitoradas, escopo de parâmetros e limites de falha.

A contabilidade de memória restringe toda escolha de otimizador. Na convenção do módulo, o estado do AdamW em precisão mista ocupa 16 bytes por parâmetro. Um modelo de 7B, portanto, carrega 112 GB = 104,31 GiB de estado totalmente replicado; ZeRO-3/64 ideal reduz o volume enumerado a 1,75 GB = 1,63 GiB por rank. Paralelismo tensorial, em pipeline, de contexto e de especialistas resolve diferentes problemas de posicionamento e comunicação.

Sistemas públicos de treinamento devem ser interpretados por meio de passaportes, e não de slogans. Kimi K2 documenta MuonClip e uma execução com 15,5T de tokens; Nemotron 3 Ultra documenta treinamento em NVFP4 e seus controles numéricos; DeepSeek V4 combina Muon, mHC, atenção híbrida e mais de 32T de tokens; Kimi K3 foi lançado com pesos completos, 2,8T de parâmetros totais e 104B ativos; Inkling relata uma política híbrida Muon/Adam para 45T de tokens multimodais. Qwen3.8-Max ilustra os eixos separados de acesso por API, pesos de texto publicados e divulgação incompleta do pré-treinamento.

### Fontes primárias

- Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361)
- Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556)
- Sardana et al., [inference-aware scaling](https://arxiv.org/abs/2401.00448)
- [FineWeb and FineWeb-Edu](https://arxiv.org/abs/2406.17557)
- [FineWeb2](https://arxiv.org/abs/2506.20920)
- [DCLM](https://arxiv.org/abs/2406.11794)
- [Nemotron-CC](https://arxiv.org/abs/2412.02595)
- [DoReMi](https://arxiv.org/abs/2305.10429)
- [Muon reference implementation](https://github.com/KellerJordan/Muon)
- [Kimi K2 technical report](https://arxiv.org/abs/2507.20534)
- [µP](https://arxiv.org/abs/2203.03466)
- [ZeRO](https://arxiv.org/abs/1910.02054)
- [mHC](https://arxiv.org/abs/2512.24880)
- [DeepSeek V4 technical report](https://arxiv.org/abs/2606.19348)
- [Kimi K3 technical report](https://arxiv.org/abs/2607.24653), [official technical blog](https://www.kimi.com/blog/kimi-k3), and [full weights](https://huggingface.co/moonshotai/Kimi-K3)
- [Qwen3.8-Max official announcement](https://qwen.ai/blog?id=qwen3.8)
- [Hugging Face July 2026 incident timeline](https://huggingface.co/blog/agent-intrusion-technical-timeline)
- [Nemotron 3 Ultra technical report](https://research.nvidia.com/labs/nemotron/files/NVIDIA-Nemotron-3-Ultra-Technical-Report.pdf)
- [Inkling official description](https://thinkingmachines.ai/news/introducing-inkling/)
- [Llama 4, MetaP, and FP8 infrastructure](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)
- [NIST CAISI evaluation of DeepSeek V4 Pro](https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro)


**A seguir.** O módulo 10 passa do custo de criar um modelo ao custo de disponibilizá-lo. Estado KV, largura de banda de memória, processamento em lotes e posicionamento do cache mostrarão por que dois modelos com quantidades semelhantes de parâmetros podem se comportar de maneiras muito diferentes em uma carga real de inferência.

---

*Fontes e acesso verificados em 11 de outubro de 2026. Os resultados das execuções mantêm o status de informações relatadas pelos desenvolvedores; os cálculos a partir do ajuste histórico são ilustrativos, não previsões de qualidade para modelos atuais.*
