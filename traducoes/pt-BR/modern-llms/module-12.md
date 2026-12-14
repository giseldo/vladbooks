# Módulo 12. Modelos de linguagem por difusão

*LLMs modernos · Aula do módulo 12 · edição de 11 de outubro de 2026*

> **O que muda neste módulo.** No módulo 11, a decodificação especulativa acelerou a amostragem preservando a distribuição de um modelo autorregressivo dado. Agora mudamos o próprio problema de modelagem. A rede ainda pode ser reconhecivelmente semelhante a um Transformer, mas seu objetivo de treinamento e **protocolo de geração** precisam permitir a reconstrução a partir de uma sequência parcialmente oculta. Isso não é simplesmente outro modo de execução para um checkpoint AR inalterado.
>
> Um amostrador autorregressivo (**AR**) estende um prefixo confirmado. Nosso principal exemplo de modelo de linguagem grande por difusão (**dLLM**) começa com máscaras e prevê várias posições ausentes de uma vez. Sua sequência de trabalho é uma **tela** (*canvas*); recuperar os tokens ocultos é **desruído**. Relacionaremos o processo de corrupção ao objetivo de aprendizado, examinaremos como um amostrador transforma previsões em texto e perguntaremos por que menos chamadas sequenciais podem exigir mais computação total. Um cenário genérico de roofline para 8B fornecerá um ponto de comparação para o passaporte real do DiffusionGemma — não substituirá suas medições.
>
> **Pré-requisitos.** Usaremos a geração autorregressiva do módulo 3, o pré-treinamento do módulo 9, o modelo de custo de atendimento do módulo 10 e a decodificação especulativa do módulo 11. Juntos, permitem uma comparação justa entre protocolos de geração. A discussão de modelos esparsos também usa MoE do módulo 7.

**Primeira leitura:** leia as seções 1 e 4–9 sobre o mecanismo, a seção 10 para um cálculo de custo e a seção 14 sobre geração em blocos. Na seção 7, concentre-se no que a perda mede e no exemplo resolvido; retorne depois à fórmula da esperança. Use as [perguntas de autoavaliação (seção 18)](/courses/modern-llms/module-12/tests/) para conferir seu entendimento.

**Segunda leitura:** trabalhe o objetivo na seção 7, o processamento em lotes na seção 11 e a implementação na seção 12 antes de fazer o [notebook (seção 13)](/courses/modern-llms/module-12/notebooks/) e resolver os [exercícios (seção 19)](/courses/modern-llms/module-12/exercises/). **Leitura de referência:** as seções 2–3 explicam a origem das ideias; as seções 15–17 são um guia datado de sistemas lançados.

**Sumário**

1. [A unidade sequencial de trabalho](#1-a-unidade-sequencial-de-trabalho)
2. [Como o campo chegou até aqui](#2-como-o-campo-chegou-ate-aqui)
3. [Três precursores intelectuais](#3-tres-precursores-intelectuais)
4. [Um mapa de dois eixos](#4-um-mapa-de-dois-eixos)
5. [O processo direto com máscara absorvente](#5-o-processo-direto-com-mascara-absorvente)
6. [Exemplo resolvido A: uma programação de máscaras](#6-exemplo-resolvido-a-uma-programacao-de-mascaras)
7. [Objetivo de treinamento e verossimilhança](#7-objetivo-de-treinamento-e-verossimilhanca)
8. [Treinamento em qualquer ordem e seus limites](#8-treinamento-em-qualquer-ordem-e-seus-limites)
9. [Amostragem e exemplo resolvido B](#9-amostragem-e-exemplo-resolvido-b)
10. [Um cálculo genérico de roofline](#10-um-calculo-generico-de-roofline)
11. [Passos, lotes e precisão dos pesos](#11-passos-lotes-e-precisao-dos-pesos)
12. [Código (nível 1)](#12-codigo-nivel-1)
13. [O que o notebook verifica](/courses/modern-llms/module-12/notebooks/)
14. [Difusão em blocos, comprimento e cache](#14-difusao-em-blocos-comprimento-e-cache)
15. [Como ler o passaporte do DiffusionGemma](#15-como-ler-o-passaporte-do-diffusiongemma)
16. [O panorama dos dLLMs em 11 de outubro de 2026](#16-o-panorama-dos-dllms-em-11-de-outubro-de-2026)
17. [Sistemas de difusão multimodal](#17-sistemas-de-difusao-multimodal)
18. [Perguntas de autoavaliação](/courses/modern-llms/module-12/tests/)
19. [Exercícios](/courses/modern-llms/module-12/exercises/)
20. [Conclusões e fontes](#20-conclusoes-e-fontes)

---

## 1. A unidade sequencial de trabalho

O gargalo na decodificação autorregressiva com lote unitário muitas vezes não é falta de operações aritméticas. O problema é que um conjunto muito grande de pesos é movimentado para produzir um único token incremental. O modelo então espera esse token antes de iniciar o próximo passo de decode.

Considere um cenário deliberadamente simplificado: um modelo denso de 8 bilhões de parâmetros, 16 GB de pesos bf16, largura de banda de memória de 3,35 TB/s e pico aritmético de 990 TFLOP/s. Um limite inferior de fluxo dos pesos para um passo de decode é

$$
 t_{\mathrm{mem}}
 =\frac{16\cdot10^9}{3.35\cdot10^{12}}
 \approx4.776\\ \mathrm{ms}.
$$

A aritmética matricial ideal correspondente, de $2P$, levaria apenas

$$
 t_{\mathrm{compute}}
 =\frac{16\cdot10^9}{990\cdot10^{12}}
 \approx16.16\\ \mu\mathrm{s}.
$$

A razão $t_{\mathrm{compute}}/t_{\mathrm{mem}}$, 0,338%, não é uma medida de utilização da GPU. É a fração desse limite inferior simplificado do passo ocupada pela aritmética ideal. Sob essas premissas, o limite com lote unitário é 209,375 tokens/s.

Um amostrador de difusão muda a granularidade. Uma chamada à rede calcula as pontuações de uma tela inteira com $N$ posições. O preço são $S$ chamadas de desruído, em vez de uma chamada causal por token. A aritmética aproximada passa a ser

$$
2PNS.
$$

Para $N=1024$, uma passagem ideal custa 16,549 ms de computação e já não é limitada pelo fluxo de pesos de 4,776 ms. Com $S=64$, o limite aritmético é 966,8 tokens/s — 4,62 vezes o limite AR com lote unitário, apesar de cerca de 64 vezes mais FLOPs.

Esse aparente paradoxo é a proposta central de engenharia da decodificação por difusão: **fazer mais trabalho total, mas atravessar menos barreiras sequenciais**. É uma proposta, não um resultado garantido. Atenção bidirecional sobre a tela, tráfego de ativações, união de especialistas em MoE, qualidade dos kernels, sobrecarga do ambiente de execução e quantidade de passos de desruído úteis determinam se a troca compensa.

Há também uma razão comportamental para usar uma tela: posições ausentes podem ser previstas a partir do contexto disponível dos dois lados. Alguns amostradores vão além e reabrem uma escolha fraca depois que seus vizinhos se tornam mais informativos. A revisão é uma opção oferecida pela política de amostragem, não uma ação necessária em toda passagem de difusão; um amostrador monotônico que revela tokens mantém aqueles que já mostrou. Da mesma forma, a decodificação AR ancestral padrão deixa inalterado o prefixo confirmado. Sistemas AR podem acrescentar um verificador, uma segunda passagem de edição, preenchimento no meio (**FIM**) ou um ciclo de agente; um sistema de difusão pode incorporar a revisão diretamente ao processo de reconstrução.

## 2. Como o campo chegou até aqui

![VIZ m12/01 — a linha do tempo dos modelos de linguagem por difusão](assets/modern-llms/en/module-12/m12_01_timeline.svg)
*O percurso vai de kernels de transição discretos a modelos de verossimilhança mascarada, difusão em blocos, sistemas de pesos abertos e APIs comerciais. Cada marco aborda um obstáculo distinto, sem substituir todos os métodos anteriores.*

O primeiro problema era matemático: o que significa “adicionar ruído” quando o objeto é um ID de token? **D3PM — modelos probabilísticos de difusão discreta para desruído** (2021) respondeu com matrizes de transição sobre estados discretos. Uma opção era um estado absorvente: um token pode virar `[MASK]` e permanecer mascarado no processo direto.

**Diffusion-LM** (2022) explorou uma alternativa contínua. Corrompia embeddings de tokens com ruído gaussiano e, depois, arredondava a representação resultante de volta ao vocabulário. Esse caminho oferecia controlabilidade, mas a fronteira entre contínuo e discreto trazia sua própria dificuldade.

Em 2024, objetivos discretos se tornaram muito mais competitivos. **SEDD — difusão discreta com entropia de escore** desenvolveu um objetivo de escore discreto adequado. **MDLM — modelos de linguagem por difusão mascarada** mostrou que uma construção com máscara absorvente admite uma perda simples orientada à verossimilhança e amostradores eficientes, inclusive geração semiautorregressiva de comprimento variável.

A questão seguinte foi a escala. **LLaDA 8B** foi treinado do zero em 2,3T tokens. **BD3-LM** introduziu difusão em blocos, permitindo que blocos concluídos formem um prefixo causal enquanto o bloco ativo é desruído bidirecionalmente. **LLaDA-MoE**, Dream, Seed Diffusion, Mercury e Gemini Diffusion exploraram modelos esparsos, conversão de checkpoints AR e ambientes de execução especializados.

A onda de 2025–2026 ampliou os dois caminhos. **LLaDA2.0** converteu checkpoints AR-MoE de 16B e 100B por meio de uma programação Warmup–Stable–Decay (**WSD**). **LLaDA2.1** acrescentou correção token a token para substituir valores já revelados. **iLLaDA** voltou ao treinamento do zero na escala de 8B, usando 12T de tokens de pré-treinamento, atenção totalmente bidirecional e geração de comprimento variável.

Lançamentos de produtos seguiram uma linha de evidência separada. Mercury 2, Gemini Diffusion, Seed Diffusion e DiffusionGemma relataram taxas de geração muito altas, mas em aceleradores, cargas de trabalho, formatos de precisão e limites de latência diferentes. Seus números só são úteis se essas condições forem mantidas junto deles.

O resultado não é um único dLLM canônico. Agora temos modelos mascarados de tela completa, modelos autorregressivos em blocos, amostradores que editam tokens, métodos flexíveis de comprimento baseados em inserção e sistemas proprietários cujos objetivos exatos não são públicos.

## 3. Três precursores intelectuais

A modelagem de linguagem por difusão herda três ideias distintas.

A primeira é a difusão contínua: definir um caminho conhecido de corrupção e aprender sua inversão. Tokens impedem uma cópia literal do ruído gaussiano de pixels, razão pela qual kernels de transição discretos são importantes.

A segunda é a modelagem de linguagem mascarada (**MLM**). A previsão bidirecional a partir de texto parcialmente observado já existe em codificadores como BERT. A difusão acrescenta uma variável temporal, uma família de níveis de corrupção e uma trajetória generativa que liga uma amostra muito corrompida a uma amostra limpa.

A terceira é a fatoração de ordem variável. Um modelo causal se compromete com

$$
p(x)=\prod_{i=1}^{N}p(x_i\mid x_{<i}).
$$

Um objetivo mascarado expõe o modelo a muitos subconjuntos observados e ocultos. Alguns objetivos podem ser interpretados como a média de fatorações autorregressivas sobre ordens de tokens. Essa interpretação pertence ao objetivo de treinamento; ela não torna todo dLLM computacionalmente idêntico a um conjunto de todos os modelos AR possíveis.

![VIZ m12/02 — um mapa de paradigmas](assets/modern-llms/en/module-12/m12_02_axes.svg)
*Dois eixos de projeto independentes: condicionamento causal ou bidirecional e token, bloco ou tela como unidade de progresso sequencial.*

## 4. Um mapa de dois eixos

É útil fazer duas perguntas separadamente:

1. Quais posições podem condicionar umas às outras em uma chamada à rede?
2. Quanto da saída se estabiliza antes da chamada seguinte?

| Regime | Estado estável antes de uma chamada | Posições atualizadas por chamada | Implicação para o cache |
|---|---|---|---|
| AR | prefixo causal | um token novo | cache KV exato do prefixo |
| difusão mascarada completa | condição fixa e tela mutável | muitas posições da tela | a tela mutável é recalculada |
| difusão em blocos | blocos concluídos | um bloco atual | prefixo concluído pode ser armazenado em cache |
| edição de tokens | rascunho parcialmente estável | substituições selecionadas | depende das regiões que continuam estáveis |
| difusão mascarada flexível | rascunho atual de comprimento variável | desmascaramento e/ou inserção | depende do método |

Uma chamada pode refinar posições no bloco atual sem concluí-lo. Podem ser necessárias várias chamadas até que seus tokens se estabilizem. O mapa evita dois erros comuns. Um modelo de difusão não está necessariamente limitado a um comprimento final fixo. Por outro lado, a difusão em blocos não se torna AR comum só porque os blocos seguem uma ordem causal: o bloco ativo ainda é modelado por refinamento bidirecional em qualquer ordem.

## 5. O processo direto com máscara absorvente

O formalismo principal deste módulo é a **difusão mascarada absorvente**. Trata-se de um kernel discreto específico, não de uma definição de todos os modelos de linguagem por difusão. D3PM também permite substituições aleatórias e matrizes de transição mais gerais.

A construção começa com um texto conhecido, não com uma resposta que estamos tentando gerar. Ocultamos alguns tokens e mantemos seus valores originais como alvos de treinamento. Especificamos a regra de corrupção; a rede precisa aprender a recuperar o conteúdo que ela remove.

Seja $x_0=(x_0^1,\ldots,x_0^N)$ uma sequência limpa. Em uma programação linear, cada posição elegível é mantida com probabilidade $1-t$ e substituída por um estado especial de máscara $m$ com probabilidade $t$:

$$
q(x_t^i\mid x_0^i)
=
(1-t)\delta_{x_0^i}(x_t^i)
+t\delta_m(x_t^i),
\qquad t\in[0,1].
$$

O símbolo $\delta_a(z)$ vale 1 quando $z=a$ e 0 caso contrário. Essa equação especifica uma marginal em um único instante: descreve a aparência de uma posição corrompida no nível de ruído escolhido. Conectar várias observações desse tipo em um histórico é uma questão separada.

Uma trajetória amostral monotônica pode ser construída sorteando um limiar $u_i\sim U(0,1)$ por posição e mascarando-a sempre que $t\ge u_i$. Sortear novas variáveis de Bernoulli em cada instante produz as marginais corretas, mas não percorre uma única trajetória absorvente. Para o treinamento, essa distinção é útil, não problemática: podemos sortear diretamente um exemplo corrompido em um instante escolhido, sem simular cada estado anterior.

“Absorvente” descreve a cadeia direta: depois de entrar no estado de máscara, a posição não retorna espontaneamente ao conteúdo. O modelo reverso aprendido prevê tokens limpos a partir da sequência parcialmente observada.

Na geração condicional, um prompt pode ser marcado como inelegível para corrupção. Apenas a região de resposta segue o processo de mascaramento. Essa separação é importante em sistemas como DiffusionGemma, nos quais o prompt é codificado e armazenado em cache enquanto a tela de geração é recalculada repetidamente.

![VIZ m12/03 — o processo direto](assets/modern-llms/en/module-12/m12_03_forward.svg)
*O mascaramento absorvente é o kernel de referência do capítulo. Outros modelos de difusão discreta podem usar ruído de substituição ou uma matriz de transição geral.*

## 6. Exemplo resolvido A: uma programação de máscaras

Por um momento, olhe adiante, da corrupção para a geração. O processo direto oculta conteúdo conhecido; um amostrador precisa preencher posições cujos valores ainda não são conhecidos. Podemos especificar a velocidade com que ele deve revelá-las antes de decidir quais tokens escolher. Para oito posições e quatro chamadas do modelo, use as contagens-alvo

$$
[8,6,4,2,0].
$$

Uma programação explícita é

$$
m_s=\left\lceil N\frac{S-s}{S}\right\rceil,
\qquad s=0,\ldots,S.
$$

Exatamente duas posições se estabilizam após cada chamada. Quando $S>N$, podem surgir contagens repetidas; uma chamada ao modelo pode então realizar trabalho sem revelar um token novo.

Aqui, $s$ é um índice discreto de iteração, enquanto $t$ no processo direto é um tempo contínuo de corrupção. A programação determinística de contagens não é a inversão literal de cada trajetória aleatória de mascaramento. Ela informa ao amostrador quanto revelar, não o que colocar nas posições reveladas. Essa segunda questão nos leva de volta ao treinamento.

## 7. Objetivo de treinamento e verossimilhança

Considere o que acontece com um exemplo de treinamento. O texto limpo está disponível. Escolhemos um nível de corrupção, sorteamos um conjunto de posições mascaradas e fornecemos à rede a sequência danificada. As previsões nessas posições são comparadas com os tokens originais. Diferentemente da geração, esse procedimento não precisa descobrir a resposta correta por meio de uma sequência completa de tentativas: os alvos foram salvos antes da corrupção.

Uma única fatia temporal amostrada basta para fornecer esse sinal de aprendizado. O objetivo abaixo não exige executar uma trajetória completa de desruído para cada exemplo. Resta saber como ponderar os erros de previsão entre níveis de corrupção para que essas tarefas locais de reconstrução correspondam a um modelo probabilístico do texto inteiro.

### Por que a verossimilhança leva a um limite variacional

Para um modelo autorregressivo, avaliar uma sequência conhecida segue um único caminho familiar: ler um prefixo, calcular a pontuação do próximo token observado e continuar. Um modelo de difusão pode produzir o mesmo texto final por diferentes estados intermediários e diferentes tempos de revelação. A probabilidade do texto inclui **todos** esses caminhos, não apenas uma reconstrução plausível.

Para esta parte do argumento, escolha uma grade finita de tempos e denote por $z$ toda a trajetória intermediária. O modelo reverso atribui uma probabilidade conjunta $p_\theta(x_0,z)$ de percorrer esse caminho e terminar no texto observado. Obter $p_\theta(x_0)$ exige somar sobre as trajetórias ocultas. Mesmo que cada transição seja simples, essa soma pode ser proibitivamente grande.

Temos uma maneira barata de obter trajetórias: aplicar ao texto conhecido o processo de mascaramento prescrito. Isso fornece uma distribuição $q(z\mid x_0)$. Podemos estimar médias sob ela em vez de enumerar cada caminho. Mas a probabilidade logarítmica média dos caminhos amostrados não é automaticamente a log-probabilidade do texto: tomar o logaritmo depois da soma é diferente de calcular a média dos logaritmos.

O **limite inferior da evidência (ELBO)** torna precisa essa relação:

$$
\operatorname{ELBO}(x_0)
=\mathbb E_{q(z\mid x_0)}
\left[\log\frac{p_\theta(x_0,z)}{q(z\mid x_0)}\right]
\le \log p_\theta(x_0).
$$

O denominador leva em conta a distribuição usada para escolher os caminhos. A desigualdade decorre da concavidade do logaritmo. Ela nos fornece um objetivo estimável ligado à probabilidade do texto inteiro sem exigir uma soma direta sobre todas as maneiras de gerá-lo.

A diferença também tem uma interpretação exata, sob as condições usuais de suporte:

$$
\log p_\theta(x_0)-\operatorname{ELBO}(x_0)
=D_{\mathrm{KL}}\\!\left(q(z\mid x_0)\\,\\|\\,p_\theta(z\mid x_0)\right)
\ge 0.
$$

As duas distribuições à direita dizem respeito a **caminhos condicionados a um texto final já observado**. Uma vem do nosso processo de corrupção; a outra é induzida pelo modelo generativo aprendido. Elas não precisam coincidir. Por isso, o objetivo é um limite, em vez de ser automaticamente a log-verossimilhança exata. Negá-lo fornece o **NELBO**, um limite superior para a log-verossimilhança negativa que minimizamos.

A expressão ainda parece exigir raciocínio sobre trajetórias inteiras. A estrutura de Markov a torna local: a probabilidade de um caminho se fatora entre transições, e o logaritmo transforma o produto em soma. Reorganizar o NELBO produz comparações entre as transições reversas conhecidas do processo de corrupção e as transições do modelo. Durante o treinamento, as transições conhecidas podem usar o texto original; na geração, essa informação indisponível precisa ser fornecida pela rede. Podemos agora examinar uma dessas comparações para uma máscara absorvente.

### De onde vem a probabilidade de revelação

Retorne à construção por limiares da seção 5. Cada posição tem um instante aleatório em que se torna mascarada. Suponha que a posição $i$ esteja mascarada no instante $t$. Seu limiar precisa estar entre zero e o instante atual; condicionado a esse evento, ele é uniforme nesse intervalo.

Considere um passo para trás de comprimento $\Delta t$, com $0<\Delta t<t$. A posição estava visível no instante anterior somente se o evento de mascaramento ocorreu **durante o intervalo final**. Esse intervalo tem o comprimento do nosso passo, enquanto a faixa completa de limiares possíveis tem o comprimento do tempo atual. Portanto,

$$
\Pr\\!\left(t-\Delta t<u_i\le t\mid u_i\le t\right)
=\frac{\Delta t}{t}.
$$

Isso não é confiança da rede nem a probabilidade de adivinhar o token correto. É a probabilidade de que inverter o **processo de corrupção especificado** exija revelar a posição neste passo. A programação a fornece. O conteúdo que deve substituir a máscara continua desconhecido.

O treinamento fornece a resposta ausente: o token original. Assim, a transição reversa conhecida, condicionada ao texto limpo, tem apenas dois resultados possíveis: manter a máscara ou restaurar esse token. A transição aprendida usa a mesma probabilidade de revelação, mas distribui a massa revelada entre tokens possíveis segundo a previsão da rede a partir da tela atual. Se a posição já estiver visível, as duas transições simplesmente a copiam.

Isso separa duas tarefas: **a programação controla se ocorre uma revelação; a rede prevê o conteúdo quando ela ocorre**. Portanto, a rede pode aprender uma distribuição de tokens limpos em vez de uma matriz de transição irrestrita entre cada par de estados do vocabulário.

### Por que a perda de transição se torna entropia cruzada

Fixe a tela atual e uma posição mascarada. Chamemos de $Q_i$ sua distribuição reversa conhecida e de $P_i$ sua distribuição reversa aprendida. Ambas mantêm a máscara com probabilidade $1-\Delta t/t$ e atribuem massa $\Delta t/t$ à revelação. A transição conhecida coloca toda a massa revelada no token correto; o modelo a distribui pelo vocabulário.

A divergência KL compara probabilidades dos **mesmos resultados**. As probabilidades de manter a máscara coincidem, então esse resultado contribui zero. Para o token correto, a probabilidade da transição do modelo contém um fator adicional: a probabilidade que a rede atribui a esse token. Outros tokens de conteúdo têm massa zero na transição conhecida e não acrescentam termos à soma KL. Assim,

$$
\begin{aligned}
D_{\mathrm{KL}}(Q_i\\|P_i)
&=\frac{\Delta t}{t}
\log\frac{\Delta t/t}
{(\Delta t/t)\\,p_\theta(x_0^i\mid x_t,t)}\\\\
&=\frac{\Delta t}{t}
\bigl[-\log p_\theta(x_0^i\mid x_t,t)\bigr].
\end{aligned}
$$

A probabilidade comum de revelação se cancela dentro do logaritmo, mas permanece fora dele. Tanto a **perda comum de previsão do token** quanto sua **ponderação dependente do tempo** surgem da mesma comparação. Não são escolhas desconexas acrescentadas à receita de treinamento.

Uma posição já visível tem transições determinísticas idênticas e contribui zero. A cópia é imposta pela construção da transição; isso não significa que uma rede ainda não treinada já preveja o token visível com probabilidade um. Sob a transição escolhida, fatorada por posição, os termos KL locais se somam. Isso não pressupõe que os tokens da linguagem sejam independentes: cada previsão da rede usa a tela disponível. A restrição diz respeito a uma transição, e a seção 9 examinará o que ocorre quando várias posições são reveladas juntas.

Agora some sobre os intervalos de tempo. Cada termo contém a largura do intervalo. À medida que a grade fica mais fina, a soma se aproxima de uma integral, deixando o inverso do tempo como coeficiente por unidade de tempo. Outra programação de corrupção altera esse coeficiente; sua forma simples aqui vem da probabilidade linear de mascaramento.

O limite variacional completo também tem termos de extremidade. Nesta construção idealizada, o processo direto termina com todas as posições mascaradas, e a geração começa dessa mesma sequência totalmente mascarada. Na extremidade limpa, os valores observados são copiados. Sob essas premissas, a distribuição inicial e a cópia final não acrescentam penalidade aprendida separada. Outras condições de extremidade, ou um preditor de tokens limpos autorizado a emitir a máscara, exigem reconsiderar essa simplificação. Essas são as condições de parametrização usadas na [derivação MDLM, seções 3.2–3.5 e apêndice B](https://arxiv.org/html/2406.07524v2#S3).

### Estimar o objetivo com uma única fatia de treinamento

Para um processo linear de máscara absorvente, uma parametrização de tokens limpos que copia os tokens observados e exclui a máscara das previsões limpas passa a ter uma interpretação concreta por meio dessas transições locais. Uma única fatia amostrada contribui com:

$$
L_t=\frac1t\sum_{i\in M_t}-\log p_\theta(x_0^i\mid x_t,t).
$$

Aqui, $M_t$ denota as posições mascaradas e logaritmos naturais expressam a perda em nats. Há duas fontes de aleatoriedade: o instante selecionado e as posições específicas corrompidas nesse instante. Portanto, uma perda observada em um exemplo danificado é uma contribuição para o objetivo, não o objetivo inteiro. Como o intervalo de tempo tem comprimento um, a integração nele equivale a uma esperança sob tempo uniforme: estimar o objetivo não exige percorrer todas as fatias temporais para cada texto. A média sobre tempo uniforme e o processo de corrupção fornece

$$
\mathcal L(x_0)=\mathbb E_{t\sim U(0,1)}\mathbb E_{q(x_t\mid x_0)}L_t,
\qquad -\log p_\theta(x_0)\le\mathcal L(x_0).
$$

O limite se aplica a esse objetivo completo, não a cada fatia amostrada individualmente. Uma máscara específica pode tornar uma reconstrução excepcionalmente fácil ou difícil; a afirmação sobre verossimilhança diz respeito à média prescrita.

Com probabilidade de retenção $\alpha(t)=1-t$, a derivação fornece o inverso do tempo. Para uma programação decrescente suave geral, o mesmo raciocínio produz $-\alpha'(t)/(1-\alpha(t))$: a taxa de desaparecimento da massa visível dividida pela massa já oculta. Na programação linear, o valor é $1/t$.

Há também uma interpretação útil para o treinamento. Uma posição tem menos chance de ser mascarada em um instante de pouco ruído, mas recebe um multiplicador maior quando é mascarada. Isso compensa a raridade dessas contribuições. É consistente com a derivação das transições, mas não a substitui: querer equilibrar frequências não basta, por si só, para estabelecer um limite de verossimilhança. A ponderação tampouco torna as tarefas de reconstrução igualmente difíceis nem exige uma quantidade fixa de máscaras em cada exemplo.

Para um processo contínuo de mascaramento linear, o peso da fatia é $1/t$. Em $t=0.25,0.5,0.75$, os valores são $4$, $2$ e $4/3$. A média é especificada pelo objetivo, mas os pesos maiores em eventos raros podem fazer estimativas individuais variar substancialmente. Isso pode aumentar a variância do estimador e motiva programações ou estratégias alternativas de amostragem temporal no treinamento prático.

### Interpretar o valor retornado pela perda

A redução faz parte do objetivo; não é apenas uma escolha de formatação para a perda exibida. Somamos as contribuições das posições que foram mascaradas. Dividir por um comprimento de sequência fixo muda a escala por uma constante. Dividir, em vez disso, pela quantidade aleatória de máscaras muda o peso relativo dos exemplos e exige uma correção se quisermos manter o mesmo estimador.

Uma amostra de corrupção sem máscaras contribui com zero para a soma. É uma amostra válida do processo prescrito, não um exemplo ausente. Descartá-la ou forçar o mascaramento de uma posição altera a lei de amostragem.

Suponha que quatro tokens-alvo mascarados recebam as probabilidades

$$
[0.9,0.7,0.6,0.8]
$$

em $t=0.5$. Então

$$
L_{0.5}
=
2[-\log0.9-\log0.7-\log0.6-\log0.8]
\approx2.392009269.
$$

![VIZ m12/04 — o objetivo da difusão mascarada](assets/modern-llms/en/module-12/m12_04_loss.svg)
*O contrato da perda: posições mascaradas, ponderação temporal e convenção explícita de redução. A interpretação em termos de verossimilhança depende do processo direto e do estimador.*

O valor $t=0$ tem medida zero em um amostrador contínuo, mas continua sendo um caso-limite de software porque $1/t$ é indefinido.

A linguagem de verossimilhança também exige cuidado. AR fornece a **NLL — log-verossimilhança negativa** computável diretamente, da esquerda para a direita, para uma sequência observada. Na construção de difusão discutida aqui, o **NELBO — limite inferior negativo da evidência** fornece um limite superior para essa quantidade.

O limite diz respeito ao modelo de processo reverso para o qual foi derivado. Substituir esse processo no momento da geração por revelação gulosa baseada em confiança ou outra heurística não preserva automaticamente sua distribuição. O objetivo de treinamento, sua estimativa numérica e um amostrador rápido escolhido estão relacionados, mas não são objetos intercambiáveis.

Ter foco em verossimilhança não significa evitar um limite variacional. Em [MDLM](https://arxiv.org/abs/2406.07524), o **ELBO — limite inferior da evidência** é precisamente o que conecta o objetivo de reconstrução à verossimilhança. Perplexidade derivada do NELBO deve ser entendida como uma grandeza baseada em limite, não automaticamente como perplexidade exata do modelo. Uma comparação justa registra o que está sendo estimado, como a média é calculada, a discretização temporal e a quantidade de amostras de Monte Carlo.

## 8. Treinamento em qualquer ordem e seus limites

A corrupção aleatória transforma um documento em muitas tarefas de previsão condicional. Em uma amostra, o nome de uma pessoa pode estar visível enquanto a relação permanece oculta; em outra, pode ocorrer o inverso. Isso oferece um sinal de treinamento mais simétrico que uma única ordem da esquerda para a direita.

Para um objetivo de ordem uniforme, a difusão mascarada pode ser relacionada a fatorações autorregressivas calculadas em média sobre permutações. O estudo Any-Order GPT também conclui que muitas ordens são menos informativas que a estrutura natural da esquerda para a direita. O resultado é um compromisso de projeto, não uma contradição: diversidade de ordens é útil, mas a linguagem ainda tem regularidades sequenciais assimétricas.

A mesma ressalva vale para a **maldição da inversão**. Considere o fato fictício “Anna Vetrova escreveu *O Porto Silencioso*”. Um modelo pode completar o nome da autora dado o título do livro e ainda falhar ao nomeá-la quando perguntado quem escreveu o livro. Inverter a pergunta não equivale a afirmar que a autoria é uma relação simétrica. LLaDA relatou um resultado marcante com poemas invertidos. Trabalhos posteriores, como DiffER, descobriram que dLLMs ainda podem falhar em relações invertidas por causa de entidades fragmentadas, dados de treinamento assimétricos ou fatos reversos totalmente ausentes. O condicionamento bidirecional remove uma assimetria arquitetural; não inventa evidências ausentes.

Um resultado empírico relacionado aparece no treinamento com dados limitados. Quando um corpus finito é reutilizado por muitas épocas, a difusão mascarada expõe o modelo a tarefas condicionais variadas. *Diffusion Beats Autoregressive in Data-Constrained Settings* relata uma vantagem nos regimes de dados e computação estudados. A afirmação deve permanecer restrita a esses regimes, em vez de se tornar uma declaração universal sobre eficiência de dados.

Treinar com muitos subconjuntos observados e ocultos ainda deixa uma decisão para o momento da geração. Isso não garante que toda ordem de revelação produza o mesmo resultado. A previsão em qualquer ordem oferece uma variedade de tarefas condicionais; o amostrador precisa escolher um percurso específico entre elas.

## 9. Amostragem e exemplo resolvido B

Uma rede de desruído retorna distribuições de tokens para a tela atual. Essa saída, por si só, não especifica quais candidatos escolher, quais posições revelar primeiro nem se uma escolha anterior pode ser revisada. Essas decisões pertencem ao amostrador.

A seção 7 separou duas decisões: a programação fornece a probabilidade de revelação e a rede prevê o conteúdo de uma posição revelada. Agora podemos usar ambas durante a geração. No processo linear absorvente, uma transição reversa padrão do instante $t$ para $\tau<t$ mantém uma posição mascarada com probabilidade $\tau/t$ e a revela com probabilidade $(t-\tau)/t$, usando a distribuição prevista dos tokens limpos. Posições visíveis são copiadas. Isso conecta o kernel direto a uma transição reversa. Políticas implantadas podem alterar a programação ou a escolha de posições para trocar qualidade por velocidade, mas essas alterações devem ser distinguidas da própria transição.

Nosso exemplo didático retorna à programação de contagens fixas de máscaras da seção 6 e usa escolhas gulosas de tokens. Ele torna as operações inspecionáveis, mas não estabelece amostragem exata da distribuição dos dados. Revelação baseada em confiança não tem uma garantia universal de correção de distribuição análoga ao algoritmo especulativo do módulo 11.

A sequência a seguir descreve uma iteração genérica com revisão opcional. O código mínimo da seção 12 usa revelação monotônica; uma variante com remascaramento também executa a primeira operação:

1. opcionalmente, mascarar novamente posições abertas usando pontuações salvas de previsões anteriores;
2. chamar o modelo uma vez nessa tela efetivamente corrompida;
3. escolher candidatos e ordenar as posições mascaradas;
4. revelar posições suficientes para alcançar a próxima contagem de máscaras;
5. salvar o resultado e as pontuações de confiança para a iteração seguinte.

Regras possíveis de ordenação incluem revelação aleatória, probabilidade máxima do candidato, entropia mínima, uma política aprendida, programações específicas por bloco e heurísticas dependentes da tarefa.

Escolher um token e escolher uma posição têm propósitos diferentes. Dentro de uma posição, precisamos de um valor candidato; entre posições, decidimos quais escolhas passarão a compor o contexto da próxima chamada à rede. Duas pontuações comuns respondem essa segunda pergunta de maneiras diferentes.

A confiança do candidato é a probabilidade isolada $p_i(v_i), enquanto a entropia $H(p_i)=-\sum_v p_i(v)\log p_i(v)$ mede a incerteza de toda a distribuição daquela posição. Entropia baixa significa que a probabilidade está concentrada em menos alternativas. As ordenações podem divergir, especialmente quando o candidato é amostrado em vez de escolhido por argmax.

A primeira trajetória congelada usa logits fixos e abre duas posições por passo. Seis dos oito tokens finais coincidem com os alvos, independentemente da ordem em que todos os candidatos gulosos são revelados. Ela testa o escalonamento, não a sensibilidade ao contexto. Um segundo experimento do notebook faz as previsões dependerem de âncoras reveladas anteriormente; nesse caso, a ordem pode alterar a resposta final.

![VIZ m12/05 — uma trajetória de desruído](assets/modern-llms/en/module-12/m12_05_demask_trace.svg)
*Uma chamada por iteração, tokens candidatos para cada posição, ordenação por confiança e uma contagem-alvo exata de máscaras.*

Um exemplo de dois tokens explica por que passagens adicionais podem importar. Suponha que a fonte emita apenas $AA$ ou $BB$, cada um com probabilidade $1/2$. Com as duas posições mascaradas, cada marginal atribui $1/2$ a A e B. Amostrá-las independentemente em uma passagem produz $AA,AB,BA,BB$, cada uma com probabilidade $1/4$; metade das saídas viola a dependência da fonte. Revele um token e recalcule a distribuição condicional do outro, e a dependência poderá ser recuperada. Previsões paralelas podem estar bem calibradas individualmente enquanto seu produto constitui um modelo conjunto ruim.

A chamada adicional é útil porque o condicionamento muda depois que uma escolha é feita. Não é apenas outra tentativa de melhorar marginais já corretas. Por isso, a quantidade de posições reveladas juntas afeta tanto a consistência do resultado quanto a velocidade com que a contagem de máscaras cai.

Um amostrador monotônico mantém os valores revelados. Remascarar acrescenta a opção de reconsiderar uma escolha inicial ruim depois que mais contexto se torna disponível. É uma política de amostragem deliberada, não uma exigência de que cada passagem de difusão edite todo token visível.

A revisão consome chamadas extras ou reduz o progresso líquido sob um orçamento fixo de chamadas. Em uma iteração com remascaramento, as posições selecionadas são ocultadas antes da chamada à rede; logits calculados quando um token ainda estava visível não são tratados como previsões de uma entrada mascarada. Portanto, a métrica útil não é apenas “tokens previstos por passagem”, mas a saída final confirmada por passagem em uma qualidade-alvo. Revisar repetidamente uma posição não cria vários tokens novos de saída.

DiffusionGemma ilustra uma política mais sofisticada. Seu amostrador recomendado **EB — limite de entropia** seleciona posições de baixa entropia sujeito a um limite de dependência entre posições reveladas conjuntamente (um limite de informação mútua), acrescenta ruído novamente às posições não selecionadas e só termina quando os critérios de entropia e estabilidade das previsões são satisfeitos. O amostrador faz parte do contrato do sistema lançado, não é um detalhe intercambiável acrescentado depois.

## 10. Um cálculo genérico de roofline

Volte ao modelo denso hipotético de 8B e conte o custo de uma saída concluída. Calcular pontuações para muitas posições em uma chamada não equivale a entregar tantos tokens finais: a mesma tela pode precisar passar pela rede repetidamente. Nada nesta seção descreve o tráfego MoE do DiffusionGemma.

Para uma tela de 1024 posições, uma passagem ideal realiza

$$
2PN
=2\cdot8\cdot10^9\cdot1024
=16.384\\ \mathrm{TFLOP}.
$$

A 990 TFLOP/s, o piso de computação é

$$
16.549\\ \mathrm{ms},
$$

maior que o piso de fluxo dos pesos, de 4,776 ms. Para $S$ chamadas,

$$
Q_{\mathrm{dLLM}}
\le
\frac{1024}{S\cdot16.549\\ \mathrm{ms}}.
$$

O numerador conta o texto concluído uma vez; o denominador paga por cada passagem incluída. Previsões intermediárias aumentam o trabalho, mas não o comprimento da saída final. Este é um cálculo de conclusão de tela, não uma previsão, por si só, de quando o primeiro trecho legível chega ao usuário.

| Chamadas $S$ | Limite aritmético |
|---:|---:|
| 16 | 3867,2 tok/s |
| 64 | 966,8 tok/s |
| 128 | 483,4 tok/s |

O ponto de paridade contínuo com o limite AR de lote unitário é cerca de $S=295.5$. Para números inteiros de chamadas, 295 é o maior valor que ainda supera esse limite.

![VIZ m12/06 — o roofline didático](assets/modern-llms/en/module-12/m12_06_roofline.png)
*Roofline genérico para um modelo denso de 8B. O valor de 0,338% é o tempo de computação ideal dividido pelo piso simplificado do passo, não uma medição de utilização do acelerador.*

O cálculo é útil justamente por ser restrito. Exclui o custo da atenção em função do comprimento da sequência, tráfego KV, ativações, comunicação, roteamento, processamento em lotes, sobrecarga dos kernels e utilização real.

## 11. Passos, lotes e precisão dos pesos

O processamento AR em lotes também amortiza as leituras dos pesos. Sob uma aproximação linear grosseira da vazão com o lote, o limite de difusão com $S=64$ iguala o AR em

$$
B^*\approx\frac{966.8}{209.4}=4.62.
$$

A comparação agora considera a vazão agregada de várias solicitações AR contra a taxa de conclusão da tela de difusão neste cenário. Taxas agregadas iguais não implicam latência igual para um usuário: o lote AR compartilha o tráfego dos pesos entre várias sequências.

Isso não afirma que a quinta solicitação concorrente sempre apaga o benefício. O processamento real em lotes altera tráfego KV, formas dos tensores, ocupação e objetivos de latência. O cálculo identifica por que o uso interativo com poucos lotes é um ambiente natural para investigar o desruído paralelo; ele não estabelece vantagem sobre um sistema de atendimento já saturado.

O mesmo modelo denso fornece uma segunda comparação didática com um bloco de 256 tokens. O piso de computação é 4,137 ms. Com 16 GB de pesos bf16, ainda domina o piso de memória, de 4,776 ms. Se todos os parâmetros fossem armazenados idealmente em quatro bits, o volume seria 4 GB e o piso de memória, 1,194 ms; o bloco passaria a ser limitado pela computação. Com 16 chamadas, o limite aritmético volta a ser 3867,2 tok/s.

![VIZ m12/07 — chamadas versus vazão](assets/modern-llms/en/module-12/m12_07_tps.png)
*Vazão em função da quantidade de chamadas no cenário genérico de modelo denso de 8B. A linha de quatro bits é uma hipótese aritmética sobre o volume, não uma medição de checkpoint do DiffusionGemma.*

Um MoE esparso invalida a substituição ingênua de “parâmetros ativos” por bytes por chamada. Posições diferentes da tela podem selecionar especialistas diferentes, de modo que a união dos pesos de especialistas acessados pode ser muito maior que a contagem ativa de um único token. Essa é a razão principal para manter separado o passaporte do modelo lançado a seguir.

## 12. Código (nível 1)

A implementação mínima precisa tornar visíveis dois contratos: a perda inclui apenas posições corrompidas, e cada iteração do amostrador faz exatamente uma chamada à rede antes de revelar a quantidade programada de tokens.

```python
"""M12: summed masked loss and deterministic reveal schedule."""
import numpy as np

def linear_mask_schedule(length: int, steps: int) -> tuple[int, ...]:
    """Target counts from fully masked to fully revealed."""
    if any(isinstance(v, (bool, np.bool_)) or
           not isinstance(v, (int, np.integer)) or v <= 0
           for v in (length, steps)):
        raise ValueError("length and steps must be positive")
    return tuple(
        (int(length) * remaining + int(steps) - 1) // int(steps)
        for remaining in range(steps, -1, -1)
    )

def dllm_loss(logits, target_ids, loss_mask, time: float) -> float:
    """(1/t) times the summed NLL on explicitly masked positions."""
    logits = np.asarray(logits, dtype=np.float64)
    target_ids = np.asarray(target_ids)
    loss_mask = np.asarray(loss_mask)
    if logits.ndim != 2 or target_ids.shape != (logits.shape[0],):
        raise ValueError("expected logits [T,V] and target_ids [T]")
    if logits.shape[1] == 0 or target_ids.dtype.kind not in "iu":
        raise ValueError("target_ids must be integers and vocabulary non-empty")
    if np.any(target_ids < 0) or np.any(target_ids >= logits.shape[1]):
        raise ValueError("target IDs must be in [0, V)")
    if loss_mask.shape != target_ids.shape or loss_mask.dtype.kind != "b":
        raise ValueError("loss_mask must be boolean [T]")
    if isinstance(time, (bool, np.bool_)) or not (0.0 < time <= 1.0):
        raise ValueError("time must be in (0,1]")
    if not np.isfinite(logits).all():
        raise ValueError("logits must be finite")
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    nll = -log_probs[np.arange(target_ids.size), target_ids]
    return float(nll[loss_mask].sum() / time)

def sample_dllm(predict, length: int, steps: int, mask_id: int):
    """Greedy confidence reveal with one model invocation per iteration."""
    schedule = linear_mask_schedule(length, steps)
    if isinstance(mask_id, (bool, np.bool_)) or not isinstance(mask_id, (int, np.integer)):
        raise ValueError("mask_id must be an integer")
    vocabulary = None
    tokens = np.full(length, mask_id, dtype=np.int64)
    trace = []
    for step, target_masked in enumerate(schedule[1:], start=1):
        logits = np.asarray(predict(tokens.copy(), step), dtype=np.float64)
        if logits.ndim != 2 or logits.shape[0] != length or logits.shape[1] == 0 or not np.isfinite(logits).all():
            raise ValueError("predict must return finite logits [T,V]")
        if vocabulary is not None and logits.shape[1] != vocabulary:
            raise ValueError("predict changed vocabulary size")
        vocabulary = logits.shape[1]
        if 0 <= mask_id < vocabulary:
            raise ValueError("mask_id must lie outside the vocabulary")
        shifted = logits - logits.max(axis=-1, keepdims=True)
        probs = np.exp(shifted)
        probs /= probs.sum(axis=-1, keepdims=True)
        candidates = probs.argmax(axis=-1)
        confidence = probs[np.arange(length), candidates]
        masked = np.flatnonzero(tokens == mask_id)
        open_count = masked.size - target_masked
        order = np.lexsort((masked, -confidence[masked]))
        opened = masked[order[:open_count]]
        tokens[opened] = candidates[opened]
        trace.append((tuple(opened), tokens.copy()))
    return tokens, trace

```

Leia o laço como um registro de execução: uma cópia da entrada vai para a rede, a saída armazenada fornece candidatos e pontuações e só então o estado muda. Em caso de empate, vence o menor índice de posição. Uma programação com mais chamadas que tokens pode incluir chamadas que não revelam nada.

Usar −1 fora do vocabulário de saída é uma interface didática, não uma exigência universal do modelo. Modelos reais costumam incluir um token especial de máscara no vocabulário e excluí-lo das previsões finais de tokens limpos por parametrização ou filtragem. O notebook acrescenta sorteios categóricos, ordenação por entropia e remascaramento. Amostradores adaptativos de produção não precisam seguir nossas contagens fixas de máscaras.

## 14. Difusão em blocos, comprimento e cache

O cache de prefixo do módulo 10 funcionava porque acrescentar uma continuação não alterava o passado mantido. Uma tela bidirecional mutável tem outra estrutura de dependências: mudar uma posição pode mudar as representações de outras posições na chamada seguinte. Até um ID de token inalterado pode adquirir outra representação quando seu contexto muda. Portanto, a estabilidade do token, sozinha, não justifica reutilizar K/V, e o argumento comum de cache de prefixo causal não se aplica dentro da tela mutável.

A difusão em blocos separa o histórico concluído de um bloco mutável de comprimento $L_b$. Para o cache ser válido, os estados do histórico precisam ser independentes dos blocos futuros. É necessária causalidade entre blocos, mas não necessariamente entre cada par de tokens dentro de um bloco concluído. Atenção bidirecional em um bloco já concluído é compatível com causalidade entre blocos, desde que não possa consultar blocos futuros. O [exercício da seção 19](/courses/modern-llms/module-12/exercises/) usa o caso especial mais simples de um prefixo causal em tokens.

O bloco ativo consulta esse histórico e todas as suas próprias posições. Depois que o amostrador faz suas escolhas finais, resta respeitar outra distinção: **valores finais dos tokens não significam necessariamente estados de cache finalizados**. A última chamada de desruído calculou representações a partir de sua entrada, e só depois suas previsões foram usadas para atualizar a tela. Essa entrada ainda pode conter máscaras ou valores anteriores.

O K/V resultante não pode se tornar automaticamente histórico concluído. O cache precisa representar o bloco limpo que foi efetivamente selecionado. BD3-LM executa o bloco limpo para obter os estados de cache; DiffusionGemma usa seu codificador para essa etapa. Essa passagem, assim como o processamento do prompt, contribui para a latência de ponta a ponta, embora fique de fora da aritmética restrita das seções 10–11.

![VIZ m12/08 — espectro da difusão em blocos](assets/modern-llms/en/module-12/m12_08_block_spectrum.svg)
*A máscara de atenção didática torna o prefixo concluído independente do bloco ativo. Os estados de cache precisam corresponder ao histórico finalizado.*

À medida que $L_b$ muda:

- $L_b=1$ se aproxima de AR;
- blocos maiores expõem mais trabalho paralelo;
- blocos concluídos podem ser armazenados em cache;
- o bloco ativo continua bidirecional;
- o comprimento da saída pode crescer bloco a bloco.

BD3-LM formaliza essa classe. MDLM também apresenta amostragem semiautorregressiva de comprimento variável, FlexMDM insere estados de máscara e iLLaDA relata geração de comprimento variável. Portanto, difusão em blocos é um projeto forte, mas não detém o monopólio do comprimento flexível.

LLaDA2.0 usa o tamanho do bloco como currículo de conversão. Durante o aquecimento:

$$
1\rightarrow4\rightarrow32\rightarrow64\rightarrow4096.
$$

A fase estável treina difusão mascarada em sequência completa; a etapa de decaimento retorna a blocos menores para inferência eficiente. LLaDA2.1 acrescenta edição token a token para que um valor revelado possa ser substituído depois. O mecanismo publicado revisa valores mantendo as posições atuais.

## 15. Como ler o passaporte do DiffusionGemma

DiffusionGemma é um caso útil porque seu cartão de modelo expõe arquitetura, amostrador e condições de hardware, em vez de apenas um número chamativo de TPS.

![VIZ m12/09 — passaporte do DiffusionGemma](assets/modern-llms/en/module-12/m12_09_gemma_passport.svg)
*Codificador AR do prompt, contexto armazenável em cache, tela de difusão bidirecional, roteamento MoE esparso e caminhos separados H100 FP8 e Blackwell NVFP4.*

| Campo | Especificação lançada |
|---|---|
| arquitetura | codificador–decodificador, difusão multicâmera autorregressiva em blocos |
| parâmetros totais/ativos | 25,2B / 3,8B |
| camadas | 30 |
| especialistas | 128 roteados, top-8, mais um compartilhado |
| tela | 256 tokens |
| contexto | até 256K |
| janela deslizante | 1024 |
| entrada | texto, imagens e vídeo representado como quadros |
| saída | texto |
| amostrador | desruído com limite de entropia, parada adaptativa, no máximo 48 chamadas |
| progresso confirmado | normalmente 15–20 tokens finais por passagem direta |
| velocidade relatada | mais de 1100 tok/s, H100, FP8, lote pequeno |
| caminho nativo de baixa precisão | NVFP4 em NVIDIA Blackwell |

O prompt é processado por um codificador autorregressivo e armazenado como contexto reutilizável em cache. Um decodificador bidirecional desruí a tela ativa por atenção cruzada ao prefixo. Após a conclusão, a tela é codificada e acrescentada ao cache de prefixo.

Dois volumes idealizados de quatro bits são fáceis de calcular:

$$
25.2\mathrm{B}\times\frac4{8}=12.6\\ \mathrm{GB}=11.735\\ \mathrm{GiB},
$$

$$
3.8\mathrm{B}\times\frac4{8}=1.9\\ \mathrm{GB}=1.770\\ \mathrm{GiB}.
$$

Nenhum dos dois corresponde a bytes medidos por chamada de difusão. O banco completo contém tensores heterogêneos; uma tela de 256 posições pode encaminhar tokens a especialistas diferentes; o tráfego real depende da união de especialistas, da precisão, dos metadados, dos caches e dos kernels.

O relatório conjunto de lançamento do vLLM fornece 1008 tokens/s em H100 FP8 em seu próprio experimento. Esse é um registro de protocolo separado do valor “mais de 1100” no cartão do modelo, não um número a ser combinado por média.

A qualidade importa tanto quanto a velocidade. O cartão do modelo relata pontuações inferiores às do Gemma 4 AR em muitos benchmarks, com algumas exceções. DiffusionGemma é, portanto, um ponto em uma curva de qualidade e latência, não uma prova de que um paradigma de geração domine todas as tarefas.

## 16. O panorama dos dLLMs em 11 de outubro de 2026

As linhas a seguir incluem deliberadamente o contexto das medições. Tokens por segundo sem hardware, amostrador e sobrecarga não formam uma métrica comparável.

| Sistema | Acesso e origem | Resultado publicado | Limite da evidência |
|---|---|---|---|
| LLaDA 8B | pesos abertos, treinamento do zero | 2,3T de tokens de pré-treinamento | resultado de escala; resultado sobre inversão pertence a uma tarefa |
| LLaDA-MoE 7B-A1B | pesos abertos | MoE de difusão esparso, 1,4B ativos | a contagem ativa não determina a velocidade em execução |
| LLaDA2.0 16B / 100B | pesos abertos, conversão AR | WSD e difusão em blocos | a vazão depende de CAP/dInfer, limiar e hardware |
| LLaDA2.1 | pesos abertos | edição token a token | revisão de valores, não edição de comprimento baseada em inserção |
| iLLaDA 8B | pesos abertos, treinamento do zero | 12T de tokens de pré-treinamento, comprimento variável | resultado de modelo fundacional, não alegação universal de TPS |
| Mercury 2 | API comercial | 1009 tok/s em Blackwell, contexto 128K | configuração do produto relatada pelos desenvolvedores |
| Gemini Diffusion | demonstração experimental | amostragem a 1479 tok/s, 0,84 s de sobrecarga excluídos | taxa de amostragem não é latência de ponta a ponta |
| Seed Diffusion Preview | experimental, voltado a código | 2146 tok/s em H20 | resultado dos desenvolvedores em cargas de programação |
| DiffusionGemma | pesos abertos | >1100 tok/s, H100 FP8; 15–20 tokens confirmados/passagem | passaporte aberto detalhado com condições de medição declaradas |

Mercury 2 acrescenta controles de raciocínio, uso de ferramentas e JSON restrito por esquema a uma API comercial de dLLM. Gemini Diffusion deixa explícito o limite da medição: 1479 tok/s exclui 0,84 segundo de sobrecarga fixa. Seed Diffusion tem como alvo código e informa vazão em H20. Nenhum desses valores pode ser classificado de forma justa sem repetir as medições numa carga de trabalho comum.

iLLaDA destaca outra fronteira: aprimorar um modelo bidirecional treinado do zero, em vez de apenas acelerar um checkpoint convertido. Sua execução de pré-treinamento com 12T de tokens e geração de comprimento variável mostram que o espaço de pesquisa inclui qualidade de modelos fundacionais, não apenas velocidade de amostragem.

## 17. Sistemas de difusão multimodal

“Difusão multimodal” pode se referir a componentes diferentes.

**LLaDA-V** aplica a modelagem de linguagem por difusão à compreensão de visão e linguagem: uma representação visual condiciona uma resposta textual gerada por difusão.

**LLaDA2.0-Uni** discretiza entradas visuais por meio de SigLIP-VQ, usa um backbone dLLM MoE sobre tokens semânticos e emprega um decodificador de difusão separado para reconstruir imagens. A difusão de tokens de texto e a geração de pixels/latentes são partes distintas da infraestrutura.

**DiffusionGemma** aceita texto, imagens e quadros de vídeo intercalados, mas produz texto. Seu codificador visual não implica que a resposta seja gerada pelo mesmo decodificador de difusão de imagens usado em um sistema de texto para imagem.

A pergunta útil para o passaporte é:

> Qual objeto sofre difusão — tokens de linguagem, tokens semânticos visuais, um latente contínuo de imagem ou vários desses elementos em etapas diferentes?

Sem essa distinção, dois sistemas com o mesmo rótulo podem ter perfis de computação e memória totalmente diferentes.

## 20. Conclusões e fontes

![VIZ m12/10 — modelos de linguagem por difusão em resumo](assets/modern-llms/en/module-12/m12_10_cheatsheet.svg)
*O kernel direto, a perda, o amostrador, o roofline didático, o espectro de blocos e um passaporte de evidências de sistema lançado em uma página.*

**Protocolo de geração.** AR confirma um token. A difusão mascarada revisa uma tela. A difusão em blocos torna o histórico concluído independente dos blocos futuros e permite armazená-lo em cache.

**Processo direto.** O capítulo usa uma máscara absorvente; a difusão discreta admite outros kernels.

**Objetivo.** O exemplo 2.392009269 usa ponderação temporal e redução por soma sobre posições corrompidas. Afirmações de verossimilhança exigem um estimador explícito.

**Amostragem.** Ordem de revelação, remascaramento, limites de entropia e parada adaptativa fazem parte do algoritmo, não são opções cosméticas de decodificação.

**Roofline.** Os números de 8B/H100 são um piso didático genérico. A grandeza de 0,338% não é utilização medida.

**DiffusionGemma.** 25,2B totais / 3,8B ativos, 128 especialistas roteados com top-8 mais um compartilhado, tela de 256 tokens, 15–20 tokens confirmados por passagem, mais de 1100 tok/s em H100 FP8 e um caminho nativo NVFP4 em Blackwell. A contabilidade de parâmetros em quatro bits não equivale ao tráfego medido por passagem.

**Evidências.** Mercury, Gemini, Seed e DiffusionGemma relatam vazão segundo protocolos diferentes. Sempre associe hardware, precisão, amostrador, lote, sobrecarga e qualidade aos resultados.

**Fontes principais**

- [D3PM](https://arxiv.org/abs/2107.03006)
- [Diffusion-LM](https://arxiv.org/abs/2205.14217)
- [SEDD](https://arxiv.org/abs/2310.16834)
- [FlexMDM](https://arxiv.org/abs/2509.01025)
- [DiffusionGemma no vLLM](https://vllm-project.github.io/2026/06/10/diffusion-gemma)
- [MDLM](https://arxiv.org/abs/2406.07524)
- [LLaDA](https://arxiv.org/abs/2502.09992)
- [BD3-LM](https://arxiv.org/abs/2503.09573)
- [Any-Order GPT como difusão mascarada](https://arxiv.org/abs/2506.19935)
- [Difusão com dados limitados](https://arxiv.org/abs/2507.15857)
- [LLaDA2.0](https://arxiv.org/abs/2512.15745)
- [DiffER](https://arxiv.org/abs/2601.07347)
- [LLaDA2.1](https://arxiv.org/abs/2602.08676)
- [LLaDA2.0-Uni](https://arxiv.org/abs/2604.20796)
- [iLLaDA](https://arxiv.org/abs/2606.25331)
- [Cartão de modelo do DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it)
- [Anúncio do DiffusionGemma](https://deepmind.google/models/gemma/diffusiongemma/)
- [Mercury 2](https://www.inceptionlabs.ai/blog/introducing-mercury-2)
- [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/)
- [Seed Diffusion](https://seed.bytedance.com/en/public_papers/seed-diffusion-a-large-scale-diffusion-language-model-with-high-speed-inference)

**A seguir:** O módulo 13 retorna ao caminho autorregressivo para ajuste fino supervisionado: preparar demonstrações e ensinar a um modelo pré-treinado os padrões de resposta esperados de um assistente.

---

*Panorama verificado em 11 de outubro de 2026. Os números de vazão dos produtos são resultados relatados pelos desenvolvedores sob diferentes protocolos de hardware e amostragem. As seções 10–11 descrevem um cenário didático separado, genérico e denso de 8B.*
