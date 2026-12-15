# Módulo 20. O LLM completo: de tokens a treinamento e geração

*LLMs Modernos · módulo adicional de síntese · revisão 2026.10.25*

Até aqui, estudamos modelos de linguagem por várias perspectivas. A atenção explicou a comunicação entre posições; a otimização explicou como os pesos mudam; a inferência introduziu o estado e a seleção de tokens; a avaliação perguntou se o comportamento resultante era útil. É hora de reunir essas visões. O que, exatamente, existe entre um ID de token e a probabilidade de sua continuação? Quais partes dessa computação aprendem, e quais apenas organizam sua execução?

Construiremos uma descrição matemática completa de uma configuração específica do MiniLLM: um decodificador autorregressivo denso com pré-RMSNorm, RoPE, GQA e SwiGLU. Com a construção explícita, poderemos identificar qual operador o MoE substitui, que estado um SSM carrega e qual processo diferente de geração um modelo de difusão usa. A equação final será compacta porque seus componentes foram explicados, não porque trabalho importante tenha sido escondido num símbolo.

### Percursos de leitura

Para a primeira leitura, você precisa de multiplicação de matrizes, probabilidade condicional e significado de gradiente. O [Módulo 3](module-03.md) oferece uma revisão; os Módulos 4–6 desenvolvem posições, atenção e o bloco Transformer. Leia as Seções 1–10, depois 13–14, a [prática da Seção 17](/courses/modern-llms/module-20/notebooks/), os [exercícios da Seção 18](/courses/modern-llms/module-20/exercises/) e as Seções 19–20. Nesta leitura, as Seções 11–12 podem ser consultadas para conectar erro de previsão a mudanças nos pesos. Faça os [Exercícios 1–3 e 6 da Seção 18](/courses/modern-llms/module-20/exercises/); o material necessário está incluído neste percurso.

## 1. Três computações que não devem ser confundidas

Mantenha os pesos fixos e forneça uma sequência de IDs de tokens conhecidos. O modelo retorna um vetor de probabilidades para o próximo token. Isso é uma **passagem direta** (*forward pass*). Ela não seleciona uma continuação nem atualiza um parâmetro.

O **treinamento** fornece uma continuação-alvo, calcula uma função de perda e usa suas derivadas para atualizar os pesos. A **geração** seleciona um token, acrescenta-o ao contexto e repete a passagem direta. O token selecionado pode vir da distribuição do modelo ou de uma distribuição de decodificação modificada. Uma descrição completa precisa das três computações: uma distribuição, sozinha, não é um algoritmo de treinamento nem uma resposta.

Omitiremos a dimensão de lote e seguiremos um exemplo. Um lote aplica as mesmas operações a vários exemplos e combina na função de perda as posições-alvo escolhidas. Duas máscaras têm funções diferentes ao longo de todo o percurso: uma máscara de atenção controla qual contexto uma posição pode ler; uma máscara de perda controla quais previsões contribuem para o aprendizado.

![Uma passagem direta alimenta dois ciclos distintos: atualizações de pesos durante o treinamento e acréscimo de tokens durante a geração](assets/modern-llms/en/module-20/m20_processes.svg)

*Figura 1. O mesmo cálculo de probabilidade dá suporte a ciclos diferentes. O treinamento envia derivadas de volta aos parâmetros; a geração envia um token selecionado de volta à entrada.*

## 2. Notação e a configuração que estamos descrevendo

Seja $x_0=\mathrm{BOS}$ o token de início de sequência. A continuação $x_1,\ldots,x_N$ inclui EOS quando o exemplo deve representar uma sequência completa. Para prever $x_t$, o modelo recebe $x_0,\ldots,x_{t-1}$, um prefixo de comprimento $t$. As posições são numeradas a partir de zero; assim, a linha $t-1$ corresponde ao último token conhecido, não ao token que será previsto.

| Símbolo | Significado e forma |
|---|---|
| $V,d,L,m$ | Tamanho do vocabulário, largura do modelo, quantidade de blocos, largura da FFN |
| $h_q,h_{kv},d_h$ | Cabeças de consulta, cabeças de chave/valor, dimensão por cabeça |
| $E\in\mathbb R^{V\times d}$ | Tabela de embeddings de entrada |
| $H^{(\ell)}\in\mathbb R^{t\times d}$ | Representações após o bloco $\ell$ |
| $U\in\mathbb R^{d\times V}$ | Projeção de saída para logits do vocabulário |
| $\gamma\in\mathbb R^d$ | Ganhos aprendidos da RMSNorm |
| $\theta$ | Todos os parâmetros treináveis da configuração escolhida |
| $\odot$ | Multiplicação elemento a elemento |
| $\operatorname{softmax}_{\rm row}$ | Uma softmax separada para cada linha |

Nossa configuração tem $h_qd_h=d$, razão inteira $h_q/h_{kv}$ e $d_h$ par. São hipóteses desta derivação, não requisitos impostos a todo modelo de linguagem. O modelo-base não tem vieses lineares, dropout, normalização QK, *attention sinks* nem janela deslizante. As frequências RoPE não são reescaladas. Cada sequência é um único exemplo contínuo; empacotar documentos independentes exigiria fronteiras adicionais de atenção.

O tokenizador do [Módulo 2](module-02.md) mapeia texto para IDs antes do início desta computação. Seu algoritmo de segmentação discreta fica fora da passagem direta diferenciável. Nosso exemplo numérico fornece os IDs diretamente, portanto a aritmética não depende de um retrato do corpus ou de uma versão do tokenizador.

## 3. A busca do embedding inicia a computação

A representação de entrada é uma busca de linhas:

$$
H^{(0)}=E[x_0,\ldots,x_{t-1}].
$$

Ocorrências repetidas de um ID usam a mesma linha aprendida. Ainda assim, adquirem representações contextualizadas diferentes, pois cada posição tem um prefixo disponível diferente. É útil distinguir a tabela $E$, que é um parâmetro, da matriz selecionada $H^{(0)}$, uma ativação produzida para esta entrada.

Nosso exemplo tem vocabulário $(\mathrm{BOS},A,B,\mathrm{EOS})$, com IDs $(0,1,2,3)$. O exemplo completo é $(0,1,2,3)$: as entradas são $(0,1,2)$ e os alvos do próximo token são $(1,2,3)$. Escolha $V=4$, $d=m=2$ e $L=h_q=h_{kv}=1$. Os dados e pesos iniciais são sintéticos. Os quatro símbolos tornam a aritmética legível; este não é um modelo que aprendeu o significado de quatro palavras.

$$
E=\begin{bmatrix}1&0\\0&1\\1&1\\-1&0\end{bmatrix},\qquad
H^{(0)}=\begin{bmatrix}1&0\\0&1\\1&1\end{bmatrix}.
$$

Há três posições de entrada e três previsões. A primeira linha recebe BOS e prevê A. Manter explícito esse deslocamento de uma posição evita um erro surpreendentemente fácil: treinar o modelo para reconstruir o token que já recebeu.

## 4. RMSNorm controla a escala antes de uma subcamada

Para uma linha $h$ de largura $d$, definimos

$$
\rho(h)=\sqrt{\frac1d\sum_{i=1}^{d}h_i^2+\varepsilon},\qquad N_\gamma(h)=\gamma\odot\frac{h}{\rho(h)}.
$$

Usamos $\varepsilon=10^{-6}$ para manter o denominador positivo. A RMSNorm não subtrai a média, como faz a LayerNorm. Tampouco normaliza para comprimento euclidiano unitário: com ganhos unitários e $\varepsilon$ desprezível, torna aproximadamente um o quadrado médio.

A operação age independentemente em cada linha; portanto, não mistura posições nem revela tokens futuros. Há dois vetores de ganho distintos dentro de um bloco, um antes da atenção e outro antes da FFN, além de um vetor final depois da pilha. Valores iniciais iguais não os tornam parâmetros compartilhados.

Inicialize os três ganhos como $(1,1)$. A entrada da atenção torna-se

$$
X=N_{\gamma_a}(H^{(0)})\approx\begin{bmatrix}1.414212&0\\0&1.414212\\1.000000&1.000000\end{bmatrix}.
$$

A última linha foi arredondada para exibição: ambos os elementos são ligeiramente menores que um por causa de $\varepsilon$. Todos os resultados seguintes são calculados com valores de precisão completa, não com as matrizes arredondadas impressas na aula.

## 5. Projeções e RoPE associam uma posição a uma comparação

A atenção constrói consultas, chaves e valores a partir de $X$. Para a cabeça de consulta $j$ e a cabeça de chave/valor $g$,

$$
Q_j=XW^Q_j,\qquad K_g=XW^K_g,\qquad \mathsf V_g=XW^V_g.
$$

Cada projeção tem forma $d\times d_h$; seu resultado tem forma $t\times d_h$. Reservamos $V$ sem estilo para o tamanho do vocabulário e usamos $\mathsf V_g$ para as ativações de valores. Consultas e chaves determinam os pesos de uma interação. Valores carregam a informação que esses pesos combinarão.

A RoPE rotaciona consultas e chaves em cada posição. Na convenção `rotate_half`, a coordenada $i$ é pareada com a coordenada $i+d_h/2$, para $i=0,\ldots,d_h/2-1$. Com frequência $\omega_i=10000^{-2i/d_h}$ e posição $p$, o par $(a,b)$ se transforma em

$$
\begin{aligned}a'&=a\cos(p\omega_i)-b\sin(p\omega_i),\\b'&=a\sin(p\omega_i)+b\cos(p\omega_i).\end{aligned}
$$

Chamemos essa rotação de $\mathcal R_p$. Aplique-a às linhas de $Q_j$ e $K_g$, produzindo $\widetilde Q_j$ e $\widetilde K_g$. Nesta configuração, os valores não são rotacionados, e a rotação fixa não introduz parâmetros treináveis. O produto escalar de dois vetores rotacionados depende de sua rotação relativa; assim, diferenças de posição entram na pontuação de atenção. O pareamento das coordenadas faz parte da definição do modelo; alterá-lo sem transformar os pesos altera a função.

Para o exemplo, defina $W^Q=W^K=0.5I_2$ e $W^V=\operatorname{diag}(0.5,1)$. Há apenas um par de coordenadas, com $\omega_0=1$; portanto, as posições 0, 1 e 2 usam ângulos de 0, 1 e 2 radianos:

$$
\widetilde Q=\widetilde K\approx\begin{bmatrix}0.707106&0\\-0.595009&0.382051\\-0.662722&0.246575\end{bmatrix},\quad
\mathsf V\approx\begin{bmatrix}0.707106&0\\0&1.414212\\0.500000&1.000000\end{bmatrix}.
$$

Aqui, consultas e chaves são iguais apenas porque escolhemos matrizes de projeção iguais. Nada na construção geral exige essa igualdade.

## 6. Atenção causal e cabeças de chave/valor compartilhadas

O GQA permite que várias cabeças de consulta leiam a mesma cabeça de chave/valor. Numeração de cabeças começa em zero; definimos $g(j)=\lfloor j/(h_q/h_{kv})\rfloor$. Compartilhar K/V não tira a média das consultas: cada cabeça ainda tem sua própria $W^Q_j$ e pode atender de maneira diferente. A economia ocorre nas projeções compartilhadas e em suas ativações armazenadas em cache.

O exemplo numérico em andamento tem apenas uma cabeça de consulta e uma cabeça K/V. Isso torna a computação completa pequena o bastante para ser inspecionada, mas não demonstra por si só a economia de várias cabeças de consulta que compartilham K/V. A notação geral continua cobrindo esse caso; a Seção 8 isola o efeito numa comparação separada da contagem de parâmetros.

A posição $i$ só pode ler a chave na posição $r$ quando $r\le i$. Codificamos a condição como uma máscara aditiva:

$$
M_{ir}=\begin{cases}0,&r\le i,\\-\infty,&r>i.\end{cases}
$$

Uma cabeça de atenção fica agora completamente especificada:

$$
S_j=\frac{\widetilde Q_j\widetilde K_{g(j)}^\top}{\sqrt{d_h}}+M,\qquad A_j=\operatorname{softmax}_{\rm row}(S_j),\qquad O_j=A_j\mathsf V_{g(j)}.
$$

Os pesos permitidos em cada linha somam um; as posições mascaradas têm peso zero. A autoatenção é permitida, portanto nenhuma linha fica completamente mascarada neste exemplo. Cada saída $O_j$ tem forma $t\times d_h$. Concatenar as cabeças e multiplicar por $W^O\in\mathbb R^{d\times d}$ define $\mathcal A(X)=\operatorname{Concat}(O_0,\ldots,O_{h_q-1})W^O$.

Para a última consulta no nosso exemplo, os pesos de atenção são aproximadamente $(0.201972,0.397396,0.400632)$. Para entender sua origem, considere a pontuação desta consulta para a primeira chave: $(-0.662722\cdot0.707106+0.246575\cdot0)/\sqrt2\approx-0.331361$. Calcule todas as pontuações permitidas, exponencie-as e normalize-as; depois use os pesos resultantes para combinar as linhas de valores.

![Pesos numéricos de atenção com probabilidade zero atribuída a posições futuras](assets/modern-llms/en/module-20/m20_attention.png)

*Figura 2. A matriz $A$ do exemplo em andamento. Entradas acima da diagonal são zero por causa da máscara; as restantes são calculadas a partir de consultas e chaves.*

Escolha $W^O=0.25I_2$. A primeira soma residual produz

$$
Z=H^{(0)}+\mathcal A(X)\approx\begin{bmatrix}1.176777&0\\0.060590&1.232372\\1.085783&1.240658\end{bmatrix}.
$$

Observe o que percorre o ramo residual: é $H^{(0)}$, não sua versão normalizada $X$. A normalização pertence ao ramo de atenção. Essa distinção volta a importar quando diferenciarmos o bloco.

## 7. SwiGLU completa o bloco

A atenção trocou informações entre posições. Agora, a FFN transforma cada posição de modo independente. Defina

$$
\mathcal F(Y)=\big[\operatorname{SiLU}(YW^{\rm gate})\odot(YW^{\rm up})\big]W^{\rm down},\qquad
\operatorname{SiLU}(a)=a\sigma(a),\quad\sigma(a)=\frac1{1+e^{-a}}.
$$

As matrizes gate e up têm forma $d\times m$; a matriz down tem forma $m\times d$. Duas projeções mapeiam a representação para $m$ coordenadas, o ramo não linear modula um produto elemento a elemento, e a projeção final retorna à largura $d$. Em geral, $m$ é maior que $d$; nossos exemplos pequenos não exigem essa escolha. Esta é a construção SwiGLU desenvolvida no [Módulo 6](module-06.md).

Para o bloco numérico, use

$$
W^{\rm gate}=\begin{bmatrix}0.5&-0.25\\0.25&0.5\end{bmatrix},\quad
W^{\rm up}=\begin{bmatrix}1&0.5\\-0.5&1\end{bmatrix},\quad
W^{\rm down}=0.25I_2.
$$

A primeira linha de $Y=N_{\gamma_f}(Z)$ é aproximadamente $(1.414213,0)$. Sua projeção gate é $(0.707106,-0.353553)$ e a projeção up, $(1.414213,0.707106)$. Aplicar SiLU, multiplicar os ramos e projetar para baixo produz $(0.167440,-0.025783)$. A saída negativa é legítima: SiLU não descarta todas as entradas negativas.

Podemos agora definir um bloco completo $\mathcal B_\ell$:

$$
\boxed{\begin{aligned}Z^{(\ell)}&=H^{(\ell-1)}+\mathcal A_\ell\!\big(N_{\gamma_{a,\ell}}(H^{(\ell-1)})\big),\\
H^{(\ell)}&=Z^{(\ell)}+\mathcal F_\ell\!\big(N_{\gamma_{f,\ell}}(Z^{(\ell)})\big).\end{aligned}}
$$

Cada camada possui suas próprias projeções e ganhos de normalização. Nosso exemplo de uma camada termina em

$$
H^{(1)}\approx\begin{bmatrix}1.344217&-0.025783\\0.023804&1.398300\\1.135097&1.306390\end{bmatrix}.
$$

![Os dois ramos normalizados e as duas somas residuais de um bloco MiniLLM](assets/modern-llms/en/module-20/m20_block.svg)

*Figura 3. Cada normalização alimenta um ramo de transformação. Cada conexão residual carrega a representação de antes daquela subcamada.*

## 8. A pilha, a projeção de saída e o inventário de parâmetros

A composição aplica primeiro o operador mais à direita. Empilhar os blocos, normalizar sua saída final e projetar para o vocabulário resulta em

$$
H^{(L)}=(\mathcal B_L\circ\cdots\circ\mathcal B_1)(H^{(0)}),\qquad
R=N_{\gamma_o}(H^{(L)}),\qquad
\Lambda=RU.
$$

As entradas de $\Lambda$ são logits: pontuações reais irrestritas, não probabilidades. Uma softmax sobre as $V$ colunas de cada linha produz a distribuição do próximo token. Com **embeddings compartilhados**, $U=E^\top$. Isso significa que um parâmetro tem dois papéis computacionais, não que existam duas cópias iguais que o otimizador possa atualizar independentemente. Nosso modelo-base usa uma matriz $U$ independente.

A contagem de parâmetros fornece uma verificação útil de completude. Para blocos densos idênticos sob as hipóteses da Seção 2,

$$
P=n_E Vd+L\big(2d^2+2d h_{kv}d_h+3dm+2d\big)+d,\qquad
n_E=\begin{cases}1,&U=E^\top,\\2,&U\text{ independente.}\end{cases}
$$

Os termos têm correspondentes diretos no grafo. As projeções de consulta e saída de atenção contribuem com $2d^2$; chaves e valores, com $2dh_{kv}d_h$; as três matrizes da FFN, com $3dm$. Há $2d$ ganhos de normalização por bloco e $d$ ganhos finais. Nosso exemplo tem $16+16+12+4+2=50$ parâmetros. Compartilhar embeddings reduz a contagem para 42. Uma segunda configuração com $d=4,m=3,h_q=2,h_{kv}=1,V=4,L=1$ e tabelas independentes tem 128 parâmetros; usar duas cabeças K/V em vez de uma resulta em 144.

Essas duas últimas contagens mantêm fixa a quantidade de cabeças de consulta e alteram a quantidade de cabeças K/V. Isolam as projeções economizadas pelo compartilhamento. É uma comparação entre configurações, não uma mudança das dimensões no meio da passagem direta de uma camada.

Assim, $\theta$ inclui pesos de embeddings e de saída, projeções lineares e ganhos de normalização. IDs de tokens, máscara causal e frequências RoPE fixas não são aprendidos. Ativações, gradientes, caches e momentos do otimizador ocupam memória, mas não são parâmetros adicionais do modelo. Essa distinção conecta a equação aos orçamentos de memória dos Módulos 9–10.

## 9. Conclua a passagem direta numérica

Defina a matriz de saída como

$$
U=\begin{bmatrix}0&0.5&-0.5&0.25\\0&-0.25&0.5&-0.5\end{bmatrix}.
$$

A RMSNorm final produz linhas de $R$ aproximadamente iguais a $(1.413953,-0.027120)$, $(0.024071,1.414008)$ e $(0.927561,1.067535)$. Multiplicar por $U$ e aplicar uma softmax por linha resulta nos valores abaixo. Cada vetor de quatro elementos segue a ordem BOS, A, B, EOS.

A primeira coluna identifica o contexto disponível para cada linha. As três linhas podem ser calculadas numa única passagem mascarada causalmente: a primeira não pode ler A nem B, a segunda não pode ler B, e a última pode usar toda a entrada BOS A B. A tabela não exige três execuções independentes. A Seção 10 relacionará essa propriedade ao *teacher forcing*.

| Prefixo disponível | Logits | Probabilidades | Alvo |
|---|---|---|---|
| BOS | $(0,0.713756,-0.720536,0.367048)$ | $(0.201142,0.410661,0.097854,0.290342)$ | A |
| BOS A | $(0,-0.341466,0.694968,-0.700986)$ | $(0.237503,0.168800,0.475872,0.117824)$ | B |
| BOS A B | $(0,0.196897,0.069987,-0.301877)$ | $(0.248167,0.302173,0.266158,0.183502)$ | EOS |

O último alvo recebe uma probabilidade relativamente baixa. Isso não é defeito numérico: pesos escolhidos manualmente não têm obrigação de prever bem nossa sequência. Eles nos dão um erro concreto para acompanhar durante o treinamento.

A implementação subtrai o maior logit de cada linha antes da exponenciação. Somar ou subtrair a mesma constante de todos os logits não altera a softmax, enquanto exponenciais sem deslocamento podem transbordar. Todos os logaritmos aqui são naturais, portanto a perda é medida em nats.

## 10. Da distribuição do próximo token à verossimilhança da sequência e à perda

A última linha calculada para um prefixo fornece $p_\theta(x_t\mid x_0,\ldots,x_{t-1})$. Com um token BOS fixo, a probabilidade de uma continuação especificada é

$$
p_\theta(x_1,\ldots,x_N\mid x_0)=\prod_{t=1}^{N}p_\theta(x_t\mid x_0,\ldots,x_{t-1}).
$$

Inclua EOS ao calcular a probabilidade de uma resposta completa. Sem EOS, o produto descreve a probabilidade do prefixo fornecido. Durante o treinamento, a sequência correta é conhecida antecipadamente, então uma passagem mascarada pode calcular todas essas probabilidades condicionais. Isso é **teacher forcing**: cada posição recebe os tokens anteriores corretos, não as previsões anteriores do próprio modelo. Calcular as linhas em paralelo não lhes dá acesso a posições futuras.

Seja $b_t\in\{0,1\}$ uma máscara que seleciona posições-alvo, e $n=\sum_t b_t>0$. A entropia cruzada média por token é

$$
\mathcal L(\theta)=-\frac1n\sum_{t=1}^{N}b_t\log p_\theta(x_t\mid x_{\lt t}).
$$

Aqui, $x_{\lt t}$ inclui BOS e todos os tokens anteriores. Para um lote, a soma e seu denominador abrangem todos os alvos selecionados nesse lote. Tirar primeiro a média de cada resposta e depois calcular a média entre respostas atribuiria pesos diferentes; a normalização faz parte do objetivo.

No exemplo, os três alvos são selecionados. Suas perdas são $0.889986$, $0.742606$ e $1.695530$, com média **1.109373924**. O mesmo valor resulta diretamente dos logits, por meio de $\log\sum_v e^{\Lambda_{t-1,v}}-\Lambda_{t-1,x_t}$. Selecionar apenas EOS dá uma perda de $1.695530$, não um terço desse valor. Se a máscara não selecionar nada, a média é indefinida; o código rejeita esse caso.

## 11. A retropropagação alcança todas as partes aprendidas

Escrever $\nabla_\theta\mathcal L$ é conciso, mas não deve ocultar como a derivada alcança uma matriz. A passagem direta deixou um grafo de valores intermediários. Agora seguimos suas dependências para trás e perguntamos como uma mudança em cada ponto anterior afetaria a perda. Não tentamos reconstruir uma entrada invertendo a rede. Os pesos permanecem fixos enquanto calculamos suas derivadas; a Seção 12 fará a atualização.

Comece com uma linha de logits $\lambda$ e ID-alvo $y$. Softmax seguida de entropia cruzada resulta em

$$
\frac{\partial\mathcal L}{\partial\lambda_v}=\frac{b}{n}\big(p_v-\mathbf1[v=y]\big).
$$

Para a última linha do nosso exemplo, isso é aproximadamente $(0.082722,0.100724,0.088719,-0.272166)$. Os componentes somam zero, consistente com a invariância a um deslocamento comum dos logits. A derivada negativa do logit-alvo significa que aumentá-lo isoladamente reduziria a perda.

Esses valores ainda não são atualizações de pesos. Descrevem a sensibilidade a pontuações intermediárias do vocabulário. A retropropagação precisa levar essa sensibilidade às matrizes que produziram as pontuações. O gradiente de uma ativação mantém o cálculo avançando pelo grafo; o gradiente de um parâmetro é guardado para o otimizador. Cada gradiente tem a forma da quantidade em relação à qual foi calculado.

Use $G$ para denotar um gradiente recebido. Para uma operação linear $Y=XW$, a regra da cadeia fornece $G_X=G_YW^\top$ e $G_W=X^\top G_Y$.

Aplique a regra linear à última operação real, $\Lambda=RU$. Reúna as derivadas por linha em $G_\Lambda$. Então $G_U=R^\top G_\Lambda$ acumula a contribuição de todas as previsões selecionadas para a matriz de saída compartilhada, enquanto $G_R=G_\Lambda U^\top$ leva a sensibilidade de volta à representação anterior à projeção. Calcular a derivada da cabeça de vocabulário não encerra o trabalho: o segundo resultado conecta a perda ao restante da rede.

A próxima operação nesse caminho reverso é a RMSNorm final. A mesma regra local será necessária para as duas normalizações em cada bloco; por isso, vale entendê-la aqui. Uma linha foi dividida por uma escala calculada a partir dela própria. Alterar uma coordenada muda tanto seu numerador quanto o denominador compartilhado por todas as coordenadas. Apenas dividir o gradiente recebido pela escala armazenada perderia o segundo efeito.

Para a RMSNorm numa linha, defina primeiro $v=G_{N(h)}\odot\gamma$. As derivadas são

$$
G_h=\frac{v}{\rho}-\frac{h\,(v\cdot h)}{d\rho^3},\qquad
G_\gamma=G_{N(h)}\odot\frac{h}{\rho}.
$$

O primeiro termo da derivada da entrada considera a mudança no numerador mantendo fixa a escala. O segundo considera a mudança da própria escala. Isso acopla coordenadas dentro de uma linha, não posições da sequência. A derivada do ganho responde a outra pergunta: como mudar a amplificação aprendida de uma coordenada normalizada afetaria a perda?

Some as derivadas do ganho entre as linhas. O denominador é a mesma $\rho$ usada na passagem direta, incluindo $\varepsilon$. Remover esse termo durante a diferenciação produziria a derivada de outra função.

Aplicar essa regra à RMSNorm final fornece uma derivada de seu próprio vetor de ganhos e um gradiente a passar ao último bloco. Vamos refazer o caminho da Seção 7. O bloco terminava somando a saída da FFN a uma conexão residual. A representação anterior a essa soma afetou o resultado pelos dois caminhos; portanto, ambos contribuem para sua derivada.

Para uma operação residual $Z=H+F(H)$, achatando os arrays em vetores, temos $G_H=G_Z+J_F(H)^\top G_Z$. O ramo identidade fornece um caminho direto para o gradiente; o ramo de transformação ainda contribui com sua própria derivada.

O caminho de atalho repassa diretamente o gradiente recebido. No caminho da FFN, a primeira operação reversa é a projeção down. A regra linear fornece sua derivada de parâmetro e o gradiente em relação ao produto dos dois ramos internos. Só então dividimos essa contribuição entre gate e up.

Para SwiGLU, defina $a=YW^{\rm gate}$, $u=YW^{\rm up}$ e $c=\operatorname{SiLU}(a)\odot u$. Então

$$
G_a=G_c\odot u\odot\big[\sigma(a)+a\sigma(a)(1-\sigma(a))\big],\qquad
G_u=G_c\odot\operatorname{SiLU}(a).
$$

Para cada fator de um produto elemento a elemento, a derivada usa o valor direto do outro fator. O ramo gate também inclui a derivada da SiLU; o ramo up não tem uma não linearidade correspondente. Aplicar então a regra linear às duas projeções resulta em suas derivadas de parâmetros.

Retropropague pelas duas projeções e some suas contribuições em $Y$. Essa entrada comum é a saída da normalização pré-FFN, não a representação residual em si. Use a regra da RMSNorm com o vetor de ganhos próprio desta subcamada, retorne à representação anterior à FFN e some a contribuição que percorreu o atalho. Só neste ponto os dois caminhos a partir daquela representação foram contabilizados.

Continuar para trás alcança a soma residual anterior, a que envolve a atenção. Novamente, há um caminho direto até a entrada do bloco e outro pela transformação. No caminho da atenção, diferencie a projeção de saída e divida o gradiente da concatenação das cabeças em seus grupos de coordenadas correspondentes. Cada cabeça recebe sua própria fatia, não uma cópia de toda a concatenação.

A atenção também se decompõe em operações conhecidas. A partir de $O=A\mathsf V$, obtemos $G_A=G_O\mathsf V^\top$ e $G_{\mathsf V}=A^\top G_O$.

Uma soma ponderada pode mudar porque seus valores mudam ou porque mudam os pesos que os combinam. A derivada dos valores prossegue para a projeção V. A derivada dos pesos de mistura ainda precisa passar pela softmax e pela comparação entre consulta e chave.

Se $a$ é uma linha de saídas da softmax, sua retropropagação pode ser escrita sem materializar uma Jacobiana completa:

$$
G_s=a\odot\big(G_a-(G_a\cdot a)\mathbf1\big).
$$

Aqui, $a$ denota uma linha de probabilidades de atenção, não a ativação gate usada anteriormente na SwiGLU. A correção por produto escalar captura a dependência entre pesos normalizados: aumentar uma pontuação afeta os demais pesos da mesma linha. A softmax não é um conjunto de normalizações escalares independentes.

Entradas mascaradas têm derivada zero. Para as pontuações permitidas em $S=\widetilde Q\widetilde K^\top/\sqrt{d_h}+M$,

$$
G_{\widetilde Q}=G_S\widetilde K/\sqrt{d_h},\qquad
G_{\widetilde K}=G_S^\top\widetilde Q/\sqrt{d_h}.
$$

As derivadas de consultas e chaves rotacionadas passam em seguida pela RoPE até suas projeções sem rotação. A rotação inversa é apropriada para este mapa linear específico; não significa que a retropropagação inverta a rede inteira. A regra linear fornece então as derivadas das matrizes Q/K/V e contribuições para sua entrada normalizada comum. Some essas contribuições, diferencie a normalização pré-atenção e some o gradiente do caminho residual. Assim, um bloco fica completo. Uma pilha é percorrida do último bloco ao primeiro.

No GQA, as contribuições de todas as cabeças de consulta que compartilham uma cabeça K/V são somadas. A busca de embeddings acumula gradientes nas linhas selecionadas da tabela e soma contribuições quando um ID ocorre mais de uma vez. Se $U=E^\top$, a projeção de saída também contribui com um gradiente para essa mesma tabela. Isso contabiliza cada componente treinável listado na Seção 8.

O princípio comum é a acumulação entre usos. Cabeças K/V compartilhadas, IDs de tokens repetidos e uma tabela usada tanto na entrada quanto na saída reutilizam uma quantidade aprendida por vários caminhos computacionais. Sua derivada reúne a contribuição de cada caminho. Quando o percurso chega às linhas de embeddings, o otimizador tem derivadas para todos os parâmetros envolvidos. Nenhuma matriz foi atualizada no meio desse cálculo.

O notebook verifica o caminho completo de duas maneiras. PyTorch diferencia automaticamente seu grafo; NumPy estima cada uma das 50 derivadas por diferença central $(\mathcal L(\theta_i+h)-\mathcal L(\theta_i-h))/(2h)$ com $h=10^{-5}$. Uma execução separada compartilha os embeddings e verifica os 42 parâmetros restantes. Isso valida a configuração suave escolhida em float64, mas não prova correção para mudanças arquiteturais arbitrárias.

## 12. AdamW transforma derivadas num modelo novo

Um gradiente especifica uma sensibilidade local, não uma regra de atualização completa. AdamW também precisa do estado do otimizador. Seja $g_s$ o gradiente na etapa de treinamento $s$. Com um limiar global de clipping $c$, primeiro calculamos

$$
\widetilde g_s=g_s\min\!\left(1,\frac{c}{\lVert g_s\rVert_2}\right).
$$

Defina o fator como um quando o gradiente for zero. A norma abrange todos os escalares treináveis; isto não é clipping independente de cada elemento. AdamW usa em seguida um histórico de gradientes. Um acumulador mantém uma direção assinada suavizada; o outro mantém coordenadas quadráticas suavizadas para escalar a atualização. Não são camadas aprendidas adicionais. São o estado do otimizador que determina como as derivadas serão usadas. As duas estimativas de momentos são atualizadas assim:

$$
m_s=\beta_1m_{s-1}+(1-\beta_1)\widetilde g_s,\qquad
v_s=\beta_2v_{s-1}+(1-\beta_2)\widetilde g_s^2,
$$
$$
\widehat m_s=\frac{m_s}{1-\beta_1^s},\quad
\widehat v_s=\frac{v_s}{1-\beta_2^s},\quad
\theta_s=(1-\eta_s\lambda)\theta_{s-1}-\eta_s\frac{\widehat m_s}{\sqrt{\widehat v_s}+\varepsilon_{\rm opt}}.
$$

Quadrados, raízes e divisões são elemento a elemento. A taxa de aprendizado é $\eta_s$; o decaimento de pesos $\lambda$ pode diferir entre grupos de parâmetros. Nosso experimento atribui $\lambda=0.1$ às matrizes e zero aos ganhos de normalização. Esse agrupamento é uma escolha experimental, não uma propriedade universal do AdamW. Seu estabilizador numérico, $\varepsilon_{\rm opt}=10^{-8}$, é distinto do épsilon da RMSNorm.

A equação final separa duas operações. O decaimento dos pesos contrai diretamente o parâmetro antigo, enquanto o termo adaptativo aplica uma direção escalada pelo histórico de gradientes. Acrescentar uma penalidade à perda e incluir sua derivada nas estimativas de momentos geralmente produziria outra atualização com Adam. Essa distinção explica por que o decaimento aparece ao lado do peso antigo, e não dentro do gradiente.

Comece com momentos nulos, $\beta_1=0.9$, $\beta_2=0.95$, $\eta_1=0.01$ e $c=1$. A norma do gradiente é **0.587186334**; portanto, o clipping não é ativado. A correção de viés no primeiro passo dá $\widehat m_1=g_1$ e $\widehat v_1=g_1^2$. Depois da atualização, a perda na mesma sequência cai de **1.109373924** para **1.084831548**.

Este é o resultado de uma etapa especificada, não uma garantia de melhoria monotônica ou generalização. Etapas posteriores usam momentos acumulados; aplicar repetidamente a fórmula de primeiro passo com estado nulo não implementaria AdamW. O notebook compara nossa atualização com `torch.optim.AdamW` e, depois, executa um breve ciclo de treinamento que preserva o estado do otimizador entre etapas.

![Probabilidades-alvo antes e depois da primeira atualização AdamW](assets/modern-llms/en/module-20/m20_update.png)

*Figura 4. São as mesmas três previsões da Seção 9. As barras mostram suas probabilidades-alvo; uma distribuição uniforme sobre quatro tokens atribuiria 0,25.*

## 13. A geração acrescenta uma regra de seleção

Para este exemplo de decodificação, **retorne aos pesos e logits originais da Seção 9, antes da atualização AdamW**. O treinamento mostrou como o próprio modelo muda. Agora mantemos fixa sua distribuição para isolar outra escolha: a regra usada para selecionar um token. Portanto, as probabilidades abaixo pertencem à tabela original, não ao checkpoint atualizado.

No momento da inferência, fixe $\theta$ e comece com um prefixo conhecido. A decodificação gulosa seleciona um token de probabilidade máxima. A amostragem, por sua vez, sorteia de uma distribuição que o decodificador pode modificar. Com temperatura $\tau>0$ e conjunto de candidatos $K$ não vazio, defina

$$
q(v\mid x_{\lt t})=\frac{\mathbf1[v\in K]\exp(\lambda_v/\tau)}{\sum_{u\in K}\exp(\lambda_u/\tau)}.
$$

Quando $\tau=1$ e $K$ é todo o vocabulário, $q=p_\theta$. Top-k mantém os $k$ maiores logits e renormaliza entre esses candidatos. Seleção, acréscimo de tokens e parada fazem parte do algoritmo de geração. Argmax deve ser declarado como regra separada, em vez de ser implementado substituindo a temperatura por zero nesta equação.

Para a última linha do exemplo, top-2 retém A e B. Com $\tau=0.5$, a distribuição de decodificação é $q=(0,0.563116,0.436884,0)$. EOS é excluído nesta etapa, embora o modelo-base lhe atribua probabilidade 0.183502. Consequentemente, a probabilidade de uma continuação amostrada por este decodificador é um produto de termos $q$, não dos termos originais $p_\theta$.

Acrescente o token selecionado e calcule a distribuição seguinte. Pare em EOS ou quando atingir o limite de comprimento especificado. Apenas incluir EOS no vocabulário não garante o encerramento para pesos e regras de seleção arbitrários. Um experimento de geração reproduzível registra, portanto, os pesos, o prefixo inicial, as configurações de decodificação e a semente aleatória.

## 14. O cache KV preserva uma computação já realizada

Nesta arquitetura causal, acrescentar um token não altera ativações anteriores. O argumento funciona camada por camada: normalização e FFN operam linha a linha, e uma linha de atenção anterior não recebe novas chaves permitidas. Assim, as chaves e os valores do prefixo processado podem ser mantidos.

Numa etapa posterior, cada camada calcula Q/K/V apenas para posições novas, acrescenta suas K/V ao próprio cache e lê todas as chaves armazenadas permitidas. Nossa convenção armazena chaves rotacionadas e valores sem rotação. Fundamentalmente, a nova consulta usa sua **posição absoluta**: depois de três tokens processados, a posição seguinte é 3, não 0.

Para atenção completa, um único exemplo precisa de $2Lth_{kv}d_h$ valores escalares em cache após $t$ tokens. Nosso exemplo de uma camada armazena 12 escalares depois das três entradas, ou 48 bytes em float32 antes da sobrecarga de runtime. Os pesos do modelo são separados dessa contagem. O GQA reduz a quantidade de cabeças armazenadas em cache para $h_{kv}$, mantendo $h_q$ cabeças de consulta.

Um cache é válido para o mesmo prefixo, pesos e regras posicionais. Atualizar os pesos o invalida. Janelas deslizantes, quantização do cache e esquemas posicionais modificados exigem condições próprias de equivalência. As verificações comparam uma passagem completa com execução token a token e com um sufixo de vários tokens. Pequenas diferenças de arredondamento em float32 são esperadas; um resultado matemático diferente, não.

![K/V anteriores são mantidos enquanto cada novo token conserva sua posição absoluta](assets/modern-llms/en/module-20/m20_cache.svg)

*Figura 5. O cache altera a ordem de execução e o armazenamento. Não acrescenta um parâmetro de memória aprendido à rede.*

## 15. O MoE substitui um operador específico

O [Módulo 7](module-07.md) apresentou especialistas como substitutos da FFN densa. Agora podemos identificar a substituição exata: troque $\mathcal F_\ell$ da Seção 7 por $\mathcal F_{\rm MoE,\ell}$. Mantendo todas as demais configurações, atenção, conexões residuais, cabeça de vocabulário e fatoração autorregressiva permanecem inalteradas.

Considere o roteador sigmoide do MiniLLM sem limite de capacidade de especialistas. Com $E_r$ especialistas roteados, a matriz do roteador tem forma $W^r\in\mathbb R^{d\times E_r}$. Para uma linha normalizada $y$, seja $r=yW^r$ e $a_e=\sigma(r_e)$. Um deslocamento de balanceamento $b_e$ afeta o conjunto selecionado $S(y)=\operatorname{TopK}_e(a_e+b_e)$, enquanto os pesos de mistura usam as pontuações sigmoides originais:

$$
w_e(y)=\frac{a_e}{\varepsilon_r+\sum_{j\in S(y)}a_j},\quad e\in S(y),\qquad
\mathcal F_{\rm MoE}(y)=\sum_{e\in S(y)}w_e(y)\mathcal F_e(y)+\sum_{e\in\mathcal S_{\rm shared}}\mathcal F_e(y).
$$

O MiniLLM usa estabilizador de denominador $\varepsilon_r=10^{-9}$. Sem ele, os pesos selecionados somariam exatamente um; com ele, sua soma é ligeiramente menor. Para pontuações usuais, é uma pequena correção numérica, mas importa quando todas as pontuações sigmoides selecionadas estão perto de zero. Cada especialista é uma SwiGLU separada. Especialistas compartilhados em $\mathcal S_{\rm shared}$ sempre são executados e somados sem normalização nesta configuração. Outras implementações podem escalonar essas contribuições de maneira diferente; esse escalonamento pertence às equações delas.

Considere logits do roteador $(0,1,-1)$, deslocamentos $(0,-0.5,0.5)$ e seleção top-2. As pontuações sigmoides são $(0.5,0.731059,0.268941)$, enquanto as pontuações de seleção são $(0.5,0.231059,0.768941)$. Os especialistas 2 e 0 são escolhidos. Seus pesos normalizados são aproximadamente $(0.349755,0.650245)$. Incluir os deslocamentos de balanceamento nesta normalização definiria outro roteador.

Dentro de uma região em que o conjunto selecionado permanece fixo, os gradientes passam pelas saídas dos especialistas selecionados e seus pesos de mistura. O top-k é discreto; derivadas suaves comuns não descrevem uma mudança do conjunto selecionado numa fronteira. O MiniLLM atualiza os deslocamentos de balanceamento por uma regra de controle separada, em vez de usar AdamW sobre a entropia cruzada. Eles são estado de roteamento, distintos das matrizes treinadas por gradiente em $\theta$. Excluímos limites de capacidade e descarte de tokens porque introduzem dependências das atribuições e da ordem dentro de um lote.

## 16. Outros objetivos e a fronteira do modelo

O SFT pode manter intacta toda a passagem direta e ainda selecionar apenas alvos de resposta por meio de $b_t$. Tokens do prompt continuam visíveis à atenção: excluir um alvo da perda não remove seu token do contexto. LoRA altera a parametrização de matrizes selecionadas. Para $W_0\in\mathbb R^{d_{\rm in}\times d_{\rm out}}$, escreva $W=W_0+(\alpha/r)AB$, com $A\in\mathbb R^{d_{\rm in}\times r}$, $B\in\mathbb R^{r\times d_{\rm out}}$, posto do adaptador $r>0$ e escala especificada $\alpha$. O $W_0$ congelado participa da computação enquanto o otimizador atualiza as matrizes adaptadoras.

Aprendizado por preferência pode alterar o próprio objetivo. Para DPO, defina $\ell_\theta(y\mid c)=\sum_i\log p_\theta(y_i\mid c,y_{\lt i})$, a **soma** dos logaritmos das probabilidades dos tokens da resposta condicionados ao prompt $c$. Seja $y^+$ preferida a $y^-$, e $\pi_{\rm ref}$ um modelo de referência fixo. Escreva $\ell_{\rm ref}$ para a soma correspondente dos logaritmos das probabilidades da resposta sob esse modelo. A perda de um par é

$$
\mathcal L_{\rm DPO}=-\log\sigma\!\left(\beta\left[\ell_\theta(y^+\mid c)-\ell_\theta(y^-\mid c)-\ell_{\rm ref}(y^+\mid c)+\ell_{\rm ref}(y^-\mid c)\right]\right).
$$

Aqui, $\beta>0$ define a escala da comparação. Substituir somas dos logaritmos das probabilidades das respostas por médias normalizadas pelo comprimento alteraria esse objetivo. O [Módulo 14](module-14.md) desenvolve a derivação e as limitações. Para esta síntese, o ponto-chave é que a mesma distribuição direta pode dar suporte a objetivos de aprendizado diferentes.

Um modelo multimodal pode inserir projeções de imagem ou áudio na sequência de entrada em vez de usar apenas linhas de $E$. A recuperação fornece documentos ao contexto. Um controlador de agente chama ferramentas e constrói uma solicitação posterior. Nenhum desses comportamentos é fornecido automaticamente pela multiplicação final por $U$. A equação central descreve um cálculo de probabilidade; não certifica precisão factual, qualidade da recuperação nem confiabilidade do sistema. Por isso, o curso também precisa dos métodos de avaliação do Módulo 19.

## 19. Onde a construção muda: SSMs e difusão

### Um SSM carrega uma representação diferente do passado

A atenção retém registros separados de chave/valor para posições passadas e os lê segundo a consulta atual. Um **modelo de espaço de estados (SSM)** carrega um estado cuja forma é fixa pela arquitetura. Um núcleo discreto de espaço de estados pode ser escrito como

$$
s_p=\overline A_p s_{p-1}+\overline B_p u_p,\qquad y_p=C_p s_p+D u_p.
$$

Para esta recorrência local, use vetores-coluna: entrada $u_p\in\mathbb R^{d_u}$, estado $s_p\in\mathbb R^n$ e saída $y_p\in\mathbb R^{d_y}$. As formas dos coeficientes são $\overline A_p\in\mathbb R^{n\times n}$, $\overline B_p\in\mathbb R^{n\times d_u}$, $C_p\in\mathbb R^{d_y\times n}$ e $D\in\mathbb R^{d_y\times d_u}$. Modelos seletivos tornam alguns coeficientes dependentes da entrada atual. As barras indicam coeficientes já expressos em tempo discreto; o [Módulo 8](module-08.md) explica a conexão com a dinâmica contínua.

Para um caso escalar transparente, escolha $\overline A=0.5$, $\overline B=C=1$, $D=0$ e $s_{-1}=0$. As entradas $(1,0,-1)$ produzem estados e saídas $(1,0.5,-0.75)$. Entradas anteriores afetam o resultado por meio do estado, em vez de registros K/V endereçáveis individualmente. O tamanho do estado não precisa crescer com o comprimento do prefixo; isso não significa que preserve sem perda cada detalhe de um histórico arbitrariamente longo.

A pilha precisa agora conter um bloco SSM onde quer que esse mecanismo de processamento de contexto seja usado. Um bloco Mamba completo não é obtido apenas substituindo o produto $QK^\top$: ele pode incluir projeções, convolução e gating, e não precisa ter uma FFN separada. Um modelo híbrido pode intercalar tipos de bloco diferentes. Ainda assim, se o modelo continuar prevendo causalmente o próximo token, a softmax do vocabulário, o produto autorregressivo e a entropia cruzada por token mantêm seu significado. As principais mudanças são o operador de contexto e o estado carregado entre posições. [Mamba](https://arxiv.org/abs/2312.00752) oferece uma arquitetura concreta construída em torno dessa ideia.

### A difusão muda o caminho da aleatoriedade para uma sequência

A difusão muda mais que a maneira de representar um prefixo. Seja $z^{(s)}$ uma **sequência inteira** no nível de ruído $s$, para que esse índice não seja confundido com uma posição de token. A sequência limpa é $z^{(0)}$. Comece com $z^{(S)}$ extraída de uma distribuição de ruído especificada; um processo de mascaramento pode começar com todos os tokens MASK. Um denoiser recebe a sequência atual e informações do nível de ruído, não apenas um prefixo esquerdo imutável.

Seja $K_{\theta,s}(z^{(s-1)}\mid z^{(s)},c)$ a transição reversa normalizada, condicionada ao prompt $c$. Para um comprimento de sequência fixo,

$$
\boxed{p_\theta(z^{(0)}\mid c)=\sum_{z^{(1)},\ldots,z^{(S)}}p_S(z^{(S)}\mid c)\prod_{s=1}^{S}K_{\theta,s}(z^{(s-1)}\mid z^{(s)},c).}
$$

O produto descreve uma única trajetória de refinamento. A soma considera todas as sequências intermediárias ocultas que poderiam levar ao mesmo resultado limpo. Versões com ruído contínuo usam integrais correspondentes. Se o comprimento também for gerado, sua distribuição precisa ser modelada em separado.

Marginalizar todos os caminhos define a probabilidade de um resultado especificado; não é uma instrução para enumerar cada caminho ao gerar uma amostra. A amostragem pode sortear a sequência inicial ruidosa, sortear o próximo estado em cada transição reversa especificada e retornar a string final. Uma execução realiza uma trajetória aleatória. A soma acima descreve a distribuição do ponto final. Calcular a probabilidade de uma string específica e sortear uma string são tarefas computacionais diferentes.

Um denoiser frequentemente prevê probabilidades de tokens limpos, enquanto a transição $K$ também depende do processo e da agenda de corrupção. Portanto, não podemos identificar automaticamente $K$ com uma única softmax por token. A atenção também pode se tornar bidirecional: posições podem ler o estado ruidoso disponível ao longo da sequência. Apenas remover uma máscara causal enquanto se pede à rede que copie tokens corretos visíveis vazaria alvos, em vez de definir uma tarefa válida de difusão. No [Módulo 12](module-12.md), o treinamento reconstrói tokens ocultos a partir de entradas corrompidas; de modo mais geral, o objetivo segue o processo direto de corrupção e a formulação do modelo reverso escolhidos. [D3PM](https://arxiv.org/abs/2107.03006) desenvolve esse cenário discreto.

Para tornar a marginalização concreta, considere uma **cadeia reversa especificada manualmente**, não um denoiser treinado. Duas posições binárias têm quatro strings possíveis: 00, 01, 10 e 11. A partir de dois símbolos MASK, a primeira transição produz $r=(0.18,0.42,0.12,0.28)$. A segunda transição mantém cada bit independentemente com probabilidade 0,8 e o inverte com probabilidade 0,2. Para strings que diferem em $h$ posições, a probabilidade de transição é $0.8^{2-h}0.2^h$. Multiplicar $rK$ resulta em $(0.2128,0.3472,0.1672,0.2728)$. Por exemplo, a probabilidade de 00 é $0.18\cdot0.64+0.42\cdot0.16+0.12\cdot0.16+0.28\cdot0.04=0.2128$. Isso soma quatro caminhos possíveis; não é a previsão do primeiro bit seguida da previsão do segundo.

A distinção é concreta nesta pequena cadeia. Para calcular a probabilidade de 00, somamos as contribuições das quatro strings intermediárias. Para gerar uma amostra, sortearíamos uma string intermediária da primeira transição e aplicaríamos a segunda transição ao estado escolhido. Repetir esse procedimento produz a distribuição dos resultados finais sem enumerar todos os caminhos em cada execução.

![Atenção, recorrência de espaço de estados e refinamento de sequência mantêm estados diferentes e avançam por tipos diferentes de etapa](assets/modern-llms/en/module-20/m20_families.svg)

*Figura 6. Um SSM pode manter um objetivo autorregressivo. Uma etapa de refinamento por difusão diz respeito à sequência inteira, cujas representações mutáveis geralmente impedem a reutilização de um cache KV comum, somente de acréscimo.*

Qualquer distribuição conjunta normalizada admite uma fatoração pela regra da cadeia em condicionais de tokens. Essa identidade não torna autorregressivo um amostrador de difusão: avaliar essas condicionais pode exigir marginalizar trajetórias ocultas. Arquitetura do denoiser, modelo probabilístico e algoritmo de amostragem são descrições relacionadas, mas não intercambiáveis.

## 20. A expressão final, com seu significado intacto

Retorne à configuração MiniLLM densa. Escreva $\mathcal T_G(H)=H+G(H)$ para a soma residual. É uma abreviação para a conexão de atalho já analisada, não uma camada adicional; aqui $G$ denota uma transformação, não um gradiente da Seção 11. Um bloco é então $\mathcal B_\ell=\mathcal T_{\mathcal F_\ell\circ N_{\gamma_{f,\ell}}}\circ\mathcal T_{\mathcal A_\ell\circ N_{\gamma_{a,\ell}}}$. As Seções 5–7 já expandiram todas as operações dentro de $\mathcal A$ e $\mathcal F$. A distribuição condicional é

$$
\boxed{p_\theta(x_t=v\mid x_{\lt t})=\left[\operatorname{softmax}\!\left(\left[N_{\gamma_o}\!\left((\mathcal B_L\circ\cdots\circ\mathcal B_1)(E[x_{\lt t}])\right)\right]_{t-1,:}U\right)\right]_v.}
$$

Leia-a de dentro para fora: busque embeddings do prefixo; aplique os blocos completamente definidos em ordem; normalize; selecione a última linha; projete para logits do vocabulário; normalize esses logits; tome o componente do token $v$. Uma passagem de treinamento mantém todas as linhas para suas previsões-alvo, em vez de selecionar apenas a última.

Multiplique as probabilidades condicionais para obter a probabilidade de uma sequência. Escolha uma função de perda e diferencie-a para treinar. Transforme a distribuição final em $q$ e selecione um token para gerar. O procedimento completo é expresso pelas seguintes equações conectadas:

$$
\boxed{\begin{aligned}p_\theta(x_{1:N}\mid x_0)&=\prod_{t=1}^{N}p_\theta(x_t\mid x_{\lt t}),\\
\mathcal L(\theta)&=-\frac{1}{\sum_t b_t}\sum_t b_t\log p_\theta(x_t\mid x_{\lt t}),\\
(\theta_s,m_s,v_s)&=\operatorname{AdamW}_s\!\left(\theta_{s-1},m_{s-1},v_{s-1},\nabla_\theta\mathcal L(\theta_{s-1})\right),\\
x_t&\sim q_\theta(\,\cdot\mid x_{\lt t})\quad\text{com os pesos fixos.}\end{aligned}}
$$

O operador AdamW inclui aqui a regra de clipping, o cronograma da taxa de aprendizado e os grupos de decaimento definidos na Seção 12. A última linha descreve amostragem; a decodificação gulosa substitui-a por argmax. Essas linhas não são executadas simultaneamente: o treinamento produz pesos novos, enquanto a geração usa um checkpoint escolhido.

Essas linhas compactas ainda descrevem o percurso numérico que seguimos: a Seção 9 forneceu probabilidades, a Seção 10 uma perda, a Seção 11 suas derivadas e a Seção 12 novos pesos. A geração da Seção 13 fecha um ciclo diferente, acrescentando um token selecionado sem atualizar aquelas matrizes. A notação final reúne essas relações, em vez de substituir a explicação de como funcionam.

A expressão agora tem escopo preciso. O MoE substitui $\mathcal F$ e acrescenta roteamento. Um SSM altera um bloco e seu estado carregado, mantendo o objetivo autorregressivo quando esse é o objetivo escolhido. A difusão usa uma trajetória de geração diferente e uma distribuição sobre estados ocultos de refinamento. A arquitetura especifica uma computação; escala, dados e otimização determinam o que seus parâmetros aprendem. A equação não prevê, por si só, o nível de capacidade do modelo, mas nos permite localizar cada operação, quantidade aprendida e algoritmo ao redor.

### Fontes e próximo passo prático

Os Módulos 3–9 e 12–14 contêm tratamentos detalhados dos mecanismos individuais. Descrições primárias incluem [Attention Is All You Need](https://arxiv.org/abs/1706.03762), [RMSNorm](https://arxiv.org/abs/1910.07467), [RoFormer](https://arxiv.org/abs/2104.09864), [GQA](https://arxiv.org/abs/2305.13245), [AdamW](https://arxiv.org/abs/1711.05101) e [DPO](https://arxiv.org/abs/2305.18290). Este módulo especifica uma configuração didática particular do MiniLLM; suas matrizes numéricas foram criadas para o exemplo em andamento.

Conclua com as [perguntas de autoavaliação](/courses/modern-llms/module-20/tests/). O primeiro percurso inclui as 13 perguntas sem rótulo; retorne a **20.11.1** após a passagem detalhada para trás da Seção 11 e a **20.15.1** após o roteador da Seção 15. Depois, revisite o [projeto final MiniLLM](/courses/modern-llms/module-20/notebooks/) e mapeie seu `config.json` para a equação. Uma mudança na quantidade de cabeças, no compartilhamento de embeddings ou no tipo de FFN agora deve corresponder a uma alteração explícita de dimensões, operações e parâmetros que você possa verificar computacionalmente.
