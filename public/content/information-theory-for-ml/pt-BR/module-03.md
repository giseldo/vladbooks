# Módulo 3. Entropia cruzada e divergência KL

> **Como ler este módulo.** As seções 3.1–3.7 formam o percurso principal. Começamos com log-loss, separamos a incerteza dos dados da incompatibilidade do modelo, levamos a decomposição à classificação e à modelagem de linguagem e terminamos com o gradiente em logits e a perplexidade. A seção 3.8 aprofunda matematicamente a direção da KL numa família de modelos restrita. A seção 3.9 mapeia aplicações; leia seletivamente e volte a ela quando inferência variacional, destilação e RLHF se tornarem relevantes.

## 3.1. O modelo retorna uma distribuição; o mundo, um resultado

Um modelo probabilístico raramente responde com uma única classe. Ele retorna uma distribuição. Tomar o `argmax` preserva o vencedor e descarta a maior parte da informação.

Considere dois classificadores de três classes:

$$q_A=(0.55,0.40,0.05),\qquad q_B=(0.95,0.04,0.01).$$

Ambos escolhem a primeira classe. Se ela for observada, o modelo $B$ recebe uma pontuação logarítmica muito melhor:

$$-\ln0.55\approx0.598,\qquad -\ln0.95\approx0.051.$$

Mas, se a segunda classe estiver correta, o cenário se inverte:

$$-\ln0.40\approx0.916,\qquad -\ln0.04\approx3.219.$$

Confiança ajuda quando aponta na direção certa e custa caro quando o modelo está confiantemente errado. É exatamente isso que a **perda logarítmica** (`log-loss`) mede. Para um resultado observado $y$,

$$\ell(q,y)=-\log q(y).$$

O logaritmo faz dois trabalhos ao mesmo tempo. Transforma o produto de probabilidades da sequência numa soma de perdas por token e penaliza fortemente um modelo que declarou quase impossível um evento observado.

Introduzimos agora os dois papéis que atravessam o módulo:

- $P$ é a distribuição que gera os dados;
- $Q_\theta$ é um modelo probabilístico com parâmetros $\theta$.

Em classificação, são distribuições condicionais $p(y\mid x)$ e $q_\theta(y\mid x)$; num modelo de linguagem autorregressivo, $p(x_t\mid x_{<t})$ e $q_\theta(x_t\mid x_{<t})$.

Não recebemos $P$ como uma tabela pronta. Observamos resultados individuais de $P$ e perguntamos, a cada vez: **quanta probabilidade o modelo atribuiu ao que de fato ocorreu?** Calcular a média dessas pontuações leva à entropia cruzada.

O Módulo 2 usou a entropia para quantificar a incerteza de uma distribuição. Agora temos duas distribuições, e a questão de engenharia passa a ser: **quanto da perda média é incerteza inevitável dos dados e quanto vem da incapacidade do modelo de representá-los?**

Salvo indicação em contrário, o alfabeto do percurso principal é finito. Denotamos a base do logaritmo por $b$: $b=2$ dá bits e $b=e$ dá nats. Bibliotecas de aprendizado profundo normalmente usam o logaritmo natural; por isso, perdas de treinamento costumam ser reportadas em nats.

A história tem dois passos. Shannon relacionou $-\log p$ ao comprimento informacional de uma mensagem; Kullback e Leibler formalizaram uma discrepância direcionada entre duas distribuições. O treinamento moderno por entropia cruzada combina essas ideias.

## 3.2. Entropia cruzada: a conta logarítmica média do modelo

Para distribuições $P=(p(x))$ e $Q=(q(x))$ no mesmo alfabeto, a **entropia cruzada** é

$$\boxed{H_b(P,Q)=\mathbb E_{X\sim P}[-\log_bq(X)]=-\sum_xp(x)\log_bq(x)}.$$

Leia cada argumento conforme seu papel:

- o primeiro, $P$, diz **de onde vêm os resultados e qual distribuição define a média**;
- o segundo, $Q$, diz **de quem são as probabilidades que aparecem dentro do logaritmo**.

A entropia cruzada é, portanto, direcionada: em geral, $H(P,Q)\ne H(Q,P)$. Trocar os argumentos muda o experimento, tanto a fonte dos eventos quanto o modelo avaliado.

### De perdas individuais a uma esperança

Se $x_1,\ldots,x_N$ são observações de $P$, a média amostral

$$\widehat L_b(Q)=-\frac1N\sum_{i=1}^N\log_bq(x_i)$$

estima $H_b(P,Q)$. Sob condições usuais, a lei dos grandes números faz a média amostral convergir à esperança populacional. Por isso, um laço de treinamento pode processar um exemplo de cada vez, embora a afirmação formal sobre a qualidade do modelo seja feita no nível da distribuição.

Para predição condicional — classificação, regressão probabilística ou previsão do próximo token — a quantidade natural é

$$H_P(Y\mid C;Q):=\mathbb E_{(C,Y)\sim P}[-\log q(Y\mid C)].$$

O ponto e vírgula separa a distribuição dos dados $P$ do preditor $Q$ avaliado. A seguir, chamaremos isso simplesmente de entropia cruzada condicional.

### Um rótulo é uma observação, não toda a lei condicional

Em aprendizado supervisionado, o rótulo-alvo $y$ costuma ser representado pelo vetor one-hot $e_y$. A perda por exemplo é

$$-\sum_{k=1}^K(e_y)_k\log q_k=-\log q_y.$$

Essa é uma representação conveniente do evento observado. Ela não transforma a verdadeira distribuição $P(Y\mid X=x)$ numa lei one-hot degenerada. A mesma entrada pode admitir anotações ambíguas, várias continuações válidas, ruído nos rótulos ou contexto oculto. Um conjunto de dados revela um resultado de cada vez; a distribuição emerge pela repetição e pela estrutura.

### Quando o modelo considera impossível um evento possível

Duas convenções de fronteira importam. Um resultado com massa zero sob $P$ não contribui:

$$0\log\frac0q:=0.$$

Mas, se $p(x)>0$ e $q(x)=0$, então

$$-p(x)\log q(x)=+\infty.$$

O modelo atribuiu probabilidade zero a um evento que ocorre, portanto sua conta logarítmica média é infinita. A condição de finitude é escrita $P\ll Q$: o suporte de $P$ deve estar contido no suporte de $Q$.

Com logits finitos, uma rede softmax atribui formalmente probabilidade positiva a todas as classes. Numericamente, porém, valores muito pequenos podem sofrer underflow e virar zero. Por isso, a entropia cruzada é calculada por uma forma estável de `log_softmax`, em vez de aplicar `softmax` e `log` separadamente.

## 3.3. Divergência KL: a parte da perda atribuída ao modelo

A entropia da fonte é

$$H_b(P)=-\sum_xp(x)\log_b p(x).$$

Somemos e subtraiamos $\log_b p(x)$ dentro da entropia cruzada:

$$\begin{aligned}H_b(P,Q)&=-\sum_xp(x)\log_bq(x)\\&=-\sum_xp(x)\log_bp(x)+\sum_xp(x)\log_b\frac{p(x)}{q(x)}.\end{aligned}$$

O segundo termo é a **divergência KL**, ou entropia relativa:

$$D_{\mathrm{KL},b}(P\|Q):=\sum_xp(x)\log_b\frac{p(x)}{q(x)}.$$

Daí vem a identidade central do módulo:

$$\boxed{H_b(P,Q)=H_b(P)+D_{\mathrm{KL},b}(P\|Q)}.$$

Leia a decomposição em palavras:

- $H(P)$ é a incerteza que permanece mesmo para um preditor ideal que conhece $P$;
- $D_{\mathrm{KL}}(P\|Q)$ é o custo adicional causado pela incompatibilidade entre o modelo $Q$ e a distribuição dos dados $P$.

Uma formulação compacta e útil é:

> **KL é a sobretaxa média por usar o modelo probabilístico errado.**

![](assets/information-theory-for-ml/en/module-03/M3_kl_geometry_EN.png)

KL não é uma métrica: é assimétrica e não precisa satisfazer a desigualdade triangular. Isso não é um defeito para otimização. O próprio problema é direcionado: os resultados vêm de $P$, enquanto $Q$ fornece as probabilidades.

### Por que a sobretaxa não é negativa

Se algum $x$ tem $p(x)>0$ e $q(x)=0$, a divergência KL é $+\infty$. Caso contrário, seja $\mathcal S=\{x:p(x)>0\}$ o suporte positivo e usemos $\ln u\le u-1$:

$$\begin{aligned}-D_{\mathrm{KL}}(P\|Q)&=\sum_{x\in\mathcal S}p(x)\ln\frac{q(x)}{p(x)}\\&\le\sum_{x\in\mathcal S}p(x)\left(\frac{q(x)}{p(x)}-1\right)\\&=\sum_{x\in\mathcal S}q(x)-1\\&\le0.\end{aligned}$$

Logo, $D_{\mathrm{KL}}(P\|Q)\ge0$. A igualdade exige tanto $q(x)=p(x)$ em $\mathcal S$ quanto ausência de massa de $Q$ fora de $\mathcal S$. Portanto,

$$D_{\mathrm{KL}}(P\|Q)=0\quad\Longleftrightarrow\quad P=Q.$$

Esta é a **desigualdade de Gibbs**. O Módulo 4 recuperará o mesmo resultado pela desigualdade de Jensen e pela desigualdade log-soma. Aqui, o mecanismo é o mais importante: a log-loss média se divide em um termo inevitável e um erro não negativo do modelo.

### Log-loss exige a distribuição inteira

A decomposição implica imediatamente

$$\mathbb E_{Y\sim P}[-\log q(Y)]\ge\mathbb E_{Y\sim P}[-\log p(Y)],$$

com mínimo único em $Q=P$. Portanto, log-loss é uma **regra de pontuação estritamente própria**: em esperança, declarar a distribuição verdadeira é o melhor, não apenas declarar a classe mais provável.

Isso é mais forte do que uma garantia de `argmax`. Dois preditores podem ter a mesma acurácia e entropias cruzadas diferentes, pois um distribui a probabilidade com mais fidelidade entre o resultado observado e as alternativas. Por isso, log-loss é útil quando importam probabilidades, calibração e decisões posteriores com custos de erro distintos.

### O que a máxima verossimilhança realmente faz

Para um modelo $q_\theta$, maximizar a verossimilhança equivale a minimizar a **log-verossimilhança negativa** (NLL) empírica. No nível populacional, o objetivo é

$$\min_\theta D_{\mathrm{KL}}(P\|Q_\theta),$$

pois $H(P)$ não depende de $\theta$.

Se a família de modelos contém $P$ e valem as condições estatísticas usuais, o ótimo populacional é a distribuição verdadeira. Se o modelo está mal especificado, escolhe a melhor **projeção KL** disponível:

$$\theta^*\in\arg\min_\theta D_{\mathrm{KL}}(P\|Q_\theta).$$

Isso não enfraquece o significado da máxima verossimilhança; expressa-o com precisão. O objetivo define qual aproximação é considerada melhor dentro da família escolhida. Dados finitos, qualidade da amostra e otimização determinam o quanto uma execução específica se aproxima dessa solução populacional.

## 3.4. O código errado: como a KL se torna bits extras

Em bits, a quantidade

$$\ell_Q(x)=-\log_2q(x)$$

é o comprimento informacional ideal do resultado $x$ sob o modelo $Q$. Se os símbolos reais vêm de $P$, a conta média é

$$\mathbb E_P[\ell_Q(X)]=H_2(P,Q).$$

Um código ideal ajustado à própria fonte teria comprimento informacional médio $H_2(P)$. A diferença é

$$H_2(P,Q)-H_2(P)=D_{\mathrm{KL},2}(P\|Q).$$

Isso dá à KL uma interpretação operacional: **o número médio de bits extras pagos quando dados de $P$ são codificados usando probabilidades do modelo $Q$**.

Um código de prefixo binário real precisa de comprimentos inteiros. A conexão permanece, com pequena sobrecarga. Um código de Shannon construído a partir de $Q$ usa

$$L_Q(x)=\left\lceil-\log_2q(x)\right\rceil,$$

logo

$$H_2(P,Q)\le\mathbb E_P[L_Q(X)]<H_2(P,Q)+1.$$

Para blocos de comprimento $n$, a sobrecarga é menor que um bit por bloco e, portanto, menor que $1/n$ bit por símbolo. Codificadores aritméticos e de faixa implementam essa ideia na prática. Assim, “KL são bits extras” não é apenas metáfora; é uma afirmação assintótica de engenharia.

### Exemplo diádico: mesma entropia, custo de incompatibilidade diferente

Sejam

$$P=\left(\frac12,\frac14,\frac18,\frac18\right),\qquad Q=\left(\frac18,\frac12,\frac14,\frac18\right).$$

As duas distribuições são diádicas, então seus comprimentos ideais são inteiros:

| resultado | $p(x)$ | $q(x)$ | $-\log_2p(x)$ | $-\log_2q(x)$ |
|---:|---:|---:|---:|---:|
| $x_1$ | $1/2$ | $1/8$ | 1 | 3 |
| $x_2$ | $1/4$ | $1/2$ | 2 | 1 |
| $x_3$ | $1/8$ | $1/4$ | 3 | 2 |
| $x_4$ | $1/8$ | $1/8$ | 3 | 3 |

As entropias são iguais:

$$H_2(P)=H_2(Q)=1.75\ \text{bits/símbolo}.$$

Mas o código ajustado a $Q$ custa especialmente caro para o evento mais frequente, $x_1$:

$$H_2(P,Q)=2.375,\qquad D_{\mathrm{KL},2}(P\|Q)=0.625\ \text{bit}.$$

Na direção inversa,

$$H_2(Q,P)=2.25,\qquad D_{\mathrm{KL},2}(Q\|P)=0.5\ \text{bit}.$$

Entropias iguais significam que as duas fontes têm a mesma incerteza média. Não significam que substituir um modelo pelo outro tenha o mesmo custo. A direção determina **quais eventos ocorrem com frequência e que preços o código incompatível lhes atribui**.

![](assets/information-theory-for-ml/en/module-03/M3_code_comparison_EN.png)

## 3.5. Uma fórmula para classificação e modelagem de linguagem

Sejam $C$ um contexto e $Y$ um rótulo ou próximo token. A log-loss condicional esperada é

$$\mathcal L(\theta)=\mathbb E_{(C,Y)\sim P}[-\log q_\theta(Y\mid C)].$$

Aplique a decomposição anterior a cada contexto e depois calcule a média sobre $C$:

$$\boxed{\mathcal L(\theta)=H_P(Y\mid C)+\mathbb E_{C\sim P}D_{\mathrm{KL}}\!\left(P(\cdot\mid C)\|Q_\theta(\cdot\mid C)\right)}.$$

A distinção entre incerteza da tarefa e erro do modelo fica explícita:

- $H_P(Y\mid C)$ é a ambiguidade do próximo resultado depois do contexto disponível;
- a KL condicional é a incompatibilidade média entre as distribuições verdadeiras e modeladas das continuações.

Se o mesmo contexto admitir várias respostas naturais, até um modelo ideal pode não alcançar perda zero em todo exemplo. Ele deve distribuir corretamente a probabilidade entre continuações válidas.

### Uma sequência autorregressiva

Para uma sequência de comprimento $T$,

$$p(x_{1:T})=\prod_{t=1}^Tp(x_t\mid x_{<t}),\qquad q_\theta(x_{1:T})=\prod_{t=1}^Tq_\theta(x_t\mid x_{<t}).$$

O logaritmo transforma o produto em soma:

$$-\log q_\theta(x_{1:T})=\sum_{t=1}^T-\log q_\theta(x_t\mid x_{<t}).$$

Depois de calcular a média,

$$\mathbb E_P[-\log q_\theta(X_{1:T})]=H_P(X_{1:T})+D_{\mathrm{KL}}(P_{1:T}\|Q_{\theta,1:T}).$$

A regra da cadeia da KL decompõe a incompatibilidade conjunta passo a passo:

$$\boxed{D_{\mathrm{KL}}(P_{1:T}\|Q_{\theta,1:T})=\sum_{t=1}^T\mathbb E_{X_{<t}\sim P}D_{\mathrm{KL}}\!\left(P(\cdot\mid X_{<t})\|Q_\theta(\cdot\mid X_{<t})\right)}.$$

Esta é a forma exata, em teoria da informação, do treinamento padrão de modelos de linguagem: cada token envia ao modelo uma conta logarítmica, e a NLL total soma essas contas ao longo da sequência.

### Teacher forcing: avaliar o modelo nos contextos em que os dados aparecem

Com `teacher forcing`, o contexto $X_{<t}$ vem dos dados. Isso torna o objetivo tratável e avalia diretamente as probabilidades condicionais do modelo em prefixos reais. São exatamente esses prefixos que ponderam os termos KL acima.

Durante a geração livre, o modelo passa gradualmente a criar os próprios contextos. Um erro inicial muda a entrada seguinte, depois a próxima, e a distribuição dos prefixos visitados pode se deslocar de $P$ em direção à distribuição induzida por $Q_\theta$. Portanto, NLL de validação com teacher forcing mede a qualidade do modelo condicional na distribuição dos dados, mas não substitui uma avaliação separada do comportamento nas trajetórias geradas pelo próprio modelo.

Esse limite é útil, não desanimador. Ele sugere um desenho de avaliação: NLL em dados retidos testa a modelagem probabilística dos dados; geração, cenários interativos e verificações de robustez testam o comportamento depois que o modelo acumula decisões próprias.

### O que o objetivo do próximo token promete

No nível populacional, o objetivo recompensa

$$Q_\theta(\cdot\mid C)\approx P(\cdot\mid C)$$

para contextos amostrados dos dados. É uma afirmação forte e precisa. Correção factual, abstenção útil e alinhamento de preferências surgem na medida em que os dados e a definição da tarefa os codificam. Recuperação de informação, ferramentas de verificação, ajuste fino por preferências e avaliações especializadas acrescentam sinais ausentes na NLL comum do próximo token.

NLL baixa é, portanto, uma propriedade fundamental de um modelo probabilístico de linguagem, mas não a única métrica de um sistema implantado.

## 3.6. Por que `CrossEntropyLoss` é tão conveniente para otimização

Suponha que a rede produza logits $z\in\mathbb R^K$, com probabilidades

$$q_j=\operatorname{softmax}(z)_j=\frac{e^{z_j}}{\sum_ke^{z_k}}.$$

Para uma distribuição-alvo $r=(r_1,\ldots,r_K)$, em que $r_j\ge0$ e $\sum_jr_j=1$, a perda de entropia cruzada é

$$\begin{aligned}\ell(z;r)&=-\sum_{j=1}^Kr_j\log q_j\\&=\log\sum_{k=1}^Ke^{z_k}-\sum_{j=1}^Kr_jz_j.\end{aligned}$$

Essa forma expõe a estrutura da otimização: `logsumexp` contabiliza todas as classes, enquanto o segundo termo eleva os logits segundo a distribuição-alvo.

A diferenciação dá uma das fórmulas mais úteis do aprendizado profundo:

$$\boxed{\frac{\partial\ell}{\partial z_j}=q_j-r_j}.$$

Para um alvo one-hot $r=e_y$,

$$\nabla_z\ell=q-e_y.$$

O modelo reduz os logits das classes às quais atribuiu mais probabilidade do que o alvo exige e eleva o logit da classe observada. A atualização já é escalada pelas probabilidades atuais; não é necessário acrescentar à mão um fator softmax separado.

A Hessiana é

$$\nabla_z^2\ell=\operatorname{diag}(q)-qq^\top.$$

Para todo vetor $v$,

$$v^\top\nabla_z^2\ell\,v=\sum_jq_jv_j^2-\left(\sum_jq_jv_j\right)^2=\operatorname{Var}_{J\sim q}(v_J)\ge0.$$

Logo, a entropia cruzada é convexa nos logits. Uma rede profunda ainda é não convexa em seus pesos, pois os logits são função não linear de muitas camadas de parâmetros.

### Forma numericamente estável

Calcular `softmax` e depois `log` separadamente não é seguro: exponenciais de logits grandes podem transbordar, enquanto probabilidades minúsculas podem sofrer underflow e virar zero. Use

$$\log\sum_ke^{z_k}=m+\log\sum_ke^{z_k-m},\qquad m=\max_kz_k.$$

Por isso, `nn.CrossEntropyLoss` e `F.cross_entropy` do PyTorch esperam **logits brutos e não normalizados**. Com alvos que são índices de classe, a operação fundida equivale a `log_softmax` seguida de NLL:

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[2.0, -1.0, 0.5]], requires_grad=True)
target = torch.tensor([2])

loss_fused = F.cross_entropy(logits, target)
loss_manual = F.nll_loss(F.log_softmax(logits, dim=-1), target)

assert torch.allclose(loss_fused, loss_manual)
loss_fused.backward()
```

A implementação fundida não é apenas mais rápida; ela preserva a escala numérica correta do cálculo.

### Uma API pode definir vários objetivos estatísticos

Com suavização de rótulos (`label smoothing`), o alvo one-hot é substituído, por exemplo, por

$$r=(1-\varepsilon)e_y+\varepsilon u,$$

em que $u$ é uma distribuição de suavização, frequentemente uniforme. O gradiente dos logits continua sendo $q-r$, mas o ótimo populacional passa a corresponder à distribuição condicional suavizada. Isso é uma regularização deliberada, não NLL comum sobre as observações one-hot originais.

Pesos de classe alteram o custo relativo dos erros. `ignore_index`, mascaramento e modo `reduction` determinam quais elementos entram na média e com qual normalização. Portanto, o nome `CrossEntropyLoss` não especifica por completo o risco estatístico: importam alvos, pesos, máscaras e normalização.

A perplexidade por token normalmente é calculada com a NLL média sem suavização e sem pesos, sobre exatamente os tokens-alvo incluídos pelo protocolo de avaliação.

## 3.7. Perplexidade: voltando da escala logarítmica

NLL é conveniente para somar e otimizar, mas sua escala logarítmica nem sempre é intuitiva. A **perplexidade** (PPL) eleva a perda média de volta a uma escala multiplicativa.

Para $N$ alvos observados,

$$\widehat L_b=-\frac1N\sum_{i=1}^N\log_bq_i(y_i),$$

e

$$\boxed{\operatorname{PPL}=b^{\widehat L_b}}.$$

Se a NLL é medida em nats, $\operatorname{PPL}=e^{\widehat L}$; em bits, $\operatorname{PPL}=2^{\widehat L_2}$. A forma equivalente é especialmente informativa:

$$\operatorname{PPL}=\left(\prod_{i=1}^N\frac1{q_i(y_i)}\right)^{1/N}.$$

PPL é, portanto, **a média geométrica das probabilidades recíprocas que o modelo atribuiu aos alvos observados**.

### Um exemplo pequeno

Suponha que o modelo atribua aos tokens observados as probabilidades $1/2$, $1/4$ e $1/8$. A NLL média em bits é

$$\widehat L_2=\frac{1+2+3}{3}=2,$$

portanto

$$\operatorname{PPL}=2^2=4.$$

O mesmo resultado vem da média geométrica:

$$(2\cdot4\cdot8)^{1/3}=4.$$

A expressão “número efetivo de escolhas equiprováveis” é exata quando o modelo é realmente uniforme sobre o mesmo número de resultados em cada etapa. Para uma distribuição geral, é uma escala útil, não uma contagem literal de candidatos.

### PPL e entropia preditiva respondem a perguntas diferentes

A entropia preditiva do modelo no contexto $c$ é

$$H(Q_\theta(\cdot\mid c))=-\sum_yq_\theta(y\mid c)\log q_\theta(y\mid c).$$

Ela mede quão espalhada está a distribuição do próprio modelo. NLL e PPL observam a probabilidade do resultado **que de fato ocorreu**.

Assim, um modelo confiante pode ter entropia preditiva muito baixa e PPL enorme se estiver confiante na resposta errada. Inversamente, um contexto objetivamente ambíguo pode ter entropia alta e boa NLL esperada quando a massa de probabilidade está corretamente distribuída entre continuações válidas.

![](assets/information-theory-for-ml/en/module-03/M3_ppl_vs_entropy_EN.png)

No nível populacional, a decomposição da seção 3.5 dá $\mathcal L(\theta)\ge H_P(Y\mid C)$, com igualdade para um preditor condicional ideal. O mínimo numa família restrita pode ser maior. Uma estimativa finita de validação é aleatória e às vezes pode ficar abaixo da esperança; por isso, um único valor de validação ou uma assíntota extrapolada de uma lei de escala não deve ser automaticamente chamada de “entropia verdadeira da linguagem”.

### Comparar perplexidades

PPL depende do que conta como evento de predição. Tokenizadores diferentes dividem a mesma cadeia de formas diferentes, então perplexidades por token não são diretamente comparáveis entre tokenizadores.

Uma comparação sólida exige ao menos:

- o mesmo corpus e pré-processamento;
- o mesmo tokenizador;
- o mesmo comprimento e política de contexto;
- a mesma máscara de alvos e normalização.

Bits por byte ou por caractere fornecem uma unidade física comum e melhoram a comparabilidade, embora a composição do corpus e o protocolo de contexto continuem fazendo parte do experimento. O Módulo 6 tornará literal essa ligação: um modelo probabilístico vira compressor, e a NLL vira comprimento mensurável de arquivo.

## 3.8. Aprofundamento matemático: por que a direção da KL muda a resposta

> **Opcional na primeira leitura.** Para o percurso principal, basta saber que a máxima verossimilhança minimiza $D(P\|Q)$ e que a direção importa sobretudo quando a família de modelos não representa a distribuição-alvo exatamente.

Agora passamos de somas a densidades:

$$D_{\mathrm{KL}}(P\|Q)=\int p(x)\log\frac{p(x)}{q(x)}\,dx.$$

Nesta seção, chamaremos $D_{\mathrm{KL}}(P\|Q)$ de **KL direta**, do alvo $P$ para a aproximação $Q$, e $D_{\mathrm{KL}}(Q\|P)$ de **KL reversa**. A terminologia depende de qual distribuição é considerada alvo; por isso, a ordem dos argumentos importa mais que o rótulo.

As duas direções calculam médias em lugares diferentes:

- a KL direta calcula esperança sob $P$: toda região que contém dados tem peso;
- a KL reversa calcula esperança sob $Q$: o modelo paga sobretudo pelas regiões em que ele próprio coloca massa.

Se todas as distribuições forem permitidas e $P$ puder ser representada exatamente, as duas direções têm o mesmo mínimo, $Q=P$. A diferença aparece quando há **má especificação do modelo**.

### Exemplo canônico: dois picos e uma gaussiana

Seja a densidade-alvo

$$p(x)=\tfrac12\mathcal N(x;-3,1)+\tfrac12\mathcal N(x;3,1),$$

enquanto o modelo está restrito a uma única gaussiana $q_{\mu,\sigma}(x)=\mathcal N(x;\mu,\sigma^2)$.

#### KL direta: é preciso explicar os dois picos

Para $P$ fixo, minimizar $D(P\|Q_{\mu,\sigma})$ equivale a minimizar

$$-\mathbb E_P[\log q_{\mu,\sigma}(X)]=\frac12\log(2\pi\sigma^2)+\frac{\mathbb E_P[(X-\mu)^2]}{2\sigma^2}.$$

A gaussiana ótima iguala a média e a variância de $P$:

$$\mu^*=\mathbb E_P[X]=0,\qquad(\sigma^*)^2=\operatorname{Var}_P(X)=1+3^2=10.$$

Assim, $\mu^*=0$ e $\sigma^*=\sqrt{10}\approx3.162$. O modelo cobre os dois modos e inevitavelmente também coloca massa entre eles. Nesta família, esse comportamento costuma ser descrito como **cobertura de modos** ou **busca pela média**.

#### KL reversa: selecionar uma região segura pode custar menos

Para

$$\min_{\mu,\sigma}D_{\mathrm{KL}}(Q_{\mu,\sigma}\|P),$$

não há solução fechada. A otimização numérica encontra dois mínimos globais simétricos próximos de

$$\mu^*\approx\pm2.984,\qquad\sigma^*\approx1.023.$$

Cada um se ajusta bem a um modo e quase ignora o outro: o padrão canônico de **busca por modo**.

O cenário é mais rico do que o slogan. Há também um mínimo local central mais amplo, próximo de $\mu\approx0$ e $\sigma\approx2.744$, mas seu valor de KL reversa é maior. Inicialização, parametrização e otimizador afetam qual solução é encontrada.

![](assets/information-theory-for-ml/en/module-03/M3_mode_seek_cover_EN.png)

Quando os suportes contêm zeros exatos, a direção pode gerar penalidades infinitas: $D(P\|Q)$ proíbe $Q=0$ onde $P$ tem massa; $D(Q\|P)$ proíbe massa de $Q$ onde $P=0$. No exemplo gaussiano, todas as densidades são positivas na reta real, então a diferença aparece mesmo sem zeros exatos — pelas diferentes ponderações das esperanças e pela família restrita.

O slogan “a direta cobre, a reversa seleciona um modo” é uma heurística forte e útil. Não é um teorema universal sobre toda arquitetura, divergência e execução de otimização.

## 3.9. Mapa de objetivos KL em aprendizado de máquina

> **Seção de referência.** A mesma matemática aparece em várias funções. Em cada exemplo, identifique primeiro o argumento inicial da KL, o segundo e a distribuição usada para amostrar os contextos.

### Máxima verossimilhança e modelagem de linguagem

A NLL comum nos dados minimiza $D_{\mathrm{KL}}(P_{\mathrm{dados}}\|Q_\theta)$ — mais precisamente, a KL condicional média nos contextos dos dados. Essa é a conclusão exata da seção 3.5. A intuição de cobertura de modos pode ajudar em famílias restritas, mas o comportamento observado num LLM grande também depende de dados finitos, arquitetura, decodificação, pós-treinamento e distribuição de implantação.

### Inferência variacional

Para um modelo de variáveis latentes, a identidade ELBO padrão é

$$\log p_\theta(x)=\operatorname{ELBO}(x)+D_{\mathrm{KL}}\bigl(q_\phi(z\mid x)\|p_\theta(z\mid x)\bigr).$$

Com o modelo generativo fixo, maximizar o ELBO em relação a $q_\phi$ minimiza a KL reversa até a posterior. Uma família variacional restrita pode sub-representar alguns modos da posterior.

**Colapso da posterior** em VAE é outro fenômeno. Costuma designar o regime em que $q_\phi(z\mid x)\approx p(z)$, de forma que a variável latente carrega pouca informação sobre $x$. Subcobertura de modos e colapso da posterior podem aparecer no mesmo sistema, mas não são dois nomes para o mesmo efeito.

### Destilação de conhecimento

A destilação clássica com alvos suaves minimiza $H(P_T,P_S)$, equivalente, para um professor fixo, a $D_{\mathrm{KL}}(P_T\|P_S)$. O aluno recebe não apenas a classe vencedora, mas também as probabilidades relativas das demais — o `dark knowledge` do professor.

Num modelo autorregressivo surge outra escolha: **quais prefixos** definem a comparação? O treinamento num conjunto fixo usa prefixos dos dados ou gerações do professor. Generalized Knowledge Distillation (GKD) acrescenta sequências geradas pela própria política do aluno e permite divergências alternativas. Isso separa dois eixos de projeto: a distribuição dos contextos e a discrepância local entre professor e aluno.

### Aprendizado por preferências regularizado por KL

Um objetivo idealizado para um prompt $x$ é

$$\max_\pi\left\{\mathbb E_{y\sim\pi(\cdot\mid x)}[r(x,y)]-\beta D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\|\pi_{\mathrm{ref}}(\cdot\mid x)\bigr)\right\}.$$

A recompensa puxa a política na direção das respostas preferidas, enquanto a KL atribui um custo ao afastamento da política de referência. O coeficiente $\beta$ regula a troca entre essas forças. O Módulo 8 resolverá exatamente este problema variacional e obterá uma inclinação exponencial da distribuição de referência.

O PPO prático também inclui um objetivo de gradiente de política, clipping, amostragem e controle aproximado do desvio da política; não é definido por um único termo KL. DPO deriva do mesmo cenário regularizado por KL, mas otimiza uma perda de classificação de preferências pareadas. Sua ligação com KL está no modelo e na derivação subjacentes, não numa penalidade KL explícita calculada em cada minibatch.

## 3.11. Referências e fontes primárias

1. C. E. Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf), *Bell System Technical Journal*, 1948.
2. S. Kullback e R. A. Leibler, [*On Information and Sufficiency*](https://doi.org/10.1214/aoms/1177729694), *Annals of Mathematical Statistics*, 22(1):79–86, 1951.
3. T. M. Cover e J. A. Thomas, [*Elements of Information Theory*](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X), 2.ª ed., Wiley, 2006.
4. T. Gneiting e A. E. Raftery, [*Strictly Proper Scoring Rules, Prediction, and Estimation*](https://doi.org/10.1198/016214506000001437), *JASA*, 102(477):359–378, 2007.
5. D. M. Blei, A. Kucukelbir e J. D. McAuliffe, [*Variational Inference: A Review for Statisticians*](https://arxiv.org/abs/1601.00670), *JASA*, 2017.
6. G. Hinton, O. Vinyals e J. Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531), 2015.
7. R. Agarwal et al., [*On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*](https://arxiv.org/abs/2306.13649), 2023.
8. L. Ouyang et al., [*Training Language Models to Follow Instructions with Human Feedback*](https://arxiv.org/abs/2203.02155), 2022.
9. R. Rafailov et al., [*Direct Preference Optimization: Your Language Model Is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290), 2023.
10. J. He et al., [*Lagging Inference Networks and Posterior Collapse in Variational Autoencoders*](https://arxiv.org/abs/1901.05534), 2019.
11. Documentação do PyTorch: [`torch.nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) e [`torch.nn.functional.cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html).
