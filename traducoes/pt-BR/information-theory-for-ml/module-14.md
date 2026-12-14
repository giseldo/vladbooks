# Módulo 14. Visão computacional pela teoria da informação

> **Como ler este módulo.** Este módulo bônus é para leitores que trabalham com imagens, modelos multimodais e sistemas de visão computacional implantados. O percurso principal são as seções 14.1–14.8. Começa pela ligação mais literal à teoria da informação — comprimir uma imagem num fluxo real de bits — e passa à qualidade perceptual, modelos de difusão, CLIP, aprendizado visual auto-supervisionado e compressão do próprio modelo. A seção 14.9 aprofunda, opcionalmente, a contabilidade exata de taxa num codec com hiperprior e identidades Gaussianas de denoising.

## 14.1. Por que visão computacional é um bom banco de testes para teoria da informação

Considere uma imagem RGB comum de $1024\times1024$, com oito bits por canal. Em formato bruto, ocupa

$$1024\cdot1024\cdot3\cdot8=25\,165\,824$$

bits, exatamente 3 MiB. No entanto, a mesma imagem pode cumprir vários papéis bem diferentes num sistema de visão:

- ser **armazenada ou transmitida**, gastando bits enquanto toleramos distorção controlada;
- ser observada com ruído e **restaurada** com a maior precisão possível;
- ser mapeada a uma **representação** compacta para classificação, recuperação, segmentação ou controle;
- por fim, o próprio modelo precisa ser **implantado** sob limites de memória, largura de banda, latência e energia.

Os quatro cenários usam palavras como compressão, informação, ruído e gargalo. Seus significados matemáticos não são iguais.

Num codec de imagem aprendido, a ligação com Shannon é operacional: há uma fonte, um símbolo quantizado, um modelo probabilístico de entropia, um codificador e um arquivo cujo tamanho pode ser contado. Em difusão, identidades Gaussianas exatas conectam médias posteriores, scores e informação mútua, mas não especificam a arquitetura nem o algoritmo completo de amostragem. Em CLIP e aprendizado auto-supervisionado, grandezas informacionais ajudam a interpretar o jogo de treinamento, mas não tornam todo codificador um Information Bottleneck ótimo. Em quantização de pesos, a analogia taxa-distorção só é útil depois de declarar qual taxa é medida fisicamente e qual erro é tratado como distorção.

Esta escala de exatidão é mais útil que um catálogo de métodos:

| Cenário | O que é definido com precisão | O que ainda cabe ao engenheiro escolher |
|---|---|---|
| Compressão de imagens | fluxo de bits, decodificador, medida de distorção | arquitetura, modelo de entropia, latência |
| Denoising e difusão | canal Gaussiano, ótimo de MSE, identidades de score | cronograma de ruído, parametrização, amostrador |
| CLIP e SSL | jogo de treinamento e perda substituta | aumentações, negativos, tarefa posterior |
| Compressão de modelo | formato numérico e orçamento de recursos | distorção funcional relevante |

![](assets/information-theory-for-ml/en/module-14/M14_big_picture_EN.png)

O hábito central deste módulo é simples:

> **Antes de invocar informação, nomeie as variáveis aleatórias, o código ou observação e o critério pelo qual o erro é cobrado.**

Com esse hábito, muitas analogias ambiciosas ficam mais estreitas e úteis.

## 14.2. Compressão de imagem aprendida: modelos de entropia e fluxos reais de bits

Começamos onde a ligação à teoria da informação pode ser verificada literalmente: armazenar uma imagem e reconstruí-la a partir do arquivo resultante.

Um codec aprendido constrói uma representação latente $Y=g_a(X)$, quantiza-a como $\widehat Y=Q(Y)$ e reconstrói a imagem como $\widehat X=g_s(\widehat Y)$. Aqui $g_a$ é a transformação de análise e $g_s$ a transformação de síntese. Seus papéis lembram as transformadas direta e inversa de um codec clássico, mas ambas são aprendidas a partir de dados.

Um tensor latente ainda não é um arquivo comprimido. Para emitir um fluxo de bits, o codificador precisa de probabilidades para seus símbolos discretos. Suponha que o modelo de entropia atribua $p_\psi(\widehat y)$ a determinado latente. Um codificador aritmético ou de intervalo pode transmiti-lo em aproximadamente $-\log_2p_\psi(\widehat y)$ bits, mais sobrecarga finita de término, cabeçalhos e aritmética de precisão finita.

Vale ler a fórmula literalmente. Se a conta média do modelo for $0.25$ bit por pixel, uma imagem de $1024\times1024$ exige idealmente $0.25\cdot1024^2=262\,144$ bits, ou 32 KiB. Já não é metáfora para “representação compacta”, mas um número comparável ao tamanho físico do arquivo.

### Objetivo taxa-distorção

Um objetivo padrão de treino é

$$\boxed{\mathcal L=\underbrace{\mathbb E[-\log_2p_\psi(\widehat Y)]}_{R:\ \text{taxa esperada}}+\lambda\underbrace{\mathbb E[d(X,\widehat X)]}_{D:\ \text{distorção}}}.$$

O multiplicador $\lambda$ define a taxa de troca entre bits e qualidade da reconstrução. Valores diferentes de $\lambda$ produzem pontos de operação diferentes numa curva empírica de taxa-distorção.

É aqui que a frase “a rede aprende a comprimir” ganha sentido matemático concreto. O modelo probabilístico não apenas regulariza o latente: sua pontuação logarítmica conduz o codificador de entropia. Os primeiros codecs aprendidos ponta a ponta otimizavam exatamente neste cenário conjunto a transformação de análise, o modelo de entropia e a transformação de síntese. ([Ballé, Laparra e Simoncelli, 2017](https://arxiv.org/abs/1611.01704))

![](assets/information-theory-for-ml/en/module-14/M14_neural_codec_EN.png)

### Treinar através de quantização não diferenciável

Arredondamento é conveniente para um arquivo e inconveniente para um gradiente. Uma aproximação comum o substitui durante o treino por ruído uniforme aditivo: $\widetilde Y=Y+U$, com $U_i\sim\operatorname{Unif}(-1/2,1/2)$.

A densidade contínua de $\widetilde Y$ é treinada para que sua massa num intervalo de quantização unitário aproxime a probabilidade do símbolo discreto final. Isso fornece um objetivo substituto suave.

Mas uma aproximação continua sendo aproximação. A avaliação final deve usar arredondamento real, as tabelas de probabilidade efetivas e um codificador de entropia real. O objetivo contínuo pode prever bem a taxa sem corresponder a cada arquivo emitido até o último bit.

### Hiperpriors: às vezes vale descrever primeiro o contexto

Compare uma área lisa de céu com folhagem densa. O tensor latente principal tem o mesmo formato nas duas imagens, mas a escala e variabilidade locais esperadas dos coeficientes diferem. Um único modelo totalmente fatorado precisa descrever ambos os regimes com uma regra só.

Uma hiperprior transmite um latente auxiliar $\widehat Z=Q(h_a(Y))$, que ajuda o decodificador a prever parâmetros da distribuição do latente principal $p_\theta(\widehat y\mid\widehat z)$. A taxa total do modelo é

$$\boxed{R=\mathbb E[-\log_2p_\psi(\widehat Z)]+\mathbb E[-\log_2p_\theta(\widehat Y\mid\widehat Z)]}.$$

A intuição é direta: gastam-se alguns bits descrevendo o regime local e então codifica-se melhor uma coleção grande de símbolos principais. A hiperprior de escala foi introduzida precisamente como informação lateral aprendida sobre estatísticas latentes que variam espacialmente. ([Ballé et al., 2018](https://arxiv.org/abs/1802.01436))

![](assets/information-theory-for-ml/en/module-14/M14_hyperprior_accounting_EN.png)

Há uma afirmação excessiva a evitar. A regra da cadeia não diz que introduzir $Z$ reduz magicamente a entropia fundamental de $Y$: $H(\widehat Y,\widehat Z)=H(\widehat Y)+H(\widehat Z\mid\widehat Y)\ge H(\widehat Y)$.

O ganho prático compara **classes de modelos restritas**. Uma prior fatorada simples pode não captar dependências em $\widehat Y$, enquanto um modelo condicional com hiperprior pode reduzir tanto a incompatibilidade que a economia no fluxo principal supera o custo de $\widehat Z$. A seção 14.9 expressa esse equilíbrio como decomposição KL exata.

### Modelos de contexto: menos bits, mais dependência sequencial

Outra forma de melhorar o modelo de entropia é usar símbolos já decodificados: $p(\widehat y_i\mid\widehat y_{<i},\widehat z)$. Esse contexto pode reduzir a entropia cruzada explorando dependências locais. Priors hierárquicas e autorregressivas são complementares; modelos que as combinam demonstraram exatamente isso. ([Minnen, Ballé e Toderici, 2018](https://arxiv.org/abs/1809.02736))

O custo é a decodificação sequencial: o símbolo $i$ depende dos anteriores. Um modelo probabilístico melhor, portanto, não é automaticamente um codec melhor para implantação. Sistemas modernos trocam explicitamente precisão de modelagem por paralelismo e latência.

Uma comparação séria de codecs deve relatar ao menos bits reais por pixel, medida de distorção, latência de codificação e decodificação, memória máxima, custo do modelo e informação lateral, compatibilidade do fluxo de bits e reprodutibilidade.

A teoria da informação fornece o objetivo central. A engenharia determina o preço de realizá-lo.

## 14.3. Distorção e qualidade perceptual

Um problema de taxa-distorção precisa escolher $d(x,\widehat x)$. Em visão computacional, essa escolha fica especialmente visível: decide o que o codec ou sistema de restauração conta como erro.

Suponha que duas texturas finas sejam igualmente plausíveis dada uma observação ruidosa. O erro quadrático prefere sua média condicional. Matematicamente, isso está correto: a média posterior minimiza MSE. Visualmente, a média entre duas texturas pode ficar borrada e não se parecer com nenhuma.

Isso separa três perguntas: quão próxima a reconstrução está desta imagem-fonte específica; quão semelhante é o par num espaço de atributos aprendido; e quão próxima a distribuição das reconstruções está da distribuição de imagens naturais. Uma única métrica raramente responde às três.

### MSE e PSNR: fidelidade de pixels

O erro quadrático médio é $\operatorname{MSE}(x,\widehat x)=\frac1N\|x-\widehat x\|_2^2$. Para uma faixa fixa de pixels, PSNR é transformação monotônica do MSE. Essas medidas são estáveis e interpretáveis quando a fidelidade numérica dos pixels importa.

A limitação não é que sejam “ruins”, mas que respondem a uma pergunta estreita. Em imagens médicas, astronomia ou sensoriamento remoto, fidelidade de pixels pode ser mais importante que plausibilidade visual. Para uma miniatura de rede social, o objetivo do produto pode ser diferente.

### LPIPS: distância no espaço de atributos para um par de imagens

LPIPS compara atributos normalizados de várias camadas de uma rede profunda. Esquematicamente,

$$d_{\mathrm{LPIPS}}(x,\widehat x)=\sum_l\|w_l\odot(F_l(x)-F_l(\widehat x))\|_2^2.$$

Seus pesos foram calibrados com julgamentos perceptuais humanos e, nos benchmarks correspondentes, alinharam-se a esses julgamentos melhor que várias métricas tradicionais de pixels. ([Zhang et al., 2018](https://arxiv.org/abs/1801.03924))

É preciso nomear corretamente o objeto: LPIPS é distância **entre um par particular de imagens** num espaço de atributos escolhido. Não é MMD, divergência f nem comparação de duas distribuições de imagens.

### FID: comparação de distribuições no espaço de atributos

Um gerador ou codec generativo suscita outra pergunta: o conjunto de reconstruções se parece com amostras da distribuição real dos dados?

FID aproxima as duas distribuições de atributos Inception por Gaussianas e calcula sua distância $W_2$ ao quadrado:

$$\operatorname{FID}=\|\mu_r-\mu_g\|_2^2+\operatorname{Tr}\left(\Sigma_r+\Sigma_g-2(\Sigma_r^{1/2}\Sigma_g\Sigma_r^{1/2})^{1/2}\right).$$

É uma estatística de conjunto. FID bom não garante que uma reconstrução específica preservou um detalhe da fonte correspondente. Inversamente, MSE baixo para pares individuais não garante que a distribuição das saídas pareça realista. FID foi introduzida por Heusel et al. ([2017](https://arxiv.org/abs/1706.08500)).

### Taxa-distorção-percepção

Blau e Michaeli acrescentaram uma restrição distributiva explícita à restrição clássica de distorção:

$$\boxed{R(D,P)=\inf_{P_{\widehat X\mid X}}I(X;\widehat X)}$$

sujeito a $\mathbb E[d(X,\widehat X)]\le D$ e $\mathcal D(P_X,P_{\widehat X})\le P$. Sem a restrição perceptual, volta-se à teoria comum de taxa-distorção. Se as reconstruções precisam ser fiéis às entradas individuais e estatisticamente realistas, a região alcançável geralmente diminui. Melhor percepção precisa ser paga em taxa, distorção ou ambas. ([Blau e Michaeli, 2019](https://arxiv.org/abs/1901.07821))

![](assets/information-theory-for-ml/en/module-14/M14_rdp_frontier_EN.png)

Não há fórmula aditiva universal aplicável a toda fonte e toda métrica. A fronteira depende da fonte, medida de distorção, discrepância entre distribuições, aleatoriedade disponível e modelo operacional de codificação.

### O que um decodificador generativo oferece

Num cenário ambíguo, um decodificador MSE tende à média posterior. Um decodificador generativo pode escolher uma realização plausível de uma distribuição condicional. A textura pode parecer mais convincente, enquanto detalhes específicos podem diferir da fonte.

HiFiC demonstrou uma versão prática dessa troca combinando termos de taxa, distorção, percepção e adversarial, e avaliando reconstruções numericamente e num estudo com usuários. ([Mentzer et al., 2020](https://arxiv.org/abs/2006.09965))

![](assets/information-theory-for-ml/en/module-14/M14_metric_taxonomy_EN.png)

A conclusão correta não é que codec generativo seja “melhor em geral”. Ele implementa outro contrato de produto. Se inventar detalhes é perigoso, realismo não substitui fidelidade. Se a prioridade é plausibilidade visual a taxa extremamente baixa, precisão estrita de pixels pode ser um uso ruim do orçamento.

## 14.4. Modelos de difusão: ruído Gaussiano, denoising e I–MMSE

A difusão pode parecer distante de codificação de fonte. Seu processo direto, porém, é uma família de canais Gaussianos em diferentes razões sinal-ruído.

Seja $X_t=\alpha_tX_0+\sigma_t\varepsilon$, com $\varepsilon\sim\mathcal N(0,I)$. Dividindo por $\sigma_t$, obtemos $Y_\gamma=X_t/\sigma_t=\sqrt\gamma X_0+N$, com $\gamma=\alpha_t^2/\sigma_t^2$. Cada nível de ruído é o mesmo sinal observado numa SNR diferente.

### O que MSE de fato aprende

Se uma rede prevê a imagem limpa minimizando $\mathbb E\|X_0-f_\theta(X_t,t)\|^2$, o ótimo populacional é a média condicional $\boxed{f^*(x_t,t)=\mathbb E[X_0\mid X_t=x_t]}$.

Se prevê o ruído pela perda $\mathbb E\|\varepsilon-\varepsilon_\theta(X_t,t)\|^2$, o ótimo é $\varepsilon^*(x_t,t)=\mathbb E[\varepsilon\mid X_t=x_t]$.

Isso não é milagre específico de difusão. A média condicional é o preditor ótimo usual sob erro quadrático. O poder da difusão vem de resolver esses problemas numa escada ou contínuo de níveis de ruído.

### De um denoiser ao score

Para corrupção Gaussiana,

$$\boxed{\nabla_{x_t}\log p_t(x_t)=\frac{\alpha_t\mathbb E[X_0\mid x_t]-x_t}{\sigma_t^2}=-\frac1{\sigma_t}\mathbb E[\varepsilon\mid x_t]}.$$

Dados $\alpha_t$ e $\sigma_t$, média posterior, preditor ótimo de ruído e score são parametrizações equivalentes da mesma informação condicional.

Um único denoiser MMSE ainda não é um gerador. Uma SDE reversa no tempo, ou a EDO associada, usa o campo de score em todos os níveis de ruído para mover um ponto aleatório de uma distribuição-base simples em direção à distribuição dos dados. O score determina a dinâmica reversa em modelos generativos baseados em score. ([Song et al., 2021](https://arxiv.org/abs/2011.13456))

### I–MMSE: quanta informação um incremento de SNR compra

Para $Y_\gamma=\sqrt\gamma X+N$ e informação mútua em nats,

$$\boxed{\frac{d}{d\gamma}I(X;Y_\gamma)=\frac12\operatorname{mmse}(\gamma)}.$$

Aqui, $\operatorname{mmse}(\gamma)=\mathbb E\|X-\mathbb E[X\mid Y_\gamma]\|^2$.

A identidade vale para uma classe ampla de distribuições de entrada com segundo momento finito. ([Guo, Shamai e Verdú, 2005](https://arxiv.org/abs/cs/0412108)) Sua forma integral é especialmente clara:

$$I(X;Y_{\gamma_2})-I(X;Y_{\gamma_1})=\frac12\int_{\gamma_1}^{\gamma_2}\operatorname{mmse}(\gamma)\,d\gamma.$$

Quando o sinal continua difícil de estimar, um pequeno aumento de SNR compra quantidade perceptível de informação. Quando o erro posterior já é pequeno, SNR adicional contribui menos.

![](assets/information-theory-for-ml/en/module-14/M14_diffusion_immse_EN.png)

### Onde a explicação termina

Essas identidades realmente conectam ruído Gaussiano, denoising, scores e informação mútua. Não escolhem o formato do cronograma de ruído, pesos da perda entre níveis de ruído, número de etapas de amostragem, solucionador numérico, arquitetura U-Net ou Transformer, condicionamento nem mecanismos de guidance.

Variational Diffusion Models mostrou que o limite variacional em tempo contínuo pode ser expresso em termos de SNR e que, para SNRs terminais fixas, sua esperança é invariante ao formato detalhado do cronograma, embora o cronograma ainda afete variância do estimador, discretização e otimização. ([Kingma et al., 2021](https://arxiv.org/abs/2107.00630))

Este é um papel representativo da teoria da informação em ML moderno: fornece um esqueleto estrutural exato sem substituir todo o problema de projeto.

## 14.5. CLIP e alinhamento contrastivo entre imagem e texto

CLIP propõe uma tarefa simples e escalável: dada uma imagem, identificar sua legenda correspondente entre os textos de um lote e, simetricamente, identificar a imagem correspondente a cada texto.

Sejam $z_i^I=f_I(x_i)$, $z_j^T=f_T(y_j)$, e seja $s(z_i^I,z_j^T)$ a similaridade cosseno ou produto interno entre representações normalizadas. Uma metade do objetivo simétrico é

$$\ell_{I\to T}^{(i)}=-\log\frac{\exp(s(z_i^I,z_i^T)/\tau)}{\sum_{j=1}^{K}\exp(s(z_i^I,z_j^T)/\tau)}.$$

O codificador visual é, portanto, treinado para distinguir a correspondência correta de texto entre candidatos. É um jogo de classificação contrastiva, não reconstrução de pixels. ([Radford et al., 2021](https://arxiv.org/abs/2103.00020))

![](assets/information-theory-for-ml/en/module-14/M14_clip_contrastive_EN.png)

### Conexão com InfoNCE

Sob o esquema de amostragem padrão — um par positivo da distribuição conjunta e $K-1$ negativos independentes da marginal — obtém-se $I(Z_I;Z_T)\ge\log K-\mathcal L_{\mathrm{NCE}}$.

É uma conexão substancial. A classificação contrastiva empurra o crítico para uma razão de densidades entre conjunta e produto, e a qualidade do crítico fornece um limite inferior para informação mútua.

A perda empírica de CLIP, porém, não é uma medida numérica exata da MI verdadeira. O limite depende do esquema de amostragem negativa, da classe do crítico e de uma esperança populacional. O termo $\log K$ limita este limite inferior específico, não o conteúdo informacional das representações aprendidas.

Um lote maior fornece mais candidatos e eleva o teto possível do limite. Também muda a otimização, o número de falsos negativos e o custo computacional. “Mais negativos” é uma alavanca de engenharia, não uma lei monotônica de qualidade de representação.

### Que pressão de treinamento o codificador visual recebe

Uma afirmação positiva precisa não requer chamar CLIP de método IB:

> **CLIP amplifica distinções entre imagens que ajudam a identificar os textos associados entre os candidatos disponíveis.**

Isso cria naturalmente estrutura semântica forte. Objetos, ações, estilos e categorias que são expressos regularmente nas legendas recebem pressão direta de treino, o que ajuda a explicar transferência para classificação zero-shot e recuperação.

Um objetivo Information Bottleneck trocaria explicitamente $I(X;Z)-\beta I(Z;Y)$. A perda padrão de CLIP não contém penalidade separada sobre $I(X_I;Z_I)$. Portanto, não implica que o codificador tenha encontrado uma representação suficiente mínima ou descartado toda informação não textual. É mais preciso falar em **pressão da tarefa em direção à relevância** do que num problema IB resolvido.

SigLIP ilustra que mesmo dentro do mesmo objetivo amplo são possíveis jogos de treino diferentes: substitui a normalização softmax global por perda sigmoide par a par. O alinhamento imagem-texto permanece, mas as estatísticas dos negativos e a organização computacional mudam. ([Zhai et al., 2023](https://arxiv.org/abs/2303.15343))

### Por que a lente informacional não explica tudo

Falhas em OCR, contagem ou fundamentação espacial não se reduzem a um único gargalo. Também podem refletir resolução de entrada e tamanho dos patches; composição dos dados imagem-texto; qualidade das legendas; arquitetura do codificador visual; conector entre codificador visual e LLM; protocolo posterior e de avaliação.

Suficiência é sempre relativa a uma variável-alvo específica. A condição $Y_{\mathrm{tarefa}}\perp X\mid Z$ precisa ser avaliada separadamente para recuperação, OCR, segmentação e localização. Uma “representação semântica” não é estatística suficiente universal para toda tarefa visual.

## 14.6. Representações visuais auto-supervisionadas: invariâncias e prevenção de colapso

Aprendizado auto-supervisionado substitui rótulos humanos por um problema de previsão construído deliberadamente. Uma configuração comum sorteia duas vistas aumentadas da mesma imagem: $V_1=T_1(X)$ e $V_2=T_2(X)$.

Aumentações não são apenas uma forma de ampliar o conjunto de dados. Fazem parte da especificação da tarefa:

> **Se duas vistas são declaradas equivalentes, o modelo é treinado para não depender das diferenças entre elas.**

Ajuste de cores, recorte, desfoque e transformações geométricas definem invariâncias pretendidas.

Há também um limite exato. Se uma aumentação destruir informação sobre um alvo posterior $Y$, nenhum codificador poderá recriá-la do nada: $Y\to X\to V\to Z$; pela desigualdade de processamento de dados, $I(Y;Z)\le I(Y;V)\le I(Y;X)$.

Uma aumentação forte pode ajudar uma tarefa posterior e prejudicar outra. A invariância é sempre relativa ao que se pedirá que a representação preserve depois.

### Métodos contrastivos: SimCLR e MoCo

SimCLR aproxima duas vistas da mesma imagem e afasta imagens diferentes usando uma perda parecida com InfoNCE. O estudo original constatou que composição das aumentações, cabeça de projeção e número suficiente de negativos são componentes centrais. ([Chen et al., 2020](https://arxiv.org/abs/2002.05709))

MoCo aborda o mesmo problema amplo com um dicionário dinâmico: uma fila de chaves negativas e um codificador atualizado por momento mantêm um conjunto grande e comparativamente consistente de candidatos, sem colocar todos os negativos no minibatch atual. ([He et al., 2020](https://arxiv.org/abs/1911.05722))

A visão por limite inferior de MI explica parte do mecanismo. A visão de alinhamento e uniformidade explica outra: pares positivos devem se alinhar, enquanto a distribuição das representações não deve colapsar num só ponto.

### Autodestilação: BYOL e DINO

Se o objetivo apenas exige que duas vistas tenham representações iguais, um vetor constante é solução perfeita, porém inútil. Isso é colapso: o objetivo de correspondência foi satisfeito, mas não resta estrutura útil.

BYOL evita pares negativos convencionais. Uma rede online prevê a representação de uma rede-alvo atualizada lentamente, enquanto stop-gradient e assimetria entre ramos alteram a dinâmica de otimização. ([Grill et al., 2020](https://arxiv.org/abs/2006.07733))

DINO usa autodestilação aluno-professor, centralização, sharpening e treino com múltiplos recortes. No trabalho original, atributos de ViTs auto-supervisionados exibiram estrutura espacial notável e bom desempenho em protocolos de avaliação k-NN e linear. ([Caron et al., 2021](https://arxiv.org/abs/2104.14294))

Esses métodos podem ser estudados por lentes informacionais, mas suas perdas não são estimadores padrão de MI.

### Restrições de variância e redundância

VICReg combina termo de invariância que iguala duas vistas, limite inferior para variância por coordenada e penalidade de covariância entre coordenadas. O termo de variância evita que todas as amostras virem um ponto; o de covariância reduz redundância linear. ([Bardes, Ponce e LeCun, 2021](https://arxiv.org/abs/2105.04906))

Barlow Twins empurra a matriz de correlação cruzada entre duas vistas em direção à identidade. ([Zbontar et al., 2021](https://arxiv.org/abs/2103.03230))

Variância positiva não garante utilidade semântica, e covariância zero não implica independência em geral. Esses termos resolvem um problema concreto de geometria das representações, não toda a questão de suficiência.

### Modelagem mascarada: MAE

MAE mascara grande fração dos patches, codifica apenas os visíveis e treina um decodificador leve para reconstruir os pixels ausentes. ([He et al., 2022](https://arxiv.org/abs/2111.06377)) Aqui o sinal não trivial vem de prever conteúdo oculto. É objetivo de reconstrução, não classificação contrastiva nem limite InfoNCE comum.

![](assets/information-theory-for-ml/en/module-14/M14_ssl_families_EN.png)

O mapa resultante é útil:

| Família | O que liga as duas vistas | Como evita soluções triviais | O que molda fortemente a qualidade |
|---|---|---|---|
| SimCLR, MoCo | discriminação contrastiva | candidatos negativos | aumentações e dicionário negativo |
| BYOL, DINO | previsão aluno-professor | assimetria, stop-gradient, dinâmica do professor | arquitetura e dinâmica de atualização |
| VICReg, Barlow Twins | correspondência estatística | variância e descorrelação | estatísticas de lote escolhidas |
| MAE | reconstrução mascarada | conteúdo de entrada oculto | taxa de máscara e decodificador |

A lição unificadora não é que todos esses métodos “maximizam MI”. Eles constroem formas diferentes de preservar estrutura previsível, impor invariâncias úteis e impedir colapso. Essas diferenças determinam a transferência posterior.

## 14.7. Comprimindo um modelo de visão: quantização, poda e destilação

Até aqui comprimimos uma imagem ou representação. Agora o objeto limitado é o próprio sistema: tamanho serializado, tráfego de memória, latência e energia.

### Quantização

Para um quantizador afim uniforme,

$$q=\operatorname{clip}(\operatorname{round}(w/s)+z,q_{\min},q_{\max}),\qquad\widehat w=s(q-z).$$

INT4 nominal significa que o código de cada valor quantizado usa quatro bits. Um modelo serializado também armazena escalas, pontos zero, metadados de agrupamento, alinhamento e, às vezes, codebooks.

Por exemplo, INT4 por grupos de 128 pesos, com uma escala de 16 bits por grupo, usa antes do alinhamento $4+16/128=4.125$ bits por peso original.

Para transformar quantização num problema real de taxa-distorção, é preciso escolher a distorção. Erro local de pesos $\|W-\widehat W\|_2^2$ é uma aproximação conveniente, mas a mesma perturbação em pesos diferentes pode afetar ativações, logits e métricas da tarefa de formas muito distintas. Métodos práticos usam dados de calibração, reconstrução de saídas de camadas, sensibilidade Hessiana ou perda ponta a ponta.

### PTQ, QAT e especificidades de Vision Transformers

Quantização pós-treino calibra uma rede já treinada. Treinamento com conhecimento de quantização insere simulação de quantização no treino para que os parâmetros possam se adaptar.

Vision Transformers criam regimes distintos: entradas de LayerNorm, saídas GELU e probabilidades de atenção têm escalas e formatos distributivos diferentes. FQ-ViT e PTQ4ViT introduziram quantizadores e critérios de calibração ajustados a esses componentes. ([Lin et al., 2021](https://arxiv.org/abs/2111.13824); [Yuan et al., 2021](https://arxiv.org/abs/2111.12293))

### Precisão mista como alocação de orçamento

Se a camada $l$ recebe $b_l$ bits, um problema de engenharia assume a forma $\min_{b_1,\ldots,b_L}D(b_1,\ldots,b_L)$ sujeito a $\sum_l n_lb_l\le B$.

Isso realmente lembra alocação de bits na teoria clássica de taxa-distorção. A função $D$, porém, pertence a um modelo, conjunto de dados e tarefa específicos. Não há alocação fechada universal para rede arbitrária.

### Poda: zeros ainda precisam de formato

Poda não estruturada reduz o número de parâmetros não nulos, mas custos de índices e armazenamento irregular permanecem. Em esparsidade moderada, uma representação esparsa pode ocupar tanto quanto ou mais que um tensor denso de baixa precisão e executar mal em hardware comum.

Poda estruturada remove canais, cabeças ou blocos. Tem maior chance de produzir ganhos reais de velocidade, pois preserva operações regulares.

MDL oferece disciplina útil: é preciso pagar tanto pelos valores quanto pelo padrão de esparsidade. A palavra “esparso” sozinha não determina tamanho de arquivo nem latência.

### Destilação: comprimir uma função

Destilação de conhecimento treina um aluno para aproximar a distribuição de um professor, por exemplo por $D_{\mathrm{KL}}(q_T(\cdot\mid x)\|q_S(\cdot\mid x))$. É natural ler isso como compressão funcional: um modelo menor recebe orçamento computacional mais apertado e precisa reproduzir o comportamento do maior.

Aqui, taxa pode significar parâmetros, tamanho do arquivo, FLOPs ou latência. Distorção pode ser KL das saídas, erro dos logits ou degradação numa métrica posterior. Até que se declarem essas quantidades, “destilação é taxa-distorção” permanece uma analogia ampla.

A curva sintética abaixo usa grupos de 128 pesos, clipping p99.9 dentro de cada grupo e uma escala FP16 armazenada por grupo. Sua taxa e MSE de pesos normalizado descrevem, portanto, o mesmo esquema de quantização.

![](assets/information-theory-for-ml/en/module-14/M14_quantization_rd_EN.png)

Um relatório útil de implantação deve incluir tamanho serializado do modelo; memória máxima; latência no dispositivo-alvo; vazão ou energia quando medidas; métrica da tarefa final; calibração e robustez depois da compressão.

A largura de bits nominal é o início da medição, não sua conclusão.

## 14.8. Um pipeline de visão computacional, quatro orçamentos de informação diferentes

Considere um sistema de recuperação texto-imagem executado num dispositivo de borda:

1. uma câmera captura a imagem $X$;
2. um codec a armazena ou transmite quando necessário;
3. um codificador visual produz embedding $Z=f(X)$;
4. um codificador textual produz embedding de consulta $U=g(T)$;
5. um índice procura vetores $Z$ próximos;
6. um modelo quantizado precisa caber no orçamento de memória e latência do dispositivo.

![](assets/information-theory-for-ml/en/module-14/M14_cv_pipeline_EN.png)

Um único produto contém várias contas independentes.

| Componente | Taxa ou recurso | Distorção ou critério |
|---|---|---|
| codec de imagem | bits por pixel, tamanho do arquivo | MSE, LPIPS, desempenho posterior |
| representação visual | dimensão e estatísticas de $Z$ | preservação de informação relevante para a tarefa |
| índice de recuperação | bytes por item | recall@K, mudanças na ordenação |
| modelo | bytes, memória, FLOPs, latência | NLL, acurácia, qualidade da recuperação |

### Codec de dados

Para um codec aprendido, $R_{\mathrm{image}}\approx\mathbb E[-\log_2p(\widehat Y,\widehat Z)]$. A taxa tem interpretação operacional.

### Representação

O embedding $Z$ deve preservar o que importa para recuperação textual. Segmentação de pixels, localização precisa ou avaliação da qualidade da imagem podem exigir outra representação.

Um vetor não pode ser simultaneamente mínimo e suficiente para toda tarefa possível. Minimalidade é sempre relativa a uma variável relevante escolhida.

### Índice

Quantização de produto ou hashing binário comprime embeddings. Aqui a taxa é bytes por item. Distorções candidatas incluem erro de reconstrução vetorial, perda de recall@K e mudanças na ordenação de vizinhos mais próximos. São objetivos distintos; melhorar um não precisa melhorar os outros.

### Modelo

INT8 ou INT4 reduz tamanho do modelo e tráfego de memória. A distorção deve ser medida de ponta a ponta por qualidade de recuperação, latência e robustez no dispositivo-alvo.

### Perguntas diagnósticas

Este pipeline contém várias geometrias e variáveis aleatórias fáceis de confundir:

- distância cosseno entre embeddings não é divergência f entre distribuições;
- baixa entropia das coordenadas não garante boa recuperação;
- $I(X;Z)$ alta não garante relevância textual;
- FID bom não garante preservação de detalhe específico da fonte;
- INT4 não determina tamanho físico do arquivo sem formato de empacotamento.

O módulo se reduz, portanto, a três perguntas diagnósticas:

$$\boxed{\text{taxa de quê?}\qquad\text{distorção em relação a quê?}\qquad\text{informação sobre qual tarefa?}}$$

## 14.9. Aprofundamento matemático: dois cálculos exatos

> **Opcional numa primeira leitura.** Agora tornamos exatas duas intuições úteis de engenharia.

### 14.9.1. Quando uma hiperprior realmente economiza bits

Seja $P_Y$ a distribuição verdadeira do latente principal quantizado e $Q_f$ um modelo de entropia fatorado. Seu comprimento ideal esperado é $R_{\mathrm{fact}}=\mathbb E_{P_Y}[-\log_2Q_f(Y)]=H_2(P_Y)+D_{\mathrm{KL},2}(P_Y\|Q_f)$.

Introduza uma variável auxiliar $Z$ e um modelo hierárquico $Q_h(y,z)=Q_Z(z)Q_{Y\mid Z}(y\mid z)$. Sua conta esperada é

$$\begin{aligned}R_{\mathrm{hier}}&=\mathbb E_{P_{Y,Z}}[-\log_2Q_Z(Z)-\log_2Q_{Y\mid Z}(Y\mid Z)]\\&=H_2(P_{Y,Z})+D_{\mathrm{KL},2}(P_{Y,Z}\|Q_h)\\&=H_2(P_Y)+H_2(Z\mid Y)+D_{\mathrm{KL},2}(P_{Y,Z}\|Q_h).\end{aligned}$$

Portanto,

$$\boxed{R_{\mathrm{fact}}-R_{\mathrm{hier}}=D_{\mathrm{KL},2}(P_Y\|Q_f)-H_2(Z\mid Y)-D_{\mathrm{KL},2}(P_{Y,Z}\|Q_h)}.$$

A hiperprior vence quando a redução na incompatibilidade do modelo supera o preço da informação lateral mais a incompatibilidade restante do modelo hierárquico.

Se $Z$ for função determinística de $Y$ codificado, então $H(Z\mid Y)=0$: a entropia conjunta ideal não aumentou. Um codec real ainda paga incompatibilidade de entropia cruzada, custos de precisão finita e cabeçalhos. Se $Z$ carregar aleatoriedade adicional em relação a $Y$, sua entropia condicional é um custo verdadeiro.

Esse é todo o mecanismo. Hiperprior não viola o limite de Shannon; permite que um modelo probabilístico restrito se aproxime mais dele.

### 14.9.2. Identidades Gaussianas de denoising

Sejam $X\sim\mathcal N(0,\sigma_X^2)$, $Y_\gamma=\sqrt\gamma X+N$ e $N\sim\mathcal N(0,1)$. Então $I(X;Y_\gamma)=\frac12\ln(1+\gamma\sigma_X^2)$ e a variância posterior é $\operatorname{mmse}(\gamma)=\frac{\sigma_X^2}{1+\gamma\sigma_X^2}$. Logo, $\frac{dI}{d\gamma}=\frac12\frac{\sigma_X^2}{1+\gamma\sigma_X^2}=\frac12\operatorname{mmse}(\gamma)$.

Agora considere $X_t=\alpha X+\sigma\varepsilon$, com $\varepsilon\sim\mathcal N(0,1)$. A distribuição marginal é $X_t\sim\mathcal N(0,\alpha^2\sigma_X^2+\sigma^2)$, logo $\nabla_{x_t}\log p_t(x_t)=-x_t/(\alpha^2\sigma_X^2+\sigma^2)$. A média posterior é $\mathbb E[X\mid X_t=x_t]=\frac{\alpha\sigma_X^2}{\alpha^2\sigma_X^2+\sigma^2}x_t$. Substituindo, obtém-se $\frac{\alpha\mathbb E[X\mid x_t]-x_t}{\sigma^2}=\nabla_{x_t}\log p_t(x_t)$.

No caso Gaussiano, toda a ponte entre denoising, estimação do score e I–MMSE aparece em forma fechada. Para dados não Gaussianos, as mesmas identidades estruturais permanecem, mas média posterior e score tornam-se não lineares — as quantidades que uma rede neural precisa aproximar.

## 14.11. Conclusão

Visão computacional é um domínio útil porque vários significados de “informação” aparecem num único sistema e revelam rapidamente suas diferenças.

Num codec aprendido, probabilidades latentes tornam-se fluxo de bits real. Essa é uma conexão operacional.

Em difusão, um canal Gaussiano liga médias posteriores, scores e informação mútua. É um mecanismo matemático exato, mas não uma receita completa para o sistema generativo.

Em CLIP e aprendizado auto-supervisionado, o objetivo de treino determina quais distinções visuais devem ficar acessíveis na representação. A teoria da informação ajuda a interpretar o objetivo, enquanto aumentações, dados, geometria dos embeddings e avaliação posterior continuam moldando o resultado.

Em quantização e poda, o objeto comprimido é o próprio modelo. A taxa precisa ser medida no formato real e no hardware-alvo, e a distorção precisa ser medida pelo comportamento do sistema, não apenas pelo erro local dos pesos.

A lição principal pode ser dita sem metáfora:

> **A teoria da informação é mais útil em visão computacional não quando todo método é renomeado como canal ou gargalo, mas quando nos força a declarar exatamente o que é transmitido, o que é reconstruído e como o erro é cobrado.**

## Referências principais

1. J. Ballé, V. Laparra e E. P. Simoncelli, [*End-to-end Optimized Image Compression*](https://arxiv.org/abs/1611.01704), 2017.
2. J. Ballé et al., [*Variational Image Compression with a Scale Hyperprior*](https://arxiv.org/abs/1802.01436), 2018.
3. D. Minnen, J. Ballé e G. Toderici, [*Joint Autoregressive and Hierarchical Priors for Learned Image Compression*](https://arxiv.org/abs/1809.02736), 2018.
4. Y. Blau e T. Michaeli, [*The Perception-Distortion Tradeoff*](https://arxiv.org/abs/1711.06077), 2018.
5. Y. Blau e T. Michaeli, [*Rethinking Lossy Compression: The Rate-Distortion-Perception Tradeoff*](https://arxiv.org/abs/1901.07821), 2019.
6. R. Zhang et al., [*The Unreasonable Effectiveness of Deep Features as a Perceptual Metric*](https://arxiv.org/abs/1801.03924), 2018.
7. F. Mentzer et al., [*High-Fidelity Generative Image Compression*](https://arxiv.org/abs/2006.09965), 2020.
8. D. Guo, S. Shamai e S. Verdú, [*Mutual Information and Minimum Mean-Square Error in Gaussian Channels*](https://arxiv.org/abs/cs/0412108), 2005.
9. Y. Song et al., [*Score-Based Generative Modeling through Stochastic Differential Equations*](https://arxiv.org/abs/2011.13456), 2021.
10. D. P. Kingma et al., [*Variational Diffusion Models*](https://arxiv.org/abs/2107.00630), 2021.
11. A. Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020), 2021.
12. X. Zhai et al., [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343), 2023.
13. T. Chen et al., [*A Simple Framework for Contrastive Learning of Visual Representations*](https://arxiv.org/abs/2002.05709), 2020.
14. K. He et al., [*Momentum Contrast for Unsupervised Visual Representation Learning*](https://arxiv.org/abs/1911.05722), 2020.
15. J.-B. Grill et al., [*Bootstrap Your Own Latent*](https://arxiv.org/abs/2006.07733), 2020.
16. M. Caron et al., [*Emerging Properties in Self-Supervised Vision Transformers*](https://arxiv.org/abs/2104.14294), 2021.
17. A. Bardes, J. Ponce e Y. LeCun, [*VICReg*](https://arxiv.org/abs/2105.04906), 2021.
18. J. Zbontar et al., [*Barlow Twins*](https://arxiv.org/abs/2103.03230), 2021.
19. K. He et al., [*Masked Autoencoders Are Scalable Vision Learners*](https://arxiv.org/abs/2111.06377), 2022.
20. Y. Lin et al., [*FQ-ViT*](https://arxiv.org/abs/2111.13824), 2021.
21. Z. Yuan et al., [*PTQ4ViT*](https://arxiv.org/abs/2111.12293), 2021.
