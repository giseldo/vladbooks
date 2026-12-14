# Módulo 16. Folha de referência do curso

## 16.1. Folha de referência: ideias e fórmulas principais

Este não é mais um módulo teórico. É uma referência de trabalho para três situações: lembrar uma definição, escolher o objeto informacional adequado e detectar uma afirmação exagerada antes que vire erro de modelagem ou experimental.

Não é preciso ler linearmente. Volte ao bloco relevante quando a pergunta real for: *o que exatamente estou medindo, em relação a qual distribuição e em que unidades?* Demonstrações, exemplos, código e fontes primárias permanecem nos Módulos 1–15.

### Quatro perguntas diagnósticas para começar

Antes de usar qualquer fórmula da teoria da informação, pergunte:

1. **De quem é a distribuição dentro do logaritmo?** A lei geradora $P$, o modelo $Q_\theta$, uma posterior, política ou crítico?
2. **Qual distribuição define a média?** Dados, amostras do modelo, mistura, trajetórias da política ou aleatoriedade do algoritmo de aprendizado?
3. **Qual é a unidade?** Bits, nats, bits por token, por byte, por pixel, por uso do canal ou comprimento total de descrição?
4. **Qual é o status da quantidade?** Objeto populacional, estimador de amostra finita, objetivo de treino, limite variacional ou fluxo físico de bits?

Muita confusão em ML não vem de matemática difícil, mas de mudar silenciosamente a resposta a uma dessas perguntas.

### Notação e unidades

Aqui $P$ geralmente denota a distribuição-fonte ou dos dados, e $Q$ denota um modelo. Logaritmos de base 2 produzem bits; logaritmos naturais produzem nats: $\log_2x=\ln x/\ln2$.

Se $p(x)>0$ mas $q(x)=0$, o modelo declarou impossível um evento possível; a entropia cruzada e a KL correspondentes são infinitas.

---

### 1. Surprisal, entropia e a conta do modelo — M1–M3

#### Surprisal de um resultado

$$s_P(x)=-\log_bp(x).$$

O logaritmo transforma produtos de probabilidades independentes em custos informacionais aditivos: $s(pq)=s(p)+s(q)$. Eventos raros recebem conta grande; eventos prováveis, conta pequena. Essa conta, por si só, nada diz sobre importância semântica: um erro tipográfico improvável pode custar muitos bits e ainda ser irrelevante.

#### Entropia

$$H_b(X)=\mathbb E_{X\sim P}[-\log_bp(X)]=-\sum_xp(x)\log_bp(x).$$

Entropia é a conta média da incerteza da fonte. Para alfabeto finito de tamanho $K$, $0\le H_b(X)\le\log_bK$, com igualdade no máximo para distribuição uniforme.

A regra da cadeia é $H(X,Y)=H(X)+H(Y\mid X)$, e para sequência $H(X_{1:T})=\sum_{t=1}^TH(X_t\mid X_{<t})$. Essa é a identidade contábil por trás de modelagem autorregressiva: uma conta global vira sequência de contas condicionais.

#### Entropia cruzada e KL

$$H_b(P,Q)=\mathbb E_{X\sim P}[-\log_bq(X)],\qquad D_{\mathrm{KL},b}(P\|Q)=\mathbb E_{X\sim P}\left[\log_b\frac{p(X)}{q(X)}\right].$$

A decomposição central é $\boxed{H_b(P,Q)=H_b(P)+D_{\mathrm{KL},b}(P\|Q)}$. $H(P)$ é incerteza irredutível da fonte. KL é a sobretaxa média por usar o modelo probabilístico errado.

Para previsão condicional, $\mathcal L(\theta)=\mathbb E_P[-\log q_\theta(Y\mid X)]=H_P(Y\mid X)+\mathbb E_XD_{\mathrm{KL}}(P(\cdot\mid X)\|Q_\theta(\cdot\mid X))$. Máxima verossimilhança pode reduzir incompatibilidade, mas não remove a incerteza inerente à fonte.

#### NLL autorregressiva e perplexidade

$$-\log q_\theta(x_{1:T})=\sum_{t=1}^T-\log q_\theta(x_t\mid x_{<t}).$$

Perda logarítmica média $\bar L_b$ vira perplexidade por $\operatorname{PPL}_b=b^{\bar L_b}$. Perplexidade é reexpressão monotônica da NLL média, não medida separada de verdade, raciocínio ou correção factual.

#### Gradiente de entropia cruzada softmax

Se $q=\operatorname{softmax}(z)$, $r$ é a distribuição-alvo e a entropia cruzada é medida em nats, então $\boxed{\nabla_z\ell=q-r}$. Para base $b$, o gradiente é $(q-r)/\ln b$. O modelo aumenta logits quando a massa-alvo supera a massa do modelo e os reduz onde alocou probabilidade em excesso.

#### Não confundir

- **Entropia preditiva** $H(Q_\theta(\cdot\mid x))$ pergunta quão espalhado está o modelo antes de observar a resposta.
- **NLL** $-\log q_\theta(y\mid x)$ pergunta quanta probabilidade o modelo atribuiu à resposta realizada.
- **Entropia da fonte** $H_P(Y\mid X)$ pertence à distribuição verdadeira dos dados.

Uma previsão confiantemente errada pode ter baixa entropia preditiva e NLL enorme.

---

### 2. Média através de uma não linearidade: Jensen e limites variacionais — M4

Para convexa $\phi$, $\phi(\mathbb E[X])\le\mathbb E[\phi(X)]$. Para funções côncavas, a desigualdade se inverte. É uma bússola confiável: identifique primeiro a curvatura, depois decida se a média ocorre antes ou depois da função não linear.

#### Ensembles de probabilidades

Como $-\log$ é convexa, $-\log(\sum_j\lambda_jq_j(y))\le\sum_j\lambda_j[-\log q_j(y)]$. Uma mistura aritmética de probabilidades não é pior que o membro médio em perda logarítmica por exemplo. Isso não melhora automaticamente acurácia, calibração ou robustez sob mudança de distribuição.

#### ELBO

Para modelo de variável latente, $\log p_\theta(x)=\operatorname{ELBO}(x)+D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))$, onde $\operatorname{ELBO}(x)=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x,z)-\log q_\phi(z\mid x)]$. ELBO é limite inferior da evidência logarítmica, e sua lacuna é conhecida exatamente: KL posterior.

#### Agregação grosseira

Se um mapa determinístico ou estocástico descarta detalhes, distinguibilidade KL não pode aumentar: $D_{\mathrm{KL}}(P_Y\|Q_Y)\le D_{\mathrm{KL}}(P_X\|Q_X)$. É uma instância inicial de princípio recorrente: processamento pode reorganizar informação, mas não fabricar distinguibilidade do nada.

---

### 3. Informação mútua: o valor de uma observação — M5

As identidades de diferença de entropia abaixo são escritas para variáveis discretas com $H(Y)$ finita. Em geral, define-se MI por KL, evitando subtração de infinitos.

$$\boxed{I(X;Y)=D_{\mathrm{KL}}(P_{XY}\|P_XP_Y)=H(Y)-H(Y\mid X)}.$$

Informação mútua tem três leituras equivalentes: redução da perda logarítmica ótima populacional depois de observar $X$; divergência em relação ao mundo onde $X$ e $Y$ são independentes; intensidade média da dependência estatística.

Informação mútua condicional é $I(X;Y\mid Z)=H(Y\mid Z)-H(Y\mid X,Z)$. Pergunta o que $X$ acrescenta sobre $Y$ depois que $Z$ já é conhecido. Por isso, CMI capta redundância e sinergia que seleção de uma variável por vez pode deixar passar.

#### Desigualdade de processamento de dados

Se $Y\to X\to T$, então $I(Y;T)\le I(Y;X)$. Um codificador pode tornar informação-alvo existente mais fácil de extrair por um classificador restrito sem criar bits novos sobre o alvo.

#### InfoNCE

Com par positivo sorteado de $P_{XY}$ e $N-1$ negativos sorteados independentemente de $P_Y$ e do par positivo, o limite populacional é $I(X;Y)\ge\log N-\mathcal L_{\mathrm{NCE}}$. O teto $\log N$ pertence a esse limite inferior particular, não à MI populacional nem à qualidade geral da representação.

#### Estimação de MI

Mantenha separados estes três objetos: $\text{MI populacional}\ne\text{estimativa de amostra finita}\ne\text{proxy de treinamento}$. Estimadores plug-in, de vizinho mais próximo e neurais têm vieses, variâncias e modos de falha diferentes. Um valor numérico de MI sem protocolo de estimação raramente tem significado.

---

### 4. De probabilidades a bits e de mensagens a canais — M6–M7

#### Desigualdade de Kraft

Para comprimentos de código prefixal binário, $\sum_i2^{-\ell_i}\le1$. É o orçamento de uma árvore binária: palavra-código curta ocupa parcela grande do espaço disponível.

#### Teorema de codificação de fonte

Para um código prefixal ótimo de símbolo único, $H_2(X)\le L^*<H_2(X)+1$. Para código ajustado ao modelo $Q$, o comprimento ideal esperado é $\mathbb E_P[-\log_2q(X)]=H_2(P)+D_{\mathrm{KL},2}(P\|Q)$.

Codificador aritmético ou de intervalo transforma probabilidades condicionais sequenciais num fluxo reversível real, mas precisão finita, término, cabeçalhos e metadados adicionam sobrecarga. Portanto, distinga $L_{\mathrm{ideal}}$, $L_{\mathrm{fluxo}}$ e $L_{\mathrm{total}}$. O último pode incluir modelo, tokenizador e protocolo de decodificação.

#### AEP e taxa de entropia

Para fonte i.i.d., $-\frac1n\log_2P(X^n)\to H_2(X)$. Para fonte estacionária com memória, o objeto central é a taxa de entropia $h=\lim_{n\to\infty}\frac1nH(X_{1:n})$.

#### Capacidade do canal

Para canal discreto sem memória, $\boxed{C=\max_{P_X}I(X;Y)}$. MI sob distribuição de entrada fixa é um ponto operacional. Capacidade ainda otimiza sobre leis admissíveis de entrada.

Exemplos canônicos: $C_{\mathrm{BSC}}=1-h_2(\varepsilon)$; $C_{\mathrm{BEC}}=1-\varepsilon$; $C_{\mathrm{AWGN}}=\frac12\log_2(1+P/\sigma^2)$. Comunicação confiável é assintoticamente possível para $R<C$ e impossível com erro tendendo a zero para $R>C$.

No problema assintótico padrão de fonte-canal sem memória, com $\kappa$ usos do canal por símbolo-fonte, separação garante alcançabilidade na região interior $R(D)<\kappa C$. A fronteira de igualdade exige análise separada: desigualdade estrita é suficiente, não universalmente necessária.

Janela de contexto, matriz de atenção ou estado oculto não são automaticamente capacidade de canal. Primeiro é preciso definir mensagens, entradas admissíveis, ruído, custo, unidade de uso do canal e critério de erro.

---

### 5. MaxEnt, famílias exponenciais e inclinação exponencial — M8

#### Máxima entropia relativa

Dada medida de referência $m$ e restrições lineares de esperança, resolva a projeção informacional $q^*=\arg\min_{q\in\mathcal C}D_{\mathrm{KL}}(q\|m)$. Para solução interior sob as condições da §8.2, obtém-se a forma exponencial; solução de fronteira pode exigir limite paramétrico:

$$\boxed{q_\lambda(x)=\frac{m(x)e^{\lambda^\top f(x)}}{Z(\lambda)}}.$$

Inclinação exponencial é mecanismo recorrente: redistribui massa de referência a estados com pontuação alta e paga o custo de normalização.

#### Família exponencial

$$p_\eta(x)=h(x)\exp(\eta^\top T(x)-A(\eta)).$$

Para família regular, $\nabla A(\eta)=\mathbb E_\eta[T(X)]$ e $\nabla^2A(\eta)=\operatorname{Cov}_\eta(T(X))$. Gradiente da log-partição fornece estatísticas suficientes médias; Hessiana fornece sua covariância e informação de Fisher nas coordenadas naturais.

#### Softmax como ótimo exato

$$\boxed{\operatorname{softmax}(z/\tau)=\arg\max_{q\in\Delta}\{q^\top z+\tau H(q)\}}.$$

Com entropia em nats, a lacuna de otimalidade exata é $\max_{u\in\Delta}\{u^\top z+\tau H(u)\}-\{q^\top z+\tau H(q)\}=\tau D_{\mathrm{KL}}(q\|q^*)$.

#### Modelo baseado em energia

$$q_\theta(x)=\frac{e^{-E_\theta(x)}}{Z_\theta}.$$

Seu gradiente de NLL é $\nabla_\theta[-\log q_\theta(x)]=\nabla_\theta E_\theta(x)-\mathbb E_{q_\theta}[\nabla_\theta E_\theta(X)]$. A fase positiva reduz energia dos dados; a negativa aumenta energia de amostras típicas do modelo.

#### Política regularizada por KL

$$\max_\pi\{\mathbb E_\pi[r]-\beta D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\}$$

tem ótimo Gibbs $\boxed{\pi^*(y\mid x)=\frac{\pi_{\mathrm{ref}}(y\mid x)e^{r(x,y)/\beta}}{Z(x)}}$. KL cobra movimento para longe da política de referência; não certifica a recompensa.

Ao longo do caminho exponencial $\pi_\alpha\propto\pi_0e^{\alpha r_{\mathrm{proxy}}}$,

$$\frac{d}{d\alpha}\mathbb E_{\pi_\alpha}[g]=\operatorname{Cov}_{\pi_\alpha}(g,r_{\mathrm{proxy}}).$$

A recompensa proxy cresce porque sua derivada é sua variância. Qualidade verdadeira só cresce enquanto sua covariância com proxy for positiva.

---

### 6. Esquecimento útil: taxa-distorção, IB e VAE — M9

#### Taxa-distorção

$$\boxed{R(D)=\min_{P_{\widehat X\mid X}:\,\mathbb E[d(X,\widehat X)]\le D}I(X;\widehat X)}.$$

$R(D)$ pergunta quanta informação precisa ser retida para manter distorção média abaixo de $D$. A resposta depende da função de distorção; informação só se torna “irrelevante” em relação a uma tarefa e critério de erro.

#### Information Bottleneck

$$\mathcal L_{\mathrm{IB}}=I(X;T)-\beta I(T;Y).$$

Sob $Y-X-T$, $I(X;Y)-I(T;Y)=\mathbb E_{X,T}D_{\mathrm{KL}}(P(Y\mid X)\|P(Y\mid T))$. Uma representação é comprimida em relação à tarefa quando reúne entradas sem alterar materialmente o que se pode prever sobre $Y$.

#### VIB e VAE

Em VIB, KL a uma prior escolhida limita superiormente a taxa:

$$\mathbb E_XD_{\mathrm{KL}}(q_\phi(T\mid X)\|r(T))=I(X;T)+D_{\mathrm{KL}}(q_\phi(T)\|r(T)).$$

Para VAE, $-\operatorname{ELBO}(x)=\underbrace{\mathbb E_{q_\phi(z\mid x)}[-\log p_\theta(x\mid z)]}_{\text{distorção}}+\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z))}_{\text{taxa variacional}}$.

VAE padrão é sistema taxa-distorção para modelar $X$, mas não é idêntico a IB supervisionado com variável externa de relevância $Y$.

#### I–MMSE

Para canal Gaussiano $Y_\gamma=\sqrt\gamma X+N$, $N\sim\mathcal N(0,1)$, $N\perp X$ e $\mathbb E[X^2]<\infty$, informação mútua em nats satisfaz $\boxed{\frac{d}{d\gamma}I(X;Y_\gamma)=\frac12\operatorname{mmse}(\gamma)}$. A taxa de acúmulo de informação com SNR equivale à metade do erro ótimo de estimação. É uma ponte poderosa para denoising e difusão, não uma escolha completa de arquitetura ou cronograma de ruído.

---

### 7. Descrições individuais e MDL — M10

Complexidade de Kolmogorov de uma sequência é $K_U(x)=\min_{p:\,U(p)=x}|p|$. Depende da máquina universal apenas a menos de uma constante aditiva, mas em geral é incomputável.

A maioria das sequências de comprimento $n$ é incompressível: para $X$ uniforme em $\{0,1\}^n$, $\Pr\{K(X)<n-c\}<2^{-c}$.

Para distribuição computável $P$, Shannon e descrições algorítmicas coincidem em média: $H_2(P)\le\mathbb E_P[K(X)]\le H_2(P)+K(P)+O(1)$.

Comprimento Mínimo de Descrição usa $L(h,D)=L(h)+L(D\mid h)$. Um modelo paga tanto pela própria descrição quanto pelo resíduo dos dados que não explica. Comprimento de descrição ainda não é valor semântico, custo computacional ou saída de compressor prático.

---

### 8. Comparando distribuições implícitas — M11

Para $f$ convexa com $f(1)=0$ e $P\ll Q$, divergência f é $D_f(P\|Q)=\mathbb E_Q[f(p(X)/q(X))]$. Com geradores convexos diferentes, inclui KL, variação total, $\chi^2$, Hellinger ao quadrado e Jensen–Shannon. Sem continuidade absoluta, usa-se a extensão que inclui a parte singular (§11.2); a esperança exibida somente sob $Q$ omite essa contribuição.

#### Estimação da razão de densidades por classificador

Se amostras de $P$ têm probabilidade prévia $\pi$, o discriminador ótimo satisfaz $\operatorname{logit}D^*(x)=\log\frac{p(x)}{q(x)}+\log\frac\pi{1-\pi}$. Classificação forte da fonte não garante sozinha razão de densidades numericamente precisa; também são necessárias probabilidades calibradas.

#### Representação variacional

Sob condições adequadas, $D_f(P\|Q)=\sup_T\{\mathbb E_P[T]-\mathbb E_Q[f^*(T)]\}$. Na prática, separe o supremo exato, melhor crítico numa classe restrita e crítico obtido em treinamento com amostra finita.

Para GAN minimax original com discriminador ótimo, $\max_DV(D,Q)=-\log4+2D_{\mathrm{JS}}(P_{\mathrm{data}},Q)$. É identidade populacional, não descrição de cada etapa de otimização finita.

Quando suportes se separam, KL e JS podem dar geometria de otimização ruim. Métricas integrais de probabilidade oferecem estruturas diferentes: Wasserstein mede custo de transporte, enquanto MMD compara embeddings médios de RKHS.

---

### 9. Adaptatividade e generalização — M12

#### PAC-Bayes-kl

Para perda $\ell\in[0,1]$, amostra certificadora i.i.d. de tamanho $n\ge2$ e prior $P$ independente dessa amostra, com probabilidade de pelo menos $1-\delta$, simultaneamente para toda posterior $Q$,

$$\boxed{\operatorname{kl}(\widehat L_S(Q)\|L(Q))\le\frac{D_{\mathrm{KL}}(Q\|P)+\ln(2\sqrt n/\delta)}n}.$$

A garantia vale para preditor Gibbs $W\sim Q$, não automaticamente para rede de pesos médios.

Distribuição Gibbs generalizada minimiza risco empírico mais preço KL: $Q_\lambda(dw)\propto P(dw)e^{-\lambda n\widehat L_S(w)}$.

#### Limite de generalização por MI

Para perdas sub-Gaussianas com parâmetro $\sigma^2$,

$$|\mathbb E[L(W)-\widehat L_S(W)]|\le\sqrt{2\sigma^2I(W;S)/n}.$$

Controla lacuna esperada sobre amostra e aleatoriedade do algoritmo; não é certificado de alta probabilidade para uma execução realizada.

PAC-Bayes e MI se encontram na decomposição média exata:

$$\boxed{\mathbb E_SD_{\mathrm{KL}}(Q_S\|P)=I(W;S)+D_{\mathrm{KL}}(P_W\|P)}.$$

MI mede dependência do resultado aprendido em relação à amostra. O segundo termo mede incompatibilidade entre prior escolhida e distribuição marginal de saída do algoritmo.

---

### 10. Raciocínio e computação em tempo de teste — M13

Suponha que um rascunho interno seja gerado como $C=G_\theta(X,U)$, com $U\perp Y^*\mid X$. Então $\boxed{I(Y^*;C\mid X)=0}$. Uma cadeia gerada internamente não acrescenta fato novo sobre a resposta correta além da entrada completa para um observador ideal. Ainda pode ajudar como computação sequencial, memória de trabalho ou busca.

Se o sistema recebe observação externa $O$, $I(Y^*;X,O)=I(Y^*;X)+I(Y^*;O\mid X)$, e o último termo pode ser positivo.

Para $N$ candidatos independentes, cada um correto com probabilidade $p$, um verificador ideal obtém $P_{\mathrm{oracle}}(N)=1-(1-p)^N$. Desempenho real depende de cobertura do gerador e qualidade de seleção. Busca mais ampla pode encontrar mais candidatos corretos, mas também mais oportunidades de explorar erros do verificador.

Para estados arbitrários não encaixados, $H(Y\mid S_{j-1})-H(Y\mid S_j)=I(Y;S_j\mid S_{j-1})-I(Y;S_{j-1}\mid S_j)$. Melhoria de estado é saldo entre informação relevante recém-disponível e informação relevante descartada quando o estado anterior é substituído.

---

### 11. Visão computacional: quatro orçamentos diferentes — M14

#### Compressão de imagem aprendida

Um codec aprendido típico otimiza $\mathcal L=R+\lambda D$, onde $R$ é comprimento de código esperado dos latentes quantizados e informação lateral, e $D$ é distorção explicitamente escolhida.

Para hiperprior, $R=\mathbb E[-\log_2p_\phi(\widehat Z)]+\mathbb E[-\log_2p_\psi(\widehat Y\mid\widehat Z)]$. Informação lateral só ajuda quando a economia no código do latente principal supera seu custo de transmissão.

#### Denoising e score

Para $X_t=\alpha_tX_0+\sigma_t\varepsilon$, com $\varepsilon\sim\mathcal N(0,I)$, independente de $X_0$, $\sigma_t>0$ e $\mathbb E\|X_0\|^2<\infty$, o denoiser ótimo em MSE é a média posterior $f^*(x_t)=\mathbb E[X_0\mid X_t=x_t]$. O score da marginal ruidosa é

$$\nabla_{x_t}\log p_t(x_t)=\frac{\alpha_t\mathbb E[X_0\mid x_t]-x_t}{\sigma_t^2}.$$

É ponte exata entre denoising e estimação de score, não derivação completa de arquitetura de difusão.

#### Mantenha separados quatro orçamentos

- codec de dados é medido em bits reais ou bits por pixel;
- representação é julgada pela informação útil para tarefa escolhida;
- observação ruidosa limita qualidade de estimação;
- modelo implantado paga em armazenamento, largura de bits, largura de banda de memória e latência.

---

### 12. Geometria da informação — M15

#### Fisher como forma local de KL

Para família suave $p_\theta$, $D_{\mathrm{KL}}(p_\theta\|p_{\theta+d\theta})=\frac12d\theta^\top G(\theta)d\theta+o(\|d\theta\|^2)$, onde $G(\theta)=\mathbb E_{p_\theta}[\nabla_\theta\log p_\theta(X)\nabla_\theta\log p_\theta(X)^\top]$.

Fisher mede distinguibilidade estatística local; não torna KL globalmente assimétrica numa distância métrica.

#### Gradiente natural

Gradiente natural associado a orçamento KL local é $\widetilde\nabla_\theta L=G(\theta)^{-1}\nabla_\theta L$. Usa-se seu negativo para descida. Com coordenadas regulares, o campo vetorial é invariante; passo finito de Euler coincide apenas em primeira ordem. Matriz $G$ singular exige trabalhar no espaço identificável: $G^\dagger\nabla L$ escolhe representante dependente de coordenadas, embora gradientes compatíveis possam induzir o mesmo movimento distributivo. Amortecimento e Fisher aproximada também dependem da implementação.

#### Duas geometrias

Fisher–Rao pergunta quão distinguíveis são distribuições vizinhas. Wasserstein pergunta quanto custa transportar massa de probabilidade pelo espaço das observações: $W_2^2(P,Q)=\inf_{\gamma\in\Pi(P,Q)}\mathbb E_{(X,Y)\sim\gamma}\|X-Y\|^2$.

Nenhuma geometria é universalmente correta. Primeiro escolha o objeto: distribuição preditiva, política, densidade de imagem ou fluxo de massa física.

Para família exponencial, $G(\eta)=\nabla^2A(\eta)$ e KL é divergência de Bregman da log-partição: $D_{\mathrm{KL}}(p_\eta\|p_\xi)=A(\xi)-A(\eta)-\nabla A(\eta)^\top(\xi-\eta)$.

---

### 13. Tabela de consulta rápida

| Pergunta | Objeto principal | O que não promete |
|---|---|---|
| Quão espalhado está o próprio modelo? | entropia preditiva | verdade ou calibração |
| Qual conta o modelo recebeu nos dados? | NLL / entropia cruzada | entropia-fonte sem hipóteses adicionais |
| Qual o custo de incompatibilidade do modelo? | KL | simetria ou geometria métrica |
| O que uma variável revela sobre outra? | MI / CMI | direção causal |
| Quantos bits exige uma fonte? | entropia, taxa de entropia, comprimento de código real | custo do modelo e protocolo se não contabilizados |
| Quão rápido mensagens atravessam ruído? | capacidade de canal | resposta sem restrições de canal e entrada |
| Que distribuição deve satisfazer informação parcial? | MaxEnt / projeção I | correção das próprias restrições |
| Quanta informação manter sob erro permitido? | taxa-distorção / IB | função de distorção universal |
| Como comparar distribuições implícitas por amostras? | divergência f variacional, MMD, Wasserstein | precisão com crítico fraco ou amostra pequena |
| Como pagar pela escolha adaptativa do modelo? | KL PAC-Bayes ou $I(W;S)$ | mesmo tipo de garantia |
| O que compram tokens extras de raciocínio? | computação sequencial, busca, observações externas | criação automática de informação nova |
| O que conta como atualização pequena do modelo? | geometria Fisher/KL, Bregman ou Wasserstein | uma geometria para todo objeto |

---

### 14. Afirmações exageradas comuns

| Afirmação excessivamente resumida | Formulação precisa |
|---|---|
| Entropia baixa significa resposta correta | Entropia baixa significa distribuição do modelo concentrada |
| NLL é a entropia da linguagem | NLL estima entropia cruzada dados-modelo sob protocolo específico |
| KL é uma distância | KL é assimétrica; forma quadrática local define geometria Fisher |
| Codificador cria informação-alvo | Sem dados externos, só pode preservá-la, perdê-la ou reorganizá-la |
| InfoNCE mede toda MI | Fornece um limite inferior sob um esquema de amostragem |
| VAE é igual a IB supervisionado | Compartilham estrutura taxa-distorção, mas usam variáveis de relevância diferentes |
| KL impede Goodhart | KL limita mudança distributiva, mas não corrige recompensa mal especificada |
| Cadeia de pensamento mais longa acrescenta fatos | CoT interno acrescenta computação; fatos novos exigem observações externas |
| Classificador forte estima $p/q$ com precisão | Estimar razão de densidades também exige probabilidades calibradas |
| Compressão melhor equivale a inteligência | Compressão mede exatamente perda logarítmica preditiva e pode correlacionar-se com algumas capacidades |
| Clipping do PPO garante KL pequena | Clipping controla substituto local nas ações amostradas |
| Uma grandeza informacional explica todo ML | Variáveis, protocolo, restrições e tipo de garantia precisam ser especificados |

---

### 15. Sete mecanismos que conectam o curso

1. **Logaritmos transformam produtos de probabilidades em custos aditivos.** Daí vêm surprisal, NLL, comprimento de código e fatoração autorregressiva.
2. **KL isola custo de incompatibilidade.** Surge em entropia cruzada, inferência variacional, MaxEnt, RLHF, PAC-Bayes e geometria da informação — mas entre objetos diferentes em cada caso.
3. **Jensen controla a ordem entre média e não linearidade.** Garantias de ensemble, ELBO, log-sum e muitos limites variacionais vêm daí.
4. **MI mede o valor preditivo de uma observação.** CMI mede valor adicional, DPI limita processamento e InfoNCE fornece um limite inferior treinável particular.
5. **Codificação dá significado operacional às probabilidades.** Um modelo probabilístico vira compressor apenas junto de codificador de entropia e protocolo compartilhado de decodificação.
6. **Inclinação exponencial é atualização universal sob restrições.** Unifica MaxEnt, famílias exponenciais, softmax e políticas regularizadas por KL.
7. **Informação não substitui tarefa, computação ou semântica.** Uma fórmula só se torna útil depois de fixar variáveis, critério de qualidade, observações disponíveis e restrições de recursos.

Com este mapa, as fórmulas deixam de parecer coleção de truques. Tornam-se respostas diferentes a uma pergunta recorrente:

> **Como medir, transmitir, preservar, comparar ou redistribuir incerteza sob restrições explícitas?**

Esta folha de referência não introduz resultados novos. As fontes primárias e condições completas permanecem nas listas de referências dos Módulos 1–15, junto aos tópicos correspondentes.
