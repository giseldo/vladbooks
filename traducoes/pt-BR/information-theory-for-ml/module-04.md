# Módulo 4. Desigualdade de Jensen: quando a média encontra a não linearidade

> **Como ler este módulo.** As seções 4.1–4.5 formam o percurso principal. Um único teorema atravessa três construções conhecidas de ML: ensembles, ELBO e contração da KL por agregação de estados. O aprofundamento matemático sobre a lacuna de Jensen e a divergência de Bregman pode ficar para uma segunda leitura. Para seguir ao Módulo 5, basta compreender a direção da desigualdade, as condições de igualdade e duas consequências práticas: garantias para ensembles e a desigualdade log-soma.

## 4.1. Tirar a média primeiro ou calcular a perda primeiro?

Em aprendizado de máquina, uma média raramente aparece sozinha. Geralmente vem antes ou depois de uma não linearidade: logaritmo, exponencial, quadrado, softmax ou `logsumexp`. Quando aparece uma função não linear, a ordem das operações importa.

Considere o menor exemplo possível. Dois modelos atribuem à classe observada as probabilidades

$$q_1(y\mid x)=0.9,\qquad q_2(y\mid x)=0.1.$$

A NLL média deles é

$$\frac{-\ln0.9-\ln0.1}{2}\approx1.204\ \text{nats}.$$

Se calcularmos primeiro a média das probabilidades, obtemos $0.5$ e, então,

$$-\ln0.5\approx0.693\ \text{nats}.$$

Nenhum dos modelos originais melhorou. Apenas mudamos a ordem de duas operações:

$$-\log\left(\frac{q_1+q_2}{2}\right)\qquad\text{em vez de}\qquad\frac{-\log q_1-\log q_2}{2}.$$

A diferença vem da curvatura de $-\log u$. O mesmo padrão reaparece em cenários mais importantes:

- um ensemble mistura predições antes de receber uma pontuação logarítmica;
- um modelo de variáveis latentes soma ou integra explicações ocultas antes de aplicar o logaritmo;
- uma transformação de dados combina estados antes de compararmos as distribuições resultantes por KL;
- a média de logits passa pela função convexa `logsumexp`.

Cada caso faz a mesma pergunta:

$$\phi(\mathbb E X)\qquad\text{ou}\qquad\mathbb E[\phi(X)]?$$

> **A desigualdade de Jensen funciona como bússola quando tentamos deslocar uma média através de uma não linearidade.** Ela indica o sentido da mudança; a lacuna de Jensen mede o custo da troca.

Salvo indicação em contrário, este módulo usa logaritmos naturais. Trocar a base apenas multiplica quantidades logarítmicas por uma constante positiva e, portanto, não muda o sentido de nenhuma desigualdade.

## 4.2. Desigualdade de Jensen: a curvatura determina o sentido

### De uma corda a uma variável aleatória

Seja $C\subseteq\mathbb R^d$ convexo. Uma função $\phi:C\to\mathbb R$ é convexa se, para todos $x_1,x_2\in C$ e $\lambda\in[0,1]$,

$$\phi(\lambda x_1+(1-\lambda)x_2)\le\lambda\phi(x_1)+(1-\lambda)\phi(x_2).$$

Geometricamente, a corda que liga dois pontos do gráfico fica acima do próprio gráfico. Para uma função côncava, a desigualdade se inverte.

A forma finita ponderada é

$$\phi\!\left(\sum_{j=1}^M\lambda_jx_j\right)\le\sum_{j=1}^M\lambda_j\phi(x_j),\qquad\lambda_j\ge0,\quad\sum_j\lambda_j=1.$$

Passar de uma mistura finita a uma variável aleatória dá a forma de esperança conhecida como desigualdade de Jensen. Se as esperanças necessárias existem e $X$ assume valores em $C$,

$$\boxed{\phi(\mathbb E[X])\le\mathbb E[\phi(X)]}.$$

Para $\phi$ côncava, o sentido se inverte:

$$\boxed{\phi(\mathbb E[X])\ge\mathbb E[\phi(X)]}.$$

![](assets/information-theory-for-ml/en/module-04/M4_jensen_EN.png)

Quatro funções reaparecerão ao longo do curso:

| Função | Curvatura | O que nos fornece |
|---|---|---|
| $-\log u$, $u>0$ | estritamente convexa | garantia para misturas de probabilidades |
| $\log u$, $u>0$ | estritamente côncava | ELBO e outros limites inferiores |
| $\operatorname{LSE}(z)=\log\sum_ke^{z_k}$ | convexa | garantia para média de logits |
| $u\log u$, $u\ge0$ | convexa | desigualdade log-soma e convexidade da KL |

O quadrado fornece o caso especial mais familiar:

$$(\mathbb EX)^2\le\mathbb E[X^2],$$

ou, de forma equivalente,

$$\operatorname{Var}(X)=\mathbb E[X^2]-(\mathbb EX)^2\ge0.$$

### Uma prova curta que vale a pena ver uma vez

Suponha que $\phi$ seja diferenciável e convexa, e seja $m=\mathbb EX$. O hiperplano tangente a uma função convexa é um limite inferior global:

$$\phi(x)\ge\phi(m)+\nabla\phi(m)^\top(x-m).$$

Tomando esperanças,

$$\begin{aligned}\mathbb E[\phi(X)]&\ge\phi(m)+\nabla\phi(m)^\top(\mathbb EX-m)\\&=\phi(m).\end{aligned}$$

O termo linear desaparece justamente porque a tangente é calculada na média $m$. Esse é todo o mecanismo. No caso geral não diferenciável, um subgradiente de suporte cumpre o mesmo papel; a versão diferenciável basta para as aplicações de ML abaixo.

### Quando há igualdade?

Se $\phi$ é estritamente convexa no fecho convexo do suporte essencial de $X$, então

$$\phi(\mathbb EX)=\mathbb E\phi(X)$$

só é possível quando $X$ é constante quase certamente. Numa mistura finita de pesos positivos, todos os argumentos que participam efetivamente precisam coincidir.

Para uma função convexa, mas não estritamente convexa, são possíveis casos de igualdade não triviais — por exemplo, quando o suporte está inteiramente numa região em que a função é afim.

Isso não é apenas uma nota técnica. Responde a uma pergunta prática: **quando a média realmente muda algo?** Se os modelos fornecem o mesmo argumento relevante, Jensen não cria ganho; se os argumentos diferem e a função tem curvatura entre eles, a lacuna é diferente de zero.

### Aprofundamento matemático: lacuna, curvatura e divergência de Bregman

Para $\phi$ convexa, definimos a lacuna de Jensen

$$J_\phi(X):=\mathbb E\phi(X)-\phi(\mathbb EX)\ge0.$$

Se $X$ é escalar, concentrada perto de $m=\mathbb EX$, e $\phi$ é duas vezes diferenciável, uma expansão de Taylor fornece a aproximação local

$$J_\phi(X)\approx\frac12\phi''(m)\operatorname{Var}(X).$$

Em várias dimensões, a expressão correspondente é

$$J_\phi(X)\approx\frac12\operatorname{tr}\!\left(\nabla^2\phi(m)\operatorname{Cov}(X)\right).$$

Isso dá uma intuição útil de engenharia: calcular a média só faz diferença quando há tanto **dispersão nos argumentos** quanto **curvatura nas direções relevantes**. O slogan “modelos mais diversos sempre formam um ensemble melhor” é grosseiro demais. Importa a diversidade das predições nas direções em que a perda tem curvatura.

Para $\phi$ convexa e diferenciável, definimos a divergência de Bregman

$$D_\phi(x,m)=\phi(x)-\phi(m)-\nabla\phi(m)^\top(x-m).$$

Mais uma vez, o termo linear desaparece quando calculamos a média:

$$\boxed{J_\phi(X)=\mathbb E D_\phi(X,\mathbb EX)}.$$

Para $\phi(x)=x^2/2$, o lado direito é $\operatorname{Var}(X)/2$. Assim, a lacuna de Jensen pode ser lida como um deslocamento médio, sensível à curvatura, entre um argumento aleatório e sua média. Essa conexão é útil, mas não é necessária para o percurso principal.

## 4.3. Ensembles: garantia exata para log-loss

Suponha que $M$ modelos produzam distribuições $q_1(y\mid x),\ldots,q_M(y\mid x)$, com pesos $\lambda_j\ge0$ cuja soma é 1. Há pelo menos duas maneiras naturais de montar um ensemble, e elas definem modelos preditivos distintos.

### Mistura de probabilidades

Defina a mistura aritmética

$$q_{\mathrm{mix}}(y\mid x)=\sum_{j=1}^M\lambda_jq_j(y\mid x).$$

Para o rótulo observado $y$, a função $-\log u$ é estritamente convexa, então

$$\boxed{-\log q_{\mathrm{mix}}(y\mid x)\le\sum_{j=1}^M\lambda_j[-\log q_j(y\mid x)]}.$$

Isso é mais forte que uma afirmação média sobre o conjunto de teste: vale **para cada exemplo individual**. Calcular a média num conjunto de dados preserva a desigualdade.

Há igualdade quando todos os modelos com peso positivo atribuem a mesma probabilidade à classe observada. Suas distribuições completas ainda podem diferir: a NLL por exemplo só enxerga a coordenada da classe observada.

A fórmula compara a mistura com o membro médio, não com o melhor membro. Tampouco promete automaticamente maior acurácia top-1, melhor calibração em toda distribuição ou robustez a mudanças de domínio. Esse não é um defeito do resultado; é seu alcance exato: **para predições fixas, uma mistura de probabilidades não é pior do que o membro médio em log-loss**.

### Média de logits

Seja $q_j=\operatorname{softmax}(z_j)$ e tire a média dos logits, em vez das probabilidades:

$$\bar z=\sum_j\lambda_jz_j.$$

A entropia cruzada para a classe $y$ é

$$\ell(z,y)=\operatorname{LSE}(z)-z_y,\qquad\operatorname{LSE}(z)=\log\sum_ke^{z_k}.$$

`logsumexp` é convexa, e subtrair um termo linear preserva a convexidade. Portanto,

$$\boxed{\ell(\bar z,y)\le\sum_j\lambda_j\ell(z_j,y)}.$$

Esse ensemble também não é pior do que o membro médio em NLL. Sua distribuição, porém, não é a mistura aritmética. Pela definição da softmax,

$$\operatorname{softmax}(\bar z)_k=\frac{\prod_jq_j(k)^{\lambda_j}}{\sum_r\prod_jq_j(r)^{\lambda_j}}.$$

Assim, calcular a média dos logits produz uma **média geométrica normalizada**, também conhecida como pool de opiniões logarítmico.

A distinção tem uma interpretação qualitativa útil:

- a mistura aritmética tolera discordância: se um membro atribui alta probabilidade a uma classe, pode mantê-la em consideração;
- a mistura geométrica exige mais concordância: uma probabilidade muito baixa atribuída por um membro suprime mais fortemente a classe.

Para logits finitos, há igualdade na desigualdade dos logits, em particular, quando todos os modelos definem a mesma distribuição softmax — isto é, quando os logits diferem apenas por constantes aditivas comuns a todas as classes.

### Nenhum método vence sempre

![](assets/information-theory-for-ml/en/module-04/M4_ensemble_EN.png)

Considere dois exemplos, com pesos iguais e classe observada 1:

| Exemplo | NLL média dos membros | Mistura de probabilidades | Média de logits |
|---|---:|---:|---:|
| $q_1=(0.7,0.2,0.1)$, $q_2=(0.2,0.3,0.5)$ | 0.983 | **0.799** | 0.812 |
| $q_1=(0.83,0.01,0.16)$, $q_2=(0.11,0.88,0.01)$ | 1.197 | 0.755 | **0.367** |

A mistura aritmética vence no primeiro exemplo; a geométrica, no segundo. Ambas satisfazem sua garantia de Jensen, mas não existe uma ordem universal entre elas.

### Detalhe de implementação: são linhas de código diferentes

Se os modelos já retornam logits, calcule a mistura de probabilidades de forma estável no espaço logarítmico:

```python
import torch
import torch.nn.functional as F

# logits: [num_models, num_classes]
# weights: [num_models], positivos e somando um
# target: índice escalar da classe
log_probs = F.log_softmax(logits, dim=-1)
log_weights = weights.log()

# Mistura aritmética de probabilidades, calculada de forma estável.
log_q_mix = torch.logsumexp(
    log_probs + log_weights[:, None], dim=0
)
loss_probability_mix = -log_q_mix[target]

# Média de logits produz um pool geométrico normalizado.
mean_logits = (weights[:, None] * logits).sum(dim=0)
loss_logit_mix = F.cross_entropy(
    mean_logits[None, :],
    torch.tensor([target], device=logits.device),
)
```

A média dos logits não é um substituto numericamente conveniente para a média das probabilidades. É outra operação e pode produzir uma predição substancialmente diferente.


## 4.4. ELBO: o logaritmo fica fora das explicações ocultas

Num modelo de variáveis latentes, uma observação $x$ pode ter várias explicações ocultas $z$. A verossimilhança marginal as soma:

$$p_\theta(x)=\int p_\theta(x,z)\,dz.$$

O treinamento precisa de $\log p_\theta(x)=\log\int p_\theta(x,z)\,dz$, mas a integral muitas vezes é intratável. O problema estrutural conhecido reaparece: o logaritmo é aplicado **depois** da soma sobre estados ocultos.

Introduza uma distribuição variacional $q_\phi(z\mid x)$ que seja positiva onde quer que $p_\theta(x,z)>0$. Então

$$\begin{aligned}\log p_\theta(x)&=\log\int q_\phi(z\mid x)\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz\\&=\log\mathbb E_{q_\phi(z\mid x)}\!\left[\frac{p_\theta(x,Z)}{q_\phi(Z\mid x)}\right].\end{aligned}$$

O logaritmo é côncavo, então Jensen inverte o sentido da desigualdade:

$$\boxed{\log p_\theta(x)\ge\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x,Z)-\log q_\phi(Z\mid x)]}.$$

O lado direito é o **limite inferior da evidência** (`evidence lower bound`, ELBO):

$$\operatorname{ELBO}(x):=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x,Z)-\log q_\phi(Z\mid x)].$$

Aqui, Jensen não apenas certifica a existência de um limite. Ela transforma uma integral logarítmica difícil numa esperança que pode ser estimada com amostras de $q_\phi$ e otimizada com gradientes estocásticos.

### A lacuna é conhecida exatamente

Usando $p_\theta(z\mid x)=p_\theta(x,z)/p_\theta(x)$, obtemos

$$\log p_\theta(x)-\operatorname{ELBO}(x)=\mathbb E_{q_\phi}\!\left[\log\frac{q_\phi(Z\mid x)}{p_\theta(Z\mid x)}\right]=D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x)).$$

Portanto,

$$\boxed{\log p_\theta(x)=\operatorname{ELBO}(x)+D_{\mathrm{KL}}(q_\phi(z\mid x)\|p_\theta(z\mid x))}.$$

![](assets/information-theory-for-ml/en/module-04/M4_elbo_EN.png)

A condição de igualdade de Jensen recebe agora uma interpretação probabilística. O peso de importância

$$W(z)=\frac{p_\theta(x,z)}{q_\phi(z\mid x)}$$

precisa ser constante sob $z\sim q_\phi$. Isso ocorre exatamente quando $q_\phi(z\mid x)=p_\theta(z\mid x)$ quase em toda parte. Nesse caso, $W(z)=p_\theta(x)$ e o limite é justo.

### Um exemplo discreto pequeno

Para um $x$ fixo, suponha que $p(x,z=0)=0.09$ e $p(x,z=1)=0.01$. Então $p(x)=0.1$ e $p(z\mid x)=(0.9,0.1)$. Tomemos a aproximação grosseira $q(z\mid x)=(0.5,0.5)$. Temos

$$\log p(x)=\ln0.1\approx-2.303,$$

$$\operatorname{ELBO}(x)=\frac12\ln\frac{0.09}{0.5}+\frac12\ln\frac{0.01}{0.5}\approx-2.813.$$

A lacuna é $-2.303-(-2.813)\approx0.511$ nat, exatamente

$$D_{\mathrm{KL}}((0.5,0.5)\|(0.9,0.1)).$$

O valor 0,511 não é uma penalidade acrescentada manualmente. É o custo exato de usar $q$ em vez da posterior verdadeira.

### A forma conhecida dos VAEs

Se o modelo conjunto se fatoriza como $p_\theta(x,z)=p(z)p_\theta(x\mid z)$, o ELBO se torna

$$\boxed{\operatorname{ELBO}(x)=\mathbb E_{q_\phi(z\mid x)}[\log p_\theta(x\mid z)]-D_{\mathrm{KL}}(q_\phi(z\mid x)\|p(z))}.$$

O primeiro termo costuma ser chamado de termo de reconstrução, embora matematicamente seja uma log-verossimilhança condicional esperada e sua forma exata dependa do decodificador. O segundo compara a posterior aproximada com a priori. Ele decorre da decomposição probabilística; não é um regularizador externo anexado depois ao objetivo.

O resultado positivo já é forte: maximizar o ELBO eleva um limite inferior computável de $\log p_\theta(x)$; o quão justo é o limite depende da KL em relação à posterior verdadeira; e uma família variacional mais rica pode reduzir a melhor lacuna alcançável.

O limite da afirmação também importa. Um ELBO maior não garante ótimo global, representação latente útil para toda tarefa posterior nem otimização fácil. IWAE, lacuna de amortização e colapso da posterior ficam para o Módulo 9, que apresentará todo o cenário dos VAEs.

## 4.5. Desigualdade log-soma: o que se perde ao fundir estados

Suponha que $P$ e $Q$ difiram em quatro estados e depois agrupemos esses estados em dois conjuntos. Descartamos detalhes. A distinguibilidade KL das distribuições pode aumentar?

Não. O mecanismo algébrico é a **desigualdade log-soma**.

### Enunciado

Sejam $a_i,b_i\ge0$, com $A=\sum_i a_i$ e $B=\sum_i b_i$. Adotemos as convenções $0\log(0/b):=0$ e $a\log(a/0):=+\infty$ para $a>0$. Então

$$\boxed{\sum_i a_i\log\frac{a_i}{b_i}\ge A\log\frac AB}.$$

Se $A,B>0$ e o lado esquerdo é finito, há igualdade exatamente quando os vetores normalizados coincidem: $a_i/A=b_i/B$ para todos os índices relevantes. Equivalentemente, as razões $a_i/b_i$ são constantes.

### Por que é a mesma não negatividade da KL

Normalize as sequências: $p_i=a_i/A$ e $q_i=b_i/B$. Então

$$\begin{aligned}\sum_i a_i\log\frac{a_i}{b_i}&=A\sum_i p_i\log\frac{Ap_i}{Bq_i}\\&=A\log\frac AB+A D_{\mathrm{KL}}(P\|Q)\\&\ge A\log\frac AB.\end{aligned}$$

A desigualdade log-soma não é um truque independente a memorizar junto à KL. É a não negatividade da KL depois da normalização adequada.

Também pode ser derivada diretamente pela desigualdade de Jensen aplicada à função convexa $u\log u$, com pesos $b_i/B$. As duas provas expõem a mesma estrutura por perspectivas diferentes.

### Convexidade conjunta da KL: a mistura oculta o índice do componente

Sejam $(P_j,Q_j)$ pares de distribuições com pesos $\lambda_j$. Para cada resultado, aplique log-soma a $a_j=\lambda_jp_j(x)$ e $b_j=\lambda_jq_j(x)$; em seguida, some sobre $x$. Isso fornece

$$\boxed{D_{\mathrm{KL}}\!\left(\sum_j\lambda_jP_j\middle\|\sum_j\lambda_jQ_j\right)\le\sum_j\lambda_jD_{\mathrm{KL}}(P_j\|Q_j)}.$$

Esta é a **convexidade conjunta da KL**.

A fórmula tem uma interpretação experimental útil. Primeiro escolhemos um índice $J=j$ e depois sorteamos uma observação de $P_j$ ou $Q_j$. Enquanto $J$ está visível, a distinguibilidade média é o lado direito. Se ocultarmos $J$, restando apenas as misturas, a distinguibilidade não pode aumentar. A mistura removeu informação sobre qual componente gerou a observação.

Com $P$ fixo, obtemos

$$D_{\mathrm{KL}}\!\left(P\middle\|\sum_j\lambda_jQ_j\right)\le\sum_j\lambda_jD_{\mathrm{KL}}(P\|Q_j),$$

a versão no nível das distribuições da garantia para ensembles de probabilidades.

### Agregação de estados não aumenta a KL

Substitua o estado detalhado $X$ por um rótulo de grupo $Y=T(X)$. Para cada grupo $y$, aplique log-soma aos valores $p(x)$ e $q(x)$ sobre a fibra $\{x:T(x)=y\}$. Somando sobre os grupos,

$$\boxed{D_{\mathrm{KL}}(P_Y\|Q_Y)\le D_{\mathrm{KL}}(P_X\|Q_X)}.$$

![](assets/information-theory-for-ml/en/module-04/M4_logsum_EN.png)

Para $P=(0.4,0.3,0.2,0.1)$ e $Q=(0.1,0.2,0.3,0.4)$, temos $D(P\|Q)\approx0.4564$ nat. Agrupemos os dois primeiros estados e os dois últimos: $\bar P=(0.7,0.3)$ e $\bar Q=(0.3,0.7)$. Então $D(\bar P\|\bar Q)\approx0.3389$ nat. A distinguibilidade diminuiu porque já não vemos como a massa de probabilidade se distribui **dentro** de cada grupo.

A condição de igualdade é especialmente informativa. A KL é preservada exatamente quando a razão de verossimilhanças $p(x)/q(x)$ é constante dentro de cada grupo. Equivalentemente, quando as massas do grupo são positivas, $P(X=x\mid Y=y)=Q(X=x\mid Y=y)$. Conhecido o grupo, o estado detalhado não fornece evidência adicional para distinguir $P$ de $Q$. Essa é a forma algébrica exata da afirmação de que a compressão não perdeu nada relevante para essa distinção. O mesmo padrão levará à desigualdade de processamento de dados e às estatísticas suficientes.

Para um canal estocástico arbitrário, a prova tem a mesma forma: aplique log-soma aos termos $p(x)K(y\mid x)$ e $q(x)K(y\mid x)$. No Módulo 5, essa construção será a base do processamento de informação mútua.

## 4.6. Um teorema, quatro mecanismos práticos

| Onde aparece a média | Não linearidade | Consequência de Jensen |
|---|---|---|
| probabilidades do modelo | $-\log$ | NLL da mistura não supera a NLL média |
| logits do modelo | `logsumexp` | NLL da média dos logits não supera a NLL média |
| explicações ocultas $z$ | $\log$ | limite inferior ELBO |
| termos de uma soma ou estados agrupados | $u\log u$ | log-soma, convexidade da KL e contração da distinguibilidade |

A habilidade importante não é apenas reconhecer a palavra “Jensen” numa prova. É fazer uma pergunta que possa ser reutilizada:

> **O que está sendo promediado, qual função é aplicada depois da média e qual é a curvatura dessa função no domínio relevante?**

Essa pergunta evita dois erros opostos. O primeiro é trocar operações como se a não linearidade fosse linear. O segundo é enxergar convexidade e tirar uma conclusão muito mais ampla sobre o sistema inteiro. Jensen compara quantidades específicas numa configuração fixa; generalização, otimização e comportamento sob mudança de distribuição exigem argumentos próprios.

O mesmo mecanismo reaparecerá em formas mais ricas:

- no Módulo 5, log-soma se torna processamento de dados para KL e informação mútua;
- no Módulo 8, condições de igualdade voltam junto a estatísticas suficientes e famílias exponenciais;
- no Módulo 9, o ELBO aparece em VAEs, Gargalo de Informação e taxa-distorção;
- no Módulo 11, convexidade produz representações variacionais de divergências;
- no Módulo 12, KL aparece como termo de complexidade em PAC-Bayes.

## 4.7. O que levar para a prática de ML

1. Para $\phi$ convexa, $\phi(\mathbb EX)\le\mathbb E\phi(X)$; para uma função côncava, o sentido se inverte.
2. A lacuna vem tanto da dispersão dos argumentos quanto da curvatura da função. Calcular a média de predições idênticas não muda nada.
3. Mistura de probabilidades e média de logits definem ensembles diferentes. Ambos superam o membro médio em NLL, mas nenhum domina universalmente o outro.
4. O ELBO é Jensen aplicada diretamente à log-verossimilhança marginal; sua lacuna exata é $D_{\mathrm{KL}}(q(z\mid x)\|p(z\mid x))$.
5. Log-soma é uma forma operacional da não negatividade da KL. Explica a convexidade conjunta e por que fundir estados não aumenta a distinguibilidade.
6. Convexidade dá uma garantia local exata sobre quantidades especificadas. Não substitui verificações de otimização, generalização, calibração ou desempenho na distribuição-alvo.

## 4.9. Referências e fontes primárias

- Boyd e Vandenberghe, *Convex Optimization* — funções convexas, hiperplanos de suporte, `logsumexp` e desigualdade de Jensen.
- Cover e Thomas, *Elements of Information Theory* — desigualdade log-soma, convexidade conjunta da KL e processamento de dados.

