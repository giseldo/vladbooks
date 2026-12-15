# Módulo 13 — Exercícios

## Exercício 1. Por que uma cadeia interna não acrescenta informação de Shannon

Seja $(X,Y^*)\sim P$ e $C=G_\theta(X,U)$, com $U\perp Y^*\mid X$.

1. Prove $I(Y^*;C\mid X)=0$.
2. Derive $H(Y^*\mid X,C)=H(Y^*\mid X)$.
3. Explique por que um modelo restrito ainda pode se tornar mais preciso.
4. Dê uma observação externa $O$ para a qual $I(Y^*;O\mid X)>0$.

**Solução.** Dado $X$, a variável $C$ depende apenas da aleatoriedade $U$, que é condicionalmente independente de $Y^*$. Logo $Y^*\perp C\mid X$, o que implica MI condicional nula e a identidade de entropia. Uma cadeia pode reorganizar informação já presente em $X$ de forma mais acessível a um decodificador com capacidade restrita, sem acrescentar informação no sentido de Shannon. Uma observação externa como o resultado de uma ferramenta que consulta uma fonte adicional pode conter informação nova sobre $Y^*$ além de $X$.

## Exercício 2. Votação e erros correlacionados

Para $N$ ímpar, derive

$$P_{maj}(N,p)=\sum_{r=(N+1)/2}^{N}{N\choose r}p^r(1-p)^{N-r}.$$

1. Mostre que, para $p>1/2$ e tentativas independentes, a probabilidade tende a 1.
2. O que ocorre para $p<1/2$?
3. Construa um modelo de erros totalmente correlacionados em que aumentar $N$ não ajuda.
4. Que mecanismos de amostragem podem reduzir a correlação entre trajetórias?

**Solução.** A soma binomial é a probabilidade de pelo menos metade mais um dos votos estar correto. Pela lei dos grandes números, a fração de votos corretos converge a $p$: se $p>1/2$, a maioria correta tende a ocorrer com probabilidade 1; se $p<1/2$, a maioria tende a estar errada. No modelo totalmente correlacionado, todas as tentativas repetem o mesmo resultado aleatório, então votar não altera a probabilidade de sucesso. Diversificar sementes, temperaturas, prompts ou amostradores pode reduzir correlação, embora não garanta independência.

## Exercício 3. Best-of-$N$ com verificador imperfeito

1. Com verificador ideal, prove $P_{success}=1-(1-p)^N$.
2. Construa um exemplo em que candidatos incorretos às vezes recebem pontuações maiores que candidatos corretos.
3. Explique por que aumentar $N$ pode reduzir a acurácia do candidato escolhido enquanto oracle pass@N cresce.
4. Quais duas métricas devem ser reportadas para separar qualidade do gerador e do verificador?

**Solução.** Se cada candidato é correto com probabilidade independente $p$, a chance de nenhum dos $N$ estar correto é $(1-p)^N$; o complemento é a fórmula. Um verificador imperfeito pode atribuir pontuação alta a uma resposta incorreta, por exemplo, por favorecer uma justificativa plausível porém factualmente falsa. Com mais amostras, aumenta a chance de existir uma resposta correta (oracle pass@N), mas também a chance de surgir um erro com pontuação espuriamente alta que o verificador seleciona. Reporte oracle pass@N e a acurácia do candidato efetivamente selecionado.

## Exercício 4. ICL como mistura Bayesiana

Seja $Z$ uma tarefa latente. As demonstrações $D$ e o novo par $(x_{m+1},y_{m+1})$ são condicionalmente independentes dado $Z$, cada qual com lei $p(x,y\mid z)$.

1. Derive $p(z\mid D)$.
2. Derive a preditiva posterior para uma nova entrada. Quando se pode trocar $p(z\mid x_{m+1},D)$ por $p(z\mid D)$?
3. Mostre que $I(Z;D)\ge0$.
4. Explique por que isso é exato apenas para o modelo gerativo declarado, não uma descrição universal de todo LLM.
5. Compare os papéis informacionais das demonstrações $D$ e de uma cadeia interna gerada $C$.

**Solução.** Bayes dá $p(z\mid D)\propto p(z)\prod_{(x_i,y_i)\in D}p(x_i,y_i\mid z)$. A preditiva marginaliza a tarefa latente: $p(y_{m+1}\mid x_{m+1},D)=\sum_zp(y_{m+1}\mid x_{m+1},z)p(z\mid x_{m+1},D)$. Pela independência condicional postulada, se a distribuição de $x_{m+1}$ não informa sobre $Z$ além de $D$, pode-se usar $p(z\mid D)$. MI é uma KL entre a distribuição conjunta e o produto das marginais, portanto não negativa. O argumento depende das independências e da família gerativa assumidas; um LLM arbitrário não precisa corresponder a esse modelo. Demonstrações externas podem atualizar a distribuição sobre $Z$; uma cadeia interna gerada a partir de $X$ não acrescenta MI sobre o alvo condicionado em $X$, embora possa facilitar o processamento.

## Exercício 5. Fidelidade e monitorabilidade

Projete um experimento para um modelo de raciocínio: escolha tarefas com respostas verificáveis; obtenha trajetória intermediária e resposta final; aplique ao menos três intervenções (remover uma etapa, mudar um número, inserir inferência falsa ou parafrasear); defina métricas separadas para sensibilidade causal, robustez da resposta e qualidade do monitoramento externo; explique por que uma resposta inalterada pode indicar reconstrução robusta ou desconsideração da cadeia visível; proponha um teste de monitorabilidade após otimização contra o monitor.

**Proposta.** Use tarefas determinísticas com gabarito automático e intervenções contrafactuais pareadas. Meça a mudança na resposta após cada intervenção como sensibilidade causal; a taxa de respostas ainda corretas como robustez; e precisão/recall de um avaliador independente ao detectar erros inseridos como qualidade de monitoramento. Resposta inalterada pode refletir cálculo independente correto ou uma cadeia sem influência causal. Para testar monitorabilidade sob pressão, otimize o modelo para obter boa pontuação do monitor e compare, em conjunto oculto, a detecção de erros reais e a concordância entre explicações e processo causal.

## Exercício 6. Python: computação, votação e verificação

Execute `M13_test_time_compute_experiments.py`. O arquivo contém: paridade comparando uma leitura linear de $X$ com leitura de um estado de trabalho sequencial; votação com erros independentes e correlacionados; e best-of-$N$ com verificadores bom e fraco.

Explique por que o rascunho torna a resposta linearmente acessível apesar de $I(Y;C\mid X)=0$; por que a correlação reduz o retorno de amostras adicionais; e por que oracle pass@N pode crescer enquanto a acurácia selecionada diminui.

**Resposta.** O estado intermediário pode implementar uma representação ou algoritmo que o decodificador linear consegue ler, embora não contenha informação nova em relação a $X$. Erros correlacionados fazem várias amostras falharem juntas, reduzindo o benefício da agregação. A busca aumenta a chance de incluir uma resposta correta, mas um verificador fraco pode selecionar uma incorreta de pontuação alta.

## Bônus. Quando uma diferença de entropia cruzada é CMI

Para estados arbitrários $S_{j-1}$ e $S_j$, prove

$$H(Y\mid S_{j-1})-H(Y\mid S_j)=I(Y;S_j\mid S_{j-1})-I(Y;S_{j-1}\mid S_j).$$

Derive a simplificação para estados aninhados; introduza preditores $g_{j-1}$ e $g_j$ e derive a decomposição pelas lacunas variacionais; indique quando a diferença de entropia cruzada coincide com CMI; explique por que a entropia preditiva de um único modelo não estabelece essas condições.

**Solução.** Expanda cada MI condicional como diferença de entropias condicionais; os termos se cancelam e resulta a identidade. Se $S_{j-1}$ é função de $S_j$, então $I(Y;S_{j-1}\mid S_j)=0$, restando a CMI. A entropia cruzada de cada preditor é a entropia condicional verdadeira mais uma KL esperada entre posterior real e preditor; ao subtrair, a diferença inclui a diferença dessas lacunas. Igualdade com CMI exige lacunas iguais (por exemplo, ambos os preditores Bayesianos). A entropia reportada por um único modelo não comprova calibração, optimalidade nem igualdade dessas lacunas.
