# Módulo 9. RLVR e GRPO: recompensas verificáveis, estimativas relativas ao grupo e estabilidade

> **Versão do material:** 2026.21  
> **Revisão do texto explicativo:** 2026-10-27  
> **Recorte factual:** 2026-08-05  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — navegador e unidade central de processamento (CPU); nível B — Colab T4 gratuito com Adaptação de Baixa Ordem (LoRA)  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 10–13 horas, sem treinamento opcional do modelo

O Módulo 8, “RLHF e otimização direta de preferências” ([abrir módulo](/courses/rl-for-llm/module-08/)), comparou RLHF com otimização de política sobre pares de preferência fixos. Agora examinamos em detalhe um ciclo com dados novos: para cada prompt, são produzidas várias respostas, um procedimento de verificação atribui recompensas e a atualização seguinte do treinamento altera a distribuição das respostas futuras.

Esse regime é chamado de aprendizado por reforço com recompensas verificáveis (RLVR). A Otimização de Política Relativa ao Grupo (GRPO) é frequentemente usada nele, mas os nomes não são sinônimos:

- **RLVR** descreve a fonte de feedback: um programa, sistema formal, conjunto de testes ou ambiente consegue verificar o resultado;
- **GRPO** descreve uma maneira de estimar vantagens relativas e atualizar a política sem um crítico aprendido.

O problema prático deste módulo é:

> **Construir um ciclo reproduzível de RLVR em que a recompensa realmente verifique a propriedade pretendida e a variante GRPO escolhida não esconda viés de normalização, incompatibilidade entre políticas ou perda de diversidade.**

Ao concluir o módulo, você será capaz de:

1. distinguir RLVR de GRPO, PPO, otimização direta de preferências e busca durante a inferência;
2. explicar as funções das políticas atual, antiga e de referência numa atualização por grupo;
3. deduzir vantagens relativas ao grupo e o objetivo GRPO canônico com clipping;
4. explicar por que “sem crítico” não significa “sem linha de base”;
5. projetar um verificador e distinguir recompensas falso-positivas e falso-negativas;
6. calcular a probabilidade de um grupo informativo e o custo da reamostragem dinâmica;
7. comparar GRPO original, Dr. GRPO, DAPO e GSPO pela unidade exata de normalização e correção de importância;
8. diagnosticar perda de entropia, deriva de comprimento, truncamento e incompatibilidade entre geração e treinamento;
9. discutir a questão “elicitação versus descoberta” sem exagerar as evidências de pass@k;
10. executar exercícios determinísticos em CPU e preparar um experimento opcional com um modelo de aproximadamente 0,6 bilhão de parâmetros.

A prática continua separada da aula: [exercícios](/courses/rl-for-llm/module-09/exercises/), [questões de avaliação](/courses/rl-for-llm/module-09/tests/) e o [notebook em inglês](/downloads/rl-for-llm/notebooks/module-09-rlvr-grpo.en.ipynb). As fontes primárias e os limites das afirmações de pesquisa aparecem no fim do capítulo.

> **Roteiro de prática.** Tarefas avaliadas, soluções comentadas reveladas após uma tentativa e prática executável vêm depois da aula. A explicação é autocontida.

## Aula 9.1. RLVR como contrato de feedback

Comece antes do otimizador. Aprender com uma verificação exige saber o que ela testa, como pode falhar e quando um grupo de respostas oferece alguma comparação. Só então um número no registro se torna base defensável para uma atualização.

### Etapa 9.1.1 — O que torna uma recompensa verificável

Uma recompensa de RL pode vir de uma pessoa, de um modelo aprendido, de um ambiente ou de uma medição física. RLVR identifica um regime mais específico: existe um procedimento reproduzível para verificar uma resposta ou trajetória.

Exemplos incluem:

- comparar um número ou expressão simbólica com uma referência canonicalizada;
- executar código numa sandbox contra testes;
- verificar uma prova com um kernel formal confiável;
- avaliar uma chamada de ferramenta pelo estado resultante do ambiente;
- pontuar a trajetória de um jogo ou simulador segundo regras explícitas.

Verificável não significa binário. Uma recompensa pode ser real, ter vários componentes ou receber gradação parcial. A pontuação deve vir de um procedimento de verificação declarado e esse procedimento precisa testar algo suficientemente próximo da propriedade pretendida. Um verificador determinístico retorna o mesmo resultado para a mesma entrada completa e versão. Com testes aleatorizados ou ambiente estocástico, o conjunto de testes, o estado do ambiente e a semente aleatória — ou uma distribuição de tentativas explicitamente definida — também fazem parte do experimento. Repetir apenas o texto da resposta não necessariamente repete as condições de verificação. O exemplo numérico a seguir usa uma regra determinística.

O ciclo é

$$q\longrightarrow\{o_i\}_{i=1}^{G}\longrightarrow\{r_i\}_{i=1}^{G}\longrightarrow\{\widehat A_i\}_{i=1}^{G}\longrightarrow\text{atualização da política}.$$

Aqui, $q$ é um prompt, $o_i$ são respostas amostradas pela política antiga, $r_i$ são saídas do verificador e $\widehat A_i$ são estimativas relativas dentro do grupo.

**Limite.** Best-of-N com o mesmo verificador continua sendo busca no momento da inferência quando os parâmetros do modelo não mudam. DPO continua sendo otimização de preferências sobre dados fixos quando não se coletam respostas novas durante a etapa. RLVR começa quando um resultado verificável entra numa atualização da política.

---

### Etapa 9.1.2 — DeepSeek-R1-Zero como caso histórico, não receita universal

O relatório técnico do DeepSeek-R1 apresenta o DeepSeek-R1-Zero como uma etapa de RL iniciada diretamente do DeepSeek-V3-Base, sem uma etapa supervisionada anterior contendo rastros de raciocínio rotulados. Os autores relatam que, durante o treinamento, as respostas ficaram mais longas e passaram a incluir com maior frequência verificações intermediárias, retrocessos e abordagens alternativas.

O relatório também documenta limitações sérias: baixa legibilidade, mistura de idiomas e concentração estreita em tarefas formalmente verificáveis. Por isso, o DeepSeek-R1 final usou um pipeline de várias etapas com dados de início a frio, mais ajuste fino supervisionado, dados amostrados por rejeição e etapas posteriores de RL. A lição histórica vem das duas partes: a execução pura mostra que um sinal verificável pode remodelar fortemente a distribuição das respostas; o pipeline final mostra que essa etapa, sozinha, não é uma receita completa para um modelo útil em geral.

A recompensa de R1-Zero é descrita por dois componentes baseados em regras:

$$R_{\mathrm{regra}}=R_{\mathrm{precisão}}+R_{\mathrm{formato}}.$$

Em matemática, verificava-se a resposta final; para código, usavam-se compilação e testes; um termo separado incentivava a estrutura de resposta exigida.

A fórmula GRPO compacta exibida no relatório inclui um termo KL com coeficiente $\beta$ e uma razão de probabilidades da resposta inteira. O relatório, porém, não fornece um passaporte de execução completo por máquina a partir do qual se possam reconstruir todos os cronogramas da política de referência, detalhes de reutilização de rollouts e escolhas de estimador. A formulação cuidadosa é: **o objetivo relatado permite regularização KL; o coeficiente efetivo e os demais detalhes de engenharia pertencem à implementação versionada ou à configuração da execução**. “R1-Zero era, por definição, GRPO sem qualquer KL” e “todo sistema RLVR deveria copiar a configuração de R1” vão além das evidências disponíveis.

> **Status epistêmico:** projeto do pipeline, tipos de recompensa e comportamento observado são afirmações do relatório técnico dos autores do modelo. Demonstram um processo bem-sucedido em grande escala, não que a ausência de SFT preliminar, a mesma recompensa ou os mesmos hiperparâmetros sejam ideais para outro modelo ou distribuição de tarefas.

---

### Etapa 9.1.3 — Um verificador é uma pilha, não um único booleano

“Recompensa igual a correção” esconde uma sequência de decisões:

$$\text{texto da resposta}\longrightarrow\text{extração}\longrightarrow\text{canonicalização}\longrightarrow\text{verificação}\longrightarrow\text{recompensa}.$$

Uma tarefa numérica precisa especificar onde a resposta aparece, como interpretar frações, se arredondamentos são aceitos e como tratar várias respostas finais. Código acrescenta versão da linguagem, dependências, limites de tempo e memória, acesso à rede e ao sistema de arquivos, aleatoriedade e testes ocultos.

Dois erros têm consequências diferentes:

- **recompensa falso-positiva:** uma resposta incorreta passa e dá à política um incentivo direto para explorar o verificador;
- **recompensa falso-negativa:** uma resposta correta falha, suprimindo uma trajetória útil.

Falsos positivos são especialmente perigosos sob otimização repetida, pois uma brecha rara pode virar a estratégia dominante. Falsos negativos tornam o sinal mais esparso e reduzem o número efetivo de sucessos.

Um passaporte mínimo do verificador registra:

1. versões do analisador sintático e da resposta de referência;
2. regras de canonicalização;
3. formatos aceitos;
4. restrições de execução;
5. testes positivos, negativos e adversariais;
6. categorias de falha: sem resposta, erro de análise, tempo esgotado, exceção, resultado incorreto;
7. hash da configuração para reprodução posterior.

O verificador faz parte da especificação da tarefa, não é um detalhe auxiliar da implementação.

---

### Etapa 9.1.4 — Um verificador numérico: núcleo útil, limites explícitos

A implementação didática usa um contrato estreito e testável:

1. usa o conteúdo do último `\boxed{...}`, quando houver;
2. caso contrário, usa o último número ou fração;
3. remove separadores de milhares;
4. interpreta frações exatamente com `Fraction`;
5. compara com tolerâncias absoluta e relativa.

```python
from module_9_reference import verify_numeric_answer

assert verify_numeric_answer(r"Final: \boxed{3/7}", "0.428571") == 1
```

Isso serve para um exercício aritmético, mas não é um verificador matemático geral. Ele não sabe automaticamente que $\sqrt{8}=2\sqrt{2}$, não trata conjuntos e intervalos, não acompanha unidades nem verifica condições de existência.

Antes de conectar qualquer regra ao RL, teste pelo menos:

- respostas corretas em todos os formatos permitidos;
- respostas erradas plausíveis;
- um número correto mencionado numa derivação incorreta;
- vários blocos `\boxed{}`;
- denominadores zero;
- `NaN`, infinitos e estouro numérico;
- respostas muito longas;
- tentativas de injetar sequências de controle ou código.

**Regra de engenharia.** Primeiro execute os testes do verificador; depois colete recompensas sem atualizar pesos; em seguida inspecione falhas; só então habilite o aprendizado. Caso contrário, a política explora o comportamento não documentado do analisador, em vez da tarefa pretendida.

---

### Etapa 9.1.5 — Quando um grupo fornece sinal de aprendizado?

Suponha que cada uma das $G$ respostas condicionalmente independentes esteja correta com probabilidade $p$ e que a recompensa seja binária. Um grupo é informativo para uma estimativa de grupo centralizada quando contém pelo menos um sucesso e uma falha:

$$P_{\mathrm{info}}(p,G)=1-p^G-(1-p)^G.$$

Quando $p\approx0$, quase todos os grupos estão totalmente errados; quando $p\approx1$, quase todos estão totalmente corretos. A probabilidade de um grupo não degenerado é máxima perto de $p=1/2$. Aqui “informativo” significa que a centralização deixa um sinal de recompensa relativa. Ainda não diz nada sobre a correção do verificador, a direção da atualização completa ou a generalização. Um grupo pode distinguir respostas segundo o critério errado, e coeficientes diferentes de zero não precisam produzir uma soma vetorial diferente de zero. O cálculo descreve a disponibilidade deste sinal específico, não o valor geral de aprendizado por unidade de computação.

Para $G=8$:

| $p$ | $P_{\mathrm{info}}$ |
|---:|---:|
| 0,01 | 0,0773 |
| 0,10 | 0,5695 |
| 0,50 | 0,9922 |
| 0,90 | 0,5695 |
| 0,99 | 0,0773 |

Para obter $B$ prompts informativos a uma taxa aproximadamente estacionária,

$$\mathbb E[N_{\mathrm{sorteios}}]=\frac{B}{P_{\mathrm{info}}}.$$

Isso motiva reamostragem dinâmica e um currículo de dificuldade móvel. Também altera a distribuição de treinamento: prompts fáceis e quase impossíveis deixam de contribuir com gradientes. Preserve o fluxo original, o motivo de rejeição e a avaliação sobre toda a distribuição retida.

## Aula 9.2. GRPO canônico

As respostas verificadas estão disponíveis. Podemos acompanhar suas recompensas até coeficientes fixos, combinar probabilidades armazenadas com as atuais e traçar o caminho diferenciável até os parâmetros. O objeto central é um lote coletado primeiro e otimizado depois.

### Etapa 9.2.1 — Três políticas e uma fonte de dados

Para o prompt $q$, a política antiga $\pi_{\theta_{\mathrm{old}}}$ amostra um grupo

$$\{o_i\}_{i=1}^{G}\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid q).$$

Três funções precisam permanecer distintas:

1. **política antiga** — fonte real das ações armazenadas e denominador das razões de importância;
2. **política atual** $\pi_\theta$ — modelo cujo gradiente está sendo calculado;
3. **política de referência** $\pi_{\mathrm{ref}}$ — âncora KL opcional.

Políticas antiga e de referência podem começar com pesos idênticos, mas são objetos matemáticos distintos. A política antiga fica congelada durante um lote de rollout e é substituída quando um novo lote é coletado. A referência pode continuar congelada, ser substituída segundo um cronograma explícito ou ser omitida. A política atual muda enquanto o lote é otimizado.

Para o token $o_{i,t}$, defina

$$\rho_{i,t}(\theta)=\frac{\pi_\theta(o_{i,t}\mid q,o_{i,<t})}{\pi_{\theta_{\mathrm{old}}}(o_{i,t}\mid q,o_{i,<t})}.$$

O denominador precisa descrever a **política real de comportamento** após temperatura, máscaras, top-k/top-p e qualquer outro processamento de logits. Se a geração usou uma distribuição transformada, não se podem substituir log-probabilidades da softmax bruta só porque são mais fáceis de obter. Log-probabilidades antigas armazenadas, parâmetros de decodificação e versão do gerador pertencem ao registro do rollout.

O numerador precisa de definição igualmente explícita: é a softmax bruta do modelo atual ou sua política após as mesmas transformações de geração? Quando igualamos políticas antiga e atual antes de uma atualização, queremos dizer essas distribuições, não apenas os arquivos de checkpoint. Numerador e denominador com regras de decodificação diferentes podem divergir antes mesmo do primeiro passo do otimizador. Isso exige a interpretação separada desenvolvida no Módulo 6.

---

### Etapa 9.2.2 — Linha de base do grupo e estimativa de vantagem

Para recompensas $r_1,\ldots,r_G$, o GRPO canônico usa

$$\bar r=\frac1G\sum_{i=1}^{G}r_i,$$

$$\widehat A_i=\frac{r_i-\bar r}{s_r+\varepsilon},$$

onde $s_r$ é o desvio padrão dentro do grupo.

Cada resposta é comparada primeiro com as outras tentativas do mesmo prompt e depois medida em unidades da dispersão de recompensa daquele grupo. O resultado é um coeficiente relativo de treinamento, não uma probabilidade de correção, utilidade absoluta ou valor exato de $A^\pi(s_t,a_t)$ em cada prefixo. Quando o lote é reutilizado, as recompensas e estatísticas do grupo permanecem fixas. A retropropagação não diferencia pelo procedimento de verificação nem pelo sorteio anterior das respostas.

A mesma $\widehat A_i$ costuma ser aplicada a cada token da resposta $o_i$. Isso elimina o modelo de valor aprendido, mas não resolve a atribuição de crédito por token: todo token numa resposta bem-sucedida recebe o mesmo sinal.

É falso dizer que “GRPO não tem linha de base”. A média do grupo é uma linha de base. O que o GRPO remove é um **crítico aprendido** que prevê valores de estado.

Se todas as recompensas forem iguais, a contribuição centralizada da recompensa desaparece. Um termo KL separado, regularizador de entropia ou outro objetivo auxiliar ainda pode produzir uma atualização. Um $\varepsilon$ numérico positivo torna bem definido o caso de dispersão zero; não inventa informação de recompensa.

Considere agora um grupo binário de $G>1$ respostas com exatamente um sucesso. Usando a convenção populacional,

$$\bar r=\frac1G,\qquad s_r^2=\frac1G\left[\left(1-\frac1G\right)^2+(G-1)\left(0-\frac1G\right)^2\right]=\frac{G-1}{G^2}.$$

Assim, $s_r=\sqrt{G-1}/G$. Dividir os dois desvios possíveis em relação a $1/G$ por essa escala dá

$$\widehat A_{\mathrm{sucesso}}=\sqrt{G-1},$$

e cada falha tem

$$\widehat A_{\mathrm{falha}}=-\frac1{\sqrt{G-1}},$$

ignorando o $\varepsilon$ numérico. As estimativas do grupo somam zero, mas sua escala depende da composição do grupo.

Uma soma de coeficientes igual a zero não desliga o aprendizado. Cada coeficiente multiplica o vetor de gradiente de uma resposta diferente. Esses vetores não precisam se cancelar quando combinados com pesos positivos e negativos. A centralização define uma comparação; as derivadas específicas de cada resposta a transformam numa redistribuição de probabilidade, assim como na discussão de linha de base do grupo no Módulo 4.

Os números acima usam divisor $G$ para a variância das recompensas. Um desvio padrão amostral com divisor $G-1$ altera a escala. Também mantenha a constante de normalização $\varepsilon$ distinta do parâmetro de clipping $\epsilon$: os símbolos parecidos têm funções diferentes.

---

### Etapa 9.2.3 — O objetivo com clipping

Acompanhe uma resposta depois da verificação do grupo. Seus tokens agora estão fixos e suas log-probabilidades antigas vêm do registro do rollout. O modelo atual reavalia as mesmas ações nos mesmos prefixos. Cada token recebe uma razão $\rho_{i,t}$, um coeficiente fixo de resposta $\widehat A_i$ e uma contribuição surrogate com clipping. Depois, as contribuições são reduzidas. A verificação determina quais mudanças são desejáveis; as log-probabilidades atuais fornecem o caminho diferenciável até os parâmetros.

Uma implementação que minimiza uma perda usa o negativo do objetivo $J$ abaixo. Essa convenção de sinal não inverte o significado de uma vantagem: um coeficiente positivo favorece localmente a ação selecionada, enquanto um negativo a desfavorece, sujeito ao clipping e aos parâmetros compartilhados.

A apresentação original do DeepSeekMath usa razões em nível de token e calcula a média dos termos de tokens dentro de cada resposta antes de calcular a média das respostas:

$$J_{\mathrm{GRPO}}(\theta)=\mathbb E\left[\frac1G\sum_{i=1}^{G}\frac1{|o_i|}\sum_{t=1}^{|o_i|}\left(\min\left[\rho_{i,t}\widehat A_i,\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)\widehat A_i\right]-\beta K_{i,t}\right)\right].$$

$K_{i,t}$ é o estimador escolhido do desvio em relação à referência. Sua forma exata importa: uma razão de log-probabilidades amostrada, uma forma amostral não negativa como $k_3$ e a KL categórica exata têm variâncias, vieses e contratos de gradiente diferentes.

Escolher um escalar para registrar ainda não é escolher seu gradiente de otimização. O Módulo 6 mostrou por que é necessário especificar a distribuição amostral das ações e dos prefixos, as operações stop-gradient e se a regularização entra diretamente na perda ou já foi incluída na recompensa. Trocar estimadores de diagnóstico sem essa derivação pode alterar a atualização. Até uma soma exata sobre o vocabulário em prefixos antigos não é automaticamente o gradiente exato da KL de sequência da política atual.

O clipping atua de forma diferente para os dois sinais da vantagem:

- quando $\widehat A_i>0$, o ramo superior impede o crescimento adicional da contribuição surrogate depois que a razão aumentou demais;
- quando $\widehat A_i<0$, o ramo inferior limita o aparente ganho de reduzir a probabilidade agressivamente;
- clipping não projeta a política numa região de confiança, não força todas as razões a ficarem no intervalo e não impõe um limite estrito de KL.

A notação varia entre artigos e bibliotecas. DeepSeekMath usa razões por token; o relatório do DeepSeek-R1 mostra uma expressão compacta por sequência; bibliotecas atuais expõem vários níveis de razão e esquemas de redução. Portanto, a palavra GRPO não reconstrói uma implementação. No mínimo, especifique a unidade da razão, o denominador da redução, as épocas por lote de rollout, o tratamento do truncamento e o contrato KL.

---

### Etapa 9.2.4 — Por que a primeira atualização pode dispensar uma razão não trivial

Quando os rollouts foram gerados pela política atual, a reavaliação usa as mesmas transformações de distribuição e os parâmetros ainda não mudaram,

$$\pi_\theta=\pi_{\theta_{\mathrm{old}}},$$

no ponto de avaliação, portanto $\rho_{i,t}=1$. O denominador continua sendo um valor registrado ou resultado de uma política congelada. Só o numerador varia com os parâmetros treináveis:

$$\nabla_\theta\rho_{i,t}(\theta)=\rho_{i,t}(\theta)\nabla_\theta\log\pi_\theta(o_{i,t}\mid q,o_{i,<t}),$$

$$\left.\nabla_\theta\rho_{i,t}\right|_{\theta=\theta_{\mathrm{old}}}=\left.\nabla_\theta\log\pi_\theta(o_{i,t}\mid q,o_{i,<t})\right|_{\theta=\theta_{\mathrm{old}}}.$$

Um valor igual a um é, portanto, compatível com uma derivada diferente de zero. Substituir a razão pela constante `1` no grafo computacional eliminaria essa derivada. Com larguras de clipping positivas, um está dentro do intervalo e o ramo limitante fica inativo nessa avaliação inicial.

As razões importam depois de vários minilotes, várias iterações de otimização sobre as mesmas respostas ou atraso assíncrono do gerador. Os dados tornam-se então progressivamente menos on-policy.

Conte atualizações reais de parâmetros, não apenas chamadas de retropropagação: acumular gradientes em várias partes sem executar o passo do otimizador ainda não muda a política. Por outro lado, após a primeira atualização dos parâmetros, o restante do rollout salvo pertence a uma distribuição anterior. Uma pequena contagem de reutilização não é, por si só, um limite para a distância entre políticas; as razões e outros diagnósticos precisam comprovar se a reutilização continua modesta.

Uma classificação precisa é:

- respostas novas e uma atualização: efetivamente on-policy;
- várias iterações sobre um lote de rollout: near/on-policy com reutilização limitada;
- grande atraso assíncrono ou buffer de longa duração: off-policy, exigindo análise própria.

Registre `num_iterations`, idade do rollout, checkpoint do gerador e distribuição das razões. “Usamos GRPO” não informa nenhum desses detalhes.

---

### Etapa 9.2.5 — Relação com REINFORCE, RLOO e PPO

Remova a KL e examine o ponto inicial em que as políticas coincidem e o clipping está inativo. Para o grupo fixo, a derivada do objetivo da Etapa 9.2.3 é

$$\widehat g_{\mathrm{média}}=\frac1G\sum_{i=1}^{G}\frac{\widehat A_i}{|o_i|}\left.\nabla_\theta\log\pi_\theta(o_i\mid q)\right|_{\theta=\theta_{\mathrm{old}}}.$$

Somar as log-probabilidades dos tokens produziu uma log-probabilidade da resposta inteira, mas o denominador de comprimento permanece. Remover clipping ou reutilização não remove essa redução.

Faça uma escolha adicional: some as contribuições por token em vez de calculá-las como média dentro de cada resposta. Isso produz a expressão semelhante a REINFORCE para a resposta inteira:

$$\widehat g=\frac1G\sum_{i=1}^{G}\widehat A_i\nabla_\theta\log\pi_\theta(o_i\mid q).$$

Com comprimentos iguais, essas reduções diferem por um multiplicador comum. Com comprimentos diferentes, reponderam exemplos de forma relativa. “Semelhante a REINFORCE” descreve a forma, não uma garantia de ausência de viés para qualquer $\widehat A_i$. A média comum inclui a própria recompensa da resposta, e o desvio $s_r$ depende do grupo inteiro. Nenhuma dessas dependências desaparece ao renomear o estimador.

O REINFORCE Leave-One-Out (RLOO) usa, em vez disso, a média das recompensas **das outras** respostas para a resposta $i$:

$$b_{-i}=\frac1{G-1}\sum_{j\ne i}r_j.$$

Sob amostragem condicionalmente independente, essa linha de base é independente da ação atual e evita o fator de escala amostral finita $(G-1)/G$ induzido pela média comum do grupo. Em geral, GRPO mantém a média comum do grupo e acrescenta normalização, clipping e, às vezes, KL.

A afirmação sobre $(G-1)/G$ vale para a comparação com linha de base de grupo não padronizada do Módulo 4, antes de introduzir padronização aleatória, clipping ou outras operações de reponderação. Depois dessas operações, o estimador completo precisa de análise própria.

PPO usa um crítico aprendido e estimativas de vantagem por etapa. GRPO substitui o crítico por comparações entre respostas do mesmo prompt. Isso economiza memória de modelo, mas aumenta a dependência do número de rollouts, da qualidade do verificador e da diversidade dentro do grupo.

**Mapa compacto:** RLVR especifica de onde vem a recompensa; REINFORCE, RLOO, GRPO e PPO especificam como o gradiente é estimado e aplicado.

---

## Aula 9.3. Normalização e variantes de algoritmo

A fórmula GRPO está montada, mas suas médias não são meros detalhes de implementação. Denominadores diferentes alteram os coeficientes atribuídos a prompts, respostas e tokens. Vamos separar essas escolhas antes de interpretar nomes de algoritmos como combinações de operações específicas.

### Etapa 9.3.1 — Dividir pelo desvio padrão do grupo repondera prompts

A normalização

$$\widehat A_i=\frac{r_i-\bar r}{s_r+\varepsilon}$$

torna a escala de cada grupo não degenerado aproximadamente unitária. Isso é numericamente conveniente, mas também altera o peso relativo dos prompts.

Considere as recompensas centralizadas

$$(-0{,}75,0{,}25,0{,}25,0{,}25)$$

e
$$(-0{,}075,0{,}025,0{,}025,0{,}025).$$

O segundo grupo tem diferenças dez vezes menores. Ignorando o $\varepsilon$ numérico, dividir pelo desvio padrão próprio de cada grupo torna as vantagens normalizadas idênticas. Um sinal parcial pouco diferenciado recebe a mesma escala que uma grande diferença de recompensa.

Esse exemplo trata da escala da recompensa, ainda não da dificuldade binária da tarefa. Para recompensas binárias, a conexão fica explícita: com fração de sucessos empírica $\widehat p$, o desvio populacional é $s_r=\sqrt{\widehat p(1-\widehat p)}$. A escala depende agora da composição de sucessos do grupo. Um sucesso raro entre falhas recebe um coeficiente positivo grande, como mostrou o cálculo de um sucesso. Se não houver sucesso, porém, o sinal centralizado continua zero. É preciso considerar em conjunto um coeficiente grande condicionado à observação de um evento e a baixa probabilidade de observá-lo.

A padronização não é simplesmente uma redução de variância garantida para REINFORCE inalterado. Seu denominador aleatório é calculado a partir das mesmas recompensas que formam o numerador. Isso altera o estimador e a ênfase relativa dos prompts; preservar o gradiente esperado original exige um argumento sobre a construção completa.

*Understanding R1-Zero-Like Training: A Critical Perspective* chama essa questão de viés de dificuldade por pergunta e propõe Dr. GRPO com

### Etapa 9.3.2 — A normalização pelo comprimento decide quem recebe gradiente

O GRPO original calcula a média de cada resposta sobre seus próprios tokens:

$$\frac1{|o_i|}\sum_t\ell_{i,t}.$$

Cada resposta tem, assim, uma soma de coeficientes aritméticos independente do comprimento, enquanto cada termo por token recebe um coeficiente proporcional a $1/|o_i|$. Mantidas as demais condições, cada token de uma falha longa recebe peso negativo menor do que cada token de uma falha curta. Isso descreve coeficientes de redução, não normas de gradiente iguais: as derivadas dos tokens diferem em direção e magnitude e podem se cancelar parcialmente.
O Dr. GRPO substitui o denominador específico da resposta por uma constante fixa $L$, como o comprimento máximo da resposta completa:

$$J_{\mathrm{Dr}}=\mathbb E\left[\frac1{GL}\sum_i\sum_t\ell_{i,t}\right].$$

O DAPO normaliza pelo número total de tokens ativos:

$$J_{\mathrm{DAPO-token}}=\mathbb E\left[\frac1{\sum_i|o_i|}\sum_i\sum_t\ell_{i,t}\right].$$

Ambos removem o denominador de comprimento por resposta, mas não são idênticos. O Dr. GRPO usa um denominador independente dos comprimentos aleatórios do lote; o denominador do DAPO muda com a contagem de tokens ativos. Isso pode importar entre configurações distribuídas e esquemas de acumulação de gradientes.

Aqui $\ell_{i,t}$ denota uma contribuição por token do surrogate escolhido, não necessariamente uma log-probabilidade simples. O domínio da soma também precisa ser explícito. O denominador do DAPO conta todos os tokens ativos no lote de redução declarado. Calcular médias de sublotes normalizados independentemente geralmente difere de dividir o numerador combinado pela contagem total de tokens; para obter esta última redução, é preciso ponderar os segmentos de forma correspondente. O denominador é, portanto, uma escolha matemática antes de virar detalhe de sistemas distribuídos no Módulo 12.

Nenhum dos objetivos prova que respostas mais longas sejam úteis. Ele apenas distribui o orçamento de gradiente entre os tokens.

---

### Etapa 9.3.3 — DAPO: quatro alterações relacionadas, mas independentes

A Otimização de Política com Clipping Desacoplado e Amostragem Dinâmica (DAPO) combina quatro técnicas.

1. **Clip-Higher.** Separa os limites inferior e superior:

$$\operatorname{clip}(\rho,1-\epsilon_{\mathrm{baixo}},1+\epsilon_{\mathrm{alto}}),\qquad\epsilon_{\mathrm{alto}}>\epsilon_{\mathrm{baixo}}.$$

Os autores argumentam que um limite superior inicial pode suprimir o crescimento de tokens raros, mas úteis. É um mecanismo empírico e uma escolha de estabilização, não uma garantia de diversidade.

Esses são limites da operação de clipping, não restrições que mantêm $\rho$ dentro do intervalo. A razão pode cruzar um limite enquanto o surrogate muda de ramo. Portanto, Clip-Higher deve ser interpretado junto das contribuições positivas que realmente alcançam o patamar superior, e não apenas pela largura configurada.

2. **Amostragem dinâmica.** Grupos com recompensas todas iguais são rejeitados e a geração continua até coletar prompts informativos suficientes. O custo são tokens adicionais e uma distribuição de prompts alterada.
3. **Perda de gradiente de política por token.** Todos os tokens ativos no lote compartilham um normalizador em vez de calcular primeiro a média de cada resposta.
4. **Shaping de recompensa para respostas longas.** O artigo avalia primeiro mascarar respostas truncadas e depois introduz a penalidade suave

$$R_{\mathrm{comprimento}}(y)=\begin{cases}0,&|y|\le L_{\max}-L_{\mathrm{cache}},\\[3pt]\dfrac{L_{\max}-L_{\mathrm{cache}}-|y|}{L_{\mathrm{cache}}},&L_{\max}-L_{\mathrm{cache}}<|y|\le L_{\max},\\[7pt]-1,&|y|>L_{\max}.\end{cases}$$

Portanto, o DAPO não pode ser resumido como “sempre descartar respostas truncadas”. Mascarar foi uma variante investigada; o pacote com esse nome inclui uma recompensa gradual por comprimento perto do limite.

---

### Etapa 9.3.4 — GSPO: uma razão normalizada por resposta

A Otimização de Política por Sequência de Grupo (GSPO) altera a unidade de correção. Ela usa uma razão por resposta **normalizada pelo comprimento**:

$$s_i(\theta)=\left(\frac{\pi_\theta(o_i\mid q)}{\pi_{\theta_{\mathrm{old}}}(o_i\mid q)}\right)^{1/|o_i|}=\exp\left[\frac1{|o_i|}\sum_t\log\rho_{i,t}\right].$$

O termo em nível de sequência sofre clipping:

$$J_{\mathrm{GSPO}}=\mathbb E\left[\frac1G\sum_i\min\left(s_i\widehat A_i,\operatorname{clip}(s_i,1-\epsilon,1+\epsilon)\widehat A_i\right)\right].$$

Isso é a média geométrica das razões por token, não o produto não normalizado das probabilidades de sequência completa.

Extrair a raiz faz parte do projeto do surrogate. Amostragem por importância exata de uma expectativa sobre respostas inteiras usa a razão de verossimilhança completa, não sua raiz. Consequentemente, $s_i$ não é uma correção universalmente não enviesada para expectativas arbitrárias em nível de sequência. Uma escala de clipping mais administrável é uma escolha sobre a atualização, não uma identidade de amostragem por importância inalterada. Os autores do GSPO argumentam que a unidade de correção e clipping deve corresponder à recompensa em nível de sequência. Eles relatam estabilidade melhor nos contextos de respostas longas e mistura de especialistas que estudaram. São experimentos relatados, não um teorema de superioridade universal.

Derive um $s_i$ mantendo fixos o comprimento registrado da resposta e o denominador da política antiga:

$$\nabla_\theta s_i(\theta)=\frac{s_i(\theta)}{|o_i|}\sum_{t=1}^{|o_i|}\nabla_\theta\log\pi_\theta(o_{i,t}\mid q,o_{i,<t}).$$

No ramo sem clipping, essa derivada é multiplicada por $\widehat A_i$. Todos os tokens compartilham um único multiplicador em nível de sequência e uma única decisão sobre o patamar de clipping. Quando se escolhe o ramo constante com clipping, a contribuição de recompensa desta resposta por esse termo tem derivada zero. As probabilidades ainda podem mudar por outras respostas ou termos auxiliares, pois os parâmetros são compartilhados.

Inicialmente $s_i=1$. Com vantagens fixas iguais, políticas coincidentes, sem KL e clipping inativo, esse gradiente equivale a $\widehat g_{\mathrm{média}}$ da Etapa 9.2.5. A diferença importante surge depois desse ponto: uma ponderação e decisão de clipping compartilhadas substituem decisões por token. Mudanças nas razões de log-probabilidade dos tokens podem se compensar dentro da média; assim, um patamar em nível de sequência não limita cada razão por token. Faixas de clipping GSPO não são numericamente intercambiáveis com faixas GRPO por token porque as razões têm escalas diferentes.

---

### Etapa 9.3.5 — O nome do método não é uma especificação completa

| Variante | Escala da recompensa | Normalização do termo por token | Nível da razão | Escolhas adicionais |
|---|---|---|---|---|
| GRPO original | centralização e desvio padrão do grupo | comprimento por resposta | token | clipping simétrico, KL opcional |
| Dr. GRPO | apenas centralização | constante fixa | token | remove os dois mecanismos identificados pelos autores |
| DAPO | em geral, escala do grupo | tokens ativos no lote | token | Clip-Higher, amostragem dinâmica, shaping de comprimento |
| GSPO | estimativa relativa ao grupo | objetivo de sequência | razão normalizada por resposta | razão de média geométrica e clipping por sequência |

Código de produção frequentemente cria híbridos: normalização por token do DAPO sem escala pelo desvio padrão, clipping assimétrico com Dr. GRPO ou razão por sequência com outra redução. Essa execução não pode ser descrita honestamente por um único acrônimo.

Um registro mínimo do algoritmo inclui:

- origem e versão da política de comportamento;
- conclusões por prompt;
- agregação dos componentes de recompensa;
- centralização e escala da recompensa;
- nível da razão de probabilidades;
- função de clipping;
- normalização por token, resposta e dispositivo;
- iterações de reutilização de rollout;
- estimador e coeficiente KL;
- máscaras de truncamento e motivos de parada.

**Snapshot de software em 2026-08-05.** A TRL 1.9.2 expõe esses eixos de forma independente. A documentação de `GRPOConfig` lista, entre outros padrões:

```text
loss_type="dapo"
scale_rewards="group"
importance_sampling_level="token"
beta=0.0
mask_truncated_completions=False
```

Outros modos incluem `loss_type="dr_grpo"`, escala da recompensa no nível do lote, razões no nível de sequência e mascaramento explícito de respostas truncadas. Esses padrões descrevem uma versão de biblioteca, não a definição matemática de GRPO. Uma execução reproduzível guarda os argumentos reais, em vez de depender de padrões lembrados de outra versão.

---

## Aula 9.4. Dinâmica de treinamento e diagnóstico

Uma perda internamente coerente ainda pode produzir um resultado inútil. Vamos comparar o que o otimizador recompensa com o que a política atualizada realmente gera. O diagnóstico deve explicar por que uma métrica melhora enquanto outra piora, e não apenas registrar sua variação.

### Etapa 9.4.1 — Entropia: especifique o que está sendo medido

Para o prefixo $s_t$, a entropia dos tokens é

$$H_t=-\sum_{v\in\mathcal V}\pi(v\mid s_t)\log\pi(v\mid s_t).$$

Os registros normalmente calculam a média de $H_t$ sobre tokens ativos e respostas completas. Uma única média esconde a estrutura: tokens de abertura, escolhas de operação, formatação e resposta final podem se comportar de maneiras diferentes.

Distinga:

- entropia da softmax-base;
- entropia da política real de comportamento após transformações de amostragem;
- diversidade de respostas completas;
- diversidade de estratégias semânticas;
- pass@k em avaliação retida.

Essas quantidades se relacionam, mas não são idênticas. Entropia alta de tokens pode ser gasta em pontuação; entropia baixa pode codificar um algoritmo correto e estável.

[*The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models*](https://arxiv.org/abs/2505.22617) estuda a queda rápida de entropia e relaciona mudanças de entropia a uma propriedade de covariância das atualizações; suas intervenções visam tokens com grande contribuição correspondente. Outro artigo, [*Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning*](https://arxiv.org/abs/2506.01939), investiga atualizações restritas a uma pequena fração de posições de alta entropia. Entropia distributiva alta e grande contribuição de covariância não são propriedades intercambiáveis, portanto os achados não devem ser fundidos.

O preprint de 2026 [*Understanding and Preventing Entropy Collapse in RLVR with On-Policy Entropy Flow Optimization*](https://arxiv.org/abs/2605.11491) estuda o equilíbrio entre atualizações que aumentam e reduzem a entropia. Oferece uma hipótese de pesquisa adicional e resultados dos experimentos dos autores, não uma prescrição universal. Nenhum desses estudos define um limiar único e transferível de “entropia saudável” para todos os modelos, recompensas e comprimentos de resposta.

---

### Etapa 9.4.2 — Perda de diversidade e intervenções

Sinais de alerta incluem:

1. entropia caindo sem estabilizar;
2. respostas quase duplicadas dentro dos grupos;
3. taxa de grupos informativos caindo mais depressa do que a acurácia explica;
4. pass@1 aumentando enquanto a curva pass@k deixa de melhorar;
5. fração no limite superior do clipping e razões de cauda pesada crescendo;
6. sementes aleatórias diferentes convergindo para o mesmo template de resposta.

Leia esses sinais em conjunto. Com recompensa binária, menos grupos mistos pode significar sucesso quase universal ou falha quase universal. Acompanhe separadamente grupos em que todas as respostas são corretas e grupos em que todas são incorretas: uma métrica agregada não distingue domínio da tarefa de perda de acesso a um sinal positivo de aprendizado.

Intervenções possíveis:

- aumentar a diversidade da política real de comportamento;
- ampliar o clipping superior positivo;
- adicionar regularização de entropia com cautela;
- aumentar $G$ ou a diversidade de prompts;
- deslocar a faixa de dificuldade;
- reduzir iterações de reutilização de rollout;
- parar antes de um colapso grave;
- separar componentes da recompensa quando um domina.

Toda intervenção tem custo. Aumentar a temperatura de amostragem pode reduzir a correção e encarecer a geração. Um bônus de entropia recompensa incerteza útil e inútil. Um $G$ maior custa mais geração. Clip-Higher relaxa uma restrição, mas não corrige uma recompensa errada.

A intervenção deve corresponder a um mecanismo que esteja realmente ativo. Na primeira avaliação nova, com $\rho=1$, ampliar o limite superior não altera a contribuição de recompensa, pois o clipping ainda não está ativo. Pode importar depois, durante a reutilização. Um grupo maior dá mais chances de observar diferenças quando $0<p<1$; não garante uma estratégia de solução nova. Diagnostique o mecanismo operacional antes de alterar sua configuração.

---

### Etapa 9.4.3 — Comprimento, EOS e truncamento técnico

Um aumento do comprimento médio da resposta pode indicar:

- etapas adicionais de raciocínio úteis;
- penalidades por token fracas para falhas longas;
- repetição incentivada pelo formato ou pela recompensa;
- probabilidade decrescente do token de fim de sequência (EOS);
- aumento da fração de respostas cortadas pelo limite de comprimento.

Registre o comprimento junto com:

- recompensa ou correção por faixa de comprimento;
- taxas de término natural e truncamento;
- posição de EOS;
- comprimento após remover tags de controle;
- taxas de repetição e falha de análise;
- custo de geração.

Uma resposta truncada não está necessariamente errada: o verificador não observou seu final. Ignorar incondicionalmente todas as respostas truncadas também é inseguro, pois a política pode aprender a evitar feedback negativo nunca parando. Escolha e registre um contrato: mascaramento, penalidade suave, rótulo separado ou orçamento maior.

O objetivo não é respostas “mais longas” ou “mais curtas”. É obter melhor qualidade com um orçamento declarado e um processo de parada interpretável.

---

### Etapa 9.4.4 — Elicitação de comportamento alcançável versus descoberta de novas estratégias eficazes

Um grande aumento de pass@1 após RL não explica, por si só, a origem da melhoria.

Uma hipótese é que a política reponderou trajetórias bem-sucedidas que o modelo-base já conseguia produzir com um orçamento de amostragem suficientemente grande. Isso é **elicitação de comportamento praticamente alcançável**. Outra hipótese é que o treinamento tornou praticamente alcançáveis estratégias que estavam essencialmente ausentes sob o orçamento original. Isso é **descoberta de novas estratégias eficazes**.

Use o termo “suporte” com cuidado. Uma softmax padrão dá probabilidade não nula à maioria dos tokens. O objeto operacional é o suporte efetivo sob temperatura, comprimento máximo e orçamento de amostragem fixos.

Um protocolo mínimo de comparação:

1. trace curvas pass@k do modelo-base e do modelo com RL sob decodificação idêntica;
2. compare agrupamentos de estratégias, não apenas respostas finais;
3. use tarefas novas e controles contra contaminação;
4. repita com sementes aleatórias diferentes;
5. separe os efeitos de RL dos de SFT ou destilação posteriores.

Curvas pass@k descrevem o acesso a resultados corretos sob um orçamento de amostragem, não a origem de uma estratégia específica. A mesma resposta pode surgir por caminhos diferentes; não observar uma estratégia numa amostra finita do modelo-base não prova que ele nunca poderia gerá-la. Portanto, a análise de trajetórias não é um enfeite acrescentado à métrica: ela responde a outra pergunta.

Um estudo de 2025 conclui que, para os modelos e tarefas examinados, boa parte do ganho poderia ser explicada pela reponderação de trajetórias já alcançáveis pelo modelo-base. É um contrapeso importante a alegações fortes de “criação de raciocínio”, não uma resposta definitiva para todas as escalas e domínios.

O tratamento completo de Best-of-N, autoconsistência e busca está no [Módulo 10, “Busca, verificação e computação no momento do teste”](/courses/rl-for-llm/module-10/).

---

### Etapa 9.4.5 — Um painel mínimo

Um painel de RLVR baseado em grupos precisa de vários eixos independentes.

**Dados e verificação**

- cada componente de recompensa separadamente;
- erros de análise, tempos esgotados e exceções;
- fração de grupos informativos;
- distribuições de recompensa por fonte e dificuldade.

**Política e otimização**

- entropia média e por posição;
- KL em relação à referência declarada, quando calculada;
- distribuição das razões por token ou sequência;
- frações de clipping positivo e negativo separadamente;
- idade e contagem de reutilização dos rollouts.

**Respostas e qualidade**

- pass@1 e vários valores pass@k em dados retidos;
- comprimento médio, mediano e de cauda;
- taxas de EOS, truncamento e falhas de análise;
- diversidade de strings e de estratégias semânticas;
- desempenho em tarefas de controle fora do domínio de treinamento.

**Sistema**

- tokens gerados por prompt informativo;
- tempo de geração e otimização;
- pico de memória;
- fração de rollouts desatualizados ou reutilizados.

Defina critérios de parada antes do treinamento, por exemplo, ausência de melhoria de qualidade independente enquanto a recompensa proxy continua subindo, queda acentuada de pass@k ou aumento da taxa de erros do verificador.

---

## Aula 9.5. Das fórmulas a uma execução reproduzível

Transforme as condições anteriores numa execução reproduzível. O registro da execução importa porque preserva as escolhas que determinaram recompensas, coeficientes do grupo e gradientes. O pequeno exemplo de treinamento mostra então por que a melhoria local não basta para comprovar sucesso mais amplo.

### Etapa 9.5.1 — Passaporte de dados e verificador

Antes da primeira atualização, registre:

- proveniência dos prompts e regras de divisão entre treino e avaliação;
- proveniência e licença das respostas de referência;
- versão do verificador;
- taxas de falso positivo e falso negativo numa amostra revisada manualmente;
- distribuição da taxa inicial de acerto;
- formato da resposta e template de chat;
- regras de parada;
- limites de comprimento e execução;
- tratamento de exemplos ambíguos ou danificados.

Tarefas de código também exigem imagem de contêiner, compilador, dependências, política de rede, tempo, memória e determinismo dos testes. Matemática formal precisa da versão do kernel e dos axiomas permitidos. Tarefas numéricas precisam de canonicalização e tolerâncias.

A amostragem dinâmica não deve apagar a distribuição original. Guarde prompts aceitos e rejeitados, com os motivos da rejeição.

---

### Etapa 9.5.2 — Passaporte de rollout e atualização

Um lote de rollout deve reproduzir a perda sem gerar as respostas novamente.

O Módulo 6 estabeleceu os tokens, máscaras e o registro de probabilidades. O aprendizado em grupo acrescenta outra estrutura essencial: quais respostas pertencem juntas e quais recompensas produziram suas estatísticas. Agrupar novamente as mesmas respostas pode alterar seus coeficientes. A identidade do grupo e a convenção precisa de normalização fazem, portanto, parte do exemplo de treinamento, não são apenas metadados incidentais.

O registro inclui:

- identificador e tokens do prompt;
- tokens da resposta completa e máscara de ação;
- log-probabilidades sob a política antiga real;
- checkpoint/versão do gerador;
- parâmetros de decodificação e semente aleatória;
- componentes de recompensa;
- resultado de análise e motivo de parada;
- comprimento antes e depois do truncamento;
- log-probabilidades de referência, quando necessárias;
- identificador do grupo e respostas por prompt.

O passaporte da atualização acrescenta:

- centralização e escala da recompensa;
- `loss_type` e denominador exato;
- nível da razão de importância;
- intervalos de clipping;
- iterações por lote;
- coeficientes KL e de entropia;
- tamanho global do lote e acumulação de gradientes.

As distribuições do gerador e do treinador podem divergir até com o mesmo identificador de checkpoint, por diferenças nas versões das bibliotecas, precisão, processadores de logits e templates. Meça essa incompatibilidade em vez de presumir que seja zero.

---

### Etapa 9.5.3 — Perfis de recursos e ausência de receita universal

**Nível A: CPU.** Funções de referência em NumPy, testes do verificador, grupos sintéticos, comparação de normalização, clipping e razões de sequência. Essas verificações locais não precisam de rede neural. A rota de CPU também inclui o pequeno ciclo de treinamento GRU descrito abaixo: tem modelo próprio, mas não exige baixar um LLM pré-treinado.

**Nível B: Colab T4 gratuito.** Modelo de aproximadamente 0,6B, LoRA, respostas curtas, poucas gerações e configuração de teste explícita. O objetivo é observar o fluxo de dados, não reproduzir um relatório técnico em grande escala.

**Nível C: execução completa opcional.** Modelo maior, respostas longas, motor de rollout separado, várias GPUs e infraestrutura reproduzível. O custo depende do comprimento das respostas, tamanho do grupo, reutilização e custo de verificação.

Não copie $G$, $\epsilon$, $\beta$, temperatura ou taxa de aprendizado como “receita R1”. Eles interagem com tamanho do modelo, escala da recompensa, comprimento de sequência, tamanho do lote, otimizador e normalização da perda. Alterar o denominador altera a escala efetiva do gradiente.

---

### Etapa 9.5.4 — Prática: ciclo autorregressivo em CPU e modelo real opcional

Rotas executáveis separadas em russo e inglês acompanham a aula.

A rota principal funciona em CPU e usa um modelo autorregressivo pequeno, mas real: camada de embeddings, GRU e cabeça de modelo de linguagem. As respostas são geradas token a token sob uma gramática restrita. O verificador versionado retorna separadamente correção, consistência intermediária, estado do formato e recompensa total. Cada prompt recebe um grupo amostrado pela política antiga congelada; a política atual é então otimizada com um objetivo clipped relativo ao grupo. Uma política de referência separada é mantida para diagnósticos KL com teacher forcing.

O ciclo é pequeno em escala, mas realista em seu contrato. Ele expõe:

1. a distribuição real de comportamento após a máscara de tokens permitidos;
2. a reprodução das log-probabilidades antigas armazenadas sob a política antiga congelada;
3. vantagens de grupo e sinal nulo de um grupo com recompensas iguais;
4. várias épocas de atualização sobre um lote de rollout;
5. entropia, clipping, comprimento, KL e taxa de grupos informativos;
6. avaliação com geração nova, em vez de somente perda de treinamento;
7. prompts aritméticos retidos e cobertura em nível de prompt.

O perfil fixo de teste do curso produziu:

| Métrica | Antes de RL, treino | Depois de RL, treino | Antes de RL, avaliação retida | Depois de RL, avaliação retida |
|---|---:|---:|---:|---:|
| acurácia | 0,313 | 0,408 | 0,033 | 0,000 |
| recompensa média | 0,341 | 0,448 | 0,037 | 0,000 |
| comprimento médio | 7,03 | 8,38 | 6,92 | 9,24 |
| entropia de tokens | 0,292 | 0,148 | 0,382 | 0,285 |
| KL com teacher forcing à referência | 0,000 | 0,219 | 0,000 | 0,195 |
| pass@4 | 0,583 | 0,450 | 0,111 | 0,000 |

Este é um **resultado sintético gerado pelo curso**, não um benchmark externo. A acurácia média de treino subiu, mas a entropia e pass@4 caíram, os sucessos se concentraram em menos prompts de treino e a transferência para combinações retidas desapareceu. Portanto, uma recompensa média não é evidência suficiente de uma boa atualização. O pequeno experimento não afirma que GRPO precise colapsar; demonstra de forma reproduzível um padrão de falha que uma avaliação séria precisa detectar.

Maior acurácia média com menor pass@4 não é contradição. Mais sucessos podem se concentrar em tarefas já acessíveis enquanto outros prompts se tornam quase insolúveis. A probabilidade de pelo menos um sucesso é não linear na taxa de sucesso de cada prompt; portanto, a média de pass@4 entre prompts heterogêneos não pode ser recuperada apenas pela acurácia agregada. É necessária cobertura em nível de prompt para interpretar as duas médias.

A linha de KL segue uma convenção específica. A avaliação primeiro amostra uma resposta da política sob teste. Em cada prefixo visitado, calcula a KL direta categórica exata em relação à referência sobre as ações permitidas pela gramática, calcula a média desses valores dentro da resposta e depois calcula a média entre respostas. Teacher forcing significa reavaliar a sequência escolhida, não fornecer uma solução correta de referência. Esse diagnóstico normalizado pelo comprimento não é a soma que define a KL de sequência. As políticas avaliadas também visitam distribuições diferentes de prefixos. Os números publicados mantêm esse protocolo.

O ramo opcional com modelo real vem desabilitado por padrão:

```python
RUN_REAL_MODEL = False
SMOKE_MODE = True
```

O esqueleto de configuração mira `Qwen/Qwen3-0.6B`, LoRA e `GRPOTrainer`. O snapshot fixa TRL 1.9.2, Transformers 5.14.1, Datasets 5.0.1, PEFT 0.20.0, Accelerate 1.14.0 e bitsandbytes 0.50.0. **Esse ramo não foi executado na verificação de lançamento**: não se reivindicam resultados de ambiente, uso de memória ou qualidade. Antes de executar no Colab, confira novamente a imagem CUDA atual, o modelo, a compatibilidade dos pacotes e cada argumento de `GRPOConfig`.

---

### Etapa 9.5.5 — Conclusões e limites

As principais conclusões são:

1. RLVR é um regime de feedback; GRPO é uma família de atualizações de política. Um não define o outro.
2. Uma recompensa verificável continua sendo proxy. Análise, canonicalização, testes e ambiente de execução fazem parte do contrato de treinamento.
3. GRPO canônico substitui um crítico aprendido por uma linha de base de grupo, mas não resolve a atribuição de crédito dentro da resposta.
4. As políticas antiga, atual e de referência têm funções diferentes. O denominador da razão precisa corresponder à política real de comportamento.
5. Normalizar pelo desvio padrão do grupo e pelo comprimento de cada resposta não é neutro: distribui pesos entre prompts e tokens.
6. Dr. GRPO, DAPO e GSPO modificam partes diferentes do protocolo; a comparação requer o objetivo e a redução completos.
7. Entropia, diversidade de respostas, pass@k e taxa de grupos informativos são diagnósticos distintos.
8. Uma resposta mais longa não prova raciocínio melhor, e truncamento não equivale a resposta incorreta.
9. Afirmações sobre elicitação versus descoberta exigem orçamentos de amostragem comparáveis e análise das próprias trajetórias.
10. Uma execução de teste demonstra que o ciclo funciona; não reproduz um resultado de artigo em grande escala.

Agora podemos ler um grupo como uma computação conectada: a verificação produz recompensas, a comparação dentro do prompt produz coeficientes, a redução distribui pesos entre tokens e respostas e as probabilidades atuais fornecem o caminho diferenciável até os parâmetros. Alterar uma operação muda uma parte específica do algoritmo. O próximo módulo mantém a verificação e os vários candidatos, mas remove a atualização dos pesos: o problema passa a ser selecionar uma resposta sob um orçamento de inferência.

Continuação neste curso:

- [Módulo 10, “Busca, verificação e computação no momento do teste”](/courses/rl-for-llm/module-10/) desenvolve Best-of-N, autoconsistência e busca;
- [Módulo 12, “Infraestrutura de RL para LLMs: memória, rollouts e assincronia”](/courses/rl-for-llm/module-12/) trata de geração distribuída, versões de política e economia de rollout;
- [Módulo 13, “Avaliação de sistemas de RL para LLMs: estatística, exploração da recompensa e segurança”](/courses/rl-for-llm/module-13/) constrói a pilha de avaliação estatística e de segurança.

Extensões nos cursos complementares:

- *LLMs modernos*, [Módulo 14, “Aprendizado com feedback: RLHF, DPO, RLOO e GRPO”](/courses/modern-llms/module-14/), oferece o contexto mais amplo de pós-treinamento;
- *LLMs modernos*, [Módulo 15, “Modelos de raciocínio e computação no momento do teste”](/courses/modern-llms/module-15/), conecta RLVR às arquiteturas de raciocínio e aos orçamentos de inferência;
- *Teoria da Informação para ML*, [Módulo 2, “Entropia”](/courses/information-theory-for-ml/module-02/), desenvolve formalmente a entropia;
- *Teoria da Informação para ML*, [Módulo 3, “Entropia cruzada e divergência KL”](/courses/information-theory-for-ml/module-03/), trata a KL como divergência entre distribuições;
- *Teoria da Informação para ML*, [Módulo 8, “Entropia máxima, modelos exponenciais e regularização KL”](/courses/information-theory-for-ml/module-08/), apresenta a visão variacional de atualizações de política regularizadas por KL.

Essas referências aprofundam tópicos específicos, mas o Módulo 9 continua autocontido: toda definição e equação necessária aos exercícios e à prática é introduzida aqui.

## Fontes e roteiro de leitura

- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) — apresentação original do GRPO e objetivo clipped em nível de token.
- [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948) — R1-Zero, recompensas baseadas em regras e pipeline final de várias etapas.
- [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) — análise de normalização, comprimento de resposta e dificuldade da questão por trás do Dr. GRPO.
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) — Clip-Higher, amostragem dinâmica, redução por token e shaping de recompensa para respostas longas.
- [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) — unidade em nível de resposta para razão e decisão de clipping.
- [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617) — análise empírica e mecanística da entropia nas execuções estudadas pelos autores.
- [Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://arxiv.org/abs/2506.01939) — estudo separado de atualizações em posições de alta entropia, não do critério de covariância do trabalho anterior.
- [Understanding and Preventing Entropy Collapse in RLVR with On-Policy Entropy Flow Optimization](https://arxiv.org/abs/2605.11491) — preprint de 2026 sobre equilíbrio das mudanças de entropia; evidências preliminares de um método e conjunto experimental específicos.
- [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?](https://arxiv.org/abs/2504.13837) — evidências sobre trajetórias praticamente alcançáveis; suas conclusões não são universais entre modelos e regimes.
- [Documentação do TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) — interface atual de engenharia, não fonte primária de garantias matemáticas.

O status dos experimentos do curso é declarado junto aos resultados: os números publicados de CPU pertencem a um protocolo didático fixo, enquanto o ramo opcional com modelo real não é apresentado como experimento executado.

