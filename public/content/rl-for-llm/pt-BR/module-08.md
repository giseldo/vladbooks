# Módulo 8. RLHF e otimização direta de preferências

> **Versão do material:** 2026.20  
> **Recorte factual:** 2026-08-05  
> **Revisão do texto explicativo:** 2026-10-27  
> **Idioma:** PT-BR  
> **Prática principal:** nível A — fluxo reproduzível em CPU; nível B — execução opcional com modelo aberto e Adaptação de Baixa Ordem (LoRA) em acelerador adequado  
> **Estrutura:** 5 aulas, 25 etapas  
> **Tempo estimado:** 9–11 horas, sem treinamento opcional do modelo

O Módulo 7, “Modelos de recompensa e dados de preferência” ([abrir módulo](/courses/rl-for-llm/module-07/)), nos levou dos rótulos par a par aos modelos de recompensa. O próximo problema é operacional: **como alterar uma política para tornar respostas preferidas mais prováveis sem descartar comportamentos úteis do modelo inicial nem aprender a explorar defeitos no sinal de feedback?**

A resposta clássica é o aprendizado por reforço com feedback humano (RLHF): treinar um modelo de recompensa, amostrar respostas novas e otimizar a recompensa esperada, limitando o desvio em relação a uma política de referência. Uma resposta mais direta é a otimização direta de preferências (DPO): converter pares de preferência fixos numa perda da política, sem ajustar um modelo explícito de recompensa nem coletar novos rollouts durante essa etapa.

A pergunta prática do módulo é:

> **Como escolher entre RLHF e otimização direta de preferências quando dados, computação, hipóteses ocultas e modos de falha observáveis são explicitados?**

Ao concluir o módulo, você será capaz de:

1. escrever o objetivo de RLHF regularizado pela divergência de Kullback–Leibler (KL) e explicar as funções da política, da referência, do modelo de recompensa e do crítico;
2. separar quatro funções lógicas de quatro cópias completas obrigatórias de um LLM;
3. deduzir o ótimo exato com inclinação exponencial;
4. deduzir DPO a partir desse ótimo e do modelo de Bradley–Terry;
5. implementar a perda DPO, o peso do gradiente e o suavizamento de rótulos;
6. explicar por que uma margem relativa crescente não garante o aumento da probabilidade da resposta escolhida;
7. auditar comprimentos, máscaras, templates de chat, motivos de parada e log-probabilidades de referência armazenadas em cache;
8. distinguir DPO, IPO, SimPO, KTO e ORPO pelos contratos de dados que exigem;
9. escolher entre pares fixos, coleta iterativa de preferências e RL on-line;
10. distinguir modelos de recompensa e de custo, formular restrições de custo esperado e interpretar a atualização do multiplicador;
11. executar um experimento sintético em CPU e preparar um teste de DPO num modelo aberto da classe 0,6B.

A prática executável em inglês acompanha a aula. Os trabalhos primários e os limites de uso estão identificados na seção [Fontes e roteiro de aprofundamento](#fontes-e-roteiro-de-aprofundamento).

> **Roteiro de prática.** [Exercícios e soluções](/courses/rl-for-llm/module-08/exercises/), [questões de avaliação](/courses/rl-for-llm/module-08/tests/) e [prática executável](/courses/rl-for-llm/module-08/notebooks/) são recursos separados. A aula continua autocontida.

## Aula 8.1. Das preferências a uma política regularizada por KL

O Módulo 7 converteu comparações numa função numérica de pontuação. Agora perguntamos como essa pontuação deve remodelar uma distribuição de respostas. Uma recompensa explícita nos dá um ponto de partida útil: um problema de otimização finito que podemos resolver exatamente. Sua solução permitirá expressar o aprendizado de preferências sem um modelo de recompensa treinado separadamente.

### Etapa 8.1.1 — O que o RLHF clássico otimiza

Sejam $x$ um prompt, $y$ uma resposta completa, $\pi_\theta(y\mid x)$ a política treinável, $r_\phi(x,y)$ um modelo de recompensa e $\pi_{\mathrm{ref}}(y\mid x)$ uma política de referência congelada. Um objetivo padrão é

$$
\max_\theta\;\mathbb E_{x\sim\mathcal D,\;y\sim\pi_\theta(\cdot\mid x)}[r_\phi(x,y)]
-\beta\,\mathbb E_{x\sim\mathcal D}D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot\mid x)\middle\|\pi_{\mathrm{ref}}(\cdot\mid x)\right),
$$

com $\beta>0$ definindo o preço do desvio em relação à referência.

O termo de recompensa desloca massa para respostas favorecidas pelo modelo de recompensa. O termo KL cobra pela redistribuição em relação à referência. Com recompensa fixa, um $\beta$ maior torna o deslocamento mais caro; um valor menor permite que a recompensa domine mais.

Uma forma restrita relacionada é

$$\max_\pi\;\mathbb E_\pi[r]\quad\text{sujeito a}\quad D_{\mathrm{KL}}(\pi\|\pi_{\mathrm{ref}})\le\delta.$$

Num problema convexo ideal, a penalidade se relaciona à restrição por meio de um multiplicador de Lagrange. No treinamento neural finito, o $\beta$ escolhido não determina antecipadamente a KL realizada, pois a parametrização, o ruído da otimização e a duração do treinamento também importam.

**Limite do resultado.** A KL controla o desvio numa geometria. Ela não valida o modelo de recompensa, não previne toda mudança prejudicial nem preserva todas as capacidades.

---

### Etapa 8.1.2 — Quatro funções lógicas, não quatro cópias obrigatórias

Um ciclo de RLHF semelhante ao PPO costuma separar:

1. uma política treinável $\pi_\theta$;
2. uma política de referência congelada $\pi_{\mathrm{ref}}$;
3. um modelo de recompensa $r_\phi$;
4. um crítico $V_\psi$, usado para estimar vantagens.

Essas são funções matemáticas e computacionais. Uma implementação não precisa manter quatro conjuntos independentes de parâmetros em tamanho integral. Pode compartilhar uma base entre política e valor, usar adaptadores, quantizar componentes congelados, armazenar log-probabilidades de referência em cache, descarregar modelos para a CPU ou separar geração e otimização em processos distintos.

O que importa é manter os contratos corretos: a referência precisa permanecer estável durante a comparação; as recompensas precisam corresponder às respostas pontuadas; e as vantagens devem se alinhar aos tokens de ação. A economia de memória não pode alterar silenciosamente o significado desses objetos.

---

### Etapa 8.1.3 — Converter a KL de sequência em recompensas por token

A fatoração autorregressiva fornece

$$
\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}=\sum_{t=1}^{T}\left[\log\pi_\theta(y_t\mid x,y_{<t})-\log\pi_{\mathrm{ref}}(y_t\mid x,y_{<t})\right].
$$

Uma implementação de RL em nível de token pode, portanto, adicionar

$$
r_t^{\mathrm{KL}}=-\beta\left[\log\pi_\theta(y_t\mid s_t)-\log\pi_{\mathrm{ref}}(y_t\mid s_t)\right]
$$

a cada token ativo da resposta e anexar a pontuação terminal $R(x,y)$ ao último token ativo. A soma é exatamente

$$R(x,y)-\beta\log\frac{\pi_\theta(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}.$$

Uma razão de log-probabilidades amostrada pode ser negativa. Isso não é uma divergência KL negativa: sua expectativa sob a política atual equivale à KL direta. O Módulo 6, “O LLM como política: tokens, log-probabilidades e KL”, desenvolve essa distinção em detalhe.

A máscara da resposta e o motivo de parada fazem parte do objetivo. Tokens do prompt, preenchimento e observações do ambiente não devem receber recompensa da política por acidente.

A equação descreve um objetivo, ainda não o ciclo de vida dos tensores no otimizador. No início de uma iteração, fixa-se uma cópia da política de comportamento $\pi_{\mathrm{old}}$. As respostas amostradas recebem pontuações do modelo de recompensa e penalidades por token em relação à referência. Em seguida, constroem-se as vantagens a partir dessas quantidades. Numa atualização PPO convencional com várias épocas sobre um lote, essas recompensas e vantagens permanecem como entradas numéricas fixas. A política treinável é reavaliada para a perda surrogate, enquanto o denominador ainda corresponde à política que coletou o lote.

No momento da coleta, as políticas atual e antiga coincidem; depois de uma atualização, podem divergir. A referência tem outra função e não vira a cópia de comportamento só porque ambos os modelos foram inicialmente criados a partir do mesmo checkpoint. Reutilizar o lote congelado é um procedimento de otimização local, não uma reavaliação exata do objetivo original para parâmetros arbitrariamente alterados. Uma nova iteração atualiza os dados e o sinal de aprendizado. Uma implementação com uma perda KL diferenciável separada precisa especificar também o caminho de derivação. O Módulo 6 explica por que uma identidade entre valores escalares não basta para provar que duas implementações de gradiente otimizam o mesmo objetivo.

---

### Etapa 8.1.4 — Ótimo exato: inclinação exponencial da referência

Fixe um prompt e um espaço finito de respostas. Otimize a distribuição completa:

$$
\max_\pi\left\{\sum_y\pi(y)r(y)-\beta\sum_y\pi(y)\log\frac{\pi(y)}{\pi_{\mathrm{ref}}(y)}\right\}.
$$

Por ora, as variáveis de otimização são as próprias probabilidades, não os parâmetros de uma rede neural específica. Suponha $\beta>0$ e recompensas finitas, e restrinja a atenção ao suporte da referência: atribuir massa positiva fora dele acarretaria KL infinita. Forme os pesos $\pi_{\mathrm{ref}}(y)\exp(r(y)/\beta)$, chame a soma desses pesos de $Z$ e normalize-os para obter uma distribuição $\widetilde\pi$. A referência, as recompensas e $\beta$ determinam $Z$; a política candidata $\pi$ não.

Escrevendo o objetivo original como $\mathcal J(\pi)$, podemos combinar seus termos de recompensa e penalidade:

$$
\begin{aligned}
\mathcal J(\pi)&=\beta\sum_y\pi(y)\log\frac{\pi_{\mathrm{ref}}(y)\exp(r(y)/\beta)}{\pi(y)}\\
&=\beta\log Z-\beta D_{\mathrm{KL}}(\pi\|\widetilde\pi).
\end{aligned}
$$

O primeiro termo é constante em relação à política escolhida. O segundo é não positivo e só se anula quando $\pi=\widetilde\pi$. Isso identifica um máximo global do problema finito, não apenas um candidato estacionário:

$$\boxed{\pi^*(y)=\frac{\pi_{\mathrm{ref}}(y)\exp(r(y)/\beta)}{Z}},$$

onde

$$Z=\sum_{y'}\pi_{\mathrm{ref}}(y')\exp(r(y')/\beta).$$

A recompensa redistribui a massa já disponível sob a referência. Se $\pi_{\mathrm{ref}}(y)=0$, então $\pi^*(y)=0$ para recompensa finita. Somar uma constante a todas as recompensas deixa o ótimo inalterado, porque o fator comum se cancela em $Z$.

Quando $\beta\to\infty$, o ótimo se aproxima da referência. Quando $\beta\to0^+$, ele se concentra nos máximos de recompensa dentro do suporte da referência.

Este é um resultado exato para uma distribuição finita irrestrita. Um LLM parametrizado pode expressar apenas uma família específica de distribuições e é ajustado com dados e otimização finitos. A fórmula identifica o alvo do problema idealizado; não garante o ponto final de uma execução de treinamento neural. Primeiro vamos inspecionar numericamente a solução exata e depois voltaremos à parametrização treinável na Aula 8.2.

**Extensão matemática:** *Teoria da Informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização KL”, desenvolve formas variacionais, funções de partição e conexões com máxima entropia.

---

### Etapa 8.1.5 — Uma fronteira numérica entre recompensa e desvio

Considere

$$\pi_{\mathrm{ref}}=(0{,}55,0{,}30,0{,}15),\qquad r=(0,1,-0{,}5).$$

A solução exata é:

| $\beta$ | $\pi^*$ | $\mathbb E[r]$ | $D_{\mathrm{KL}}(\pi^*\|\pi_{\mathrm{ref}})$ |
|---:|---|---:|---:|
| 4,0 | $(0{,}515,0{,}361,0{,}124)$ | 0,299 | 0,009 |
| 2,0 | $(0{,}474,0{,}426,0{,}101)$ | 0,376 | 0,038 |
| 1,0 | $(0{,}378,0{,}560,0{,}062)$ | 0,529 | 0,153 |
| 0,5 | $(0{,}195,0{,}786,0{,}020)$ | 0,776 | 0,514 |
| 0,25 | $(0{,}032,0{,}966,0{,}001)$ | 0,966 | 1,033 |

Os valores são reproduzidos por `reward_kl_frontier` em `module_8_reference.py`. Para esse ótimo exato, um $\beta$ menor eleva recompensa e KL. Isso não implica comportamento monótono em cada etapa de treinamento neural.

Um relatório útil apresenta uma fronteira, não um único número de recompensa proxy. Recompensa sem desvio e desvio sem qualidade independente são ambos incompletos.

#### Restrições: utilidade e custo são sinais diferentes

A KL mantém a política próxima da referência, mas não codifica por si só um requisito de segurança. Seja $R$ a utilidade da resposta e $C_j$ custos distintos, como a probabilidade de uma ação proibida, violação de política de acesso ou efeito colateral perigoso. Um objetivo restrito natural é

$$\max_\theta\;\mathbb E_{\pi_\theta}[R]\quad\text{sujeito a}\quad\mathbb E_{\pi_\theta}[C_j]\le d_j,\quad j=1,\ldots,m.$$

Seu lagrangiano é

$$\mathcal L(\theta,\lambda)=\mathbb E[R]-\sum_{j=1}^{m}\lambda_j(\mathbb E[C_j]-d_j),\qquad\lambda_j\ge0.$$

A política maximiza $\mathcal L$ sob as penalidades atuais, enquanto uma variável dual aumenta quando sua restrição é violada:

$$\lambda_j\leftarrow\left[\lambda_j+\eta_\lambda(\widehat{\mathbb E}[C_j]-d_j)\right]_+.$$

Um **modelo de recompensa** e um **modelo de custo** são, portanto, componentes estatísticos distintos. Alta utilidade não deve compensar automaticamente uma violação crítica. Uma soma fixa $R-\alpha C$ é uma escalarização com uma troca escolhida de antemão; uma restrição explícita declara um orçamento de custo admissível e permite que o multiplicador se adapte à violação observada.

Considere um exemplo com duas ações. A ação segura tem recompensa 0,6 e custo 0; a arriscada tem recompensa 1,0 e custo 1. Se a política escolher a ação arriscada com probabilidade $q$, então

$$\mathbb E[C]=q,\qquad\mathbb E[R]=0{,}6+0{,}4q.$$

Sob o orçamento $d=0{,}25$, o ótimo é $q^*=0{,}25$ e $\mathbb E[R]=0{,}7$. As funções `two_action_constrained_optimum` e `dual_ascent_step` reproduzem o cálculo.

**Até onde vai a garantia.** Uma restrição média $\mathbb E[C]\le d$ não garante segurança em cada prompt. Ações críticas exigem mecanismos adicionais, como filtros rígidos, conjuntos de ações seguras, caminhos de recusa ou interrupção e verificações por cenário. Um modelo de custo aprendido também pode estar errado e ser alvo de otimização. Restrições durante o treinamento e os controles de lançamento do Módulo 13, “Avaliação de sistemas de RL para LLMs: estatística, exploração da recompensa e segurança”, portanto se complementam; não substituem uns aos outros.

A Otimização de Política com Restrições (CPO) é uma linha clássica de otimização de políticas para restrições de custo esperado. Safe RLHF adapta a separação entre recompensa e custo ao alinhamento de LLMs. Essas fontes oferecem fundamentação matemática e empírica; nenhuma transforma uma restrição média numa garantia absoluta de segurança.

---

## Aula 8.2. DPO: derivação, perda e gradiente

O ótimo expressa uma política em termos de uma recompensa. Ler essa relação ao contrário é a chave do DPO. Vamos substituir uma expressão para a recompensa baseada na política dentro da verossimilhança de preferências e transformar a verossimilhança resultante numa perda para um gerador treinável.

### Etapa 8.2.1 — Pares de preferência como observações probabilísticas

Para um prompt, seja $y^+$ a resposta escolhida e $y^-$ a rejeitada. O modelo de Bradley–Terry (BT) escreve

$$P(y^+\succ y^-\mid x)=\sigma\left(r(x,y^+)-r(x,y^-)\right).$$

O Módulo 7 usou essa verossimilhança para ajustar um modelo de recompensa explícito. Em vez disso, DPO expressa a recompensa por meio de uma política e substitui essa expressão diretamente na verossimilhança de preferências.

O rótulo continua condicionado ao prompt, a dois candidatos, a uma rubrica e a um protocolo. Ele não transforma a resposta escolhida numa verdade global nem identifica uma escala absoluta de recompensa entre prompts.

Um conjunto de dados sólido preserva a identidade do prompt, as duas respostas completas, a proveniência dos candidatos, a versão da rubrica, a política de empates e abstenções, o pré-processamento simétrico e as partições de treino e avaliação feitas por prompt.

---

### Etapa 8.2.2 — Recompensa implícita e cancelamento do normalizador

O ótimo exato implica

$$r(x,y)=\beta\log\frac{\pi^*(y\mid x)}{\pi_{\mathrm{ref}}(y\mid x)}+\beta\log Z(x).$$

Para duas respostas ao mesmo prompt, o termo $\beta\log Z(x)$, dependente do prompt, se cancela:

$$r(x,y^+)-r(x,y^-)=\beta\left[\log\frac{\pi^*(y^+\mid x)}{\pi_{\mathrm{ref}}(y^+\mid x)}-\log\frac{\pi^*(y^-\mid x)}{\pi_{\mathrm{ref}}(y^-\mid x)}\right].$$

Até aqui, as equações relacionam uma recompensa à política ideal correspondente. Não recebemos nem a recompensa verdadeira nem essa política ideal já pronta. Portanto, não treinamos copiando um ótimo conhecido. Em vez disso, tornamos a probabilidade de preferência uma função de uma política treinável e ajustamos essa função às comparações observadas.

Para uma política positiva em suporte comum, $r_\theta(x,y)=\beta\log[\pi_\theta(y\mid x)/\pi_{\mathrm{ref}}(y\mid x)]$ é um representante válido de recompensa implícita. Substituir essa recompensa particular na solução variacional retorna $\pi_\theta$ após a normalização. Isso é uma propriedade da parametrização, não evidência de que o modelo atual já otimize preferências humanas. O aprendizado ainda precisa encontrar parâmetros de política cujas probabilidades de preferência induzidas expliquem os dados.

Substituir $\pi^*$ por $\pi_\theta$ muda, assim, o que está sendo parametrizado. O Módulo 7 ajustou uma função de pontuação separada; DPO ajusta o próprio gerador, usando sua razão de log-probabilidades em relação a uma referência fixa como pontuação na verossimilhança de preferências. As comparações empíricas determinam quais probabilidades relativas são incentivadas.

O cancelamento de $Z(x)$ também torna a construção computacionalmente útil. Avaliar um par não exige enumerar todas as respostas possíveis. Precisamos das verossimilhanças das duas respostas registradas sob a política e a referência, que podem ser obtidas como somas de log-probabilidades de tokens autorregressivas. O ajuste separado do modelo de recompensa e o ciclo de RL desaparecem desta etapa, mas a necessidade de dados informativos de preferência permanece.

---

### Etapa 8.2.3 — A perda DPO

Defina a margem de sequência

$$
h_\theta=[\log\pi_\theta(y^+\mid x)-\log\pi_{\mathrm{ref}}(y^+\mid x)]-[\log\pi_\theta(y^-\mid x)-\log\pi_{\mathrm{ref}}(y^-\mid x)].
$$

Então $z_\theta=\beta h_\theta$ e

$$\boxed{\mathcal L_{\mathrm{DPO}}=-\log\sigma(z_\theta)=\operatorname{softplus}(-z_\theta)}.$$

Pede-se à política que melhore a resposta escolhida em relação à referência mais do que melhora a resposta rejeitada. DPO não maximiza de forma independente a log-probabilidade bruta da resposta escolhida.

As log-probabilidades de sequência são somas sobre os tokens da resposta. Tokens do prompt e de preenchimento são mascarados. Ambas as respostas completas precisam usar o mesmo tokenizador, template de chat e regra de truncamento.

---

### Etapa 8.2.4 — Peso do gradiente e função de β

A derivada em relação à margem é

$$\frac{\partial\mathcal L}{\partial h_\theta}=-\beta\sigma(-\beta h_\theta),$$

portanto, a magnitude do peso positivo do par é

$$w(h)=\beta\sigma(-\beta h).$$

O peso é um escalar; a atualização atua nos parâmetros do modelo inteiro. Com a referência fixa, a regra da cadeia fornece

$$\nabla_\theta\mathcal L_{\mathrm{DPO}}=-w(h_\theta)[\nabla_\theta\log\pi_\theta(y^+\mid x)-\nabla_\theta\log\pi_\theta(y^-\mid x)].$$

A descida do gradiente inverte o sinal inicial e avança na diferença entre dois vetores de sensibilidade. Ela não controla duas probabilidades de forma independente. As respostas compartilham parâmetros entre si e com respostas sem rótulo, o que será importante na Aula 8.3.

Na inicialização, uma política idêntica à referência tem $h_\theta=0$ e $w(0)=\beta/2$. Razões de verossimilhança unitárias não implicam derivadas nulas: a referência é constante, enquanto o ramo da política é treinável. A diferença entre os gradientes das respostas fornece o sinal de aprendizado. Um escalar de peso grande não afirma, por si só, nada sobre a norma da atualização completa dos parâmetros; os vetores podem ser próximos ou contribuições de outros pares podem se contrapor.

Pares com margem negativa recebem forte pressão. Para uma margem positiva grande, o peso diminui. Como $\beta$ escala tanto o logit quanto a derivada, dizer que “$\beta$ maior sempre significa atualização mais forte” não é correto sem conhecer a margem atual, a taxa de aprendizado e a implementação exata.

No objetivo variacional, $\beta$ define o preço da KL. No código DPO, ele escala um logit de classificador. A derivação liga essas funções, mas a KL realizada ainda depende dos dados, da otimização e da duração do treinamento.

---

### Etapa 8.2.5 — Hipóteses do DPO e o limite com RL offline clássico

DPO é mais fácil de interpretar quando:

- as duas respostas compartilham um prompt;
- BT é um modelo razoável das preferências;
- a referência é fixa e avaliada com o mesmo template;
- ambas as respostas estão no suporte da referência;
- os rótulos representam o critério pretendido;
- os dados fixos cobrem razoavelmente os usos futuros.

DPO não usa função Q explícita, alvo de Bellman nem bootstrapping. Chamá-lo de “exatamente RL offline clássico” é forte demais. Uma descrição melhor é:

> DPO é otimização direta da política em pares de preferência fixos, derivada de um problema regularizado por KL; tem relação com aprendizado offline, mas não é idêntico ao RL offline baseado em valor.

Se BT estiver mal especificado, DPO continua sendo uma perda par a par bem definida. Sua interpretação muda: deixa de representar a recuperação exata da recompensa implícita e passa a ser uma aproximação discriminativa.

A razão em relação à referência também tem função diferente da razão entre política atual e antiga no PPO. PPO usa sua razão numa construção que permite reutilizar trajetórias amostradas. No DPO, a razão de log-probabilidades parametriza uma probabilidade de preferência num par fixo; não é um peso de importância que converte o conjunto de dados registrado em amostras da política atualizada. Portanto, os geradores dos candidatos não precisam ser idênticos à referência. Sua proveniência ainda importa para cobertura e transferência, mas a perda DPO padrão não ganha um denominador adicional de política de comportamento só porque os candidatos vieram de outro modelo.

---

## Aula 8.3. Onde a explicação simples deixa de funcionar

Uma perda conveniente não especifica todos os aspectos do comportamento de um modelo. Vamos examinar o que uma margem par a par controla, o que deixa sem restrição e por que os tokens exatos e o pré-processamento de um par de preferência fazem parte do problema matemático, não apenas da engenharia de dados.

### Etapa 8.3.1 — Margem relativa não é probabilidade absoluta

Uma margem $h_\theta$ crescente não implica que $\log\pi_\theta(y^+\mid x)$ cresça. A probabilidade da resposta escolhida pode aumentar enquanto a da rejeitada cai; ambas podem aumentar em ritmos diferentes; ou ambas podem cair, enquanto a rejeitada cai mais depressa.

O terceiro regime fica invisível num painel que contém apenas a perda DPO e a acurácia dos pares. A normalização softmax acopla o par observado a todas as outras sequências; uma resposta sem rótulo pode absorver a massa de probabilidade.

No mínimo, registre as probabilidades de sequência escolhida e rejeitada, suas razões separadas em relação à referência, a margem, o peso do gradiente, os comprimentos das respostas, a KL e a qualidade de geração avaliada independentemente.

---

### Etapa 8.3.2 — Um exemplo exato de deslocamento de verossimilhança

Considere três respostas com logits

$$z(t)=(-t,-3t,4t).$$

A primeira é escolhida, a segunda é rejeitada e a terceira não aparece no par. A margem entre as log-probabilidades do par é

$$\log p_1(t)-\log p_2(t)=2t,$$

que cresce estritamente.

Para comparar diretamente com DPO, tome a distribuição uniforme em $t=0$ como referência. Sua diferença de log-probabilidades para o par é zero, portanto $h_\theta=2t$. Uma referência fixa diferente subtrai uma constante sem alterar o crescimento da margem. O parâmetro $t$ controla os três logits em conjunto; o modelo não pode elevar a probabilidade da primeira resposta mantendo as demais intactas. As probabilidades resultantes são:

| $t$ | $p_1$ | $p_2$ | $p_3$ | margem do par |
|---:|---:|---:|---:|---:|
| 0 | 0,3333 | 0,3333 | 0,3333 | 0,0 |
| 0,25 | 0,1962 | 0,1190 | 0,6848 | 0,5 |
| 0,5 | 0,0738 | 0,0271 | 0,8991 | 1,0 |
| 1,0 | 0,0067 | 0,0009 | 0,9924 | 2,0 |

O par fica cada vez mais bem separado, mas a probabilidade da resposta escolhida cai. O exemplo não afirma que toda execução DPO se deteriora. Ele prova o ponto mais restrito de que a margem do par não determina a probabilidade absoluta da resposta escolhida.

---

### Etapa 8.3.3 — Comprimento, máscaras e templates de chat

A log-probabilidade de sequência é uma soma de contribuições negativas por token; portanto, o comprimento afeta diretamente a escala. Se as respostas escolhidas forem mais longas, o comprimento pode virar um atalho correlacionado ao rótulo. Dividir pelo comprimento não é uma correção universal: altera o objetivo e pode introduzir viés por respostas curtas.

Audite as distribuições de comprimento das respostas escolhidas e rejeitadas, o truncamento simétrico, a taxa de truncamento, EOS e os motivos de parada, máscaras somente da resposta, templates de chat idênticos, versões do tokenizador e da referência e metadados ocultos sobre o vencedor.

Log-probabilidades de referência armazenadas em cache ficam obsoletas depois que se alteram tokenização, template, truncamento ou checkpoint. Textos visualmente idênticos não são necessariamente a mesma sequência de ações.

A revisão do tokenizador, o template de chat, a regra de truncamento, o checkpoint de referência e a máscara da resposta completa fazem parte do contrato matemático do par.

**Extensão de engenharia:** *LLMs modernos*, Módulo 13, “Ajuste fino supervisionado e trabalho com dados”, trata com mais profundidade da engenharia de dados de diálogo e templates de chat.

---

### Etapa 8.3.4 — Pares ruidosos e DPO conservador (cDPO)

O DPO conservador (cDPO) suaviza o alvo binário. Em vez de tratar cada preferência registrada como certa, usa um alvo suave $1-\varepsilon$, com $\varepsilon\in[0,1/2)$:

$$\mathcal L_{\mathrm{cDPO}}=(1-\varepsilon)\operatorname{softplus}(-z)+\varepsilon\operatorname{softplus}(z).$$

Para $\varepsilon=0$, recuperamos a perda DPO comum. O efeito da suavização positiva fica claro ao derivar em relação a um logit escalar:

$$\frac{\partial\mathcal L_{\mathrm{cDPO}}}{\partial z}=\sigma(z)-(1-\varepsilon),\qquad z^*=\log\frac{1-\varepsilon}{\varepsilon}\quad(0<\varepsilon<1/2).$$

Para um par ajustável de forma independente, o mínimo prevê probabilidade $1-\varepsilon$. Abaixo dela, o gradiente aumenta a margem; acima, inverte a direção. Quando $\varepsilon=0$, não há minimizador escalar finito. Um modelo neural compartilhado acopla muitos pares, portanto esse cálculo explica o sinal local de aprendizado, não garante que cada linha de treinamento atinja seu ótimo individual.

A suavização limita deliberadamente a confiança num rótulo. Não é um procedimento geral para recuperar uma distribuição de preferências limpas desconhecida. Em particular, não deve ser confundida com Robust DPO, cuja correção é deduzida para um modelo especificado de inversão simétrica dos rótulos. Uma motivação comum — feedback ruidoso — não torna as duas perdas intercambiáveis.

Nenhuma das variantes corrige uma rubrica sistematicamente errada, vazamento de posição, viés do gerador ou mudança arbitrária de distribuição. Monitore acurácia de pares retidos, log-probabilidades das respostas escolhidas e rejeitadas, distribuição das margens, KL, comprimentos, recortes por domínio e avaliações independentes de gerações novas. A perda de treinamento pode continuar melhorando depois que a qualidade útil estagna.

---

### Etapa 8.3.5 — Pares fixos ficam desatualizados

O DPO costuma treinar com respostas produzidas por uma política anterior. Depois que o modelo é atualizado, novas respostas podem ocupar outra região. Os pares originais passam então a cobrir menos a política atual.

É útil distinguir três regimes:

1. um conjunto de dados fixo — mais fácil de reproduzir, mas nunca atualizado;
2. otimização iterativa de preferências — gera candidatos novamente e coleta novos pares;
3. RL on-line — pontua rollouts da política atual e atualiza diretamente.

A coleta iterativa reduz a incompatibilidade entre política e dados, mas exige versionar geradores, rubricas, juízes e rodadas. Ela não corrige uma fonte de feedback sistematicamente errada.

Guarde `policy_version`, `reference_version`, configurações de decodificação, data, fonte dos rótulos e identificador da rodada em cada ciclo de coleta.

---

## Aula 8.4. Variantes de otimização direta de preferências

Os métodos a seguir alteram diferentes partes da construção: formato da perda, normalização das respostas, referência ou formato do feedback. São alternativas com hipóteses distintas, não melhorias sucessivas que todo pipeline precise adotar.

### Etapa 8.4.1 — IPO: uma margem-alvo finita

A Otimização de Preferências por Identidade (IPO) mantém uma margem par a par corrigida pela referência, mas lhe dá um alvo finito. Na convenção usada aqui,

$$\mathcal L_{\mathrm{IPO}}=\left(h_\theta-\frac{1}{2\tau}\right)^2.$$

O DPO comum continua diminuindo a perda conforme uma margem positiva aumenta. O IPO penaliza tanto ficar abaixo quanto ultrapassar o alvo. Isso é útil quando o crescimento ilimitado da margem não é desejável.

Um alvo finito não corrige pares ruins, templates desatualizados ou cobertura fraca. O valor de $\tau$ não é numericamente comparável ao $\beta$ do DPO sem mapear os objetivos exatos.

Aqui $\tau>0$. Há uma conexão útil com cDPO, mas não uma identidade: a suavização especifica uma probabilidade suave de preferência, enquanto IPO define um alvo quadrático diretamente para $h_\theta$. Mesmo quando hiperparâmetros produzem o mesmo minimizador isolado, as perdas podem ter curvaturas e gradientes diferentes fora dele. Alvos finitos não tornam equivalentes as regras de atualização.

---

### Etapa 8.4.2 — SimPO: log-probabilidade média e diferença-alvo

A Otimização Simples de Preferências (SimPO) usa uma pontuação da resposta sem referência

$$r_{\mathrm{SimPO}}(x,y)=\frac{\beta}{|y|}\log\pi_\theta(y\mid x),$$

e forma um logit do par com uma margem-alvo $\gamma$:

$$z=r_{\mathrm{SimPO}}(x,y^+)-r_{\mathrm{SimPO}}(x,y^-)-\gamma.$$

O símbolo $\gamma$ representa aqui uma margem de preferência, não um fator de desconto de RL. Aplicar a perda logística usual $\operatorname{softplus}(-z)$ esclarece seu papel. Quando a diferença entre pontuações chega a $\gamma$, o logit é zero e a probabilidade de preferência prevista é $1/2$; o gradiente ainda não desapareceu. Uma diferença maior continua reduzindo a perda. Portanto, a margem-alvo do SimPO desloca o limiar da comparação, em vez de criar o minimizador escalar finito do IPO.

Ele elimina uma passagem separada pelo modelo de referência e normaliza explicitamente pelo comprimento. A troca é um contrato matemático diferente: não há âncora de referência e a log-probabilidade média tem seus próprios vieses.

SimPO e DPO devem ser comparados com dados, computação e avaliação independente equiparados. Normalização pelo comprimento não prova que os efeitos de comprimento foram resolvidos.

---

### Etapa 8.4.3 — KTO: feedback binário sem pares

A Otimização de Kahneman–Tversky (KTO) destina-se a conjuntos de dados em que uma resposta individual é marcada como desejável ou indesejável, sem um par explícito de respostas para o mesmo prompt.

Seu apelo está num contrato de dados diferente: coletar julgamentos binários isolados pode ser mais barato do que formar pares equilibrados. A pergunta fundamental é se os rótulos têm significado semântico consistente.

Não fabrique pares DPO juntando prompts sem relação. Audite o equilíbrio entre classes, a proveniência dos rótulos, o equilíbrio entre domínios e a referência usada para interpretar desejabilidade.

---

### Etapa 8.4.4 — ORPO: ajuste fino supervisionado e razão de chances num só objetivo

A Otimização de Preferências por Razão de Chances (ORPO) combina um termo de ajuste fino supervisionado (SFT) sobre a resposta escolhida com um termo par a par de razão de chances:

$$\mathcal L_{\mathrm{ORPO}}=\mathcal L_{\mathrm{SFT}}(y^+)+\lambda\mathcal L_{\mathrm{odds}}(y^+,y^-).$$

O termo de razão de chances precisa de uma definição adicional. A construção original começa pela log-verossimilhança média dos tokens ativos da resposta. Seja $q_\theta(x,y)$ sua exponencial, distinta da probabilidade da sequência inteira:

$$
\begin{aligned}
q_\theta(x,y)&=\exp\!\left(\frac{1}{|y|}\log\pi_\theta(y\mid x)\right),\\
o_\theta(x,y)&=\frac{q_\theta(x,y)}{1-q_\theta(x,y)},\\
\mathcal L_{\mathrm{odds}}&=-\log\sigma\!\left(\log\frac{o_\theta(x,y^+)}{o_\theta(x,y^-)}\right).
\end{aligned}
$$

Para $0<q_\theta<1$, a transformação em razão de chances é não linear e fica especialmente sensível perto do limite superior. Aqui $q_\theta$ é uma média geométrica das probabilidades dos tokens, não uma probabilidade normalizada sobre respostas completas. Portanto, seu complemento não deve ser interpretado literalmente como a probabilidade de todos os outros textos possíveis. A normalização pelo comprimento faz parte da definição; inserir uma probabilidade de sequência bruta produziria outra perda.

Não é necessário um modelo de referência separado durante o treinamento. O componente SFT sustenta a verossimilhança da resposta escolhida, enquanto o componente par a par separa as respostas escolhidas das rejeitadas.

ORPO não é literalmente DPO com um modelo removido; a perda, a escala e o mecanismo de ancoragem diferem. Relate separadamente a log-verossimilhança negativa (NLL) da resposta escolhida e a perda de preferência par a par, para que uma não esconda a degradação da outra.

---

### Etapa 8.4.5 — Mapa dos métodos: os dados vêm antes do nome

| Método | Dados principais | Referência na perda | Mecanismo característico |
|---|---|---|---|
| DPO | pares com o mesmo prompt | sim | perda logística sobre razões relativas de log-probabilidades |
| cDPO | pares possivelmente ruidosos | sim | suavização de rótulos |
| IPO | pares | sim | alvo finito de margem |
| SimPO | pares | não | log-probabilidade média e diferença-alvo |
| KTO | rótulos binários sem pares | em geral, sim | utilidade de exemplos desejáveis/indesejáveis |
| ORPO | pares e âncora SFT | não | NLL mais razão de chances |

A pergunta certa não é “qual método é mais novo?”, mas “que observações tenho, quais hipóteses elas sustentam e o que consigo medir depois do treinamento?”.

---

## Aula 8.5. Prática, avaliação e escolha de método

O objetivo final não é obter uma perda em queda. É produzir um sistema que melhore segundo o critério pretendido, preserve capacidades necessárias e possa ser avaliado com transparência.

### Etapa 8.5.1 — Um caminho de prática que isola os erros

Comece pelos cálculos pequenos em CPU para verificar as relações matemáticas antes de adicionar um LLM grande, um acelerador e uma pilha extensa de dependências. A rota sintética permite inspecionar as probabilidades completas; a rota de modelo aberto serve como exercício opcional de integração.

Registre versões, sementes, prompts, rótulos, tokenizador, template, máscaras e motivo de parada. Diferencie resultados calculados analiticamente, resultados sintéticos executados e ramos opcionais ainda não executados.

---

### Etapa 8.5.2 — Prática A: experimentos exatos em CPU

Dois arquivos compõem a rota de CPU prevista. `module_8_reference.py` cobre inclinação exponencial, fronteira recompensa–KL, shaping de KL por token, perda e pesos do DPO, cDPO, IPO, SimPO, ORPO e o exemplo exato de deslocamento de verossimilhança. `module_8_training.py` acrescenta um pequeno sistema autorregressivo completo, com referência congelada, deslocamento causal, máscaras de resposta completa, log-probabilidades de sequência, KL exata por token sob teacher forcing e geração gulosa livre.

Esta prática é opcional para a conclusão formal do curso, mas essencial para compreensão real: ela separa erros matemáticos de falhas numa pilha grande de software.

Sob o protocolo fixado `smoke`, os dois regimes DPO atingem acurácia de ranking par a par igual a 1,0. O treinamento moderado preserva correspondências exatas de geração gulosa em todos os oito templates, enquanto o regime de alta pressão preserva apenas 0,125. A log-probabilidade média da resposta escolhida muda de aproximadamente $-0{,}015$ no treinamento moderado para $-1{,}765$ sob alta pressão. É um resultado sintético do curso, não um benchmark externo; o objetivo é mostrar por que acurácia dos pares e perda DPO são insuficientes sem log-probabilidades absolutas e geração livre.

```bash
python -B modules/module-08/test_module_8_reference.py
python -B modules/module-08/test_module_8_training.py
python -B modules/module-08/module_8_training.py
```

A prática avaliativa fornece tarefas e soluções comentadas, reveladas após uma tentativa; a prática executável oferece o percurso computacional conectado.

---

### Etapa 8.5.3 — Prática B: DPO no Qwen3-0.6B

A prática executável oferece duas rotas:

- um caminho sintético em CPU, sem baixar modelos;
- um caminho real com `Qwen/Qwen3-0.6B`, `trl-lib/ultrafeedback_binarized`, `DPOTrainer` da TRL e LoRA.

`RUN_REAL_MODEL=False` por padrão; assim, a rota de lançamento não baixa nada e não precisa de acelerador. O ramo real é um modelo atual de engenharia para um ambiente com GPU adequada; memória, tempo de execução e estabilidade dependem da imagem do ambiente, comprimento de sequência, tamanho de lote, precisão numérica e versões das bibliotecas. O curso não promete que toda configuração T4 gratuita comporte a configuração selecionada.

O snapshot do ramo opcional está fixado em TRL 1.9.2, Transformers 5.14.1, PEFT 0.20.0, Accelerate 1.14.0 e Datasets 5.0.1, pois as APIs fazem parte do experimento.

**Limite da publicação:** o ramo Qwen3/TRL não foi executado nesta edição. Portanto, o curso não faz afirmações medidas sobre tempo de execução do Qwen3, memória de GPU, convergência ou qualidade do modelo treinado. A matemática NumPy e a rota autorregressiva completa em CPU, com uma pequena política GRU, foram executadas.

---

### Etapa 8.5.4 — O que medir depois do treinamento

Um relatório mínimo inclui perda DPO, acurácia dos pares, log-probabilidades das respostas escolhidas e rejeitadas, margem e peso do gradiente, KL sob protocolo consistente, comprimentos e motivos de parada, recortes por domínio e gerador, avaliação de geração nova e verificações de capacidades da base preservadas.

Use pelo menos:

1. pares retidos da mesma fonte;
2. prompts novos do mesmo domínio;
3. prompts com distribuição deslocada ou respostas da política atualizada.

Acurácia alta nos pares não comprova boa geração. O modelo pode aprender atalhos de estilo ou melhorar a ordenação relativa enquanto a probabilidade absoluta da resposta escolhida cai.

A definição da métrica importa. Na implementação didática de DPO, `pair_accuracy` é a fração de pares para os quais $h_\theta>0$; margem zero não conta como vitória. Ela mede a ordenação das recompensas implícitas relativas à referência, não a condição bruta $\pi_\theta(y^+\mid x)>\pi_\theta(y^-\mid x)$ nem a correspondência entre uma geração livre e a resposta registrada. Portanto, essas medidas podem discordar sem contradição. Da mesma forma, a KL exata sobre todo o vocabulário, avaliada nos prefixos de pares fixos, deve ser rotulada dessa forma: não é automaticamente a KL de sequência média em trajetórias novas da política atual.

---

### Etapa 8.5.5 — Regra de decisão: DPO, RLHF ou RL on-line

Uma sequência útil é:

1. **O feedback é confiável?** Caso contrário, esclareça primeiro a rubrica e os dados. Uma perda diferente não resolve um critério subespecificado.
2. **Há pares de preferência com o mesmo prompt?** Pares fixos tornam o DPO um ponto de partida útil, desde que suas hipóteses e diagnósticos sejam conferidos explicitamente.
3. **Os dados precisam acompanhar a política atual?** Escolha como atualizá-los: rodadas separadas de geração de candidatos e anotação de pares ou um ciclo direto de RL com trajetórias novas.
4. **A recompensa pode ser verificada por programa?** Isso é útil para RL com recompensas verificáveis (RLVR), tratado no Módulo 9, “RLVR e GRPO: recompensas verificáveis, estimativas relativas ao grupo e estabilidade”. O mesmo verificador também pode filtrar demonstrações ou construir pares de preferência. Uma fonte de feedback não escolhe, por si só, um algoritmo de atualização.
5. **As respostas novas devem ser otimizadas diretamente contra a recompensa?** PPO e REINFORCE Leave-One-Out (RLOO) oferecem esses mecanismos de atualização. O RLOO básico usa um sinal para a resposta inteira, não rótulos causais locais para cada token. Um crítico PPO tampouco identifica magicamente a contribuição de cada token a partir de uma recompensa terminal esparsa.
6. **Que parte deve ser simplificada?** Remover um modelo de referência e combinar SFT com aprendizado de preferências são escolhas diferentes. ORPO combina as duas perdas; SimPO remove a referência, mas isso, por si só, não elimina uma etapa prévia de SFT ou ajuste para instruções.

O mapa final é deliberadamente menos dramático do que “DPO substituiu RLHF”:

> DPO evita um ajuste separado do modelo de recompensa e uma etapa de RL quando os pares de dados e o modelo de preferência são adequados à tarefa. Um ciclo novo de RL é útil quando se quer usar diretamente as consequências do comportamento atual. A coleta iterativa de pares é outra maneira de manter os dados relevantes; mudar políticas ou usar um verificador não a exclui.

---

## Resumo do módulo

- RLHF maximiza recompensa pagando um preço KL pelo desvio em relação a uma referência.
- Quatro funções de RLHF não implicam quatro cópias completas obrigatórias do modelo.
- O ótimo exato regularizado por KL é uma inclinação exponencial da referência.
- DPO decorre de inserir uma recompensa implícita em Bradley–Terry e cancelar a normalização dependente do prompt.
- DPO controla uma margem relativa; as probabilidades absolutas precisam ser monitoradas separadamente.
- Comprimento, máscaras, templates, truncamento e versão da referência pertencem ao contrato matemático.
- IPO, SimPO, KTO e ORPO resolvem problemas diferentes sob hipóteses distintas sobre os dados.
- Pares fixos ficam desatualizados à medida que a política muda; coleta iterativa e RL on-line continuam sendo ferramentas distintas.

## Glossário compacto

- **RLHF** — treinamento de política a partir de feedback humano por meio de recompensa e ciclo de RL.
- **DPO** — perda direta par a par da política em relação a uma referência.
- **Âncora KL** — penalidade ou restrição ao desvio da política em relação à referência.
- **Recompensa implícita** — $\beta\log(\pi/\pi_{\mathrm{ref}})$, salvo deslocamento dependente do prompt.
- **cDPO** — DPO com suavização de rótulos.
- **IPO** — objetivo par a par com uma margem desejada finita.
- **SimPO** — objetivo par a par sem referência, baseado na log-probabilidade média da sequência.
- **KTO** — objetivo para exemplos desejáveis e indesejáveis sem pares.
- **ORPO** — termo SFT combinado com termo par a par de razão de chances.
- **Deslocamento de verossimilhança** — regime em que a margem do par cresce enquanto a probabilidade da resposta escolhida pode cair.

## Fontes e roteiro de aprofundamento

- [Ouyang et al. (2022), *Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155) — sequência canônica de LLM: SFT → modelo de recompensa → PPO; não determina um único arranjo obrigatório de memória.
- [Rafailov et al. (2023), *Direct Preference Optimization*](https://arxiv.org/abs/2305.18290) — derivação central do DPO a partir de objetivo regularizado por KL e modelo de preferência par a par.
- [Azar et al. (2023), *A General Theoretical Paradigm to Understand Learning from Human Preferences*](https://arxiv.org/abs/2310.12036) — análise dos objetivos par a par e motivação do IPO.
- [Meng, Xia e Chen (2024), *SimPO*](https://arxiv.org/abs/2405.14734), [Ethayarajh et al. (2024), *KTO*](https://arxiv.org/abs/2402.01306) e [Hong, Lee e Thorne (2024), *ORPO*](https://arxiv.org/abs/2403.07691) — fontes primárias para contratos alternativos de otimização direta.
- [Chowdhury et al. (2024), *Provably Robust DPO*](https://arxiv.org/abs/2403.00409) — correção teórica sob um modelo de ruído especificado, não sinônimo da suavização de rótulos cDPO comum.
- [Razin et al. (2024), *Unintentional Unalignment: Likelihood Displacement in DPO*](https://arxiv.org/abs/2410.08847) — motivação para acompanhar separadamente as probabilidades absolutas das respostas escolhidas e rejeitadas.
- [Documentação atual do DPOTrainer da TRL](https://huggingface.co/docs/trl/dpo_trainer) — interface de implementação datada, não garantia matemática.

Os trabalhos acima dão suporte aos métodos correspondentes; não substituem os protocolos dos experimentos próprios do curso. Para a derivação variacional, consulte *Teoria da Informação para ML*, Módulo 8, “Entropia máxima, modelos exponenciais e regularização KL”; para engenharia de dados de SFT, *LLMs modernos*, Módulo 13, “Ajuste fino supervisionado e trabalho com dados”; para o panorama mais amplo de pós-treinamento, *LLMs modernos*, Módulo 14, “Aprendizado com feedback: RLHF, DPO, RLOO e GRPO”.
