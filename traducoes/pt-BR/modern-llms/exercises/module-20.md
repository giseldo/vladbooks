# Módulo 20 — Exercícios

## Exercício 1. Reconstrua a última linha de atenção

Use $\widetilde q_2$, as chaves e os valores da Seção 5 para calcular $A_{2,:}$ e $Z_2$. Por que a última chave não está disponível para a linha 1, embora o array completo já esteja na memória?

**Solução.** Divida os três produtos escalares por $\sqrt2$ e normalize suas exponenciais. O resultado é $(0{,}201972,0{,}397396,0{,}400632)$. A soma ponderada dos valores é aproximadamente $(0{,}343132,0{,}962634)$. Multiplicar por $0{,}25I$ e somar $(1,1)$ dá $(1{,}085783,1{,}240658)$. Para a linha 1, o score da chave 2 é substituído por $-\infty$. A visibilidade é propriedade da máscara causal, não da alocação prévia do array.

## Exercício 2. Conte parâmetros e valores em cache

Use $V=4,d=4,m=3,L=1,h_q=2,h_{kv}=1$ com projeção de saída independente. Quantos escalares K/V ficam armazenados após três tokens? O que muda com $h_{kv}=2$?

**Solução.** As duas tabelas de vocabulário contribuem 32 parâmetros; Q e O, 32; K e V, 16; FFN, 36; normas, 12: total de 128. O cache contém $2\cdot1\cdot3\cdot1\cdot2=12$ escalares. Uma segunda cabeça KV acrescenta 16 parâmetros, totalizando 144, e dobra o cache para 24 escalares. A largura concatenada das saídas das cabeças de consulta não muda.

## Exercício 3. Separe modelo e decoder

Aplique top-2 e temperatura 0,5 à linha final de logits na Seção 9. O modelo atribui probabilidade zero a EOS? Qual é a perda se apenas o alvo EOS for selecionado antes de qualquer atualização dos pesos?

**Solução.** Os dois logits mantidos diferem em aproximadamente 0,126910, ou 0,253819 após a escala de temperatura. A probabilidade de A no par é $\sigma(0{,}253819)=0{,}563116$, restando 0,436884 para B. O decoder atribui zero a EOS, mas o modelo lhe atribui 0,183502. Com apenas esse alvo selecionado, a perda é $-\log0{,}183502\approx1{,}695530$; o denominador da máscara é um.

## Exercício 4. Siga o gradiente até uma tabela compartilhada

Com embeddings empatados, por que a linha EOS recebe gradiente quando EOS não está nas entradas $(0,1,2)$? Onde os dois papéis computacionais se encontram?

**Solução.** A operação de saída $RE^T$ usa todas as linhas de $E$, incluindo EOS; a derivada dos logits contribui para essa linha. A consulta de entrada contribui apenas para as linhas selecionadas pelos IDs de entrada. Ambos os caminhos acumulam no mesmo tensor de parâmetros antes do otimizador. A verificação por diferenças finitas do notebook inclui simultaneamente os dois papéis.

## Exercício 5. Explique a primeira atualização e o roteador

Por que o primeiro passo AdamW com momentos iniciais zero independe de $\beta_1,\beta_2\in[0,1)$ após correção de viés? Por que isso deixa de valer depois? Confira especialistas e pesos selecionados na Seção 15.

**Solução.** Os fatores $1-\beta_1$ e $1-\beta_2$ se cancelam nos primeiros momentos com correção de viés, deixando $\hat m_1=\tilde g_1$ e $\hat v_1=\tilde g_1^2$. Momentos posteriores contêm gradientes passados, então o mesmo cancelamento não se aplica. Os offsets do MoE selecionam especialistas 2 e 0, mas a mistura normaliza os scores originais 0,268941 e 0,5. Os pesos são 0,349755 e 0,650245. Normalizar scores já ajustados pelos offsets mudaria a regra de roteamento.

## Exercício 6. Compare as duas mudanças na Seção 19

Calcule estados de $s_p=0{,}5s_{p-1}+u_p$, com $s_{-1}=0$ e entradas $(1,0,-1)$. Depois confira que as probabilidades finais da cadeia reversa de dois passos somam um. Qual índice percorre posições dos tokens e qual refina uma sequência inteira?

**Solução.** Os estados são $(1,0{,}5,-0{,}75)$; $p$ percorre posições sucessivas da entrada. As probabilidades da cadeia reversa $(0{,}2128,0{,}3472,0{,}1672,0{,}2728)$ somam um. Seu índice $s$ altera a sequência inteira de duas posições. Ambos os cálculos repetem uma operação, mas organizam a geração de maneiras diferentes.
