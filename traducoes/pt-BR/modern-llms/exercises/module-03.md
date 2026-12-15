# Módulo 3 — Exercícios

## Exercício 1. Eixo correto do softmax

`scores` tem forma `[B, h, T_q, T_k] = [2, 4, 3, 5]`.

1. Qual é a forma de `weights`?
2. Qual soma deve ser igual a um?
3. O que faz `softmax(dim=-2)`?

**Solução.** A forma continua `[2,4,3,5]`. Para cada tripla fixa `(batch, head, query)`, a soma no último eixo (chaves) deve ser 1. `dim=-2` normaliza as três posições de consulta para cada chave. O código executa, mas deixa de implementar a distribuição de atenção desejada.

## Exercício 2. Escala do produto escalar

Seja $d_k=64$ e suponha coordenadas independentes, de média zero e variância unitária. Estime a variância de $q^\top k$ antes e depois da escala.

**Solução.** A variância do produto escalar é 64. Dividir por $\sqrt{64}=8$ divide a variância por $8^2$, resultando em 1.

## Exercício 3. Atenção à mão

Usando as matrizes da Seção 4.5, reconstrua a segunda linha causal da saída.

**Solução.** Os logits disponíveis são `[0,0.707]`, com pesos softmax `[0.330238,0.669762]`. Portanto,

$$Z_2\approx0.330238[1,0]+0.669762[0,2]\approx[0.330238,1.339523].$$

## Exercício 4. LayerNorm

Normalize $x=[1,2,3,4]$ com $\gamma=1$, $\beta=0$ e $\varepsilon=0$.

**Solução.** A média é $2{,}5$, a variância $1{,}25$ e o desvio padrão $\sqrt{1{,}25}\approx1{,}1180$. O vetor normalizado é `[-1.3416,-0.4472,0.4472,1.3416]`.

## Exercício 5. Parâmetros de uma camada

Para $d_{model}=512$ e $d_{ff}=2048$, conte os pesos de MHA e FFN sem vieses.

**Solução.** MHA: $4\cdot512^2=1.048.576$. FFN: $2\cdot512\cdot2048=2.097.152$. Total: $3.145.728$; a FFN contém dois terços.

## Exercício 6. [Projeto] Detecte vazamento futuro

Implemente um bloco decodificador com máscara causal e outro sem máscara. Crie duas sequências iguais nas três primeiras posições e diferentes na quarta. Compare os logits nas três primeiras posições.

**Resultado esperado.** Com máscara, os logits coincidem dentro da tolerância de ponto flutuante. Sem máscara, pelo menos alguns logits anteriores diferem. O notebook do módulo inclui um teste reproduzível.

## Exercício 7. [Projeto] Desenhe o bloco de memória

Em uma folha em branco, reconstrua: (1) uma camada completa de encoder; (2) uma camada do decoder original; (3) um bloco moderno decoder-only com pré-normalização. Rotule cada seta com a forma do tensor e compare com VIZ 02 e VIZ 08.

**Critério de conclusão.** Inclua `Add & Norm` separado após cada subcamada original; envie consultas do decoder e chaves/valores do encoder à atenção cruzada; preserve $d_{model}$ no fluxo residual.

## Exercício 8. [Projeto] Um modelo de linguagem minúsculo

Envolva um `DecoderBlock` com embeddings de tokens e posições, normalização final e cabeça de vocabulário. Ajuste o modelo a uma sequência periódica curta. Confira que a perda diminui, a continuação gerada segue o padrão e o teste de invariância causal passa. Remova a máscara causal e confirme que o modelo passa a ver o próximo token-alvo, mesmo que a perda nessa sequência simples não diminua mais.

**Limite do resultado.** Um único token anterior determina o próximo item desse período. O sucesso não mostra que atenção seja necessária nem que o modelo use contextos longos; o experimento verifica o treinamento e a geração causal.
