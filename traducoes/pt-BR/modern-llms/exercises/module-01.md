# Módulo 1 — Exercícios

## E1. Aritmética do passaporte

Para 1,6T/49B, 550B/55B e 117B/5,1B, calcule o tamanho idealizado dos pesos em BF16 e em 4 bits, os GFLOP de pesos por token e a razão entre parâmetros totais e ativos.

**Solução.** Para um modelo com $P_{total}$ parâmetros totais e $P_{active}$ parâmetros ativos:

$$M_{BF16}=2P_{total}\ \text{bytes},\quad M_{4bit}=0.5P_{total}\ \text{bytes},\quad C_{token}\approx2P_{active}\ \text{FLOP},\quad r=\frac{P_{total}}{P_{active}}.$$

Por exemplo, 1,6T/49B resulta em 3,20 TB em BF16, 0,80 TB em 4 bits, 98 GFLOP/token e razão 32,65.

| Passaporte | BF16, TB | 4 bits brutos, TB | GFLOP/token | total/ativo |
|---|---:|---:|---:|---:|
| 1,6T / 49B | 3,20 | 0,80 | 98 | 32,65× |
| 550B / 55B | 1,10 | 0,275 | 110 | 10× |
| 117B / 5,1B | 0,234 | 0,0585 | 10,2 | 22,94× |

Esses valores são estimativas inferiores para o armazenamento dos pesos e as operações de multiplicação de matrizes. Um checkpoint real inclui escalas e tensores heterogêneos; o runtime acrescenta estados e buffers.

## E2. Classifique a atenção

Use as definições e a função validada no notebook principal para classificar `(Q=8, KV=8)`, `(Q=8, KV=1)` e `(Q=8, KV=2)`. Confirme que `(Q=8, KV=3)` é rejeitado. Por que `kv_lora_rank` é verificado antes da razão entre as cabeças?

**Solução.** Os três casos são MHA, MQA e GQA, com quatro cabeças Q para cada cabeça KV no último caso. `8/3` é inválido porque a quantidade de cabeças KV deve dividir a quantidade de cabeças Q. Nas convenções de configuração consideradas, `kv_lora_rank` identifica a representação comprimida do MLA e precisa de interpretação própria. Esse classificador se aplica a essas convenções, não a todas as arquiteturas possíveis.

## E3. [Projeto] Dois passaportes para um produto

Escolha um modelo de API ou checkpoint de pesos abertos. Preencha os seis eixos do passaporte do modelo e, depois, o passaporte do sistema: ferramentas, segredos, tráfego de saída, memória compartilhada, sandbox, monitoramento e protocolo de avaliação. Identifique cada campo como evidência de fonte primária, medição própria ou desconhecido.

**Orientação.** Use uma demonstração reproduzível em pequena escala como ponto de partida. Ela não substitui a conclusão do projeto completo.

## E4. [Projeto] Uma nova onda de lançamentos

Quatro a seis semanas depois, repita o retrato datado das fontes nos Apêndices C e E. Não se limite a acrescentar nomes: registre a fonte, o estado do artefato e quais campos do passaporte realmente mudaram. O exercício desenvolve um procedimento para atualizar o conhecimento sem depender de um fluxo contínuo de notícias.

**Orientação.** Compare os registros com a rodada anterior e mantenha a data e a fonte de cada alteração.

## E5. Custo por tarefa aceita

Mantenha o gasto total do sistema B em US$ 2,80, mas reduza sua quantidade de tarefas aceitas para 40 em 100. Qual sistema passa a ter o menor custo por tarefa aceita? Algum deles atende ao requisito de 80 em 100?

**Solução.** B custa $2.80/40=0.070$ dólar por tarefa aceita; A custa $3.60/60=0.060$. A é mais barato nessa medida, mas **nenhum** dos sistemas atinge o limite de qualidade. Com zero tarefas aceitas, a razão é indefinida, não zero.

## E6. Uma resposta e suas evidências

Usando os documentos A e B da Seção 1, avalie “30 dias, A”, “7 dias, A” e “30 dias, B”. Verifique separadamente o prazo de retenção e o suporte dado pela fonte. A existência do documento citado basta para tornar a resposta aceitável?

**Solução.** A primeira resposta passa nas duas verificações. A segunda informa o prazo errado: A especifica 30 dias. A terceira informa o número correto, mas cita uma regra sobre exportações temporárias, que não sustenta a afirmação sobre o registro do experimento. Uma citação acessível comprova que a fonte existe, mas não que ela implique a resposta. O notebook verifica esses casos contra uma referência explícita; esse teste limitado não é um verificador geral de texto livre.
