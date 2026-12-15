# Módulo 15 — Exercícios

## E1. Cobertura oracle

Calcule a cobertura oracle para $p=0{,}25$ em $N=1,4,8,16$. Explique por que a tabela não descreve um verificador.

**Solução.** Com tentativas independentes, a probabilidade de nenhum candidato estar correto é $(1-p)^N$, então a cobertura oracle é $1-(1-p)^N$.

| $N$ | Cobertura |
|---:|---:|
| 1 | 0,250000 |
| 4 | 0,683594 |
| 8 | 0,899887 |
| 16 | 0,989977 |

Essa é a probabilidade de **existir** um candidato correto; seu cálculo não exige verificador. Seria a acurácia do sistema com seleção perfeita. A tabela não especifica TPR/FPR de nenhum verificador real e, portanto, não prevê qual candidato será escolhido.

## E2. Distratores não uniformes

Modifique o modelo exato de votação para que dois distratores sejam comuns e quatro raros. Compare com o caso de distratores uniformes.

**Solução.** Mantenha $p_{correto}=0{,}4$ e distribua os 0,6 restantes como `(0.20, 0.20, 0.05, 0.05, 0.05, 0.05)`; a referência uniforme tem seis distratores com probabilidade 0,10. Na enumeração multinomial, altere apenas o vetor de probabilidades e mantenha a regra de empate.

| $N$ | Modo único, uniforme | Modo único, enviesado | Empate aleatório, uniforme | Empate aleatório, enviesado |
|---:|---:|---:|---:|---:|
| 1 | 0,400000 | 0,400000 | 0,400000 | 0,400000 |
| 3 | 0,352000 | 0,352000 | 0,472000 | 0,460000 |
| 5 | 0,509440 | 0,456640 | 0,595840 | 0,554380 |
| 9 | 0,671058 | 0,583120 | 0,737035 | 0,657549 |
| 17 | 0,856688 | 0,728538 | 0,889316 | 0,775702 |

Distratores comuns concentram votos errados e competem mais vezes com o modo correto. Portanto, a mesma acurácia em uma amostra não implica ganhos iguais com self-consistency.

## E3. Verificador ruidoso

Plote a curva de verificador ruidoso até $N=64$ para TPR 0,85 e FPR 0,10. Identifique os retornos decrescentes.

**Solução.** Use $p_{correto}=0{,}4$: aceite cada candidato correto independentemente com probabilidade 0,85 e cada incorreto com probabilidade 0,10; escolha uniformemente entre os aceitos e, se nenhum for aceito, use um candidato gerado aleatoriamente. Enumeração exata dá:

| $N$ | Acurácia |
|---:|---:|
| 1 | 0,400000 |
| 2 | 0,580000 |
| 4 | 0,752800 |
| 8 | 0,837403 |
| 16 | 0,849788 |
| 32 | 0,850000 |
| 64 | 0,850000 |

Os ganhos diminuem acentuadamente perto de $N=8$. O limite é $q=0{,}4\cdot0{,}85/(0{,}4\cdot0{,}85+0{,}6\cdot0{,}10)=0{,}85$. A igualdade com TPR é coincidência numérica; o limite é a correção condicionada à aceitação.

## E4. Cache KV em FP8

Recalcule a tabela KV para 48 camadas, largura KV 512 e armazenamento FP8.

**Solução.** FP8 usa um byte por elemento e K e V são armazenados separadamente:

$$M_{token}=2\cdot48\cdot512\cdot1=49152\ \text{bytes}=48\ \text{KiB}.$$

| Tokens | KV por solicitação |
|---:|---:|
| 512 | 0,023438 GiB |
| 1.000 | 0,045776 GiB |
| 4.000 | 0,183105 GiB |
| 16.000 | 0,732422 GiB |
| 64.000 | 2,929688 GiB |

Isso é 2,667 vezes menor que o cenário original de 128 KiB/token. É apenas o payload; não inclui escalas, alinhamento, overhead do alocador nem buffers do runtime.

## E5. [Projeto] Política adaptativa

Projete uma política adaptativa para uma carga de chat, programação e matemática. Especifique sinal de roteamento, regra de parada e custo de cada erro de roteamento.

**Orientação.** A demonstração do notebook do módulo 15 fornece pontos de partida. Defina sinais observáveis, orçamento e custos antes de avaliar; reporte acurácia de roteamento e custo total no conjunto retido.

## E6. [Projeto] Passaporte de API

Monte um passaporte de raciocínio para um modelo de API atual usando apenas documentação oficial e registre a data do retrato.

## E7. [Projeto] Orçamento pareado

Proponha uma comparação com orçamento equivalente entre uma trajetória longa e oito candidatos curtos.

## E8. Testes unitários como verificador

Explique como uma suíte de testes unitários pode ser mais confiável que um juiz LLM e ainda assim incompleta.

**Solução.** Com entradas fixas e ambiente determinístico, um teste verifica de modo reproduzível um requisito declarado; posição e extensão da resposta não alteram o veredito, e uma falha fornece um contraexemplo. Ainda assim, a suíte cobre apenas entradas e asserções registradas. Um programa pode se ajustar aos exemplos visíveis e falhar em casos extremos não cobertos, requisitos de segurança ou desempenho. Ambientes não determinísticos também podem gerar testes instáveis. Passar sustenta correção dentro da cobertura testada; casos ocultos, testes de propriedades, fuzzing e revisão da especificação oferecem evidências adicionais.
