# Módulo 18 — Exercícios

## E1. Contexto e latência por etapa

Um loop começa com 3.000 tokens e acrescenta 1.500 em cada uma de 20 etapas. Compare prefill do histórico completo com reuso do prefixo e encontre KV final a 128 KiB/token. Para uma etapa, some prefill de 1.500 tokens para modelo 8,03B a 495 TFLOP/s, decode de 90 tokens a 209,4 tok/s e chamada de ferramenta de 300 ms.

**Solução.** Sem reuso, a etapa $i$ processa o histórico todo, $3000+1500i$. A progressão aritmética dá $20\cdot3000+1500(0+\cdots+19)=345000$ tokens. Com reuso, o prefixo inicial é processado uma vez, assim como os 19 incrementos anteriores às chamadas: $3000+19\cdot1500=31500$, razão 10,9524 em posições de entrada processadas, sem contar o custo crescente de ler o KV antigo. KV final é $33000\cdot128$ KiB = **4,0283 GiB**.

A estimativa de prefill condicional $2PT$ é $2\cdot8{,}03\text{B}\cdot1500/(495\text{ TFLOP/s})=48{,}667$ ms. Decode leva $90/209{,}4=429{,}799$ ms; ferramenta, 300 ms. Total: **778,466 ms**, com decode em 55,21%. É um cenário condicional, sem fila ou overhead de runtime.

## E2. Confiabilidade e contabilização paralela

Calcule o sucesso em 20 etapas para probabilidades por etapa 0,98 e 0,95, sem retry e com uma repetição independente. Encontre a probabilidade por etapa necessária para 90% de sucesso em 50 etapas. Depois analise 20 subagentes com 400 minutos de trabalho, 5 de planejamento, 20 de merge, 30K tokens por worker e 128 KiB KV/token.

**Solução.** Sem retry, todas as etapas precisam ter sucesso: $0{,}98^{20}=0{,}66761$ e $0{,}95^{20}=0{,}35849$. Com uma repetição independente, sucesso por etapa é $1-(1-p)^2$, ou 0,9996 e 0,9975; elevando à potência 20, resulta **0,99203** e **0,95117**. Para exigir $p^{50}=0{,}9$, $p=0{,}9^{1/50}=0{,}997895$.

Com particionamento perfeito, o trabalho por worker é 20 minutos e o caminho crítico é $5+20+20=45$ minutos. Os ganhos são $400/45=8{,}89\times$ contra o trabalho útil e $(5+400+20)/45=9{,}44\times$ ponta a ponta. Mesmo com infinitos workers restam 25 minutos seriais, impondo limites de 16× e 17×. KV é $20\cdot30000\cdot128$ KiB = **73,242 GiB**. Independência de retries e particionamento perfeito são hipóteses fortes.

## E3. CodeAct e um trace reproduzível

Cinco ações JSON usam 90 tokens cada; um bloco CodeAct usa 160 tokens. Calcule as duas razões e interprete $150000/(2\cdot8{,}03\text{B})$. Depois reproduza um trace que corrige uma chamada falha e retorna 27,92.

**Solução.** O caminho JSON usa $5\cdot90=450$ tokens e cinco idas e voltas modelo/ferramenta; CodeAct usa 160 tokens e uma ida e volta. As razões são $450/160=\mathbf{2{,}8125\times}$ e $5/1=\mathbf{5\times}$. $150000/(2\cdot8{,}03\text{B})=9{,}33998\cdot10^{-6}$ compara 150 mil verificações simples de máscara com aritmética aproximada $2P$ para um token do modelo; como as unidades de trabalho são distintas, não é fração de tempo medida.

O trace chama `lookup(sensor_bach)` e recebe `tool_error`; corrige a chave para `sensor_batch` e obtém 13,96; chama a calculadora com `13.96 * 2`, obtém 27,92 e retorna `Answer: 27.92`. Os tipos de evento são `assistant_action → tool_error → assistant_action → tool_result → assistant_action → tool_result → assistant_final → verification_pass`, com três invocações registradas, um erro e status `completed`. A falha vira observação, em vez de execução descontrolada.

## E4. [Projeto]

Construa um agente no estilo ReAct com busca, calculadora e executor local seguro em sandbox. Em 20 tarefas, reporte sucesso, taxa de erros de protocolo, erros de ferramenta, etapas e custo. Depois conecte um servidor MCP somente leitura e repita a avaliação.

**Orientação.** A demonstração do notebook de projeto do módulo 18, seção “Demo 1”, fornece um exemplo reproduzível pequeno. Fixe permissões, tarefas e critérios de sucesso; mantenha o executor seguro e a ferramenta MCP somente leitura.

## E5. [Projeto]

Divida a análise de um projeto de dez arquivos entre subagentes. Compare versões sequencial e paralela por tempo de parede, tokens totais, memória KV, trabalho duplicado e conflitos de merge. Acrescente recuperação por checkpoint após a falha de um worker.

**Orientação.** A demonstração do notebook, seção “Demo 2”, é um scaffold em escala pequena. Registre particionamento, dependências, falha injetada e custos de coordenação além do tempo de execução.
