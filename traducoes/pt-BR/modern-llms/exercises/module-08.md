# Módulo 8 — Exercícios

## E1. Limite da aproximação

Para $a=-1$, resolva para qual passo substituir o coeficiente exato de entrada ZOH por $\Delta$ gera erro relativo de 10%.

**Solução.** Para $\dot h=ah+Bx$, a discretização ZOH exata dá coeficiente de entrada $(e^{a\Delta}-1)B/a$. Com $a=-1$ e $B=1$, isso é $1-e^{-\Delta}$; a aproximação para passo pequeno usa $\Delta$. O erro relativo em relação ao coeficiente exato satisfaz

$$\frac{\Delta}{1-e^{-\Delta}}-1=0{,}1\quad\Rightarrow\quad\Delta\approx0{,}193747558.$$

A substituição dá $\Delta/(1-e^{-\Delta})\approx1{,}1$. A expansão em passos pequenos começa com erro $\Delta/2$, então uma raiz próxima de 0,2 é uma verificação de ordem de grandeza.

## E2. Cache recorrente completo

Para 32 camadas, $d_{inner}=8192$, $d_{state}=16$, $d_{conv}=4$ e BF16, calcule os dois componentes de estado e o ponto de cruzamento com 128 KiB/token.

**Solução.** O estado SSM de uma camada contém $d_{inner}d_{state}$ elementos BF16:

$$8192\cdot16\cdot2=262144\ \text{bytes}=0{,}25\ \text{MiB}.$$

Nas 32 camadas, são 8 MiB. O estado de convolução usa $d_{inner}d_{conv}$ elementos: $8192\cdot4\cdot2=65536$ bytes por camada, ou 2 MiB no total. O cache recorrente completo é **10 MiB** e não cresce com o comprimento da sequência. A 128 KiB/token, o KV iguala esse tamanho após 80 tokens e o supera depois disso.

## E3. Cache semelhante ao Mamba-2

Defina $d_{state}=128$ e canais de convolução $8192+2\cdot128$. Encontre o cache completo e o primeiro token inteiro após o cruzamento.

**Solução.** O componente SSM é

$$32\cdot8192\cdot128\cdot2=64\ \text{MiB}.$$

A convolução tem $8192+2\cdot128=8448$ canais, portanto seu estado usa $32\cdot8448\cdot4\cdot2=2{,}0625$ MiB. O total é **66,0625 MiB**. Dividindo por 0,125 MiB de KV por token, obtemos 528,5: KV ainda é menor em 528 tokens e passa a ser estritamente maior em **529**.

## E4. [Projeto]

Compare varreduras sequencial e em blocos para um comprimento de sequência que não seja divisível pelo tamanho do bloco. O bloco final parcial deve coincidir com a recorrência de referência.

**Orientação.** A demonstração do notebook de projeto do módulo 8, seção “Demo 1”, mostra um exemplo compacto, não uma implementação completa. Inclua deliberadamente uma sequência com resto e compare cada estado final e as saídas contra a referência sequencial.

## E5. [Projeto]

Compare memória aditiva, delta e gated-delta em uma tarefa sintética. Use as mesmas chaves, valores e dimensões de estado para comparar interferência, reescrita e esquecimento. Informe separadamente o erro para a chave atual e para todas as chaves escritas anteriormente.

**Orientação.** A demonstração da seção “Demo 2” serve como ponto de partida em escala reduzida. Controle os dados e a inicialização entre métodos; reporte erros por etapa e agregados para as chaves antigas e a atual.
