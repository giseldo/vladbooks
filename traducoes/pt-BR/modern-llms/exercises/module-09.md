# Módulo 9 — Exercícios

## E1. Diferença de perda com orçamento de treino fixo

Sob a lei ajustada usada neste módulo, avalie o cenário de 8,03B parâmetros e 15T tokens. Compare com o ótimo analítico para o mesmo orçamento computacional.

**Solução.** O orçamento é

$$C=6\cdot8{,}03\cdot10^9\cdot15\cdot10^{12}=7{,}227\cdot10^{23}\ \text{FLOP}.$$

O cenário dá $L(8{,}03\text{B},15\text{T})=1{,}948310$. O ótimo ajustado é $N^*=35{,}663\text{B}$ e $D^*=3{,}377\text{T}$, com $L^*=1{,}922505$. Portanto $\Delta L\approx\mathbf{0{,}025804}$. A diferença usa valores de perda sem arredondamento; é uma conta dentro da aproximação declarada, não uma afirmação sobre a qualidade realizada de um modelo específico de 8B ou 36B.

## E2. Ponto de equilíbrio considerando inferência

O modelo de 8,03B do Exercício 1 usou $7{,}227\cdot10^{23}$ FLOP de treino. Um modelo de 70B alcança a mesma perda ajustada com menos treino. Se a decodificação densa custa aproximadamente $2N$ FLOP por token gerado, encontre o volume de saída vitalício no qual o modelo menor fica mais barato em computação total.

**Solução.** Resolver $L(70\text{B},D_{70})=1{,}948310$ dá $D_{70}=1{,}094026\cdot10^{12}$ e $C_{70}=6\cdot70\text{B}\cdot D_{70}=4{,}59491\cdot10^{23}$ FLOP. O modelo grande economiza $\Delta C=2{,}63209\cdot10^{23}$ FLOP no pré-treino, mas cada token gerado custa mais $2(70-8{,}03)\text{B}=1{,}2394\cdot10^{11}$ FLOP. Logo,

$$T^*=\frac{\Delta C}{2(N_{70}-N_8)}=\mathbf{2{,}12368\cdot10^{12}}\ \text{tokens}.$$

Abaixo desse volume, a alternativa de 70B vence nesse objetivo simplificado de computação total; acima dele, vence o modelo menor.

## E3. Memória de estados de treino e bolha 1F1B

Suponha 16 bytes por parâmetro para um modelo 7B, 64 ranks e ZeRO-3 ideal. Calcule então a bolha de pipeline para oito estágios com 32 e 128 microbatches.

**Solução.** O estado totalmente replicado é $7\cdot10^9\cdot16=112\cdot10^9$ bytes = 112 GB = 104,308 GiB. ZeRO-3 ideal em 64 ranks resulta em 1,75 GB = 1,630 GiB por rank. Para o pipeline, $f(8,32)=7/39=\mathbf{17{,}9\%}$ e $f(8,128)=7/135=\mathbf{5{,}2\%}$. Pela fórmula, são necessários ao menos 134 microbatches para ficar estritamente abaixo de 5%.

## E4. [Projeto]

Comece com os oito documentos sintéticos da Demo 1. Explique cada decisão de retenção ou rejeição e informe a sobrevivência em relação tanto ao conjunto inicial quanto à entrada de cada etapa. Altere a ordem dos filtros e o limiar de similaridade; separe mudanças na atribuição das rejeições de mudanças no conjunto retido. Os rótulos de idioma e qualidade são fornecidos. Como extensão opcional, use uma amostra externa pequena, licenciada e fixada, com classificadores e tempos medidos; não é necessário baixar 100 GB.

**Orientação.** A demonstração do notebook de projeto do módulo 9, seção “Demo 1”, é o experimento inicial, não uma conclusão em escala real. Registre a amostra, filtros, ordem, limiar e contagens por etapa.

## E5. [Projeto]

Execute o mecanismo em CPU da Demo 2: reúna uma matriz de dois shards próprios, calcule a média dos gradientes de lotes locais de mesmo tamanho e atualize cada shard. Confira paridade com uma atualização sem shards por várias etapas. Em separado, tabule um modelo hipotético 1B para ZeRO estágios 0–3 em 1, 2 e 8 ranks usando a política de 16 bytes. Acrescente um buffer gather especificado e uma reserva de ativações. Explique por que a memória de pico total deixa de escalar como um único número dividido pela quantidade de ranks. Não é necessário runtime distribuído.

**Orientação.** A demonstração do notebook do módulo 9, seção “Demo 2”, fornece o experimento matricial e uma tabela de shards. Inclua memória não particionada, buffers temporários, ativações e comunicação; cada componente pode escalar de forma diferente com os ranks.
