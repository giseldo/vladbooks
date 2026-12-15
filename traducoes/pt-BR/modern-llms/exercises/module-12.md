# Módulo 12 — Exercícios

## E1. Ponto de equilíbrio no cenário genérico dense-8B

Derive o maior número inteiro de chamadas para o qual a difusão de canvas completo continua acima do teto AR com lote 1.

**Solução.** AR emite um token por passagem, com teto $1/0{,}004776119=209{,}375$ tokens/s. Um modelo de difusão revela um canvas de 1.024 tokens em $S$ passagens completas, taxa média $1024/(S\cdot0{,}016549495)$. A difusão é mais rápida quando

$$\frac{1024}{S\cdot0{,}016549495}>209{,}375.$$

Isso exige $S<295{,}52$; o maior inteiro é **295**. Com 296 chamadas, o modelo aritmético já fica abaixo do limite AR.

## E2. Aritmética densa e DiffusionGemma

Reproduza os limites inferiores BF16 e 4 bits idealizados para um bloco denso de 8B pesos e 256 posições. Explique por que nenhum deles descreve DiffusionGemma.

**Solução.** Oito bilhões de pesos ocupam 16 GB em BF16 e 4 GB com packing ideal de 4 bits. A 3,35 TB/s, uma leitura dos pesos leva 4,776 ms ou 1,194 ms, respectivamente. O piso aritmético denso para uma passagem de 256 posições é

$$\frac{2\cdot8\text{B}\cdot256}{990\text{ TFLOP/s}}=4{,}137\text{ ms}.$$

O caso BF16 é limitado por memória pelo piso de 4,776 ms; com pesos idealizados de 4 bits aparece o piso computacional de 4,137 ms. São limites inferiores, não tempos somados sob sobreposição perfeita.

DiffusionGemma é um MoE esparso com 25,2B parâmetros totais e 3,8B ativos. Posições diferentes do canvas podem selecionar especialistas distintos, portanto uma passagem pode ler a união de muitos especialistas. As precisões dos tensores são heterogêneas e a colocação no runtime importa. O cálculo dense-8B não pode ser reinterpretado como previsão de DiffusionGemma.

## E3. Leia alegações de velocidade como passaportes

Compare 1009 tok/s de Mercury 2 em Blackwell, 1479 tok/s de Gemini Diffusion excluindo 0,84 s de overhead e 2146 tok/s de Seed Diffusion em tarefas de programação no H20.

**Solução.** Não há vencedor defensável sem alvo comum de qualidade, distribuição de prompts e saídas, lote, precisão, sampler e limite de latência ponta a ponta. Gemini torna explícito o efeito do overhead: para $N$ tokens de saída, aplicar as médias reportadas dá aproximadamente $0{,}84+N/1479$ segundos; portanto 1479 tok/s não é a taxa ponta a ponta de uma resposta curta. Uma comparação pareada deve reportar separadamente tempo até o primeiro token, latência da solicitação completa e throughput em regime estável.

## E4. Máscara de blocos

Construa a máscara de atenção para um prefixo concluído de três tokens e um bloco atual de quatro tokens. Identifique as linhas que podem ser armazenadas em cache.

**Solução.** Com linhas e colunas na ordem `P1 P2 P3 B1 B2 B3 B4`, a máscara permitida é:

```text
P1  1 0 0 | 0 0 0 0
P2  1 1 0 | 0 0 0 0
P3  1 1 1 | 0 0 0 0
    -------+--------
B1  1 1 1 | 1 1 1 1
B2  1 1 1 | 1 1 1 1
B3  1 1 1 | 1 1 1 1
B4  1 1 1 | 1 1 1 1
```

As consultas do prefixo são causais e independem do bloco ativo; seus K/V podem ser reutilizados nas etapas de denoising. Cada consulta do bloco ativo lê todo o prefixo e o bloco; quando as máscaras mudam, esses quatro estados devem ser recalculados.

## E5. [Projeto]

Treine um Transformer de difusão mascarada em nível de caractere e compare políticas de revelação aleatória, por confiança e por entropia com o mesmo orçamento de chamadas ao modelo.

**Orientação.** A demonstração do notebook de projeto do módulo 12, seção “Demo 1”, é um exemplo compacto, não uma solução completa. Mantenha fixos dados, modelo e orçamento para isolar a política de revelação.

## E6. [Projeto]

Comece pelo ledger de trabalho da demonstração. Varie comprimento do bloco e etapas de denoising, incluindo a passagem separada de bloco limpo. Compare chamadas ao modelo e posições processadas; depois estime bytes de pesos para um modelo denso hipotético supondo uma leitura completa por chamada. No modelo minúsculo treinado em CPU, meça qualidade e latência, informando threads, aquecimento e repetições. Explique por que bytes estimados não são tráfego medido. Perfilamento de memória em hardware é extensão opcional.

**Resposta.** A estimativa conta uma leitura hipotética de pesos por chamada, mas cache, fusão de kernels, recomputação, tráfego de ativações e comportamento do hardware afetam o tráfego real. A demonstração do notebook, seção “Demo 2”, é apenas um ponto de partida.
