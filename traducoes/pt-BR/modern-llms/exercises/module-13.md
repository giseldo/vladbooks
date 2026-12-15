# Módulo 13 — Exercícios

## E1. Rótulos após serialização

Uma conversa de sistema, usuário e assistente contém 12, 8 e 20 tokens de conteúdo. Cada mensagem acrescenta cinco tokens estruturais e o diálogo começa com BOS. Calcule a fração supervisionada com perda apenas no assistente, incluindo seu token de fim de turno.

**Solução.** BOS contribui 1 token, os três invólucros de mensagem contribuem $3\cdot5=15$ e o conteúdo contribui $12+8+20=40$, totalizando 56. Na perda apenas do assistente, o conteúdo e estrutura de sistema/usuário e o cabeçalho do assistente recebem rótulo `-100`. O alvo inclui 20 tokens de conteúdo do assistente e seu EOT: **21 tokens**, ou $21/56=37{,}5\%$. A fronteira do alvo deve ser obtida depois de aplicar o template real de chat, não estimada a partir das strings brutas.

## E2. First-Fit Decreasing

Empacote `[403,527,315,180,267,165,425,1347,259,230,626,556,443,174,392,754,120,267,72,126,76,326,128,514]` em recipientes de 2.048 tokens e compare a utilização com padding de cada sequência separadamente.

**Solução.** FFD ordena os comprimentos em ordem decrescente e coloca cada item no primeiro recipiente existente com espaço suficiente. Produz:

```text
[1347, 626, 72]                  = 2045
[754, 556, 527, 180]            = 2017
[514, 443, 425, 403, 259]       = 2044
[392, 326, 315, 267, 267, 230,
 174, 76]                        = 2047
[165, 128, 126, 120]             = 539
```

O comprimento útil total é 8.692. O padding independente dá utilização $8692/(24\cdot2048)=17{,}684\%$; as cinco linhas FFD dão $8692/(5\cdot2048)=84{,}883\%$. Isso reduz em 4,8× o número de linhas de forma fixa, não necessariamente o tempo de parede na mesma proporção. A máscara de atenção precisa respeitar segmentos para impedir atenção cruzada entre exemplos.

## E3. Computação, best-of-$N$ e LoRA

Revise os quatro cenários nas Seções 7, 10, 11 e 16. Para SFT, use modelo 8,03B, 200.000 exemplos de 1.200 tokens em média e três épocas. Calcule FLOP e tempo em um acelerador com pico de 990 TFLOP/s a 40% MFU e compare com pré-treino do mesmo modelo em 15 trilhões de tokens.

Para candidatos independentes com $p_{pass}=0{,}3$, calcule a cobertura best-of-$N$ para $N=1,4,8,16$. Depois estime FLOP e tempo para uma passagem de modelo 32B em 1.000 rastros de 9.000 tokens, usando oito aceleradores com o mesmo pico e MFU. Para LoRA, adapte q/k/v/o em 32 camadas, com $d=4096$, $d_{kv}=1024$ e rank 16. Informe parâmetros do adaptador, fração dos 8,03B-base e memória de estados de treino em MiB usando 16 bytes por parâmetro treinável.

**Solução.** Uma época contém $200000\cdot1200=240$M tokens; três épocas dão $D=720$M. Com $C\approx6ND$,

$$C_{SFT}=6\cdot8{,}03\text{B}\cdot720\text{M}=3{,}46896\times10^{19}\ \text{FLOP}.$$

Dividir por $990\cdot10^{12}\cdot0{,}4$ FLOP/s dá 24,33 horas; o pré-treino em 15T tokens é cerca de 20.833 vezes maior. Para best-of-$N$, $1-(1-0{,}3)^N$ resulta em 0,3000; 0,7599; 0,9424; e 0,9967. O cenário 32B tem 9M tokens, portanto $6\cdot32\text{B}\cdot9\text{M}=1{,}728\times10^{18}$ FLOP e 9,09 minutos nos oito aceleradores especificados.

Um adaptador LoRA para matriz $d_{out}\times d_{in}$ tem $r(d_{in}+d_{out})$ parâmetros. Por camada, q/o contribuem $16(4096+4096)$ cada e k/v, $16(4096+1024)$ cada; total de 425.984 por camada e **13.631.488** nas 32 camadas (0,1698% do modelo-base). Pela conta didática de 16 bytes por parâmetro, são **208 MiB**.

## E4. [Projeto]

Amplie a tarefa de diálogo em CPU da Demo 1 com segundo turno e observação de ferramenta, supervisionando apenas as ações escolhidas do assistente. Compare execução separada e empacotada em logits, perda somada e gradientes. Introduza deliberadamente um link de atenção entre exemplos e localize a divergência. Opcionalmente, fixe o tokenizador e template de chat oficiais de um modelo pequeno e repita a inspeção de fronteiras com IDs reais.

**Orientação.** A demonstração do notebook do módulo 13, seção “Demo 1”, é compacta. Compare os mesmos dados e parâmetros; confira que o mascaramento de segmentos impede vazamento entre exemplos.

## E5. [Projeto]

Na Demo 2, altere o rank verdadeiro da atualização e o tamanho do conjunto de treino. Compare atualizações completas e LoRA em parâmetros treináveis e MSE retido para várias sementes. Separe restrições de rank de erro de otimização finita. Uma extensão opcional usa pequenos conjuntos verificados de soluções e ferramentas em múltiplos turnos, com base pré-treinada comum, adicionando medidas de runtime e memória e preservando a proveniência de dados sintéticos e decisões do verificador.

**Orientação.** A demonstração do módulo 13, seção “Demo 2”, é um scaffold reproduzível, não uma avaliação em escala de produção. Mantenha base, partições e orçamento de otimização comuns e reporte dispersão entre sementes.
