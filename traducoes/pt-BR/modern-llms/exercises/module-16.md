# Módulo 16 — Exercícios

## E1. Tokens visuais e KV

Reproduza 576 tokens para imagem 336×336 com patches de 14, 2.880 para quatro recortes locais mais uma miniatura e 1.296 para 1008×1008 com fusão espacial 2×2. A 128 KiB de KV por token, calcule memória e capacidade KV em 65 GiB.

**Solução.** Uma imagem 336×336 com patches de 14 tem $336/14=24$ posições por eixo, portanto $24^2=576$ tokens. Quatro recortes locais mais uma miniatura são cinco grades: $5\cdot576=2880$. Em 1008×1008 há $72^2=5184$ patches; um combinador 2×2 une quatro posições vizinhas, restando $5184/4=1296$.

A 128 KiB/token, os payloads são 72, 360 e 162 MiB. Como 65 GiB = 66.560 MiB, as capacidades apenas KV são $\lfloor66560/M\rfloor$: **924, 184 e 410** imagens. Não incluem texto, saída, ativações, buffers nem encoder visual.

## E2. InfoNCE e tamanho do projetor

Para similaridade diagonal 0,8, similaridade fora da diagonal 0,2 e $N=4$, calcule probabilidade positiva e perda para $\tau=0{,}1$ e 0,5. Depois conte os parâmetros de uma MLP com vieses 1024→4096→4096.

**Solução.** Uma linha tem um score positivo 0,8 e três negativos 0,2:

$$p_+=\frac{e^{0{,}8/\tau}}{e^{0{,}8/\tau}+3e^{0{,}2/\tau}}=\frac1{1+3e^{-0{,}6/\tau}},\qquad L=-\log p_+.$$

Para $\tau=0{,}1$, $p_+=0{,}992619$ e $L=0{,}007409$; para $\tau=0{,}5$, $p_+=0{,}525325$ e $L=0{,}643738$. Scores iguais dão $p_+=1/4$ e $L=\log4=1{,}386294$. A primeira camada linear tem 4.198.400 parâmetros; a segunda, 16.781.312; total **20.979.712**.

## E3. Duas horas em 256K

Com uma fonte de um quadro por segundo, reserva de texto de 4.000 tokens e 576 ou 144 tokens por quadro retido, calcule quadros retidos, intervalo de amostragem e KV para o contexto completo.

**Solução.** Duas horas a 1 fps contêm 7.200 quadros de origem. Após reservar texto, o orçamento visual é 252.000 tokens. Retêm-se $\lfloor252000/576\rfloor=437$ ou $\lfloor252000/144\rfloor=1750$ quadros. Os inversos das densidades de amostragem são $7200/437=16{,}476$ ou $7200/1750=4{,}114$ segundos por quadro retido.

O KV do orçamento visual é $252000\cdot128$ KiB = **30,7617 GiB**; o contexto completo de 256K ocupa **31,25 GiB**. São posições pós-processador, não pixels. Incluindo ambos os extremos temporais, os intervalos médios reais são 16,5115 e 4,1161 s. A configuração de 437 quadros ocupa 251.712 posições visuais, ou 30,7266 GiB.

## E4. [Projeto]

Compare dois VLMs abertos em 30 exemplos DocVQA ou ChartQA. Registre quantidade real de tokens do processador, latência do encoder, prefill de linguagem, memória de pico e qualidade das respostas. Mesma resolução da fonte não significa custo igual. Se os processadores permitirem, compare também quantidades semelhantes de posições visuais; caso contrário, informe as contagens reais e a limitação que impede igualar o orçamento.

**Orientação.** A demonstração do notebook de projeto do módulo 16, seção “Demo 1”, é inicial. Fixe exemplos e regra de avaliação e reporte separadamente custo do encoder visual e do modelo de linguagem.

## E5. [Projeto]

Construa um roteador multimodal em sandbox: imagem ou áudio → classificação de intenção → ação simulada permitida por lista de permissões. Meça acurácia de roteamento, latência por etapa e custo em tokens de cada entrada de mídia.

**Orientação.** A demonstração na seção “Demo 2” é um scaffold reduzido. Use ações simuladas e allowlist explícita; contabilize tokens reais após o processador.

## E6. Unidades de áudio

Estenda a forma de onda da Seção 15 de 96.000 para 96.001 amostras. Quantos quadros acústicos e posições agrupadas resultam? Por que oito codebooks não multiplicam necessariamente o comprimento do contexto por oito?

**Solução.** Iniciando uma janela a cada 160 amostras enquanto o início fica dentro do sinal, obtemos $\lceil96001/160\rceil=601$ quadros e depois $\lceil601/4\rceil=151$ posições agrupadas. O último grupo contém um quadro; dividi-lo por quatro atenuaria incorretamente suas características. Codebooks codificam aspectos diferentes do mesmo quadro temporal. O decoder pode serializar os códigos, combiná-los ou prever alguns por outro módulo; a interface determina o comprimento final da sequência.
