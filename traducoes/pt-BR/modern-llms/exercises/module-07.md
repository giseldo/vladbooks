# Módulo 7 — Exercícios

## E1. Contagem completa do gpt-oss-120b

Partindo da tabela de componentes, calcule parâmetros totais e ativos. Quantos parâmetros foram omitidos por uma contagem total que exclui vieses das camadas lineares: 116.789.050.944?

**Solução.** Somando todas as linhas do passaporte — ambas as matrizes de vocabulário, atenção com vieses, banco completo de especialistas, roteadores, normas e sinks aprendidos — obtém-se 116.829.156.672. Portanto,

$$116.829.156.672-116.789.050.944=40.105.728.$$

Essa contagem de referência mantém escalas de normalização e attention sinks; a diferença isola os vieses das camadas lineares. A contagem ativa declarada é 5.132.849.472: inclui o caminho compartilhado do token e quatro especialistas selecionados por camada MoE, conta uma projeção completa do vocabulário de saída e não contabiliza uma consulta indexada de embedding como se todas as linhas fossem multiplicadas. Essa convenção é necessária para reproduzir o número.

## E2. Leia a configuração real do Qwen3.5-35B-A3B

Registre dimensão oculta, quantidade de camadas, especialistas roteados/compartilhados, top-k, largura do especialista e MTP. Explique por que $k/E$ vezes 35B não recupera os 3B ativos.

**Solução.** A configuração fornece largura oculta 2048, 40 camadas, 256 especialistas roteados mais um compartilhado, top-8, largura de especialista 512 e uma camada MTP. Multiplicar todos os 35B por $8/256$ trata incorretamente o modelo inteiro como banco roteado. Apenas os especialistas roteados recebem esse fator:

$$P_{active}=P_{caminho\ compartilhado}+P_{especialista\ compartilhado}+\frac{k}{E}P_{banco\ roteado}.$$

Atenção/DeltaNet, cabeça de saída, roteador, normas e especialista compartilhado não recebem o fator $k/E$. Some MTP separadamente somente quando o caminho executado o utiliza e declare a convenção dos embeddings de entrada.

## E3. Uma fronteira de seleção

O especialista 0 e o especialista 6 têm scores limpos 0,768525 e 0,710950. A cada passo, o viés do especialista 0 diminui 0,01875 e o do especialista 6 aumenta a mesma quantidade. Confira um e dois passos.

**Solução.** Após $t$ passos, $s_0(t)=0{,}768525-0{,}01875t$ e $s_6(t)=0{,}710950+0{,}01875t$. Após um passo: 0,749775 contra 0,729700; o especialista 0 segue à frente. A igualdade ocorre em

$$t=\frac{0{,}768525-0{,}710950}{2\cdot0{,}01875}=1{,}5353.$$

Assim, no primeiro passo inteiro após a travessia, passo 2, os scores são 0,731025 e 0,748450. O exemplo mostra a travessia de uma fronteira com dois incrementos opostos fixos; não reproduz a simulação completa de balanceamento.

## E4. União de lotes para Kimi K3

Calcule a fração esperada de especialistas acionados para $E=896$, $k=16$, em $N=16$ e $N=64$ sob roteamento uniforme independente.

**Solução.** Um especialista específico deixa de ser escolhido por um token com probabilidade $1-k/E$ e por todos os $N$ tokens com probabilidade $(1-k/E)^N$. A fração esperada acionada é

$$1-(1-k/E)^N.$$

Para $N=16$, resulta 0,25046; para $N=64$, 0,68437. Roteamento treinado pode diferir devido a escolhas enviesadas e correlacionadas.

## E5. Payload de LatentMoE

Com largura oculta 7168 e largura latente 3584, por qual fator a representação roteada idealizada encolhe?

**Solução.** O despacho unidirecional idealizado envia $Tkd b$ bytes. Para $T=2048$, $k=16$ e BF16, são 448 MiB no espaço oculto e **224 MiB** no espaço latente. A redução é $7168/3584=2\times$. Contar também retorno/combinação dobra ambos os valores para 896 e 448 MiB sem alterar a razão. Metadados, índices de rota, projeções, padding e protocolo de rede são custos adicionais.

## E6. [Projeto]

Colete logs de roteamento de um MoE aberto em vários domínios. Plote frequência e coativação e, em seguida, aplique intervenções antes de atribuir rótulos semânticos.

**Orientação.** As demonstrações de projeto do módulo 7 usam entradas pequenas e não concluem o projeto completo. Controle domínio e frequência, registre o caminho de código e teste intervenções que alterem entradas antes de associar semântica aos especialistas.
