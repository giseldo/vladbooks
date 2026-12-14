# Módulo 11. Decodificação especulativa e quantização

*LLMs modernos · Aula do módulo 11 · revisão de 11 de outubro de 2026*

> **Sobre este módulo.** O módulo 10 terminou com um fato desconfortável de sistemas: durante o decode autorregressivo, uma GPU pode passar mais tempo movimentando o estado do modelo do que realizando operações aritméticas. Este módulo estuda duas maneiras de mudar essa estrutura de custos. A quantização faz cada passo do modelo-alvo movimentar menos bytes. A decodificação especulativa tenta fazer um passo caro do modelo-alvo validar vários tokens. As duas técnicas já são maduras o suficiente para aparecer em mecanismos de produção, mas nenhuma oferece aceleração independente da carga de trabalho. Manteremos a matemática exata quando isso for possível e identificaremos cada número de desempenho conforme sua natureza: cenário derivado, resultado de artigo ou propriedade medida de uma implantação.
>
> **Pré-requisitos.** É útil conhecer a distinção entre prefill e decode do módulo 10, assim como o objetivo de previsão de múltiplos tokens introduzido no módulo 9. As definições necessárias são reapresentadas aqui para que a aula possa ser lida de forma independente.

> **Percursos de leitura.** Na primeira leitura, acompanhe as seções 1, 3–12, 15–17 e 20. Entenda por que propostas podem preservar uma distribuição e por que menos bits armazenados não implicam uma aceleração fixa. Leia a tabela de probabilidades e a demonstração de equilíbrio na seção 5; os blocos extensos de NumPy/PyTorch podem ficar para depois. Em seguida, use o [questionário do módulo](/courses/modern-llms/module-11/tests/) para conferir seu entendimento.
>
> Na segunda leitura, trabalhe a seção 13 e as pontes nas seções 5 e 13; depois execute o [notebook](/courses/modern-llms/module-11/notebooks/) e resolva os [exercícios](/courses/modern-llms/module-11/exercises/) antes de consultar as respostas. As demonstrações de projeto existentes na página do notebook estendem os cálculos locais à geração dependente do histórico e a um experimento de quantização por camada.
>
> Para consulta, a seção 2 fornece contexto histórico, as seções 8–9 apresentam famílias de proponentes, as seções 11–12 descrevem representações e a seção 17 registra uma execução reproduzível. Este percurso pressupõe o argumento de amostragem das seções 4–5.

---

## 1. Duas maneiras diferentes de baratear um token

Durante o **prefill**, o modelo processa os tokens conhecidos do prompt e constrói as chaves e os valores mantidos no cache KV. Durante o **decode**, ele estende esse prefixo. A geração autorregressiva comum alimenta cada token escolhido no passo seguinte. A dependência entre passos e o custo de cada passo são problemas separados; este módulo muda a economia de ambos sem presumir que algum deles desapareça.

Considere um modelo que já processou o prompt. O cache KV está residente e o servidor precisa agora de mais um token. Em um regime comum de baixa concorrência, o recurso limitante não é o pico de FLOP/s, mas a largura de banda da memória: uma grande quantidade do estado do modelo é lida para uma quantidade comparativamente pequena de trabalho útil.

Um modelo deliberadamente restrito do limite imposto pela movimentação dos pesos é

$$
Q_{\text{weights}}\lesssim\frac{BW}{W},
$$

em que $Q_{\text{weights}}$ é o número de tokens por segundo para uma sequência, $BW$ é a largura de banda em bytes por segundo e $W$ são os bytes lidos por passo. O exemplo denso de 8B pressupõe uma leitura de todos os pesos por passo. Tráfego KV, armazenamento temporário, comunicação, escalonamento e utilização imperfeita ficam de fora. A expressão não é um benchmark de serviço; é uma lente para observar duas intervenções independentes.

A quantização atua sobre $W$. Se um modelo de 8B ocupar 16 GB decimais em bf16, um sistema de memória de 3,35 TB/s terá um limite aritmético, apenas para pesos, de 209,4 tokens/s. Pesos de oito bits reduzem o volume pela metade. Uma contabilidade de 4,5 bits por peso reduz esse volume a 4,5 GB e eleva aquele limite específico a 744,4 tokens/s.

A especulação muda o que uma leitura do modelo-alvo produz. Um proponente mais barato rascunha tokens futuros; o modelo-alvo avalia várias posições em uma passagem direta. As propostas aceitas permitem que uma única chamada ao modelo-alvo avance a sequência em mais de um token.

Os dois métodos podem ser combinados porque atuam em partes diferentes do custo. Ainda assim, não devem ser tratados como descontos independentes. Quando o tráfego dos pesos cai, outro gargalo pode assumir; quando a verificação se torna mais ampla, os custos de aritmética e escalonamento podem deixar de ser desprezíveis.

## 2. Da amostragem exata a sistemas implantáveis

![VIZ m11/01 — duas linhas de desenvolvimento convergentes](assets/modern-llms/en/module-11/m11_01_timeline.svg)
*A linha da decodificação especulativa vai de algoritmos exatos baseados em rejeição a proponentes treináveis e nativos. A linha da quantização vai da quantização pós-treinamento INT4 a FP4 com microrrescalonamento e execução W4A4 acelerada pelo hardware.*

A etapa conceitual decisiva na decodificação especulativa não foi simplesmente “usar primeiro um modelo pequeno”. Foi mostrar como fazer isso **sem alterar a distribuição do modelo-alvo**. Leviathan, Kalman e Matias, e trabalhos relacionados publicados independentemente por Chen e colaboradores, transformaram um modelo preliminar em uma distribuição de propostas e usaram uma etapa de correção para preservar a amostragem exata.

O trabalho posterior se concentrou no proponente. Medusa anexou várias cabeças de previsão ao modelo-alvo e verificou uma árvore de candidatos. EAGLE aprendeu um proponente compacto a partir de características do modelo-alvo; EAGLE-3 passou à previsão direta de tokens e à fusão de características de várias camadas. Abordagens baseadas em padrões seguiram outro caminho: métodos de n-gramas, consulta ao prompt e sufixos propõem texto que já apareceu no contexto ou em um cache.

A previsão de múltiplos tokens criou um caminho nativo. Um modelo treinado para prever além do próximo token pode manter módulos que servem como proponentes internos. O relatório do DeepSeek-V3 menciona explicitamente a decodificação especulativa como uso de seu objetivo MTP, e os mecanismos de inferência atuais expõem MTP para arquiteturas compatíveis.

A quantização seguiu sua própria trajetória. GPTQ e AWQ tornaram prática a quantização de baixa precisão após o treinamento de LLMs. Métodos como SmoothQuant e transformações baseadas em rotações abordaram valores extremos de ativações e desequilíbrio entre canais. FP4 deslocou então a questão de “quatro bits” para **qual grade de valores de quatro bits, qual hierarquia de escalas e qual kernel**.

Em 11 de outubro de 2026, os dois temas são melhor entendidos como espaços de projeto, não como funcionalidades únicas. Uma decisão útil de implantação precisa especificar o proponente, o verificador, a regra de amostragem, o formato de quantização, a granularidade das escalas, o caminho de hardware e a carga de trabalho.

## 3. Ideias clássicas por trás da infraestrutura moderna

Três conexões clássicas facilitam o raciocínio sobre o restante do módulo.

A primeira é a amostragem por rejeição. Uma proposta tratável $q$ ajuda a amostrar a partir de um alvo $p$. A proposta é aceita segundo uma razão de verossimilhança, e a massa rejeitada precisa ser corrigida. A amostragem especulativa adapta essa ideia a modelos autorregressivos e organiza a correção de modo que cada ciclo sempre avance.

A segunda é a execução especulativa em processadores. O trabalho é realizado antes de se saber se será útil; previsões corretas são confirmadas e as incorretas são descartadas. O análogo em LLMs tem estrutura semelhante, mas também impõe uma obrigação estatística: o resultado aceito e corrigido precisa ter a mesma distribuição da amostragem feita apenas pelo modelo-alvo.

A terceira é o ponto flutuante em bloco. Um código numérico curto não consegue representar tanto detalhes locais finos quanto uma grande faixa global sem compartilhar alguma informação de faixa. O microrrescalonamento armazena um valor de poucos bits por elemento e uma escala para cada bloco pequeno. Blocos menores acompanham mais de perto a variação local, mas consomem mais metadados.

Essas conexões também alertam contra comparações superficiais. Um proponente não é útil apenas por ser pequeno; ele precisa ser barato **e** ter alta concordância com o modelo-alvo. Um checkpoint de quatro bits não é rápido por ter um arquivo pequeno; ele só é rápido quando o ambiente de execução consegue executar essa representação com eficiência.

## 4. O ciclo exato de propor, verificar e corrigir

O **alvo** é o modelo cuja lei de amostragem deve ser preservada. O **rascunho**, ou proponente, fornece candidatos. Na posição $i$, tanto $p_i(t)$ quanto $q_i(t)$ são condicionadas ao mesmo histórico, inclusive às propostas anteriores naquele ciclo. As equações curtas omitem os índices; ainda assim, as probabilidades podem mudar de uma posição para outra.

O módulo 3, seção 12.1, percorreu numericamente temperatura → top-k → top-p. Aqui usamos as distribuições resultantes das quais os tokens são realmente amostrados. A temperatura altera a nitidez dos logits; top-p mantém o menor conjunto dos tokens mais prováveis cuja massa cumulativa alcança um valor escolhido; uma máscara gramatical remove continuações proibidas. Com essas transformações ativadas, $q_i$ descreve a lei transformada das propostas e $p_i$ a lei transformada do alvo. Usar probabilidades brutas enquanto se amostra de uma lei filtrada invalida a demonstração.

Sejam $p$ a distribuição-alvo para o próximo token e $q$ a distribuição do rascunho sobre o mesmo espaço de tokens. O proponente gera $x_1,\ldots,x_\gamma$ autorregressivamente, escolhendo cada token à luz dos que já propôs. Quando o alvo é chamado, o resultado é uma continuação candidata concreta: os tokens desse caminho hipotético já são conhecidos.

Isso é o que torna possível a avaliação paralela. **Gerar uma continuação desconhecida e avaliar uma continuação fornecida são computações diferentes.** O alvo não precisa parar em cada posição para selecionar por conta própria o token anterior; o rascunho forneceu esses tokens temporariamente. Assim, uma passagem direta causal pode avaliar de uma vez as distribuições condicionais ao longo de todo o caminho candidato, assim como pode avaliar uma sequência conhecida sem olhar adiante.

As decisões que confirmam os tokens ainda precisam ocorrer em ordem. Uma distribuição posterior do alvo foi calculada supondo que os tokens anteriores do rascunho componham seu prefixo. Enquanto essas propostas forem aceitas, a suposição continua válida para a continuação produzida. Na primeira rejeição, deixamos de seguir aquele caminho. Suas distribuições posteriores não podem simplesmente ser usadas como previsões independentes. A computação paralela das probabilidades e a aceitação da esquerda para a direita cumprem, portanto, papéis diferentes no mesmo ciclo.

A verificação aqui não é uma checagem de veracidade nem pergunta se o rascunho adivinhou o token único mais provável do alvo. O objetivo é reproduzir uma lei de amostragem. Na posição $i$, o token proposto é aceito com probabilidade

$$
a(x_i)=\min\\!\left(1,\frac{p(x_i)}{q(x_i)}\right).
$$

A razão tem uma interpretação direta. Se o rascunho propõe um token mais vezes do que a distribuição-alvo permite, algumas dessas ocorrências precisam ser rejeitadas. Se o propõe menos vezes, toda ocorrência pode ser mantida, mas ainda é necessário acrescentar massa de probabilidade.

A aceitação segue da esquerda para a direita. Na primeira rejeição, o restante do sufixo proposto é invalidado. Por que não sortear então uma substituição diretamente da distribuição-alvo? Porque o ramo aceito já fornece parte da massa necessária. O ramo de correção precisa preencher o déficit, e não distribuir novamente sua probabilidade por todo o alvo. Em geral, isso desequilibraria a distribuição. A substituição é, portanto, amostrada de

$$
r(t)=\operatorname{norm}\bigl((p(t)-q(t))_+\bigr).
$$

A passagem do alvo continua causal: a linha que prevê $x_i$ não pode ver propostas posteriores. Alinhar entradas e saídas importa porque os logits em uma posição de entrada predizem o token seguinte; a previsão não pode depender antecipadamente do token que deve prever. Se todas as propostas sobreviverem, a distribuição da posição seguinte fornece um token bônus. Caso contrário, o sufixo não aceito e suas entradas de cache são descartados antes de continuar do prefixo corrigido. Isso dá à operação de reversão do módulo 10 uma finalidade específica: remover o estado de um ramo que não terá continuidade.

A notação $(u)_+$ significa $\max(u,0)$ elemento a elemento, e $\operatorname{norm}$ divide pela soma. Existe um resíduo positivo sempre que a rejeição é possível. Fim de sequência e limites do comprimento da saída podem encerrar um ciclo antecipadamente; a fórmula de progresso abaixo considera primeiro um ciclo sem esses eventos de parada.

![VIZ m11/02 — um ciclo especulativo](assets/modern-llms/en/module-11/m11_02_spec_cycle.svg)
*Uma continuação proposta, uma verificação do alvo em lote, aceitação da esquerda para a direita e nova amostragem do resíduo na primeira rejeição.*

Para confirmar o argumento, conte os dois caminhos pelos quais um token pode ser emitido. O caminho aceito contribui com a probabilidade de propor esse token multiplicada pela probabilidade de mantê-lo. Somar essa massa compartilhada sobre o vocabulário fornece a probabilidade total de aceitação. Defina

$$
\alpha=\sum_t\min(p_t,q_t).
$$

O ramo aceito emite o token $t$ com massa $\min(p_t,q_t)$, a quantidade que as duas distribuições podem fornecer. O ramo de correção é acionado com probabilidade $1-\alpha$ e contribui com $(1-\alpha)r_t$. Essa contribuição vai exatamente para onde o ramo aceito deixou um déficit. Somando os dois caminhos, temos

$$
\min(p_t,q_t)+(1-\alpha)r_t=p_t.
$$

O proponente fornece a massa compartilhada; a correção fornece a massa-alvo que faltava. Aplicar essa identidade a cada histórico alcançado preserva a lei autorregressiva da continuação completa. Igualdade de distribuição não exige a mesma sequência de saída sob a mesma semente: os algoritmos consomem números aleatórios de maneiras diferentes.

Essa afirmação é exata sob as premissas do algoritmo. Alvo e proponente precisam ter espaços de tokens compatíveis, o verificador precisa das probabilidades do alvo e a regra de aceitação e correção precisa ser implementada fielmente. Uma máscara gramatical se enquadra nessa demonstração quando é incluída nas leis normalizadas $p_i$ e $q_i$ para o mesmo histórico. Verificação gulosa de árvores, aceitação com perdas ou projeção de vocabulário exigem uma demonstração separada se alterarem a regra de proposta ou correção.

A distribuição de referência é o alvo que efetivamente produziu $p$. Se o alvo implantado for quantizado, a especulação exata corresponde ao modelo quantizado — não a um contrafactual de alta precisão que não está disponível.

## 5. Exemplo resolvido A: observar o equilíbrio componente por componente

Um vocabulário pequeno permite acompanhar os dois caminhos sem escondê-los na notação. A taxa geral de aceitação é apenas parte da história: também queremos ver quanta probabilidade chega a cada token por aceitação e quanta precisa chegar por correção. Use um vocabulário de cinco tokens com

$$
p=(0.40,0.30,0.15,0.10,0.05),\qquad q=(0.25,0.35,0.20,0.10,0.10).
$$

| token | $p$ | $q$ | $\min(1,p/q)$ | $(p-q)_+$ |
|---:|---:|---:|---:|---:|
| 0 | 0.40 | 0.25 | 1.000 | 0.15 |
| 1 | 0.30 | 0.35 | 0.857 | 0 |
| 2 | 0.15 | 0.20 | 0.750 | 0 |
| 3 | 0.10 | 0.10 | 1.000 | 0 |
| 4 | 0.05 | 0.10 | 0.500 | 0 |

A probabilidade esperada de aceitação nesta posição é a massa de sobreposição

$$
\alpha=\sum_t\min(p_t,q_t)=0.85.
$$

Para duas distribuições discretas,

$$
\alpha=1-\operatorname{TV}(p,q).
$$

A variação total é $\operatorname{TV}(p,q)=\frac12\sum_t|p_t-q_t|$. Assim, em uma posição, a aceitação é um menos a distância de variação total entre as distribuições do proponente e do alvo.

A única entrada positiva de $p-q$ é 0,15 no token 0, portanto $r=(1,0,0,0,0)$. Somar as massas aceitas e corrigidas fornece

$$
\min(p,q)+0.15r=p.
$$

![VIZ m11/03 — a verificação da exatidão em números](assets/modern-llms/en/module-11/m11_03_rejection_trace.svg)
*A sobreposição, a massa residual e a reconstrução exata da distribuição-alvo no exemplo de cinco tokens.*

Dois casos-limite merecem testes explícitos. Quando $p=q$, não pode haver rejeição e nenhuma distribuição residual é necessária. Quando $q_t=0$, a razão $p_t/q_t$ nunca deve ser calculada: o proponente não pode emitir o token $t$, e qualquer massa-alvo ausente é recuperada pelo resíduo.

### NumPy → PyTorch · B18 — Correção especulativa exata

NumPy expõe a massa de sobreposição e o resíduo positivo `(p-q)+`. PyTorch usa o mesmo equilíbrio e `torch.multinomial`; os testes recebem um gerador aleatório dedicado.

```python
import numpy as np
import torch
```

#### 1. Implementação explícita em NumPy

```python
def numpy_rejection_kernel_explicit(
    p: np.ndarray,
    q: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    acceptance = np.zeros_like(p, dtype=np.float64)
    support = q > 0
    acceptance[support] = np.minimum(1.0, p[support] / q[support])
    overlap = np.minimum(p, q)
    positive = np.maximum(p - q, 0.0)
    residual_mass = positive.sum()
    residual = positive / residual_mass if residual_mass > 0 else np.zeros_like(p)
    reconstructed = overlap + residual_mass * residual
    return acceptance, residual, reconstructed
```

NumPy expõe as três partes da demonstração: aceitação `min(1,p/q)`, sobreposição `min(p,q)` e resíduo positivo normalizado `(p-q)_+`.

#### 2. A mesma matemática com operações explícitas do PyTorch

```python
def torch_rejection_kernel_explicit(
    p: torch.Tensor,
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    acceptance = torch.zeros_like(p)
    support = q > 0
    acceptance[support] = torch.minimum(torch.ones_like(p[support]), p[support] / q[support])
    overlap = torch.minimum(p, q)
    positive = torch.clamp(p - q, min=0)
    residual_mass = positive.sum()
    residual = positive / residual_mass if bool(residual_mass > 0) else torch.zeros_like(p)
    reconstructed = overlap + residual_mass * residual
    return acceptance, residual, reconstructed

def torch_sample_speculative_token_explicit(
    p: torch.Tensor,
    q: torch.Tensor,
    proposal: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[int, bool]:
    if isinstance(proposal, bool) or not isinstance(proposal, int) or not 0 <= proposal < p.numel() or q[proposal] <= 0:
        raise ValueError("proposal must be an integer in the positive support of q")
    acceptance, residual, _ = torch_rejection_kernel_explicit(p, q)
    draw = torch.rand((), generator=generator, device=p.device, dtype=p.dtype)
    if draw < acceptance[proposal]:
        return int(proposal), True
    return int(torch.multinomial(residual, 1, generator=generator).item()), False
```

O kernel explícito pressupõe vetores unidimensionais $p$ e $q$ compatíveis, com pelo menos duas entradas, finitas, não negativas e normalizadas. As entradas Torch compartilham um dispositivo e um tipo comum float32 ou float64. Ele normaliza diferenças positivas sem descartar um resíduo pequeno. A amostragem é uma operação de inferência; escolhas discretas não carregam um gradiente comum. O `generator` opcional usa o gerador aleatório global por padrão; os testes fornecem um `torch.Generator` separado para reprodutibilidade. A proposta precisa ter sido amostrada de $q$, e não fornecida arbitrariamente.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Suporte de $q$ | máscara explícita `q>0` | máscara booleana tensorial |
| Aceitação | `np.minimum` | `torch.minimum` |
| Resíduo | `np.maximum(p-q,0)` | `torch.clamp(..., min=0)` |
| Amostragem | fora do kernel matemático | `torch.rand` / `multinomial` com gerador |
| Teste | reconstrução exata de $p$ | Monte Carlo e equivalência algébrica |

**Verificação executável de equivalência e casos extremos**

```python
p_np = np.array([0.40,0.30,0.15,0.10,0.05]); q_np = np.array([0.25,0.35,0.20,0.10,0.10])
a_np, r_np, b_np = numpy_rejection_kernel_explicit(p_np, q_np)
a_t, r_t, b_t = torch_rejection_kernel_explicit(torch.tensor(p_np), torch.tensor(q_np))
np.testing.assert_allclose(a_np, a_t.numpy()); np.testing.assert_allclose(r_np, r_t.numpy()); np.testing.assert_allclose(b_np, b_t.numpy()); np.testing.assert_allclose(b_np, p_np)
gen = torch.Generator().manual_seed(18); counts = torch.zeros(5)
q = torch.tensor(q_np); p = torch.tensor(p_np)
for _ in range(12000):
    proposal = int(torch.multinomial(q, 1, generator=gen))
    token, _ = torch_sample_speculative_token_explicit(p, q, proposal, generator=gen)
    counts[token] += 1
assert torch.max(torch.abs(counts / counts.sum() - p)) < 0.02

# A real, tiny residual must remain a probability distribution.
near_q = np.array([1.0, 0.0]); near_p = np.array([1.0-1e-14, 1e-14])
for kernel, args in [
    (numpy_rejection_kernel_explicit, (near_p, near_q)),
    (torch_rejection_kernel_explicit, (torch.tensor(near_p), torch.tensor(near_q))),
]:
    _, residual, balance = kernel(*args)
    np.testing.assert_allclose(np.asarray(residual), [0.0, 1.0], rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(balance), near_p, rtol=0, atol=1e-15)
# Uniform RNG can return zero: a zero-acceptance proposal must still be rejected.
from unittest.mock import patch
with patch.object(torch, "rand", return_value=torch.tensor(0.0, dtype=torch.float64)):
    token, accepted = torch_sample_speculative_token_explicit(
        torch.tensor([0.,1.], dtype=torch.float64),
        torch.tensor([1.,0.], dtype=torch.float64), 0, generator=gen)
    assert token == 1 and not accepted

print("B18 exact balance, tiny residual, zero draw, Monte Carlo: PASS")
```

Arquivo executável completo: `m11_inference_bridges.py`

## 6. Progresso esperado por ciclo

Um modelo compacto pressupõe probabilidade condicional de aceitação $\alpha$ para cada próxima proposta, dado que todas as anteriores sobreviveram. Essa é uma premissa de modelagem sobre cada posição alcançada, não uma consequência de conhecer a aceitação média geral. As taxas condicionais reais podem variar conforme o prompt, a posição e o histórico proposto; a seção 7 mostra por que a média não basta.

Cada ciclo emite pelo menos um token. Emite um segundo token se a primeira proposta for aceita, um terceiro se as duas primeiras forem aceitas e assim por diante. Portanto,

$$
E(\alpha,\gamma)=1+\alpha+\alpha^2+\cdots+\alpha^\gamma.
$$

Para $\alpha\ne1$,

$$
E(\alpha,\gamma)=\frac{1-\alpha^{\gamma+1}}{1-\alpha};
$$

para $\alpha=1$, a soma finita é simplesmente $\gamma+1$.

Com $\alpha=0.7$ e $\gamma=5$, a expectativa é de 2,94 tokens. Com $\alpha=0.9$ e $\gamma=7$, é de 5,70. Supondo que a $\alpha=0.85$ do exemplo anterior se aplique condicionalmente em cada posição alcançada, obtemos 3,71 tokens para $\gamma=4$.

O retorno decrescente aparece no valor-limite $1/(1-\alpha)$. O alvo já avaliou as posições propostas posteriores em sua passagem em lote, mas o procedimento de aceitação só as alcança quando todas as propostas anteriores sobrevivem. Uma rejeição inicial transforma essas avaliações posteriores em trabalho que não faz avançar a sequência confirmada. Uma proposta mais longa só é útil quando a chance de aproveitar esse trabalho extra justifica seu custo. Por isso, a qualidade e o custo do proponente dominam o ajuste ingênuo de “mais tokens especulativos”.

## 7. Um modelo de custos, um ótimo e um ponto MTP ilustrativo

A expressão geral do progresso é uma soma de cauda. Seja $A_k$ o evento de que as primeiras $k$ propostas foram aceitas. Então

$$
E=1+\sum_{k=1}^{\gamma}\Pr(A_k).
$$

Com $a_i=\Pr(A_i\mid A_{i-1})$, temos $\Pr(A_k)=\prod_{i=1}^k a_i$. Duas taxas condicionais, 0,9 e 0,5, fornecem 1+0,9+0,45=2,35 tokens emitidos. Substituí-las pela média, 0,7, fornece 2,19. Portanto, a taxa média de aceitação, por si só, não determina o comprimento médio do ciclo.

Tokens esperados não são tempo decorrido. Seja $c$ o custo de um passo do rascunho em relação a um passo do alvo. Um cenário transparente de primeira ordem é

$$
S(\alpha,\gamma,c)=\frac{E(\alpha,\gamma)}{1+\gamma c}.
$$

O denominador pressupõe que verificar um bloco custe um passo comum do alvo. Um modelo medido pode usar $\gamma c+v(\gamma)+h(\gamma)$ em seu lugar, em que $v$ é o tempo de verificação e $h$ representa outras sobrecargas, nas mesmas unidades. A exatidão não faz afirmações sobre esses custos. Inclua a decodificação comum, $\gamma=0$ e velocidade normalizada igual a 1, ao escolher um método: qualquer comprimento positivo de proposta pode ser mais lento.

Esta expressão é deliberadamente incompleta. Construção da árvore, movimentação de KV, sobrecarga de inicialização, processamento em lotes e custo não linear da verificação ficam de fora. Seu valor é conceitual: expõe o compromisso entre mais trabalho aceito e mais trabalho de proposta.

**Segunda leitura: vale a pena aumentar o rascunho em um token?** Mantendo $\alpha$ e $c$ fixos, $E_{\gamma+1}=E_\gamma+\alpha^{\gamma+1}$. Comparar as razões de velocidade adjacentes fornece

$$
S_{\gamma+1}>S_\gamma\quad\Longleftrightarrow\quad\alpha^{\gamma+1}>cS_\gamma.
$$

O lado direito converte o tempo adicional de proposta em tokens à taxa atual. Comparar diretamente o aumento de saída com $c$ misturaria uma contagem esperada de tokens com um custo de tempo. O exercício do notebook confere essa condição contra uma busca completa.

Com $\alpha=0.8$ e $c=0.1$, a busca de $\gamma=1,\ldots,10$ alcança o máximo em $\gamma=6$:

$$
E=3.951424,\qquad S=2.46964.
$$

O ótimo é amplo, não pontudo. $\gamma=5$ fornece 2,46, enquanto $\gamma=9$ ainda fornece 2,35. Na prática, reduzir o custo do proponente ou melhorar a concordância muitas vezes importa mais que escolher a última casa decimal do comprimento da proposta.

Considere agora um **cenário ilustrativo de MTP nativo** com um token proposto: $\gamma=1$, $\alpha=0.875$ e $c=0.05$. Então

$$
E=1.875,\qquad S=\frac{1.875}{1.05}=1.78571.
$$

O resultado de 1,79× pertence a esses parâmetros escolhidos. Ele não é uma derivação de um benchmark de fornecedor. É uma calibração útil: um proponente de um passo barato e com alta aceitação pode plausivelmente gerar um ganho dessa ordem, enquanto $\gamma=1$ impõe o limite superior simples $E\le2$.

![VIZ m11/04 — tokens úteis em relação ao custo da proposta](assets/modern-llms/en/module-11/m11_04_speedup.png)
*O comprimento esperado do ciclo satura com o tamanho da proposta; a curva de velocidade do cenário tem um ótimo amplo. O marcador MTP é um ponto de parâmetros ilustrativo.*

Um valor fixo de $\gamma$ é apenas uma referência. Um sistema on-line pode adaptar o comprimento da proposta à confiança, ao domínio, à carga atual e à eficiência de verificação medida.

## 8. Uma taxonomia de proponentes

O argumento de amostragem separou duas tarefas: obter candidatos baratos e decidir quais confirmar preservando a lei exigida. Agora variamos a primeira parte. A fonte das propostas altera o custo, a sobreposição com o alvo e os requisitos de memória, mas seu nome não especifica, por si só, um verificador. Para cada família, mantenha duas perguntas em mente: como os candidatos são construídos e qual procedimento de aceitação se segue à avaliação do alvo?

![VIZ m11/05 — de onde vêm os tokens preliminares](assets/modern-llms/en/module-11/m11_05_drafter_zoo.svg)
*Modelos preliminares externos, proponentes com cabeças auxiliares ou no estilo EAGLE, busca por padrões e MTP nativo ocupam pontos diferentes no espaço de custo, sobreposição e complexidade.*

**Um modelo preliminar separado** é o projeto de referência mais simples. Um modelo-irmão menor propõe uma continuação linear, e o modelo grande a verifica. Os custos operacionais são um segundo conjunto de pesos, estado KV adicional e possível incompatibilidade entre distribuições. A compatibilidade entre tokenizadores faz parte do projeto desde o início.

**Cabeças auxiliares e árvores de candidatos** trocam o tamanho do modelo por propostas estruturadas. Medusa prevê vários deslocamentos e verifica uma árvore. Seu esquema de aceitação típica busca preservar qualidade útil de geração; esse critério não fornece automaticamente a garantia estocástica exata da seção 4. Uma árvore mais larga pode aumentar a chance de sobreviver um caminho útil, mas altera a construção de máscaras, a seleção de candidatos e o custo de verificação.

**Proponentes da família EAGLE** aprendem com características do modelo-alvo. EAGLE-3 substitui a regressão de características pela previsão direta de tokens e combina representações de várias camadas. Seu artigo relata acelerações de até 6,5× nas configurações de teste dos autores e, separadamente, ganho de vazão de 1,38× no SGLang com lote 64. Isso mostra que o projeto pode ser poderoso, não estabelece uma constante transportável para todo mecanismo e carga de trabalho.

**Métodos baseados em busca** propõem texto já presente no prompt, no histórico gerado ou em uma estrutura de sufixos. Podem ser bastante eficazes para código, extração de documentos e modelos repetidos, pois o custo da proposta é baixo e continuações literais são comuns. Sua utilidade cai quando as respostas são novas, em vez de copiadas ou padronizadas.

**MTP nativo** reutiliza a capacidade de previsão incorporada à arquitetura-alvo. Elimina a necessidade de selecionar e servir um modelo preliminar completo separado. Ainda é necessário medir a aceitação, a memória adicional e a eficiência do verificador.

Não há um limite universal de tamanho de lote que separe regimes vencedores e perdedores. A orientação atual do vLLM posiciona a decodificação especulativa principalmente como otimização da latência entre tokens para cargas limitadas pela memória e com taxas de consulta baixas ou médias (QPS significa consultas por segundo). Quando o processamento comum em lotes satura a computação, o trabalho de proposta pode competir com o trabalho útil do modelo-alvo.

## 9. Previsão nativa de múltiplos tokens no momento da inferência

Entre as fontes de propostas acima, MTP tem uma ligação particularmente direta com o próprio treinamento do alvo. O módulo 9 a apresentou como forma de fornecer supervisão adicional. Aqui, a pergunta é o que acontece com essa capacidade treinada na implantação. Previsão de múltiplos tokens é, primeiro, um objetivo de treinamento: pede-se ao modelo que preveja mais que o próximo token imediato, o que pode exigir cabeças auxiliares, blocos adicionais ou módulos com pesos compartilhados. A disponibilidade desses componentes na inferência depende da arquitetura e do checkpoint.

O relatório técnico do DeepSeek-V3 afirma que seu objetivo MTP pode ser usado para decodificação especulativa. Essa frase não estabelece uma taxa universal de aceitação nem uma aceleração universal. A implantação ainda precisa manter um proponente, dispor de uma implementação compatível no ambiente de execução e realizar medições específicas para a carga de trabalho.

A documentação atual do vLLM descreve MTP como modo especulativo para modelos com capacidade nativa de prever múltiplos tokens. O caminho nativo usual não requer um modelo preliminar completo separado. O empacotamento depende da arquitetura: o caminho MTP documentado para Gemma 4 recebe um checkpoint auxiliar compatível, enquanto outras famílias mantêm os módulos no artefato principal.

![VIZ m11/06 — MTP nativo como proponente](assets/modern-llms/en/module-11/m11_06_mtp.svg)
*Um módulo MTP nativo propõe tokens futuros a partir da própria representação do modelo-alvo; o tronco do alvo os verifica. O valor 1,79× é explicitamente um cenário didático.*

Um proponente nativo de um token é operacionalmente atraente, mas tem limite matemático de dois tokens emitidos por ciclo. Proponentes de vários passos e recursivos relaxam esse limite ao custo de mais trabalho e propagação de erros mais complexa. A comparação correta é, portanto, multidimensional: comprimento aceito, latência da proposta, latência da verificação, sobrecarga de memória e comportamento sob concorrência.

A especulação também é relevante no pós-treinamento de RL. Um **rollout** é uma resposta gerada ou trajetória de ações que será avaliada e usada no aprendizado. Gerar essa experiência pode dominar o orçamento de tempo real; a especulação exata que preserva o alvo pode acelerar essa etapa sem alterar a distribuição da política amostrada. O módulo 12 de **RL para LLMs** desenvolve a infraestrutura ao redor, com ator/aprendiz, workers e execução assíncrona; esta aula fornece uma possível primitiva de inferência dentro desse sistema.

## 10. Verificação como uma operação de decode curta e mais ampla

A seção 4 explicou por que uma continuação fornecida pode ser avaliada em paralelo sem remover as dependências causais. Agora podemos revisitar essa computação pelo lado do hardware. O decode comum avalia uma posição nova. A verificação avalia várias posições propostas em conjunto, aplicando as mesmas matrizes de pesos a um bloco mais largo de entradas. Assim, é possível realizar mais aritmética por leitura dos pesos. Chamá-la de “mini-prefill” é uma intuição sobre intensidade aritmética, não uma identidade entre as duas fases.

Há uma diferença importante no significado dos tokens processados. O prompt já foi fornecido; uma continuação especulativa é provisória. Parte do trabalho feito nela pode ser descartada. Operações matriciais mais largas são valiosas apenas na medida em que seu custo é compensado pelos tokens que o ciclo efetivamente emite.

Usando o mesmo cenário simples de velocidade, tome $\alpha=0.8$, $\gamma=5$ e $c=0.06$. O multiplicador é 2.83790769. Aplicado ao limite de 209,4 tokens/s, considerando somente os pesos em bf16,

$$
Q_{\text{scenario}}=209.375\cdot2.83790769\approx594.2\\ \text{tokens/s}.
$$

Esse número é um exercício aritmético hipotético. Pressupõe que uma verificação do alvo seja próxima de uma leitura de decode do alvo e que a largura de banda dos pesos continue sendo o gargalo. Tráfego KV, mais trabalho de ativação, máscaras da árvore, escalonamento e eficiência dos kernels reduzem ou remodelam o ganho.

A métrica do sistema também importa. A especulação pode melhorar a latência entre tokens de uma única solicitação e deixar inalterada — ou até reduzir — a vazão útil de um servidor saturado. Aqui, **latência entre tokens (ITL)** é o intervalo entre tokens entregues; **vazão útil** conta apenas o trabalho que atende aos requisitos escolhidos de qualidade e latência. Uma avaliação confiável informa a vazão por solicitação, a ITL e a vazão útil agregada ao variar a concorrência.

## 11. O que a quantização de poucos bits realmente muda

Até agora, tentamos obter mais tokens aceitos de uma passagem cara pelo alvo. A outra intervenção altera a própria passagem: representa com mais compactação os números usados. Isso exige mais que escolher um tipo de dado menor. Precisamos decidir quais valores continuarão representáveis, como recuperar sua escala e o que a aproximação muda na computação.

Comece por um mecanismo numérico. Para um grupo inteiro simétrico, escolha $s>0$, armazene $z_j=\operatorname{clip}(\operatorname{round}(w_j/s),-7,7)$ e reconstrua $\hat w_j=sz_j$. Os códigos são adimensionais; a escala restaura as unidades e a faixa originais. O código identifica um nível, enquanto a escala compartilhada pelo grupo determina o valor associado a esse nível. O arredondamento torna indistinguíveis alguns valores originais diferentes: eles recebem o mesmo código e são reconstruídos como o mesmo número.

Escolher a escala é, portanto, um compromisso. Uma escala grande comporta valores extremos, mas deixa intervalos grosseiros perto de zero. Uma escala pequena representa com mais precisão os valores comuns, mas corta os extremos. Um conjunto fixo e pequeno de códigos não consegue oferecer ao mesmo tempo uma faixa arbitrariamente ampla e uma resolução arbitrariamente fina.

Os pesos são úteis pela transformação que realizam, não apenas porque podemos armazená-los com precisão. Em uma camada $Y=XW$, o erro dos pesos torna-se erro de saída por meio de $\Delta Y=X(\hat W-W)$. A entrada atua sobre a matriz de erro assim como atua sobre os pesos originais. Portanto, um erro em um canal de entrada frequentemente ativo pode importar mais que o mesmo erro em outro lugar. A proximidade entre duas matrizes de pesos, por si só, não descreve a semelhança de seu comportamento diante das entradas encontradas pelo modelo.

É aqui que os dados de ativação se tornam informativos. Um conjunto de **calibração** é uma pequena coleção de entradas representativas usada para estimar essa sensibilidade antes da implantação. Ele permite que o procedimento de quantização considere como os pesos são usados, em vez de olhar apenas sua distribuição numérica. A escolha das entradas importa: uma boa aproximação no conjunto de calibração não garante o mesmo para todas as cargas possíveis.

“Modelo de quatro bits” é um resumo publicitário, não uma especificação numérica completa. Uma implantação precisa dizer quais tensores são quantizados, como as escalas são armazenadas, qual precisão é usada na acumulação e se o hardware executa a representação nativamente.

A **quantização pós-treinamento (PTQ)** transforma um checkpoint treinado. Sua forma apenas nos pesos reduz o volume dos pesos do modelo, mantendo ativações e acumulação em precisão mais alta. **W8A8** e **W4A4** também reduzem a precisão das ativações. O **treinamento com reconhecimento de quantização (QAT)** expõe o modelo aos efeitos da quantização durante o treinamento. Muitos métodos PTQ usam dados de calibração, embora o arredondamento direto possa dispensá-los. W designa pesos e A, ativações; os numerais em W4A4 especificam a largura de suas representações. A precisão de acumulação continua sendo uma escolha separada.

GPTQ quantiza pesos levando em conta como o erro local dos pesos afeta a saída de uma camada. AWQ usa estatísticas das ativações para proteger canais desproporcionalmente importantes. Nenhum dos dois métodos deve ser avaliado apenas pelo erro quadrático médio dos pesos (MSE): o resultado relevante são os logits do modelo, sua calibração e a qualidade nas tarefas posteriores.

Depois de escolher uma aproximação, podemos voltar à pergunta de armazenamento que a motivou. Recuperar os pesos exige não apenas os códigos curtos, mas também as informações que descrevem as escalas e o layout. Para $N$ parâmetros com $b_{\text{eff}}$ bits efetivos por peso,

$$
W_{\text{payload}}=N\frac{b_{\text{eff}}}{8}.
$$

A contabilidade do módulo para 8B é:

| representação | bits efetivos/peso | GB decimais | limite de fluxo dos pesos a 3,35 TB/s |
|---|---:|---:|---:|
| bf16 | 16.00 | 16.00 | 209.38 tok/s |
| FP8 | 8.00 | 8.00 | 418.75 |
| contabilidade semelhante a NVFP4 | 4.50 | 4.50 | 744.44 |
| contabilidade semelhante a MXFP4 | 4.25 | 4.25 | 788.24 |
| W4 idealizado | 4.00 | 4.00 | 837.50 |

![VIZ m11/07 — contabilidade do volume em baixa precisão](assets/modern-llms/en/module-11/m11_07_bits_ladder.png)
*Uma escala aritmética do volume de dados. As entradas de 4,50 e 4,25 bits incluem escalas locais. Metadados adicionais, alinhamento, tensores sem quantização e empacotamento específico de formatos estão excluídos.*

A tabela é útil justamente por ser restrita. Ela mostra o que ocorre ao limite de leitura dos pesos quando o volume muda. Ainda não diz nada sobre precisão, desquantização, custo de KV ou largura de banda alcançada.

## 12. FP4 com microrrescalonamento, W4A4 e o papel do hardware

O exemplo inteiro colocou os níveis reconstruídos em intervalos uniformes. Um código curto não precisa distribuir sua faixa dessa maneira. Uma grade de ponto flutuante pode colocar níveis mais próximos em algumas regiões e mais afastados em outras. Portanto, precisamos entender separadamente duas coisas: os níveis numéricos disponíveis e a escala que os posiciona sobre determinado grupo de valores.

**E2M1** reserva um bit de sinal, dois bits de expoente e um bit de fração. Seu espaçamento é não uniforme. As magnitudes disponíveis são $0,0.5,1,1.5,2,3,4,6$; zeros positivo e negativo fornecem 16 codificações, mas apenas 15 valores distintos. O quantizador didático armazena esses 15 valores.

A escala atribuída a um grupo precisa de sua própria representação. E4M3 é um formato de ponto flutuante de oito bits, com quatro bits de expoente e três de fração. A escala E8M0 em MX codifica uma potência de dois, sem campo de fração. Esses nomes descrevem metadados de escala compartilhados; eles não aumentam a largura de bits de cada código E2M1.

Quatro bits oferecem pouquíssimos níveis numéricos. Com uma escala para um tensor grande, um valor extremo em uma região pode esticar a grade usada em todo o restante, desperdiçando resolução para valores muito menores. O microrrescalonamento atribui uma escala local a um pequeno grupo de valores de baixa precisão. Não cria mais códigos dentro do grupo; permite que o mesmo conjunto de códigos acompanhe a faixa daquele grupo em vez da faixa do tensor inteiro.

Essa flexibilidade tem custo de armazenamento. Mais grupos exigem mais escalas. Agora podemos contabilizar diretamente os bits fracionários por valor mostrados na tabela anterior.

A NVIDIA documenta NVFP4 como valores E2M1 com escalonamento hierárquico por blocos. Na receita unidimensional, um bloco de 16 valores compartilha uma escala E4M3 e o tensor tem uma escala global FP32 adicional. Contabilizando apenas a escala local de oito bits,

$$
\frac{16\cdot4+8}{16}=4.5\\ \text{bits/valor}.
$$

A receita real de treinamento pode usar outra geometria para os pesos, inclusive blocos de 16×16, e um checkpoint concreto contém metadados adicionais e tensores sem quantização.

MXFP4 costuma ser representado por 32 valores E2M1 que compartilham uma escala E8M0:

$$
\frac{32\cdot4+8}{32}=4.25\\ \text{bits/valor}.
$$

Uma taxa menor de metadados não implica desempenho universalmente melhor. Os dois cálculos contabilizam valores curtos e escalas compartilhadas, mas a geometria dos grupos e os valores de escala disponíveis diferem. Essas escolhas afetam o erro de aproximação. Após escolher a representação, resta outra pergunta: o kernel consegue executar eficientemente aquele empacotamento e esquema de escala? Expressividade da escala, granularidade dos blocos, calibração e suporte nativo dos kernels determinam em conjunto o compromisso entre qualidade e velocidade.

![VIZ m11/08 — vários significados de execução em quatro bits](assets/modern-llms/en/module-11/m11_08_fp4_war.svg)
*NVFP4 e MXFP4 usam esquemas de escala local diferentes. W4A4 acrescenta quantização das ativações; modelos ternários exigem um caminho de treinamento e execução ainda mais especializado.*

MR-GPTQ é uma correção útil a classificações simplistas de formatos. Os autores adaptam PTQ a formatos de ponto flutuante com microrrescalonamento, relatam melhorias substanciais de qualidade e velocidade em hardware em suas configurações e concluem explicitamente que FP4 não é uma atualização automática em relação a INT4.

W4A4 vai além da compressão dos pesos. A Cohere informa que o Command A+, um modelo MoE com 218B de parâmetros totais e 25B ativos, pode executar em W4A4 em uma B200 ou duas H100. Essa afirmação corresponde ao modelo lançado, à sua calibração e ao caminho de software compatível. Não deve ser generalizada para qualquer modelo de 218B.

O exemplo E2M1 do notebook compara dois quantizadores didáticos em um vetor com um valor extremo. INT4 simétrico tem MSE 3,32 vezes maior que a grade FP4 didática para esse vetor. O experimento demonstra um efeito de alocação de faixa; não é um benchmark comparativo entre modelos.

Pesos ternários no estilo BitNet levam a representação ainda mais longe. Seu benefício potencial depende de treinamento, empacotamento e kernels projetados em conjunto. Um checkpoint minúsculo, por si só, não cria aritmética ternária em aceleradores convencionais.

## 13. Código: explicitar o contrato de probabilidades

Podemos agora voltar aos dois mecanismos computacionais do capítulo. A seção 5 expôs o equilíbrio de probabilidades em NumPy e PyTorch. O primeiro kernel abaixo usa o mesmo equilíbrio para uma posição especulativa, mas valida explicitamente as distribuições de entrada antes de prosseguir: o domínio do cálculo passa a fazer parte da interface. O segundo é um quantizador didático agrupado semelhante a E2M1. Ele mostra a seleção e a reconstrução de níveis, não uma implementação NVFP4 exata bit a bit, armazenamento empacotado ou kernel de GPU.

```python
"""M11 minimal probability and grouped-value teaching kernels."""
import numpy as np

def probability_vector(values, *, name="p", atol=1e-12):
    """Validate a distribution without hidden clipping or renormalization."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError(f"{name}: expected a finite one-dimensional vector")
    if np.any(x < 0) or not np.isclose(x.sum(), 1.0, rtol=0.0, atol=atol):
        raise ValueError(f"{name}: probabilities must be >= 0 and sum to 1")
    return x

def rejection_kernel(p_values, q_values):
    """Acceptance probabilities, residual, and exact one-position balance."""
    p = probability_vector(p_values, name="p")
    q = probability_vector(q_values, name="q")
    if p.shape != q.shape:
        raise ValueError("p and q must use the same vocabulary")

    acceptance = np.zeros_like(p)
    support = q > 0  # q_t=0 means the proposer cannot emit token t
    acceptance[support] = np.minimum(1.0, p[support] / q[support])

    overlap = np.minimum(p, q)
    positive = np.maximum(p - q, 0.0)
    residual_mass = positive.sum()
    residual = (
        positive / residual_mass
        if residual_mass > 0.0
        else np.zeros_like(p)
    )
    balance = overlap + residual_mass * residual
    np.testing.assert_allclose(balance, p, rtol=0.0, atol=1e-12)
    return acceptance, residual, balance

def quantize_grouped_e2m1(values, group_size=16):
    """Teaching E2M1-like grid with one scale per group."""
    grid = np.array(
        [-6, -4, -3, -2, -1.5, -1, -0.5, 0,
          0.5, 1, 1.5, 2, 3, 4, 6],
        dtype=np.float64,
    )
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("expected a non-empty finite one-dimensional vector")
    if isinstance(group_size, bool) or not isinstance(group_size, (int, np.integer)) or group_size <= 0 or x.size % group_size:
        raise ValueError("length must be divisible by a positive group_size")

    groups = x.reshape(-1, group_size)
    max_abs = np.max(np.abs(groups), axis=1, keepdims=True)
    scale = np.where(max_abs > 0, max_abs / 6.0, 1.0)
    normalized = groups / scale
    codes = np.abs(normalized[..., None] - grid).argmin(axis=-1)
    return (grid[codes] * scale).reshape(x.shape)

```

O validador recusa deliberadamente normalizar vetores de probabilidade malformados. Uma correção silenciosa esconderia um erro no algoritmo de amostragem. O quantizador trata explicitamente um grupo inteiramente nulo para que uma escala zero não produza NaNs.

Uma implementação de produção precisa acrescentar lotes vetorizados, uma regra de arredondamento especificada, armazenamento empacotado, metadados de escala, kernels matriciais compatíveis com o formato e testes no dispositivo.

### NumPy → PyTorch · B19 — Quantização falsa agrupada

Os grupos são formados apenas ao longo da última dimensão, portanto valores de especialistas diferentes nunca compartilham uma escala.

```python
import numpy as np
import torch
import torch.nn.functional as F
```

#### 1. Implementação explícita em NumPy

```python
def numpy_grouped_fake_quant_explicit(
    x: np.ndarray,
    *,
    grid: np.ndarray,
    group_size: int,
) -> np.ndarray:
    pad = (-x.shape[-1]) % group_size
    padded = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(0, pad)])
    groups = padded.reshape(*x.shape[:-1], -1, group_size)
    max_abs = np.max(np.abs(groups), axis=-1, keepdims=True)
    scales = np.where(max_abs > 0, max_abs / np.max(np.abs(grid)), 1.0)
    normalized = groups / scales
    codes = np.abs(normalized[..., None] - grid).argmin(axis=-1)
    return (grid[codes] * scales).reshape(padded.shape)[..., : x.shape[-1]]
```

NumPy preenche com zeros apenas a última dimensão, forma grupos, calcula uma escala local e escolhe o valor mais próximo da grade. Os eixos iniciais — como o índice do especialista — nunca compartilham um grupo.

#### 2. A mesma matemática com operações explícitas do PyTorch

```python
def torch_grouped_fake_quant_explicit(
    x: torch.Tensor,
    *,
    grid: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    grid = grid.to(device=x.device, dtype=x.dtype)
    pad = (-x.shape[-1]) % group_size
    padded = torch.nn.functional.pad(x, (0, pad)) if pad else x
    groups = padded.reshape(*x.shape[:-1], -1, group_size)
    max_abs = groups.abs().amax(dim=-1, keepdim=True)
    scales = torch.where(max_abs > 0, max_abs / grid.abs().max(), torch.ones_like(max_abs))
    normalized = groups / scales
    codes = (normalized[..., None] - grid).abs().argmin(dim=-1)
    return (grid[codes] * scales).reshape(padded.shape)[..., : x.shape[-1]]
```

O kernel explícito pressupõe arrays reais, finitos e de ponto flutuante, com eixos não vazios; use float32/float64 para equivalência. O tamanho do grupo é um inteiro positivo. A grade é um array unidimensional finito que contém zero exato e um nível não nulo, inclusive depois da conversão para o tipo da entrada. Escalas e distâncias intermediárias precisam ser representáveis nesse tipo de trabalho. PyTorch repete `reshape`, `amax`, difusão e `argmin`. Trata-se de quantização falsa: o resultado continua sendo um tensor comum, sem bits empacotados. Empates selecionam a primeira entrada da grade; esta regra didática não implementa todos os modos de arredondamento de hardware.

| Aspecto | NumPy | PyTorch |
|---|---|---|
| Agrupamento | reshape do último eixo | mesmo reshape |
| Preenchimento | `np.pad` | `F.pad` |
| Escala | `max_abs / max_grid` | mesma expressão tensorial |
| Código | `argmin` na grade | `argmin(dim=-1)` |
| Resultado | array desquantizado | tensor desquantizado, sem bits empacotados |

**Verificação executável de equivalência e casos extremos**

```python
rng = np.random.default_rng(19)
x_np = rng.standard_normal((3,2,11))
grid_np = np.array([-6,-4,-3,-2,-1.5,-1,-0.5,0,0.5,1,1.5,2,3,4,6.0])
np_q = numpy_grouped_fake_quant_explicit(x_np, grid=grid_np, group_size=4)
t_q = torch_grouped_fake_quant_explicit(torch.tensor(x_np), grid=torch.tensor(grid_np), group_size=4)
np.testing.assert_allclose(np_q, t_q.numpy())
zeros = torch.zeros(2,3,7, dtype=torch.float64)
zero_q = torch_grouped_fake_quant_explicit(zeros, grid=torch.tensor(grid_np), group_size=4)
torch.testing.assert_close(zero_q, zeros)
print("B19 explicit grouped fake quantization: PASS")
```

Arquivo executável completo: `m11_inference_bridges.py`

## 15. Combinar as alavancas sem multiplicar e eliminar os gargalos

Os conceitos se compõem de forma direta. A quantização reduz o volume do alvo; a especulação amortiza uma chamada ao alvo entre mais tokens emitidos. O modelo aritmético restrito do módulo pode, portanto, combiná-los.

Um modelo de 8B com 4,5 GB tem limite de 744,44 tokens/s considerando apenas os pesos, a 3,35 TB/s. Aplicando o multiplicador MTP ilustrativo da seção 7,

$$
\frac{3.35\cdot10^{12}}{4.5\cdot10^9}\cdot\frac{1.875}{1.05}\approx1329.37\\ \text{tokens/s}.
$$

Isso corresponde a 6,35 vezes a referência de bf16 contando apenas os pesos. Não é uma previsão de ponta a ponta. O cálculo omite tráfego KV, sobrecarga de quantização/desquantização, parâmetros adicionais do proponente, escalonamento e a possibilidade de o sistema ficar limitado pela computação.

![VIZ m11/09 — perfil combinado, não uma pilha de multiplicadores](assets/modern-llms/en/module-11/m11_09_stack.svg)
*Dois cenários diferem quanto a baratear também a geração preliminar junto com o alvo. Recalcule $c$ em relação ao novo passo do alvo antes de combinar estimativas.*

A quantização também pode alterar os logits do alvo, então é preciso medir novamente as estatísticas de aceitação depois de quantizar.

O custo relativo exige o mesmo cuidado. Se o alvo ficar $k$ vezes mais rápido, mas o tempo do rascunho permanecer constante, o custo normalizado do rascunho sobe de $c$ para $kc$. Para $k=16/4.5$, um $c=0.05$ original torna-se 0.17778. Mantendo a aceitação em 0.875, obtemos então cerca de 1185,14 tokens/s, em vez de 1329,37, no mesmo modelo simplificado. O valor mais alto pressupõe que o rascunho continue custando cinco por cento do novo passo do alvo. A amostragem especulativa exata ainda corresponde à distribuição do alvo implantado, que pode diferir da do modelo de alta precisão.

QLoRA pertence à mesma economia ampla de armazenamento em baixa precisão, mas resolve outro problema. Ele congela um modelo-base de quatro bits e treina adaptadores de baixo posto em precisão mais alta, reduzindo a memória de ajuste fino. Não é um kernel de inferência quantizada nem um amostrador especulativo.

Para uma visão conceitual mais profunda, o módulo 9 de **Teoria da Informação para ML** desenvolve o raciocínio de taxa-distorção, e o módulo 14 discute por que erro local de quantização não é uma medida completa de distorção no nível da tarefa. Essas referências são opcionais; este módulo contém todas as fórmulas necessárias às próprias conclusões.

## 16. Fluxo de implantação em mecanismos atuais

Defina o resultado antes de fazer benchmarks. **TTFT** é o tempo até o primeiro token; **ITL** é o intervalo entre tokens entregues subsequentemente. Vazão conta trabalho por unidade de tempo. **Vazão útil** conta o trabalho que atende a requisitos especificados de qualidade e latência, muitas vezes expressos como **objetivos de nível de serviço (SLOs)**. Um servidor pode produzir mais tokens no total e ainda entregar menos respostas aceitáveis dentro dos prazos.

Em 11 de outubro de 2026, o vLLM documenta várias famílias especulativas: modelos preliminares externos, EAGLE, MTP nativo, propostas por n-gramas e sufixos, além de variantes especializadas. Sua orientação apresenta a especulação principalmente como otimização da latência entre tokens para cargas limitadas pela memória e com QPS baixo ou médio.

Uma implantação confiável começa com uma referência controlada. Fixe a revisão do modelo, o tokenizador, as versões do mecanismo e dos kernels, o tipo de GPU, a configuração de amostragem, as distribuições de prompts e saídas e a concorrência. Meça qualidade, memória, TTFT, ITL, vazão e vazão útil.

Em seguida, introduza somente a quantização. Confirme que o ambiente de execução está usando o kernel pretendido, em vez de apenas armazenar um checkpoint comprimido. Repita os testes de qualidade e desempenho.

Para a comparação apenas da especulação, volte ao alvo original sem quantização e ative o método especulativo sem quantizar. Registre o custo do proponente, o comprimento médio aceito, a taxa de rejeição, o tempo de verificação e a sobrecarga de memória. Só depois dessas comparações separadas combine os dois métodos e faça novo perfil. Essa sequência revela qual técnica deslocou o gargalo e quais efeitos surgem especificamente da interação entre elas.

Para MTP nativo, verifique se os módulos proponentes estão incluídos no alvo ou distribuídos como artefato auxiliar compatível; o mecanismo precisa reconhecer aquela arquitetura. EAGLE e modos genéricos de modelo preliminar exigem artefatos compatíveis. Métodos de busca dependem de estrutura textual favorável, não de um checkpoint neural.

O critério de sucesso depende do produto. Chat interativo enfatiza TTFT, ITL e latência de cauda. Geração offline valoriza vazão útil agregada. Rollouts de RL se preocupam com amostras aceitas por hora de treinamento e com a interação com o escalonamento assíncrono dos workers.

## 17. Como ler um passaporte de execução quantizada/especulativa

Um resultado reproduzível deve ser expresso como um passaporte, não como um slogan.

**Alvo:** revisão exata do checkpoint, tokenizador, política de amostragem, limite de contexto, representação da atenção/KV e quaisquer módulos especulativos do próprio modelo.

**Quantização:** tensores quantizados, formato dos valores, geometria dos grupos, tipos das escalas locais e globais, método e dados de calibração, precisão de acumulação, camadas excluídas, versão do kernel e suporte do hardware.

**Proponente e verificador:** família e checkpoint do proponente, configuração MTP nativa se aplicável, comprimento da proposta ou forma da árvore, compatibilidade de tokenizadores, regra de aceitação, comprimento médio aceito por família de tarefas, tempo de proposta e tempo de verificação.

**Carga de trabalho:** distribuições de comprimentos de prompts e saídas, concorrência/QPS, política de lotes, temperatura/top-p, estrutura de repetição e SLO.

**Resultados:** TTFT, ITL, vazão por solicitação, vazão útil agregada, volume de memória, métricas de qualidade, percentis de cauda, data e versões completas de software e hardware.

Um tamanho de grupo 16 não identifica exclusivamente NVFP4. Um sufixo no nome de um arquivo não prova que o kernel correspondente foi executado. O artefato, a configuração e o caminho em tempo de execução precisam estar de acordo.

## 20. O que guardar e fontes

![VIZ m11/10 — o módulo em um diagrama](assets/modern-llms/en/module-11/m11_10_cheatsheet.svg)
*Equações de amostragem exata, economia dos ciclos, famílias de proponentes, contabilidade de poucos bits e lista de verificação para implantação em uma página.*

A amostragem especulativa exata usa uma proposta barata sem substituir a distribuição-alvo:

$$
a(t)=\min(1,p_t/q_t),\qquad r\propto(p-q)_+.
$$

Supondo a mesma probabilidade condicional de aceitação em cada posição alcançada,

$$
E=\sum_{k=0}^{\gamma}\alpha^k,
$$

mas o benefício em tempo decorrido depende do custo da proposta e da verificação. $S=E/(1+\gamma c)$ é um modelo didático e uma checagem inicial de plausibilidade, não um contrato de execução.

Quantização é uma decisão conjunta de formato, escala e kernel. FP4 não é automaticamente superior a INT4, W4A4 não é automaticamente seguro e o MSE dos pesos não é uma métrica completa de qualidade.

Ao combinar quantização e especulação, é preciso medir novamente aceitação e gargalos. Acelerações relatadas com hardware, concorrência e precisão diferentes não são fatores independentes.

**Referências principais:**

- Leviathan, Kalman e Matias — [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192).
- Cai et al. — [Medusa](https://arxiv.org/abs/2401.10774).
- Li et al. — [EAGLE](https://arxiv.org/abs/2401.15077) e [EAGLE-3](https://arxiv.org/abs/2503.01840).
- DeepSeek-AI — [relatório técnico do DeepSeek-V3](https://arxiv.org/abs/2412.19437).
- Frantar et al. — [GPTQ](https://arxiv.org/abs/2210.17323).
- Lin et al. — [AWQ](https://arxiv.org/abs/2306.00978).
- Dettmers et al. — [QLoRA](https://arxiv.org/abs/2305.14314).
- Egiazarian et al. — [MR-GPTQ](https://arxiv.org/abs/2509.23202).
- NVIDIA Transformer Engine — [formato e escalonamento NVFP4](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html).
- OCP — [Microscaling Formats (MX), versão 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf).
- vLLM — [decodificação especulativa](https://docs.vllm.ai/en/latest/features/speculative_decoding/) e [MTP](https://docs.vllm.ai/en/latest/features/speculative_decoding/mtp/).
- Cohere — [Command A+](https://cohere.com/blog/command-a-plus).

**Aprofundamento opcional:** taxa-distorção e quantização de modelos aparecem nos módulos 9 e 14 de **Teoria da Informação para ML**. O custo da geração de rollouts e a infraestrutura assíncrona de RL são desenvolvidos no módulo 12 de **RL para LLMs**.

O módulo 12 altera o próprio protocolo de geração: um modelo de difusão refina várias posições por passagem. Vamos compará-lo aos métodos autorregressivos e especulativos desenvolvidos aqui antes de voltar a SFT e aos dados de pós-treinamento no módulo 13.

---

*Panorama verificado em 11 de outubro de 2026. Afirmações sobre mecanismos, formatos e lançamentos foram verificadas em fontes primárias. Os cálculos de fluxo dos pesos e de velocidade do módulo são cenários explícitos; resultados externos são atribuídos às fontes e às configurações experimentais correspondentes.*
