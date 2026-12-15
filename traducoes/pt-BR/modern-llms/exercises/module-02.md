# Módulo 2 — Exercícios

## E1. Contabilização de UTF-8

Antes das mesclagens, quantos tokens de nível byte representam `Привет, мир!`, `Hello, world!` e `наивный 🚀`? Explique cada byte.

**Solução.** Antes das mesclagens BPE, cada byte UTF-8 é um token-base. `Привет, мир!` tem nove letras cirílicas (seis em `Привет` e três em `мир`), cada uma ocupando dois bytes; vírgula, espaço e exclamação ocupam um byte cada: **21 bytes**. `Hello, world!` contém 13 caracteres ASCII, portanto **13 bytes**. Em `наивный 🚀`, as sete letras cirílicas ocupam 14 bytes, o espaço 1 e o emoji 4: **19 bytes**. Pode-se conferir sem tokenizador com `len(text.encode("utf-8"))`.

## E2. Codificação por ordem de mesclagem

Implemente um codificador que mescle repetidamente o par disponível de menor rank.

**Solução.** O regex primeiro divide o texto em blocos de pré-tokenização, que devem ser codificados de forma independente. Em cada bloco, enumere pares adjacentes, escolha o par presente de menor rank numérico e mescle todas as ocorrências válidas. Pare quando nenhum par presente estiver em `merges`. A frequência do corpus não é recalculada na inferência: o treinamento já incorporou seu efeito nos ranks aprendidos.

```python
def encode_by_rank(text, merges):
    chunks = re.findall(PAT, text)
    output = []
    for chunk in chunks:
        ids = list(chunk.encode("utf-8"))
        while len(ids) > 1:
            pairs = set(zip(ids[:-1], ids[1:]))
            best = min(pairs, key=lambda p: merges.get(p, float("inf")))
            if best not in merges:
                break
            ids = merge([ids], best, merges[best])[0]
        output.extend(ids)
    return output
```

## E3. Protocolo reprodutível de fertilidade

Fixe o corpus, a regra de segmentação de palavras, a revisão do tokenizador e o método de agregação. Informe o total de tokens dividido pelo total de palavras, além de bytes/token. Explique por que calcular a média da fertilidade por frase dá peso desproporcional às frases curtas.

**Solução.** Congele a versão exata e os estratos do corpus, normalização e regra de palavras, nome e revisão do tokenizador e a inclusão ou não de tokens especiais. Para cada linha, registre bytes UTF-8 $b_i$, palavras $w_i$ e IDs de tokens $t_i$ (normalmente sem BOS/EOS) e calcule

$$\text{fertilidade}=\frac{\sum_i t_i}{\sum_i w_i},\qquad \text{bytes/token}=\frac{\sum_i b_i}{\sum_i t_i}.$$

Essa média pondera cada palavra igualmente. A alternativa $\frac1N\sum_i t_i/w_i$ pondera todas as linhas igualmente, de modo que uma linha de uma palavra pesa tanto quanto uma frase longa; linhas sem palavras também exigem uma política explícita. Publique as somas de palavras, tokens e bytes e a quantidade de linhas excluídas para permitir reprodução.

## E4. [Projeto] Mapa multilíngue

Use FLORES-200 com tokenizadores publicados para `o200k_base`, Llama 4, Qwen3, Gemma 3, DeepSeek V4 e Kimi K3. Registre as revisões exatas e deixe as medições determinarem a classificação, em vez de prever antecipadamente um vencedor.

**Orientação.** Uma demonstração de projeto acompanha o módulo 2, seção “O que o denominador conta?”. Ela mostra um exemplo reproduzível compacto em entradas pequenas, não uma conclusão do projeto completo. Documente versões, idiomas, textos, normalização e denominador antes de comparar.

## E5. [Projeto] Auditoria do Harmony

Na célula opcional de rede do notebook principal, carregue `o200k_harmony`, conte nomes e IDs únicos, identifique o alias em 200018 e classifique grafias de protocolo e reservadas.

**Orientação.** A demonstração de projeto do módulo 2, seção “Por que pode haver mais nomes que IDs?”, apresenta um exemplo pequeno e reproduzível, mas não conclui a auditoria completa. Registre as grafias e IDs observados e diferencie aliases de tokens distintos.

## E6. Consulta e um passo de aprendizado

Usando $E$ da Seção 11, calcule `E[[0,2,0]]`, `E[0] @ E.T` e o payload BF16 dos pesos empatados para $V=16384,d=512$. Depois minimize $L=\frac12\sum_t\|E_{i_t}-Y_t\|^2$ com alvos zero $Y$ e IDs `[0,2,0]`: que gradiente cada linha recebe?

**Solução.** A consulta retorna `[[1,0],[0,1],[1,0]]`. Os logits são `[1,2,0]`, então o ID 1 é o vencedor. Há $16384\cdot512=8388608$ parâmetros, ocupando $16777216$ bytes BF16, ou 16 MiB. O ID 0 repetido acumula duas contribuições; o gradiente é `[[2,0],[0,0],[0,1]]`. Um passo de 0,1 produz `[[0.8,0],[2,0],[0,0.9]]`, reduzindo $L$ de 1,5 para 1,045. O notebook confere o gradiente por diferenças finitas; trata-se de uma consulta de embeddings, não de treinamento semântico do modelo.
