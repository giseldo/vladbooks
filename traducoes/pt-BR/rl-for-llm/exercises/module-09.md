# Módulo 9 — RL com recompensas verificáveis e GRPO

## 1. RLVR ou não?

Classifique RLVR, não RLVR ou informação insuficiente: (1) modelo produz 16 programas, testes escolhem melhor e pesos não mudam; (2) resultados de teste entram em atualização de gradiente de política; (3) política treinada com DPO em pares fixos de soluções matemáticas; (4) juiz LLM pontua resposta sem verificador independente.

**Resposta:** (1) não é etapa de treino RLVR; é Best-of-N com verificação. (2) RLVR se testes fornecem recompensa verificável à atualização. (3) DPO offline de preferência, não necessariamente RLVR. (4) informação insuficiente; julgamento LLM não é recompensa verificável por si só.

## 2. Três políticas

Respostas foram coletadas por checkpoint `step_1200`; otimização chegou a `step_1203`; KL é medida contra modelo SFT original. Identifique políticas antiga, atual e referência. Qual entra no denominador da razão de importância?

**Resposta:** Antiga/behavior: step_1200; atual: step_1203; referência: SFT original. Denominador usa política real que gerou rollout, step_1200.

## 3. Dois tipos de erro de verificador

Dê falso positivo e falso negativo para tarefa numérica e programação. Explique como otimização repetida pode amplificar cada um.

**Resposta:** Numérica: aceitar resposta incorreta porque parser encontra substring gold (FP); rejeitar fração equivalente `1/2` por esperar decimal (FN). Programação: teste insuficiente aceita programa com bug (FP); harness incorreto rejeita solução certa (FN). Otimização concentra respostas em exploits FP e afasta soluções legítimas marcadas FN.

## 4. “Sem crítico”

Avalie: “GRPO não tem crítico, logo não tem baseline e faz atribuição de crédito não enviesada por token.”

**Resposta.** GRPO pode remover crítico de valor aprendido, mas ainda usa baseline, normalmente média do grupo. Uma vantagem de resposta inteira aplicada a todos tokens não identifica contribuição causal token-level.

## 5. Custo de amostragem dinâmica

Por que remover grupos com recompensas todas iguais pode aumentar sinal útil por atualização, custo de geração e mudar distribuição de prompts? Cite duas métricas de auditoria.

**Resposta:** Filtragem aumenta fração de gradientes não nulos, requer gerar mais exemplos até achar grupo informativo e favorece prompts de dificuldade intermediária. Registre taxa de rejeição/reamostragem, tokens e chamadas por grupo, distribuição de dificuldade e cobertura de prompts.

## 6. Associe variantes

Associe Dr. GRPO, DAPO, GSPO e GRPO original: (A) razão geométrica por sequência e clipping ao nível da resposta; (B) escala pelo desvio padrão do grupo e média por token/resposta; (C) remove escala por desvio e normalização específica pelo comprimento; (D) Clip-Higher, amostragem dinâmica e recompensas compartilhadas.

**Resposta:** Dr. GRPO→C; DAPO→D; GSPO→A; GRPO original→B. Implementações podem combinar componentes, então descreva a configuração efetiva.

## 7. Entropia e diversidade

Explique por que entropia média por token, quantidade de strings distintas, estratégias distintas e pass@k não são intercambiáveis. Dê caso de métrica alta e outra baixa.

**Resposta:** Entropia mede incerteza local de vocabulário; strings podem diferir só em pontuação; estratégias exigem agrupamento semântico; pass@k mede chance de ao menos uma solução correta. Pode haver muitas strings/alta entropia e uma única estratégia, ou baixa diversidade de strings com alta taxa pass@k.

## 8. Truncamento

Resposta atinge limite sem EOS. Compare: (1) recompensa incorreta; (2) mascarar da perda; (3) penalidade suave de comprimento; (4) aumentar limite. Dê benefício e risco de cada.

**Resposta:** Marcar incorreta cria pressão para terminar, mas pune raciocínio correto incompleto; mascarar remove ruído, mas pode favorecer não terminar; penalidade suave controla custo, mas pode cortar respostas úteis; limite maior reduz truncamento, mas aumenta custo, latência e pode incentivar prolixidade.

## 9. Probabilidade de grupo informativo

Para recompensa binária, $p=0{,}1$, $G=8$, calcule $P_{info}=1-p^G-(1-p)^G$. Quantos prompts esperar para 32 grupos informativos? Cite hipótese otimista.

**Resposta:** $P_{info}=1-0{,}1^8-0{,}9^8\approx0{,}56953278$; expectativa $32/P_{info}\approx56{,}19$ prompts. Supõe tentativas independentes e $p$ estacionário por prompt; correlação/heterogeneidade pode piorar.

## 10. Um sucesso em grupo

Grupo $G=8$ tem um reward 1 e sete 0. Calcule vantagens normalizadas por desvio padrão populacional e verifique soma zero.

**Resposta:** Média $1/8$, desvio $\sqrt7/8$. Sucesso recebe $\sqrt7\approx2{,}6458$; cada falha $-1/\sqrt7\approx-0{,}3780$; soma zero.

## 11. Peso de token e comprimento

Duas respostas têm recompensas `[1,0]` e comprimentos `[50,500]`. GRPO original usa escala pelo desvio do grupo e coeficiente $\hat A_i/(G|o_i|)$. Calcule vantagens, pesos por token, contribuição total por resposta antes de razões de importância e razão de magnitudes por token.

**Resposta:** Vantagens $(1,-1)$. Coeficientes por token $1/(2\cdot50)=0{,}01$ e $-1/(2\cdot500)=-0{,}001$. Contribuições totais são 0,5 e −0,5; razão de magnitudes por token é 10.

## 12. Penalidade suave DAPO para comprimento excessivo

Com $L_{max}=1000$, $L_{cache}=200$, calcule $R_{length}$ para comprimentos 750, 900, 1000, 1200. Por que 900 não recebe penalidade binária?

**Resposta:** Limite sem penalidade é 800; valores são 0, −0,5, −1, −1. Comprimento 900 está na região linear entre 800 e 1000.

## 13. Razão sequencial GSPO

Razões por token $(1{,}01,0{,}99,1{,}02,1)$. Calcule $s=\exp(\frac14\sum_t\log\rho_t)$, compare média aritmética e explique média geométrica.

**Resposta:** $s=(1{,}01\cdot0{,}99\cdot1{,}02\cdot1)^{1/4}\approx1{,}0049$; média aritmética 1,005. Geométrica decorre do produto de probabilidades da sequência e da média dos log-ratios.

## 14. Modelo independente de pass@k

Para sucesso por tentativa $p=0{,}2$, calcule pelo menos um sucesso para $k=1,4,16$ via $1-(1-p)^k$. Por que verificar grupo antes de usar hipótese independente?

**Resposta:** 0,2; 0,5904; aproximadamente 0,9719. Amostras de LLM podem ser correlacionadas e dependentes do prompt; pass@k estimado de conjunto finito é objeto distinto.

## 15. Verificador numérico — programação

Implemente `verify_numeric_answer(response,gold,rtol=1e-6,atol=1e-9)`: último `\boxed{...}` tem precedência; senão use último número/fração; aceite separador de milhares, decimais, notação científica e frações; denominador zero deve ser rejeitado conforme contrato.

## 16. Vantagens relativas ao grupo — programação

Implemente `group_relative_advantages(rewards,scale=True,eps=1e-8)` com desvio populacional; `scale=False` centraliza apenas; grupo degenerado retorna zeros com escala; rejeite NaN/infinito.

## 17. Clipping assimétrico — programação

Implemente termos surrogate token-level e máscara de ramo clipping ativo para limites inferior/superior parametrizáveis; confira regiões de sinal positivo/negativo.

## 18. Três normalizadores — programação

Para um lote de recompensas e comprimentos, retorne coeficientes por token e contribuições totais para GRPO original, Dr. GRPO com comprimento fixo $L$ e DAPO com denominador total de tokens ativos. Teste `rewards=[1,0]`, `lengths=[10,1000]`, `L=1000`; explique que redução iguala totais e qual torna contribuição proporcional ao comprimento.

## 19. Razão sequencial GSPO e clipping — programação

Implemente `sequence_importance_ratio(new_logp,old_logp,mask)` como exponencial da média dos log-ratios ativos e `gspo_surrogate_term` com clipping assimétrico de resposta.

## 20. Registro mínimo de rollout — programação

Defina registro por resposta com `prompt_id`, `group_id`, IDs, máscara de ação, log-probs antigas, componentes de recompensa, motivo de parada e versão do gerador. Valide comprimentos alinhados, números finitos, ao menos uma ação ativa e motivo permitido; teste registro válido e erros de máscara/tamanho.
