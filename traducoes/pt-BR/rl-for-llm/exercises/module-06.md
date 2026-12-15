# Módulo 6 — Log-probabilidades, PPL e políticas de comportamento

## 1. Motivo de parada e semântica da tarefa

O contrato considera EOS escolhido pelo modelo término natural; atingir `max_new_tokens` é truncamento externo. Para resposta A, EOS é escolhido no 47º token novo; para B, geração para no token 64 sem EOS. Informe `stop_reason`, `terminated` e `truncated`.

**Resposta:** A: `eos`, `terminated=True`, `truncated=False`. B: limite de tokens, `terminated=False`, `truncated=True`. As flags refletem semântica da tarefa, não apenas fim da geração.

## 2. O prefixo é estado suficiente?

Compare texto autorregressivo sem chamadas externas com LLM que emite busca web e recebe resultado dependente do estado atual da rede. Em qual caso $s_t=(x,y_{<t})$ basta para MDP? O que acrescentar no segundo? Separe ações do modelo e observações do ambiente.

**Resposta:** Prefixo basta no processo autorregressivo puro, sob transição que só acrescenta token. No agente de busca, inclua estado relevante da ferramenta/rede, resultados e observações após chamadas; ação de chamada e resposta da ferramenta são eventos distintos.

## 3. Erro de um token

Logits têm forma `[B,L,V]`, `input_ids` `[B,L]`. Desenvolvedor calcula `log_softmax(logits).gather(-1,input_ids[...,None])` sem deslocar. Por que dimensões parecem plausíveis, mas resultado é semanticamente errado? Indique alinhamento correto.

**Resposta:** Mesmas dimensões escondem causalidade incorreta: logits na posição $t$ predizem token seguinte, não o token de entrada na posição $t$. Use logits `[:, :-1, :]` para alvos `input_ids[:, 1:]`.

## 4. O que PPL informa?

Modelo A tem PPL de resposta menor que B. Pode-se concluir (1) A responde corretamente mais; (2) A é mais útil; (3) A prevê melhor tokens selecionados sob mesmo tokenizador, template e máscara? Cite duas razões para protocolos diferentes não serem comparáveis.

**Resposta:** Não para (1) e (2); sim apenas no sentido restrito de (3). PPL depende de tokenizador, template, tokens contabilizados/máscara, conjunto de dados, truncamento e normalização por token.

## 5. “KL negativa”

Para um token, $\log\pi(a\mid s)-\log\pi_{ref}(a\mid s)<0$. Isso significa KL entre políticas negativa? Diferencie KL condicional exata e log-razão de uma amostra.

**Resposta:** Não. KL exata é esperança da log-razão sob $a\sim\pi$ e não negativa; uma observação pode ser negativa.

## 6. Condições de suporte para k3

Se $x\sim q$, $r(x)=p(x)/q(x)$ e $k_3=(r-1)-\log r$, separe: (1) quando $\log r$ é finito sob amostras q; (2) quando $\mathbb E_q[p/q]=1$. Por que identidade não viesada finita exige suportes compatíveis? Dê contraexemplos.

**Resposta.** Para log finito, $p(x)>0$ em q-quase todo ponto amostrado e densidades finitas. A esperança da razão é $\int_{q>0}p(x)dx$, igual a 1 apenas se p não tiver massa fora do suporte de q. Se p atribui massa onde q=0, o termo ausente impede normalização; se p=0 em ponto com q>0, log-ratio é $-\infty$.

## 7. Qual política gerou o token?

Engine aplica temperatura, bane tokens, top-p e amostra após logits base do Transformer. Treinador guarda log-probabilidade do softmax base não modificado. Que erro entra na razão PPO? Que metadados permitem reconstruir política de comportamento?

**Resposta:** Numerador/denominador deixam de comparar distribuições que realmente geraram a amostra; razão PPO fica enviesada. Registre versão da política, logits ou log-probs pós-transformação, temperatura, banimentos, top-k/p, penalidades, máscara e sementes/configuração de amostragem.

## 8. Contrato mínimo de rollout

Projete lote RLVR reprodutível. Avalie campos: texto, `response_ids`, `response_mask`, `old_logprobs`, `policy_version`, `sampling_config`, `reward_raw`, `terminated`, `truncated`, `stop_reason`, cor da interface. Explique selecionados e por que texto não substitui IDs.

**Resposta:** Guarde IDs/máscara para alinhamento de token e perda; log-probs antigos, versão e configuração para reconstruir política de comportamento e razão; recompensa bruta e flags/motivo de parada para auditar alvo e término. Texto é útil para inspeção, mas pode não reproduzir tokenização exata. Cor de interface não é necessária à função objetivo.

## 9. Log-probabilidade de sequência e PPL

Três tokens ativos têm probabilidades 0,5; 0,25; 0,8. Calcule log-probabilidade da sequência, NLL média e PPL. O que ocorre ao acrescentar token com probabilidade 1?

**Resposta:** Log sequência $\ln(0{,}1)\approx-2{,}302585$; NLL média $2{,}302585/3\approx0{,}767528$; PPL $e^{0{,}767528}\approx2{,}1544$. Token probabilidade 1 não altera soma, mas aumenta denominador e reduz NLL média/PPL.

## 10. Regra da cadeia KL em árvore de profundidade dois

Use $p_0=(0{,}6,0{,}4)$, $q_0=(0{,}5,0{,}5)$; condicionais após 0: $p=(0{,}7,0{,}3),q=(0{,}4,0{,}6)$; após 1: $p=(0{,}2,0{,}8),q=(0{,}5,0{,}5)$. Calcule KL do primeiro passo mais esperança das KL condicionais sob $p_0$ e confira igualdade com KL conjunta.

**Solução.** Use $D(p\|q)=\sum_i p_i\ln(p_i/q_i)$. O termo raiz é $D((0{,}6,0{,}4)\|(0{,}5,0{,}5))$; some 0,6 vezes KL após 0 e 0,4 vezes KL após 1. Isso coincide com KL das quatro probabilidades conjuntas pela fatoração $p(a_1,a_2)=p_0(a_1)p(a_2\mid a_1)$.

## 11. k1, k2 e k3

Para $r=p(x)/q(x)$, calcule k1, k2 e k3 para $r=2$ e $r=1/2$. Qual muda de sinal? Quais dois são não negativos?

**Resposta.** $k_1=\log r$, $k_2=\frac12(\log r)^2$, $k_3=(r-1)-\log r$. Para 2: $\ln2$, $(\ln2)^2/2$, $1-\ln2$. Para 1/2: $-\ln2$, $(\ln2)^2/2$, $\ln2-1/2$. k1 muda de sinal; k2 e k3 são não negativos.

## 12. Núcleo top-p

Distribuição ordenada $p=(0{,}50,0{,}30,0{,}15,0{,}05)$, limite top-p 0,80; mantenha token que atinge o limite. Quais tokens permanecem e qual distribuição renormalizada? O que muda com limite 0,81?

**Resposta:** Top-p 0,80 mantém os dois primeiros, massa 0,80, distribuição renormalizada $(0{,}625,0{,}375)$. Em 0,81, precisa incluir terceiro, massa 0,95, resultando aproximadamente $(0{,}526316,0{,}315789,0{,}157895)$.

## 13. Correção por truncamento

Top-p mantém conjunto com massa base $Z_S=0{,}85$; token escolhido tem probabilidade base 0,25. Calcule probabilidade/log-probabilidade pós-renormalização, aumento de log-probabilidade e fator de erro numa razão de sequência em quatro posições caso se use log-probabilidade base.

**Resposta:** Probabilidade pós-truncamento $0{,}25/0{,}85\approx0{,}294118$; log é $\ln0{,}25-\ln0{,}85$. Aumento $-\ln0{,}85\approx0{,}162519$. Se as quatro posições tiverem essa mesma massa truncada, a razão calculada com denominador base fica $0{,}85^{-4}\approx1{,}914$ vezes a razão correta; equivalentemente, razão correta/errada é $0{,}85^4\approx0{,}522$.

## 14. Violação de suporte

Política comportamento $\mu=(0{,}7,0{,}3,0)$, alvo $\pi=(0{,}6,0{,}2,0{,}2)$. Pode-se estimar $\mathbb E_{a\sim\pi}[f(a)]$ por razões $\pi/\mu$ nos dados de $\mu$? Qual ação causa problema e o que pode mudar?

**Resposta:** Não sem hipótese/modelo adicional: ação 3 tem probabilidade-alvo positiva e comportamento zero, então não há razão finita nem observações. Colete comportamento com suporte maior ou restrinja alvo ao suporte coberto.

## 15. `log_softmax` estável — programação

Implemente `stable_log_softmax(logits, axis=-1)` estável para logits de ordem $10^3$, preserve forma e normalize em float64 com erro $10^{-12}$; rejeite NaN/infinito.

## 16. Deslocamento causal e máscara de resposta — programação

Receba logits `[B,L,V]`, IDs `[B,L]` e máscara de tokens resposta. Retorne log-probs dos alvos `input_ids[:,1:]` e máscara deslocada `response_token_mask[:,1:]`; alinhamento deve usar logits `[:, :-1]`.

## 17. Métricas de sequência — programação

Com log-probs selecionadas e máscara, calcule para cada resposta contagem ativa, soma log-prob, NLL média e PPL. Máscara vazia deve gerar `ValueError`; use tipo de retorno explícito conforme enunciado.

## 18. KL exata e estimadores k1–k3 — programação

Implemente KL exata de logits $p,q$ ao longo do último eixo e valores amostrais k1–k3 de `log_q`,`log_p`; respeite orientação e suporte especificados no exercício.

## 19. Temperatura, top-k e top-p — programação

Implemente transformações independentes de distribuição. Temperatura positiva; top-k e top-p renormalizam suporte retido; use ordenação estável para que menor ID vença empate.

## 20. Valide lote de rollouts — programação

Valide `response_ids`, `response_mask`, `old_logprobs`, `ref_logprobs`, recompensas por sequência e flags/motivos de término. Verifique formas alinhadas por token e sequência, máscara de resposta não vazia e contígua, log-probs ativas finitas, NaN em padding, recompensas finitas e `stop_reason` não vazio em cada resposta.
