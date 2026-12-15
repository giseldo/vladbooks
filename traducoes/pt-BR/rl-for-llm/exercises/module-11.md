# Módulo 11 — Ambientes, crédito e trajetórias de agentes

## 1. Quatro camadas de informação

Agente opera loja online: banco contém status real do pedido; API retorna só dois eventos recentes; contexto contém diálogo; agente mantém tabela compacta de fatos. Associe a estado do ambiente, observação, histórico e memória externa. Explique por que histórico de diálogo não é necessariamente crença Bayesiana nem estado markoviano suficiente.

**Resposta:** Status real no banco = estado do ambiente; dois eventos recentes = observação; diálogo = histórico; tabela de fatos = memória externa. Histórico pode omitir estado relevante e não representa automaticamente distribuição posterior sobre estados ocultos.

## 2. Duas escalas de ação

Modelo gera chamada `run_tests` token por token; ambiente executa testes por 40 s e devolve relatório. Identifique microação, macroação, razão para semi-MDP e quantidade que deve representar diferença entre chamada de 0,1 s e 40 s quando latência importa.

**Resposta:** Microação é próximo token; macroação é chamada completa à ferramenta. Duração variável e recompensas/eventos durante ação podem exigir semi-MDP. Registre duração/tempo decorrido e desconte por tempo-base, não apenas por quantidade de chamadas.

## 3. Proveniência de tokens

Transcrição contém segmentos `system`, `user`, `assistant(tool_call)`, `tool`, `assistant(final)`. Quais normalmente entram na perda da política e por quê? O que muda se JSON da ferramenta foi produzido por controlador determinístico?

**Resposta:** Tokens assistant escolhidos pela política — chamada e resposta final — entram normalmente; mensagens system/user/tool são contexto/observação. Se controlador determinístico produz JSON, esse trecho não é ação amostrada da política e não deve receber log-prob/perda de política como se fosse.

## 4. Quatro causas de parada

Classifique como sucesso, falha de tarefa, truncamento ou erro de infraestrutura: tarefa completa e estado verificado; regras permitem até 10 chamadas e agente faz 11ª; coletor externo para em 60 s embora tarefa pudesse continuar; container falha ao iniciar por imagem quebrada.

**Resposta:** Sucesso; falha da tarefa; truncamento; erro de infraestrutura, respectivamente.

## 5. Uma recompensa para trajetória inteira

É correta a afirmação “aplicar um coeficiente de vantagem de resultado a todas ações torna estimador de gradiente necessariamente enviesado”? Dê resposta precisa e dois problemas reais em horizonte longo.

**Resposta:** Não. $R(\tau)\sum_t\nabla\log\pi(a_t\mid h_t)$ pode ser estimador não enviesado do gradiente de recompensa de trajetória. Porém tem variância alta e atribuição de crédito pobre; custo/estabilidade pioram com horizonte longo.

## 6. Shaping seguro

Agente recebe +0,1 por cada `inspect` e +1 por completar tarefa; repete `inspect`. (1) Nomeie falha; (2) escreva termo potencial; (3) cite três hipóteses/qualificações para política ótima permanecer invariante.

**Resposta:** Reward farming/exploração de proxy. Shaping potencial é $F(s,a,s')=\gamma\Phi(s')-\Phi(s)$. Invariância exige aplicar termo corretamente em todas transições, tratar terminais/absorção e manter desconto e potencial limitados/condições de contorno compatíveis.

## 7. Grupo degenerado

Com recompensa binária, política resolve tarefa com probabilidade $p=0{,}005$. Por que aumentar taxa de aprendizado não corrige falta de sinal relativo em $G=8$ rollouts? Cite quatro alavancas mais diretas.

**Resposta:** Quase todos grupos têm só falhas; centralização produz vantagens zero. Aumentar taxa escala gradiente ausente/ruidoso. Ajuste prompts/dificuldade, aumente grupo, reamostre grupos degenerados, use curriculum/verificador mais informativo ou retorno shaping validado.

## 8. Métodos com nomes similares

Compare Agentic Reinforced Policy Optimization, Agentic Replay Policy Optimization, DSPO e Agentic-DPO: dados online/offline, unidade de sinal e risco central. Por que tabela deve expandir ARPO?

**Resposta.** Os nomes não definem protocolo único. Métodos “reinforced” podem usar trajetórias online e recompensa/retorno; “replay” reutiliza dados e enfrenta defasagem/distribuição; DSPO/DPO são objetivos de preferência, frequentemente offline e em pares/segmentos. Tabela deve declarar nome expandido, artigo/implementação, dados e sinal para evitar colisão da sigla ARPO.

## 9. Máscara e diluição

Trajetória tem assistant 18 tokens, tool 160, assistant 12, tool 70, assistant 9. Só assistant treina. Calcule total, ativos, fração mascarada e fator de escala se perda divide pelo total em vez dos ativos.

**Resposta:** Total 269, tokens política 39; fração mascarada $1-39/269\approx0{,}8550$. Média sobre total em vez de ativos reduz escala por $39/269$; inversamente média ativa é $269/39\approx6{,}897$ vezes maior.

## 10. Probabilidade de grupo informativo

Para recompensa binária, calcule $P_{info}=1-p^G-(1-p)^G$ e $1/P_{info}$ para (1) $p=0{,}01,G=8$; (2) $p=0{,}05,G=4$; (3) $p=0{,}05,G=16$. Compare dois últimos sob mesmo custo de rollout.

**Resposta.** Use fórmula dada: chance de ao menos um sucesso e uma falha; o inverso é número esperado de grupos amostrados por grupo informativo. Grupo maior tende a aumentar probabilidade informativa, mas custa mais amostras; compare por orçamento total, não só por grupo.

## 11. Resíduos TD e telescopagem

Para $r=(0,0,1)$, $V=(0{,}20,0{,}35,0{,}60,0)$, $\gamma=0{,}9$: calcule deltas, soma $\sum_{t=0}^2\gamma^t\delta_t$ e $G_0-V_0+\gamma^3V_3$; confirme igualdade. Por que menor delta não identifica necessariamente pior ação?

**Resposta:** $\delta=(0{,}115,0{,}190,0{,}400)$. Soma descontada $0{,}115+0{,}9(0{,}19)+0{,}81(0{,}4)=0{,}611$. Retorno $G_0=1{,}62$, então $1{,}62-0{,}20+0=1{,}42$ — **confira:** com recompensas $(0,0,1)$ e três passos, $G_0=0{,}81$, não 1,62. Logo lado direito correto $0{,}81-0{,}20=-0{,}?=-0{,}20+0{,}81=0{,}61$, coincidente. Delta é erro de previsão local, não contrafactual causal de ação.

## 12. Shaping por potencial numericamente

Para $\gamma=0{,}9$, recompensas $(0,0,1)$ e potenciais $(0,0{,}3,0{,}6,0)$, calcule $F_t=\gamma\Phi_{t+1}-\Phi_t$, recompensas moldadas e compare retornos descontados. O que muda se $\Phi(s_0)=0{,}2$?

**Resposta:** $F=(0{,}27,0{,}24,-0{,}60)$ e $r'=(0{,}27,0{,}24,0{,}40)$. Retorno moldado difere do original pelo termo telescópico $-\Phi(s_0)+\gamma^T\Phi(s_T)$; com terminal potencial zero, diferença é $-\Phi(s_0)$. Mudar potencial inicial para 0,2 altera retorno moldado por −0,2, constante para trajetórias com mesmo estado inicial.

## 13. Reduções de perda diferentes

Duas trajetórias: primeira tem dois termos $(0{,}2,0{,}2)$; segunda oito termos de 0,1. Calcule média por token e média por trajetória após média interna; qual dá mais peso à trajetória longa? Por que não há resposta “correta” sem contrato?

**Resposta:** Soma 1,2; média por token $1{,}2/10=0{,}12$. Médias por trajetória 0,2 e 0,1, média entre trajetórias 0,15. Média por token pondera mais tokens/trajectória longa; média de trajetórias pondera cada episódio igualmente. Objetivos correspondem a estimandos distintos.

## 14. Desconto semi-Markov

Agente faz macroação de duração $\tau_0=2$ com recompensa 0; depois $\tau_1=3$ e recebe recompensa terminal 1 no tempo 5. Desconto por unidade-base $\gamma=0{,}9$. Calcule retorno e multiplicador terminal.

**Resposta:** Recompensa ocorre após cinco unidades; multiplicador $\gamma^5=0{,}59049$ e retorno inicial é 0,59049.

## 15. Máscara de política por papel — programação

Implemente `build_policy_mask(roles,lengths)`, marcando 1 apenas segmentos assistant; listas alinhadas, comprimentos inteiros não negativos, papéis permitidos system/user/assistant/tool; papel desconhecido dá `ValueError`; saída soma comprimentos.

## 16. Resíduos TD — programação

Implemente `td_residuals(rewards,values,gamma)` com $T$ recompensas, $T+1$ valores, validação de dimensões/valores finitos e $0\le\gamma\le1$; para exercício 11 retorna `[0.115,0.19,0.4]`.

## 17. Informatividade de grupo — programação

Implemente probabilidade $1-p^G-(1-p)^G$ estável para p pequeno; valide $p\in[0,1]$ e tamanho inteiro positivo.

## 18. Shaping potencial — programação

Implemente $r_t+\gamma\Phi_{t+1}-\Phi_t$, com um potencial a mais que recompensas e validação de formas e números finitos.

## 19. Validação de registro completo — programação

Implemente `validate_rollout_record(record)` validando campos de tarefa/ambiente/versão, tokens e máscara, log-probs, versões de política, turnos, ações/observações/recompensas, stop reason e flags `terminated`, `truncated`, `infra_error`. Retorne lista de erros; vazia significa registro válido.

## 20. Miniambiente chave-e-porta — programação

Implemente executor determinístico com ações `inspect`, `pickup_red/blue`, `open_red/blue`, `finish`. Só se pega chave após inspeção; chave correta abre porta; aplique limite de passos e retorne relatório de episódio com término/recompensa.
