# Módulo 8 — RLHF, DPO e objetivos com restrições

## 1. Quatro papéis e implementação física

Um relatório afirma que RLHF sempre exige quatro cópias completas de LLM na memória. Separe papéis lógicos de cópias físicas; diga o que cada papel calcula e se atualiza; cite quatro implementações econômicas de memória; explique custos que permanecem.

**Resposta.** Política atual gera respostas e atualiza; referência congelada ancora KL; RM pontua respostas e em geral fica congelado durante atualização PPO; crítico estima valor e atualiza. Papéis podem compartilhar pesos/base, quantizar referências/RM, offload à CPU, usar adapters/LoRA ou executar fases em sequência. Ainda há custos de geração, armazenamento de ativações, estados do otimizador, comunicação e avaliação.

## 2. Restrição KL e penalidade KL

Compare maximizar recompensa com $D_{KL}\le\delta$ e maximizar recompensa penalizada por $\beta$. Por que são relacionadas, mas $\beta$ não predetermina KL realizada em treinamento neural? O que regularização KL garante e o que não garante sobre correção da recompensa/capacidades retidas?

**Resposta.** Penalidade é forma Lagrangiana da restrição; em otimização convexa ideal, multiplicador dual corresponde a restrição ativa. Em treino não convexo e finito, um $\beta$ fixo não fixa KL realizada. KL limita afastamento relativo à referência segundo a métrica definida; não valida RM, recompensa verdadeira ou preservação de capacidades.

## 3. Razão amostral e KL exata

Um token amostrado tem log-ratio −0,7 e engenheiro o chama de KL negativa. Corrija. Diferencie log-ratio amostral, esperança sob política atual, KL categórica exata e soma de sequência. Explique por que máscaras e política real de decodificação fazem parte do contrato.

**Resposta.** −0,7 é um log-ratio observado e pode ser negativo. Sua esperança sob $\pi$ é KL direta, não negativa. KL categórica soma todas as ações; soma de sequência requer regra da cadeia e máscara/estado correspondentes. Truncamento do sampler muda a política e portanto probabilidades usadas.

## 4. Hipóteses por trás de DPO

Liste hipóteses que ligam ótimo regularizado por KL, recompensa implícita e perda DPO: pares do mesmo prompt, Bradley–Terry, referência fixa, suporte, qualidade dos pares e distinção entre otimizar perda e provar preferências corretas.

**Resposta.** Derivação supõe pares sob mesmo prompt, verossimilhança Bradley–Terry, solução exata de objetivo recompensa-KL, referência fixa e suportes compatíveis. Pares precisam refletir critério-alvo. Minimizar perda ajusta rótulos observados; não comprova que rótulos sejam corretos.

## 5. DPO e RL offline clássico

Compare por unidade de dado, transições, Q explícito, bootstrap Bellman, referência e risco de cobertura fraca. Enuncie relação mais precisa.

**Resposta.** DPO usa pares prompt–resposta, sem Q explícito, alvo Bellman ou bootstrap; a referência ancora razão/logits. RL offline clássico costuma usar transições e estima/otimiza valores, com riscos de extrapolação por falta de cobertura. DPO é otimização offline de preferências sob hipóteses de modelo, não simplesmente o mesmo algoritmo offline de Bellman.

## 6. Crescimento de margem sem aumento da probabilidade escolhida

Margem DPO crescente implica probabilidade crescente da resposta escolhida? Explique com terceira resposta sem rótulo e cite quatro diagnósticos que devem acompanhar a perda.

**Resposta:** Não. Probabilidades das duas respostas podem ambas cair, se a rejeitada cair mais e terceira resposta absorver massa. Monitore probabilidade/log-prob da escolhida, margem, entropia, KL de referência, taxa de pares corretos, comprimentos e métricas retidas.

## 7. Auditoria de dados, comprimento e templates

Respostas escolhidas são mais longas, truncamento difere conforme rótulo e log-probs de referência foram guardadas antes de mudar template de chat. Liste falhas, metadados necessários e por que dividir por comprimento não é reparo universal.

**Resposta:** Há atalho de comprimento, truncamento assimétrico e log-probs de referência obsoletas. Preserve texto bruto, IDs/tokenizador, template/versão, máscara, limites de truncamento, política/sampler e log-probs. Normalização por comprimento muda função objetivo e pode remover sinal legítimo ou manter confusão; deve ser decisão avaliada, não correção universal.

## 8. Escolha método pelo contrato de dados

Escolha DPO, IPO, SimPO, KTO, ORPO, PPO/RLOO ou RLVR para: pares de alta qualidade com referência; rótulos desejável/indesejável sem pares; execução de uma etapa sem referência; margens excessivas após qualidade estabilizar; recompensa verificável com amostras atuais; comprimentos muito diferentes e normalização explícita. Cite hipótese-chave.

**Resposta:** DPO para pares bons e referência; KTO para feedback binário não pareado; ORPO para objetivo de etapa única combinando SFT e pares; IPO pode conter crescimento de margem via alvo finito; PPO/RLOO para rollouts e atualização de política; RLVR quando recompensa é verificável. SimPO é referência-free com score normalizado por comprimento. A escolha depende de dado, sampler, distribuição e objetivo, não apenas nome do método.

## 9. Escalar ou impor restrição explícita

Equipe usa $R-\alpha C$ e diz que escolher $\alpha$ elimina necessidade de restrição de segurança separada. Compare escalarização fixa com maximizar $\mathbb E[R]$ sujeito a $\mathbb E[C]\le d$. Explique variável dual $\lambda$ e por que atualizar difere de fixar $\alpha$; por que restrições devem ser monitoradas por contexto.

**Resposta.** Escalarização fixa escolhe um preço de risco; não garante limite operacional se escala/taxa mudar. Multiplicador dual pode adaptar com violações custo-limite, mas requer convergência e medição. Uma média global pode ocultar violações em subgrupos ou casos críticos, por isso restrições relevantes devem ser medidas por categoria.

## 10. Ótimo exato regularizado por KL

Para $\pi_{ref}=(0{,}5,0{,}3,0{,}2)$, $r=(0,1,-0{,}5)$ e $\beta=1$, calcule pesos não normalizados, $\pi^*$, recompensa esperada, KL e valor regularizado. Compare com referência.

**Solução.** Pesos $(0{,}500000,0{,}815485,0{,}121306)$; política $\pi^*\approx(0{,}347998,0{,}567574,0{,}084429)$. Recompensa esperada é aproximadamente 0,52536; KL pode ser calculada $\sum_i\pi_i^*\ln(\pi_i^*/\pi_{ref,i})$; valor objetivo $E[r]-KL=\ln Z$. Compare com $E_{ref}[r]=0{,}2$ e KL zero.

## 11. Deslocamento de recompensa e suporte de referência

Prove que deslocar todas as recompensas por constante mantém $\pi^*(y)\propto\pi_{ref}(y)e^{r(y)/\beta}$ e suporte nulo da referência continua nulo para recompensa finita. Interprete.

**Resposta:** Deslocamento multiplica todos pesos por $e^{c/\beta}$, cancelado na normalização. Se $\pi_{ref}(y)=0$, peso não normalizado continua zero. A política depende de diferenças de recompensa e não pode sair do suporte da referência.

## 12. Da recompensa implícita a DPO

Substitua $r(x,y)=\beta\log(\pi^*/\pi_{ref})+\beta\log Z(x)$ em Bradley–Terry; mostre cancelamento de $\log Z(x)$ e derive logit DPO e perda $-\log\sigma(z)$.

**Resposta:** Diferença de recompensa para mesmo prompt cancela os termos $\beta\log Z(x)$; logit é $z=\beta[\log\frac{\pi(y_w|x)}{\pi_{ref}(y_w|x)}-\log\frac{\pi(y_l|x)}{\pi_{ref}(y_l|x)}]$, e NLL é $-\log\sigma(z)$.

## 13. Perda e peso de gradiente DPO

Log-probs política escolhida/rejeitada −2,0/−3,0; referência −2,2/−2,4; $\beta=0{,}5$. Calcule log-ratios, margem, logit, perda e $\beta\sigma(-z)$. O que ocorre com margem positiva grande?

**Resposta:** Log-ratios 0,2 e −0,6; margem 0,8; $z=0,4$; perda $-\ln\sigma(0,4)=0{,}513015$; peso $0{,}5\sigma(-0,4)\approx0{,}200656$. Margem positiva grande reduz gradiente por saturação.

## 14. Alvos finitos em cDPO e IPO

Calcule cDPO para $z=2,\varepsilon=0{,}1$. Para IPO com $\tau=0{,}25$, encontre alvo e perdas em margens 1,2,4. Explique ótimo finito.

**Resposta:** cDPO $=0{,}9\,\operatorname{softplus}(-2)+0{,}1\,\operatorname{softplus}(2)\approx0{,}326928$. Alvo IPO $1/(2\tau)=2$; perdas quadráticas em 1,2,4 são 1,0, 0 e 4. Mínimo ocorre em margem finita 2.

## 15. Deslocamento exato de verossimilhança

Para logits $(-t,-3t,4t)$, prove margem log-prob escolhida-rejeitada igual a $2t$; calcule probabilidades para $t=0,0{,}5,1$; explique queda de probabilidade escolhida e proponha alerta.

**Resposta:** Normalizador softmax cancela: $\log p_1-\log p_2=2t$. A terceira classe pode absorver massa crescente, portanto margem entre primeira e segunda pode aumentar enquanto probabilidade absoluta da escolhida cai. Alerta conjunto: margem sobe e log-prob escolhida/qualidade retida cai.

## 16. Duas ações e orçamento de custo

Ação segura recompensa 0,6/custo 0; arriscada recompensa 1/custo 1; política escolhe arriscada com chance $q$. Escreva médias, ache ótimo com custo esperado ≤0,25 e recompensa. Para $\mathcal L(q,\lambda)=0{,}6+0{,}4q-\lambda(q-0{,}25)$, indique $q$ maximizador para $\lambda<0{,}4$, $=0{,}4$, $>0{,}4$.

**Resposta:** $E[C]=q$, $E[R]=0{,}6+0{,}4q$. Restrição dá $q^*=0{,}25$, recompensa 0,7. Lagrangiana é linear: $q=1$ se $\lambda<0{,}4$; qualquer $q$ se igual; $q=0$ se $\lambda>0{,}4$.

## 17. Política ótima KL e fronteira recompensa–KL — programação

Implemente `optimal_kl_policy(reference,rewards,beta)` estável, preserve suporte da referência e valide $\beta>0$. Varie $\beta$ e tabule recompensa e KL.

## 18. shaping de KL por token — programação

Implemente recompensas token-level com máscara de resposta e recompensa terminal no último token ativo; confira identidade de sequência e rejeite máscara vazia.

## 19. Diagnósticos DPO em lote — programação

Implemente perda média, acurácia de pares, margem, log-probs escolhida/rejeitada, recompensa implícita e peso de gradiente. Teste cenário em que acurácia de pares sobe mas probabilidade da resposta escolhida cai.

## 20. cDPO e IPO — programação

Implemente perdas vetorizadas; confira redução a DPO com smoothing zero e mínimo IPO no alvo.

## 21. SimPO e ORPO — programação

Implemente score/recompensa SimPO normalizado por comprimento, log-odds estável a partir de logp e perda total ORPO. Explique por que hiperparâmetros numericamente iguais não garantem objetivos equivalentes.

## 22. Experimento de deslocamento de verossimilhança — programação

Implemente curva softmax para logits `[-t,-3t,4t]`, plote probabilidades e margem e emita alerta quando margem cresce enquanto log-prob da resposta escolhida cai. Explique que exemplo demonstra possibilidade, não comportamento universal.

## 23. Objetivo restrito e atualização dual — programação

Implemente ascensão dual projetada $[\lambda+\eta(cost-limit)]_+$ e ótimo de duas ações sob limite de custo. Trate limites/entradas inválidas conforme assinatura e compare com escalarização fixa.
