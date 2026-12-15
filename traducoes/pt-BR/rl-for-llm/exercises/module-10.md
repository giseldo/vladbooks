# Módulo 10 — Busca, votação, PRMs e alocação adaptativa

## 1. Quatro orçamentos de computação

Sistema gera uma resposta para prompts fáceis e oito para difíceis; cada resposta pode ter até 2.000 tokens; dois melhores prefixos recebem ramificação adicional. Associe elementos a computação paralela, sequencial, baseada em busca ou adaptativa. Por que “oito tentativas” não define custo total?

**Resposta.** Adaptativa: número de candidatos depende da dificuldade; paralela: oito respostas podem ser geradas em paralelo; busca: ramificar melhores prefixos; sequencial: passos de geração/expansão dependem de resultados anteriores. Custo depende de comprimentos, chamadas de avaliador, profundidade, ramificações e hardware, não só número de amostras.

## 2. Cobertura e acurácia implantada

Um conjunto de prompts tem pass@32=0,98, mas resposta selecionada entre 32 é correta só em 61%. O que isso diz do gerador e do ranker? Por que 0,98 não é acurácia do sistema?

**Resposta.** Em 98% dos conjuntos há ao menos um candidato correto sob gerador definido; seleção efetiva acerta 61%, indicando limitação do ranker/juiz e interação com candidatos. Cobertura oracle não considera capacidade real de identificar resposta correta.

## 3. Tentativas repetidas e independência condicional

Fórmula $1-(1-p)^N$ prevê ganho, mas 20 amostras repetem quase mesmo template errado. Isso por si só prova falha de independência condicional? Dê alternativas e duas métricas de diversidade junto a pass@N.

**Resposta.** Não: amostras independentes de distribuição de baixa entropia podem repetir erro; p específico do prompt pode ser baixo ou verificador incorreto. Acompanhe diversidade semântica/estratégias e correlação entre sucessos/erros, além de diversidade de strings.

## 4. Quando self-consistency prejudica

Resposta canônica correta tem probabilidade 0,32; erro sistemático, 0,44; restante espalha-se por respostas raras. O que ocorre com votação conforme N cresce? pass@N ainda pode tender a um?

**Resposta.** O erro é modo único; por lei dos grandes números, pluralidade tende à resposta errada e acurácia da votação vai a zero. pass@N ainda pode tender a 1 se existe probabilidade positiva de correta e amostras independentes, pois cobertura e seleção são diferentes.

## 5. Escopo do limite de verificador binário

No modelo didático, amostre uniformemente entre candidatos aceitos por verificador binário; para N grande, acurácia tende à precisão do verificador. Por que não vale para score contínuo seguido de argmax?

**Resposta.** Protocolo binário seleciona uniformemente entre aceitos. Argmax contínuo escolhe extremo do score; com muitos candidatos, erros extremos/caudas e correlação entre score e correção determinam limite, não simplesmente precisão média.

## 6. Proxy sobe, qualidade cai

BoN 32→512 eleva score RM e reduz avaliação humana independente. Dê duas explicações e três alterações de protocolo para separar melhoria real de sobreotimização do proxy.

**Resposta.** Possíveis causas: otimização excessiva do proxy, shift dos vencedores, atalhos de comprimento/estilo ou ruído amostral. Use avaliação humana cega e independente, controle de orçamento/seed, tarefas retidas fora do treino do RM e análises por comprimento/dificuldade.

## 7. O que um rótulo PRM estima

Para cada prefixo, amostre dez continuações da política atual e use fração de sucesso final como rótulo. Depois mude a política de continuação. Rótulo antigo é valor verdadeiro atemporal? O que estimava e por que fica obsoleto?

**Resposta.** Estima sucesso sob uma política de continuação, decodificação, horizonte e verificador específicos: $\hat V(s)=M^{-1}\sum_j\mathbf1\{success_j\}$. Mudanças nesses fatores alteram distribuição de continuações e valor esperado.

## 8. Busca complexa versus baseline simples

MCTS guiado por PRM melhora pass@1, mas usa 4× tokens e 20× chamadas de avaliador que amostragem repetida. Que comparações são necessárias antes de declarar MCTS melhor?

**Resposta.** Compare em orçamento igual de tokens, passagens do gerador, chamadas do avaliador, latência/custo monetário e limites de contexto. Reporte pass@1 e cobertura, além do custo total.

## 9. pass@N à mão

Sucesso por tentativa $p=0{,}35$, independentes. Calcule pass@6, ganho da sexta em relação à quinta e diga o que não implica sem seletor.

**Resposta:** pass@6 $=1-0{,}65^6=0{,}924581109375$. Ganho sexta $=0{,}35\cdot0{,}65^5=0{,}040610171875$. Não garante que sistema encontre/seleciona candidato correto.

## 10. pass@k em amostra finita

Prompt tem $n=100$ candidatos, $c=7$ passam verificador exato. Calcule $1-\binom{n-c}{k}/\binom nk$ para $k=10$, quatro casas.

**Resposta:** $1-\binom{93}{10}/\binom{100}{10}\approx\mathbf{0{,}5333}$. Corresponde a escolher dez sem reposição do conjunto já gerado.

## 11. Verificador binário com dois fallbacks

Candidato correto com $p=0{,}25$, TPR $\alpha=0{,}8$, FPR $\beta=0{,}05$. Se algum for aceito, escolha uniformemente entre aceitos. Para $N=6$, calcule taxa de aceitação, correção condicional aceita/rejeitada, chance nenhum aceito e sucesso final com fallback no grupo rejeitado ou amostra nova não verificada.

**Solução.** $q=p\alpha+(1-p)\beta=0{,}2375$. $\rho_{acc}=0{,}2/0{,}2375\approx0{,}8421053$; $\rho_{rej}=0{,}05/0{,}7625\approx0{,}0655738$. $P_0=0{,}7625^6\approx0{,}1965346$. Fallback rejeitado: $(1-P_0)\rho_{acc}+P_0\rho_{rej}\approx0{,}6894899$. Fallback novo: $(1-P_0)\rho_{acc}+P_0p\approx0{,}7257361$. Para N grande, ambos tendem à precisão entre aceitos 0,8421053.

## 12. Limites de votação

Compare $p^{(1)}=(0{,}34,0{,}33,0{,}20,0{,}13)$ e $p^{(2)}=(0{,}30,0{,}40,0{,}30)$, primeira resposta correta. Qual é acurácia-limite de pluralidade sob amostras independentes sem empate assintótico?

**Resposta:** Primeiro caso modo correto único: acurácia tende a 1, mas converge devagar pelo gap 0,01. Segundo caso modo incorreto único: tende a 0.

## 13. Quatro agregações PRM

Scores por etapa $(0{,}9,0{,}7,0{,}8)$. Calcule mínimo, média, produto e último score; efeito de acrescentar dez scores 0,9 ao produto.

**Resposta:** Mínimo 0,7; média 0,8; produto 0,504; último 0,8. Novo produto $0{,}504\cdot0{,}9^{10}\approx0{,}1757339338$. Produto cria dependência de comprimento sem semântica probabilística apropriada.

## 14. Alocação adaptativa e ponto de equilíbrio

Parte 1: probabilidades de sucesso $(0{,}1,0{,}3,0{,}6)$, orçamento 9 com mínimo uma tentativa por prompt. Aloque sucessivamente à maior margem $p_i(1-p_i)^{n_i}$ e calcule cobertura média. Parte 2: custo extra de treino 5.000 e redução de custo por consulta 0,08→0,03; encontre break-even.

**Resposta:** Alocação $(n_1,n_2,n_3)=(2,4,3)$; cobertura média $[(1-0{,}9^2)+(1-0{,}7^4)+(1-0{,}4^3)]/3=0{,}6286333333$. Break-even: $5000+0{,}03Q=0{,}08Q$, logo $Q=100000$ consultas. É apenas conta monetária.

## 15. Curvas pass@N — programação

Implemente `pass_at_n` numericamente estável e agregação de curva; trate $p=0,1$, amostra vazia e probabilidades inválidas.

## 16. Votação por pluralidade com desempate neutro — programação

Implemente simulação multinomial; em empate no maior número, selecione uniformemente entre categorias empatadas; `correct_index` identifica resposta correta.

## 17. N finito com fallback explícito — programação

Implemente fórmula do verificador binário com `fallback_mode` em `rejected_pool` ou `fresh_unverified`; retorne q, correção aceita/rejeitada, chance sem aceitação e sucesso final.

## 18. Agregação de score de processo — programação

Implemente `min`, `mean`, `product`, `last` e `log_product`; valide entrada não vazia e valores em [0,1].

## 19. Sobreotimização do proxy sob BoN — programação

Reproduza `proxy=g+h`, `goal=g-max(h-1,0)^2` com gaussianas padrão independentes e selecione maior proxy por tamanho de pool. Compare tendência do proxy e objetivo real.

## 20. Alocação gulosa de orçamento — programação

Alocque amostras usando ganho marginal $p_i(1-p_i)^{n_i}$, respeite mínimo por prompt e retorne contagens.
