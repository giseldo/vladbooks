# Módulo 14 — Exercícios

## E1. Bradley–Terry e DPO à mão

Calcule $\sigma(\Delta)$ para $\Delta\in\{0{,}5,1,2,4\}$ e recupere o logit associado à taxa de vitória de 75%. Depois avalie dois pares DPO com $\beta=0{,}1$. As log-probabilidades da política são $(-12{,}0,-11{,}5)$ para ambos. As da referência são $(-13{,}0,-10{,}8)$ para o par I e $(-12{,}8,-11{,}65)$ para o par II. A resposta preferida vem primeiro.

**Solução.** Os valores da sigmoide são 0,622459; 0,731059; 0,880797; 0,982014. O logit inverso é $\log(0{,}75/0{,}25)=\log3=1{,}098612$.

No par I, a margem política escolhido-menos-rejeitado é $-12-(-11{,}5)=-0{,}5$, e a margem da referência é $-13-(-10{,}8)=-2{,}2$. A diferença é 1,7, então $z=0{,}1\cdot1{,}7=0{,}17$ e $L=-\log\sigma(z)=0{,}611755$. No par II, a margem de referência é $-12{,}8-(-11{,}65)=-1{,}15$; a diferença de margens é 0,65, dando $z=0{,}065$ e $L=0{,}661175$.

O sinal da derivada importa: $dL/dz=\sigma(z)-1$, logo os valores são **−0,457602** e **−0,483756**. Com $\beta=0{,}5$, o par I tem $z=0{,}85$, perda 0,355865 e derivada −0,299433. O gradiente completo dos parâmetros também inclui $\beta$ e as derivadas das log-probabilidades.

## E2. Grupo GRPO e memória de estado persistente

Para recompensas `[1,0,0,1,0,0,1,0]`, calcule vantagens padronizadas pela população e a probabilidade de um grupo degenerado de tamanho 8 quando a probabilidade independente de sucesso é 0,3. Compare os modelos didáticos de memória PPO e DPO para 8,03B parâmetros, com 16 bytes por parâmetro treinável e 2 bytes por parâmetro BF16 congelado.

**Solução.** Três de oito recompensas são 1, então $\mu=3/8=0{,}375$ e desvio padrão populacional $\sqrt{\frac18\sum_i(r_i-\mu)^2}=0{,}484123$. A padronização dá 1,290994 para sucessos e −0,774597 para falhas; as vantagens somam zero. Um grupo é degenerado quando todos têm sucesso ou todos falham: $0{,}3^8+0{,}7^8=0{,}057714$.

Para 8,03B parâmetros, o estado treinável ocupa aproximadamente 119,656 GiB e uma cópia BF16 congelada 14,957 GiB. A anatomia didática PPO tem duas redes treináveis (política e valor) e duas congeladas (referência e recompensa): cerca de 269,227 GiB. DPO tem política treinável e referência congelada: 134,613 GiB. São pisos de estado persistente, sem ativações ou buffers de rollout.

## E3. Economia de rollouts

Gere 8 conclusões de 4.000 tokens para cada um de 256 prompts. Estime o tempo em oito aceleradores a 209,4 tokens/s cada. Compare com estimativa de treino $6ND$ para modelo 8,03B a 990 TFLOP/s por acelerador e 40% MFU.

**Solução.** O volume de rollout é $D=256\cdot8\cdot4000=8.192.000$ tokens. Oito dispositivos têm taxa agregada $8\cdot209{,}4=1675{,}2$ tokens/s; geração leva $D/1675{,}2=4890{,}2$ s = **81,50 minutos**. A computação de treino é

$$C=6ND=6\cdot8{,}03\text{B}\cdot8{,}192\text{M}\approx3{,}946\cdot10^{17}\ \text{FLOP}.$$

O throughput efetivo é $8\cdot990\text{ TFLOP/s}\cdot0{,}4=3{,}168\cdot10^{15}$ FLOP/s, resultando em 124,6 s = **2,076 minutos**. A razão é 39,25: rollout autorregressivo, não uma passagem de treino, domina esse cenário. Não é uma constante universal de RLVR.

## E4. [Projeto]

Compare `run_dpo` com $\beta=0{,}1$ e $\beta=0{,}5$ nos mesmos pares e 140 atualizações. Comece pela inicialização zero padrão, que torna ambas as execuções determinísticas. Depois use `init_std=0.02` e repita para sementes 41, 42 e 43. Para cada semente, os dois valores de $\beta$ devem começar com pesos idênticos e referência copiada desses pesos.

Registre perdas inicial e final, acurácia de ordenação dos pares de treino, probabilidade da resposta correta no conjunto retido e KL de referência. Explique por que perdas com valores distintos de $\beta$ não medem diretamente a qualidade da resposta e por que ordenar corretamente pares de treino não comprova qualidade de geração. Extensão opcional: modelo aberto de 0,5–3B com templates e máscaras fixados; inspecione comprimentos e 50 respostas geradas.

**Orientação.** A demonstração do notebook de projeto do módulo 14, seção “Demo 1”, fornece o ponto inicial. Compare métricas e sementes de forma pareada e não trate a escala da perda DPO como escala direta de qualidade.

## E5. [Projeto]

Implemente um loop semelhante a GRPO para uma tarefa com verificador binário. Compare ignorar, zerar e reamostrar grupos com recompensas iguais. Meça custo de rollout, taxa de variância zero e sensibilidade à quantidade $G$ de conclusões.

**Orientação.** A demonstração do notebook de projeto do módulo 14, seção “Demo 2”, é apenas um scaffold. Registre a política para grupos degenerados e contabilize o custo adicional de reamostragem.
