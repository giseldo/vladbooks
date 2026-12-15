# Módulo 6 — Exercícios

## E1. Contagem exata de uma camada

Calcule a contagem apenas de matrizes e a contagem completa do bloco Llama-3.1-8B.

**Solução.** Em GQA, $Q$ e $O$ são matrizes $d\times d$, enquanto a largura de K/V é um quarto de $d$. As duas matrizes K/V contribuem $2d(d/4)=0{,}5d^2$, portanto $P_{attn}=2{,}5d^2$. SwiGLU tem projeções gate, up e down; com $d_{ff}=3{,}5d$, sua contagem é $3dd_{ff}=10{,}5d^2$. Assim,

$$P_{matrix}=13d^2=13\cdot4096^2=218.103.808.$$

Duas escalas RMSNorm acrescentam $2d=8192$, totalizando **218.112.000**. Vieses são excluídos pelo contrato dessa arquitetura.

## E2. Epsilon e ganho

Compare os multiplicadores RMSNorm para RMS de entrada $10^{-3}$ com $\epsilon=10^{-6}$ e $10^{-5}$.

**Solução.** RMSNorm divide por $\sqrt{\operatorname{RMS}(x)^2+\epsilon}$. O termo do sinal ao quadrado é $10^{-6}$:

$$g_{10^{-6}}=1/\sqrt{2\cdot10^{-6}}\approx707{,}1,\qquad g_{10^{-5}}=1/\sqrt{11\cdot10^{-6}}\approx301{,}5.$$

O epsilon maior reduz o ganho para menos da metade porque domina esse sinal pequeno. O epsilon deve refletir a precisão da redução e a escala esperada das ativações, não apenas o epsilon de máquina do dtype.

## E3. O ramo negativo do gpt-oss

Explique por que o recorte do ramo `up` ainda altera o caso $z=-9$.

**Solução.** Use $g=\min(z,7)$, $u=\operatorname{clip}(z,-7,7)$ e $y=g\sigma(1{,}702g)(u+1)$:

| $z$ | $g$ | $u$ | $y$ |
|---:|---:|---:|---:|
| -9 | -9 | -7 | 0,000012019 |
| -2 | -2 | -2 | 0,064341377 |
| 0 | 0 | 0 | 0 |
| 2 | 2 | 2 | 5,806975869 |
| 7 | 7 | 7 | 55,999625026 |
| 9 | 7 | 7 | 55,999625026 |

Em $z=-9$, o gate não sofre recorte inferior e sua sigmoide quase o suprime, mas o ramo `up` muda para $-7$ e entra como $u+1=-6$. A saída é pequena devido ao gate, não porque o recorte seja irrelevante. Em 7 e 9, ambos os ramos usados coincidem e as saídas são iguais.

## E4. [Projeto]

Compare RMSNorm, DyT e DyISRU em um modelo de linguagem pequeno, mantendo sementes, otimizador, ordem dos dados e varredura de taxa de aprendizado. Não extrapole uma execução para escala de 100B.

**Orientação.** A demonstração do notebook de projeto do módulo 6, seção “Demo 1”, é um ponto inicial em escala reduzida, não prova em escala de produção. Faça comparações pareadas e registre a configuração completa.

## E5. [Projeto]

Compare distribuições de scores Q/K para dois modelos abertos com mecanismos de estabilização diferentes. Registre o caminho exato no código; não agrupe normalização L2, RMSNorm de Q/K e soft-capping de logits em um único rótulo.

**Orientação.** A demonstração do notebook, seção “Demo 2”, é apenas um exemplo inicial. Inspecione o código executado e reporte cada mecanismo separadamente.

## E6. Escala e eixos de redução

Por que um epsilon positivo fixo quebra a invariância exata à escala? Como alterar uma cabeça afeta RMSNorm por cabeça e RMSNorm sobre toda a projeção?

**Solução.** Para uma escala positiva $c$,

$$\frac{cx}{\sqrt{c^2\operatorname{mean}(x^2)+\epsilon}}=\frac{x}{\sqrt{\operatorname{mean}(x^2)+\epsilon/c^2}}.$$

Com $\epsilon>0$ fixo, a normalização muda. Para $x=10^{-3}$, $\epsilon=10^{-6}$ e escala aprendida unitária, a saída é $1/\sqrt2\approx0{,}7071$; dobrar a entrada dá $2/\sqrt5\approx0{,}8944$. Se a redução for feita conjuntamente sobre todas as cabeças, mudar uma delas altera o denominador compartilhado e afeta também as demais. Reduções independentes por cabeça mantêm denominadores separados.

## E7. Duplamente estocástica não significa identidade

Verifique o exemplo da Seção 12. Satisfazer ambas as restrições de soma implica $AX=X$?

**Solução.** Cada linha e coluna da matriz soma $0{,}75+0{,}25=1$. A primeira saída é $0{,}75\cdot2+0{,}25\cdot6=3$; a segunda é $0{,}25\cdot2+0{,}75\cdot6=5$. Logo $AX=(3,5)^T\ne X$. Entradas não negativas e linhas com soma 1 fazem de cada saída uma combinação convexa, aqui contraindo o intervalo de 2–6 para 3–5. As colunas com soma 1 preservam a soma total entre fluxos, não cada fluxo individualmente. Após número finito de iterações Sinkhorn–Knopp, confira os resíduos das duas restrições antes de tratá-las como exatas.
