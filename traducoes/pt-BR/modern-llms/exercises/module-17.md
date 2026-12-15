# Módulo 17 — Exercícios

## E1. Armazenamento, aritmética ANN e métricas

Para 10M vetores de dimensão 1024, calcule payload bruto em GB e GiB para fp32, fp16, int8, binário e MRL-256 int8. Compare varredura exata com um cenário de 2.000 distâncias a 10 GFLOP/s. Depois confira as métricas congeladas do corpus inglês para BM25, LSA, RRF e reranker.

**Solução.** O armazenamento bruto é $Ndb$. Para $N=10^7$, $d=1024$ e 4/2/1/0,125 bytes por componente, fp32 usa **40,96 GB = 38,147 GiB**; fp16, 20,48 GB = 19,073 GiB; int8, 10,24 GB = 9,537 GiB; binário, 1,28 GB = 1,192 GiB. MRL-256 int8 mantém 256 componentes e usa 2,56 GB = 2,384 GiB.

Um produto escalar custa aproximadamente $2d$ FLOP. A varredura exata usa $10^7\cdot2\cdot1024=20{,}48$ GFLOP, ou 2,048 s a 10 GFLOP/s. Duas mil distâncias usam 4,096 MFLOP, ou 0,4096 ms. A razão de trabalho aritmético é 5000, não uma garantia de aceleração igual na latência, pois índice, tráfego de memória e overhead foram omitidos.

As métricas congeladas EN `(MRR, Recall@5, nDCG@5)` são: BM25 `(1.0000, 0.9286, 0.9706)`; LSA `(0.9048, 0.7143, 0.7301)`; RRF `(0.9286, 0.8571, 0.8546)`; reranker `(1.0000, 0.9286, 0.9698)`. Reproduzem esse corpus pequeno, não uma classificação universal dos métodos.

## E2. Chunking e orçamento em cascata

Um corpus tem 20M tokens, blocos de 400, overlap 64 e dimensão de embedding 1024. Encontre a quantidade de blocos e o payload dos vetores binários. Depois some codificação da consulta 0,0776 ms, distância no cenário ANN 0,4096 ms, reranking 104,7273 ms, prefill 120,4338 ms e decode 1432,6648 ms.

**Solução.** O stride é $400-64=336$. A primeira janela cobre 400 tokens; as demais exigem

$$1+\left\lceil\frac{20.000.000-400}{336}\right\rceil=59.524$$

blocos. Um vetor binário 1024D usa $1024/8=128$ bytes; o payload é $59.524\cdot128=7.619.072$ bytes = **7,266 MiB**. A soma das etapas é **1658,313 ms**. Decode representa 86,39%; recuperação antes do prefill, 6,34%. Essas proporções valem apenas para o cenário especificado.

## E3. RAG versus contexto longo

Compare documento de 200K tokens com contexto RAG de 3712 tokens. O prefill linear estimado do documento completo é 6,4889 s e KV custa 128 KiB/token. Encontre razões de entrada, prefill e KV.

**Solução.** A razão de comprimentos é $200000/3712=\mathbf{53{,}8793}$. Sob escala linear do prefill, o RAG leva $6{,}4889/53{,}8793=0{,}120434$ s. KV do documento completo é 24,4141 GiB; o do RAG é 0,453125 GiB, também razão 53,8793. Os fatores iguais pressupõem mesma arquitetura, custo KV constante por token e estimativa linear de prefill; a qualidade da recuperação não decorre dessa aritmética.

## E4. [Projeto]

Construa recuperação híbrida em 50.000 resumos com BM25, bi-encoder aberto e RRF. Avalie ao menos 100 consultas, meça Recall@10 e nDCG@10, depois reordene os top-{20, 50, 100} e plote qualidade versus latência.

**Orientação.** A demonstração de projeto do módulo 17, seção “Demo 1”, é um exemplo compacto. Fixe consultas e julgamentos e registre versões, parâmetros de índice, hardware e latência por estágio.

## E5. [Projeto]

Compare chunking em janelas fixas com late chunking em perguntas com muitas anáforas. Depois compare recuperação visual de páginas PDF com OCR seguido de recuperação textual. Informe qualidade de recuperação, tamanho do índice e tempo de indexação separadamente.

**Orientação.** A demonstração na seção “Demo 2” é apenas um ponto inicial. Use documentos e julgamentos pareados; reporte custos e qualidade por modalidade.
