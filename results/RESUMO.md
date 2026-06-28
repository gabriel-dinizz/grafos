# Resumo do experimento — evidência empírica (rigor intermediário)

**Fonte dos dados:** CA-GrQc (SNAP, co-autoria arXiv GR-QC)

**Protocolo:** seed mestre = 42 (pipeline); algoritmos rodados com 20 sementes (0..19); valores reportados como média ± desvio-padrão (ddof=1). Comparação de tempo Louvain vs Leiden feita na MESMA biblioteca em C (python-igraph), medindo o algoritmo e não a linguagem.

## 1. Estatísticas da rede

- Nós: **5241** | Arestas: **14484**
- Densidade: **0.001055** | Componentes: **354** | Maior componente: **4158** nós
- Clustering médio: **0.5297** | gamma (OLS, exploratório): **~2.12**

## 2. A1 — Escalabilidade: Louvain vs Girvan-Newman

Sub-rede ilustrativa: 300 nós, 1983 arestas (GN é inviável no grafo completo).

- Girvan-Newman (só a 1ª divisão): **0.9019 s**
- Louvain igraph (partição completa): **0.0009 s**
- Leiden igraph (partição completa): **0.0009 s**
- Razão GN / Louvain: **1023x**

=> **SUSTENTA** A1: mesmo numa rede minúscula, só a 1ª divisão do GN custa muito mais que a partição completa de Louvain.

## 3. A2 — Louvain e comunidades desconexas (20 seeds)

- Q: **0.8476 ± 0.0006**
- Nº de comunidades: **41.4 ± 1.3**
- Comunidades DESCONEXAS: **0.05 ± 0.22**

=> **SUSTENTA** A2 (sinal fraco mas real): em média 0.05 comunidade(s) desconexa(s) por execução (dp 0.22) — ou seja, a patologia aparece em uma minoria das 20 sementes (1 em 20). O protocolo multi-seed revelou o efeito que uma execução única esconderia; é raro no CA-GrQc, mas existe, e Leiden o elimina (0.00 ± 0.00).

## 4. A3 — Leiden corrige conectividade e mantém/ melhora Q (20 seeds)

- Q: **0.8538 ± 0.0003** (Louvain 0.8476; delta médio = +0.0062)
- Nº de comunidades: **44.4 ± 1.5**
- Comunidades DESCONEXAS: **0.00 ± 0.00**
- Tempo (igraph-vs-igraph): Leiden **0.0271 ± 0.0077s** vs Louvain **0.0075 ± 0.0008s**

=> Conectividade: **SUSTENTA** — Leiden reduz as comunidades desconexas do Louvain.
=> Qualidade Q: **SUSTENTA** (Q_Leiden >= Q_Louvain).
=> Tempo: **NÃO sustenta (ver nota)** — comparação JUSTA (mesma lib em C), sem ressalva de linguagem.

## 5. Concordância Louvain vs Leiden (por seed)

- NMI: **0.8103 ± 0.0132**
- ARI: **0.6275 ± 0.0294**

Leiden refina a solução de Louvain sem reorganizá-la radicalmente (coerente com 'correção', não 'ruptura').

## 6. Eixo de centralidade — custo computacional crescente

- degree: **0.0008s** | top-5: 21012;21281;22691;12365;6610
- closeness: **6.3614s** | top-5: 13801;14485;9572;17655;2654
- betweenness: **25.6684s** | top-5: 13801;9572;14599;7689;13929
- pagerank: **0.0122s** | top-5: 14265;13801;13929;9572;2710

=> Custo betweenness / degree ≈ **30558x**. Confirma o argumento do artigo sobre o custo das métricas mais informativas.

## 7. Limitação remanescente (honesta)

Os achados referem-se a UMA única rede empírica (CA-GrQc). Generalização exigiria múltiplas redes e benchmarks com ground-truth (ex.: LFR), apontados como trabalho futuro.

## 8. Arquivos gerados

- `results/community_comparison_stats.csv`
- `results/seeds_raw.csv`
- `results/centrality_timing.csv`
- `results/partition_agreement.csv`
- `figures/degree_distribution.png`
- `figures/community_sizes.png`
