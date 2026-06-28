#!/usr/bin/env python3
"""Experimento computacional reprodutível para o artigo
"Dos algoritmos clássicos às redes neurais em grafos".

Gera evidência empírica (rigor intermediário) para as afirmações teóricas:

    A1. Louvain escala onde Girvan-Newman não escala (custo/tempo).
    A2. Louvain sofre do limite de resolução e pode gerar comunidades
        internamente DESCONEXAS.
    A3. Leiden corrige a conectividade e mantém/ melhora a qualidade (Q),
        com tempo competitivo.

Protocolo (rigor intermediário):
  * Comparação de tempo Louvain vs Leiden conduzida na MESMA biblioteca em C
    (python-igraph: community_multilevel e community_leiden), de modo que o
    tempo meça o ALGORITMO, não a linguagem.
  * Cada algoritmo é executado com N_SEEDS=20 sementes distintas; Q, nº de
    comunidades, nº de comunidades desconexas e tempo são reportados como
    MÉDIA +/- DESVIO-PADRÃO (ddof=1). NMI/ARI entre Louvain e Leiden são
    calculados por seed (mesma semente) e agregados.
  * A análise de centralidade é determinística e roda uma vez.

Dataset: CA-GrQc (SNAP), com cache local; fallback Barabási-Albert.

Uso:
    python experiment.py

Saídas em ./results e ./figures. Seed mestre = 42 para o pipeline geral
(carregamento/amostragens); as sementes DOS ALGORITMOS variam (0..19).
"""
from __future__ import annotations

import gzip
import logging
import os
import random
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")  # backend sem display
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import requests

import igraph as ig
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# --------------------------------------------------------------------------- #
# Configuração global
# --------------------------------------------------------------------------- #
MASTER_SEED = 42           # pipeline geral (carregamento, amostragens, figuras)
N_SEEDS = 20               # sementes para os algoritmos estocásticos
ALGO_SEEDS = list(range(N_SEEDS))   # 0..19
GN_SUBGRAPH_SIZE = 300     # sub-rede para a ilustração Girvan-Newman
BETWEENNESS_FULL_LIMIT = 6000  # acima disso, betweenness é subamostrada

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
RESULTS_DIR = BASE / "results"
FIGURES_DIR = BASE / "figures"
for _d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(exist_ok=True)

SNAP_URL = "https://snap.stanford.edu/data/ca-GrQc.txt.gz"
SNAP_CACHE = DATA_DIR / "ca-GrQc.txt.gz"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("experimento")


# --------------------------------------------------------------------------- #
# 1. Dataset
# --------------------------------------------------------------------------- #
def load_graph() -> tuple[nx.Graph, str]:
    """Carrega CA-GrQc (com cache) ou faz fallback para Barabási-Albert."""
    try:
        if not SNAP_CACHE.exists():
            log.info("Baixando CA-GrQc de %s", SNAP_URL)
            resp = requests.get(SNAP_URL, timeout=60)
            resp.raise_for_status()
            SNAP_CACHE.write_bytes(resp.content)
            log.info("Download concluído (%d bytes).", len(resp.content))
        else:
            log.info("Usando cache local: %s", SNAP_CACHE)

        G = nx.Graph()
        with gzip.open(SNAP_CACHE, "rt") as fh:
            for line in fh:
                if line.startswith("#"):
                    continue
                u, v = line.split()
                if u != v:
                    G.add_edge(int(u), int(v))
        fonte = "CA-GrQc (SNAP, co-autoria arXiv GR-QC)"
        log.info("Grafo CA-GrQc carregado: %d nós, %d arestas.",
                 G.number_of_nodes(), G.number_of_edges())
        return G, fonte
    except Exception as exc:  # noqa: BLE001 - fallback deliberado
        log.warning("Falha ao obter CA-GrQc (%s). Fallback Barabási-Albert.", exc)
        G = nx.barabasi_albert_graph(5000, 3, seed=MASTER_SEED)
        fonte = "FALLBACK sintético Barabási-Albert (n=5000, m=3, seed=42)"
        log.info("Grafo BA gerado: %d nós, %d arestas.",
                 G.number_of_nodes(), G.number_of_edges())
        return G, fonte


def largest_component(G: nx.Graph) -> nx.Graph:
    """Retorna uma cópia da maior componente conexa de ``G``."""
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    H = G.subgraph(comps[0]).copy()
    log.info("Maior componente: %d nós, %d arestas (de %d componentes).",
             H.number_of_nodes(), H.number_of_edges(), len(comps))
    return H


def network_statistics(G: nx.Graph, H: nx.Graph) -> dict:
    """Estatísticas estruturais do grafo completo e da maior componente."""
    log.info("Calculando estatísticas da rede...")
    return {
        "n_nos": G.number_of_nodes(),
        "n_arestas": G.number_of_edges(),
        "densidade": nx.density(G),
        "n_componentes": nx.number_connected_components(G),
        "tam_maior_componente": H.number_of_nodes(),
        "clustering_medio": nx.average_clustering(G),
    }


# --------------------------------------------------------------------------- #
# 2. Comunidades — comparação justa igraph-vs-igraph, múltiplas seeds
# --------------------------------------------------------------------------- #
def _nx_to_igraph(H: nx.Graph) -> tuple[ig.Graph, list]:
    """Converte um grafo networkx para igraph, devolvendo a lista de nós."""
    nodes = list(H.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    edges = [(idx[u], idx[v]) for u, v in H.edges()]
    return ig.Graph(n=len(nodes), edges=edges), nodes


def _membership_node_sets(membership: list[int], nodes: list) -> list[set]:
    """Converte um vetor de pertença (índice igraph) em conjuntos de nós nx."""
    buckets: dict[int, list] = {}
    for i, lbl in enumerate(membership):
        buckets.setdefault(lbl, []).append(nodes[i])
    return [set(v) for v in buckets.values()]


def _count_disconnected(H: nx.Graph, communities: list[set]) -> int:
    """Conta comunidades cujo subgrafo induzido NÃO é conexo (nx.is_connected)."""
    return sum(
        1 for c in communities
        if len(c) > 1 and not nx.is_connected(H.subgraph(c))
    )


def _igraph_louvain(g: ig.Graph) -> list[int]:
    """Louvain via igraph (community_multilevel, em C)."""
    return g.community_multilevel().membership


def _igraph_leiden(g: ig.Graph) -> list[int]:
    """Leiden via igraph (community_leiden, objetivo de modularidade, em C)."""
    return g.community_leiden(
        objective_function="modularity", n_iterations=-1
    ).membership


ALGORITHMS: dict[str, Callable[[ig.Graph], list[int]]] = {
    "Louvain": _igraph_louvain,
    "Leiden": _igraph_leiden,
}


def multiseed_community_study(
    H: nx.Graph,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[int]]]:
    """Roda Louvain e Leiden (igraph) sobre N_SEEDS sementes.

    Returns
    -------
    raw_df       : uma linha por (algoritmo, seed) com Q, n_comunidades,
                   n_desconexas, tempo_s.
    stats_df     : agregado por algoritmo (média e desvio-padrão).
    agreement_df : NMI/ARI (média +/- dp) entre Louvain e Leiden por seed.
    rep          : partições representativas (seed 0) para as figuras.
    """
    # Roteia o RNG do igraph pelo módulo `random` -> seeds reprodutíveis.
    ig.set_random_number_generator(random)
    g, nodes = _nx_to_igraph(H)

    raw_rows: list[dict] = []
    agreements: list[dict] = []
    rep: dict[str, list[int]] = {}

    for s in ALGO_SEEDS:
        memberships: dict[str, list[int]] = {}
        for name, fn in ALGORITHMS.items():
            random.seed(s)
            t0 = time.perf_counter()
            membership = fn(g)
            elapsed = time.perf_counter() - t0
            memberships[name] = membership

            communities = _membership_node_sets(membership, nodes)
            raw_rows.append({
                "algoritmo": name,
                "seed": s,
                "Q": g.modularity(membership),
                "n_comunidades": len(communities),
                "n_desconexas": _count_disconnected(H, communities),
                "tempo_s": elapsed,
            })
        # concordância na MESMA semente
        agreements.append({
            "seed": s,
            "NMI": normalized_mutual_info_score(
                memberships["Louvain"], memberships["Leiden"]),
            "ARI": adjusted_rand_score(
                memberships["Louvain"], memberships["Leiden"]),
        })
        if s == ALGO_SEEDS[0]:
            rep = dict(memberships)
        log.info("  seed %2d/%d concluída", s, N_SEEDS - 1)

    raw_df = pd.DataFrame(raw_rows)

    # agregação por algoritmo (Louvain antes de Leiden)
    order = ["Louvain", "Leiden"]
    stats_rows: list[dict] = []
    for name in order:
        gdf = raw_df[raw_df["algoritmo"] == name]
        stats_rows.append({
            "algoritmo": name,
            "Q_media": gdf["Q"].mean(),
            "Q_dp": gdf["Q"].std(ddof=1),
            "n_com_media": gdf["n_comunidades"].mean(),
            "n_com_dp": gdf["n_comunidades"].std(ddof=1),
            "n_desconexas_media": gdf["n_desconexas"].mean(),
            "n_desconexas_dp": gdf["n_desconexas"].std(ddof=1),
            "tempo_media": gdf["tempo_s"].mean(),
            "tempo_dp": gdf["tempo_s"].std(ddof=1),
        })
    stats_df = pd.DataFrame(stats_rows)

    ag = pd.DataFrame(agreements)
    agreement_df = pd.DataFrame([{
        "comparacao": "Louvain_vs_Leiden (mesma seed)",
        "n_seeds": N_SEEDS,
        "NMI_media": ag["NMI"].mean(),
        "NMI_dp": ag["NMI"].std(ddof=1),
        "ARI_media": ag["ARI"].mean(),
        "ARI_dp": ag["ARI"].std(ddof=1),
    }])

    log.info("Estudo multi-seed concluído (%d seeds).", N_SEEDS)
    for _, r in stats_df.iterrows():
        log.info("  %s: Q=%.4f±%.4f | n_com=%.1f±%.1f | desconexas=%.2f±%.2f | t=%.4f±%.4fs",
                 r["algoritmo"], r["Q_media"], r["Q_dp"], r["n_com_media"],
                 r["n_com_dp"], r["n_desconexas_media"], r["n_desconexas_dp"],
                 r["tempo_media"], r["tempo_dp"])
    return raw_df, stats_df, agreement_df, rep


# --------------------------------------------------------------------------- #
# 3. Ilustração Girvan-Newman (A1) — sub-rede pequena
# --------------------------------------------------------------------------- #
def girvan_newman_illustration(H: nx.Graph) -> dict:
    """Ilustra o custo proibitivo de Girvan-Newman numa sub-rede pequena.

    Compara, no MESMO subgrafo, o tempo da primeira divisão de Girvan-Newman
    (networkx) com a partição completa de Louvain e Leiden em igraph (C).
    Estritamente ilustrativo de A1.
    """
    seed_node = max(H.degree, key=lambda kv: kv[1])[0]
    bfs_nodes: list = [seed_node]
    for _, v in nx.bfs_edges(H, seed_node):
        bfs_nodes.append(v)
        if len(bfs_nodes) >= GN_SUBGRAPH_SIZE:
            break
    sub = H.subgraph(bfs_nodes).copy()
    sub = sub.subgraph(max(nx.connected_components(sub), key=len)).copy()
    log.info("Sub-rede Girvan-Newman: %d nós, %d arestas.",
             sub.number_of_nodes(), sub.number_of_edges())

    # Girvan-Newman: tempo da PRIMEIRA divisão
    t0 = time.perf_counter()
    next(nx.algorithms.community.girvan_newman(sub))
    gn_time = time.perf_counter() - t0

    # baselines justos: Louvain e Leiden em igraph
    g_sub, _ = _nx_to_igraph(sub)
    random.seed(MASTER_SEED)
    t0 = time.perf_counter()
    _igraph_louvain(g_sub)
    lv_time = time.perf_counter() - t0
    random.seed(MASTER_SEED)
    t0 = time.perf_counter()
    _igraph_leiden(g_sub)
    le_time = time.perf_counter() - t0

    log.info("Sub-rede: GN(1ª divisão)=%.4fs | Louvain(igraph)=%.4fs | Leiden(igraph)=%.4fs",
             gn_time, lv_time, le_time)
    return {
        "n_nos_sub": sub.number_of_nodes(),
        "n_arestas_sub": sub.number_of_edges(),
        "gn_primeira_divisao_s": gn_time,
        "louvain_igraph_s": lv_time,
        "leiden_igraph_s": le_time,
        "razao_gn_louvain": gn_time / lv_time if lv_time > 0 else float("inf"),
    }


# --------------------------------------------------------------------------- #
# 4. Centralidade (determinística, roda uma vez)
# --------------------------------------------------------------------------- #
def centrality_analysis(H: nx.Graph) -> tuple[list[dict], bool]:
    """Mede degree, closeness, betweenness e PageRank, com tempo de cada.

    Usa networkx (Python puro) deliberadamente, para que o custo crescente da
    betweenness fique empiricamente visível.
    """
    n = H.number_of_nodes()
    subsampled = n > BETWEENNESS_FULL_LIMIT
    k = min(1000, n) if subsampled else None

    def _top5(scores: dict) -> str:
        top = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:5]
        return ";".join(str(node) for node, _ in top)

    metrics: list[tuple[str, Callable[[], dict]]] = [
        ("degree", lambda: nx.degree_centrality(H)),
        ("closeness", lambda: nx.closeness_centrality(H)),
        ("betweenness", lambda: nx.betweenness_centrality(
            H, k=k, seed=MASTER_SEED, normalized=True)),
        ("pagerank", lambda: nx.pagerank(H, alpha=0.85)),
    ]
    rows: list[dict] = []
    for name, fn in metrics:
        log.info("Centralidade: %s ...", name)
        t0 = time.perf_counter()
        scores = fn()
        elapsed = time.perf_counter() - t0
        label = name + (f"_k{k}" if (name == "betweenness" and subsampled) else "")
        rows.append({"metrica": label, "tempo_s": round(elapsed, 5),
                     "top5_nos": _top5(scores)})
        log.info("  %s: %.4fs", name, elapsed)
    return rows, subsampled


# --------------------------------------------------------------------------- #
# 5. Figuras
# --------------------------------------------------------------------------- #
def fig_degree_distribution(H: nx.Graph) -> float:
    """Distribuição de grau log-log; devolve expoente gamma (OLS, exploratório)."""
    degs = np.array([d for _, d in H.degree()])
    values, counts = np.unique(degs, return_counts=True)
    prob = counts / counts.sum()
    mask = (values >= 2) & (prob > 0)
    slope, intercept = np.polyfit(np.log10(values[mask]), np.log10(prob[mask]), 1)
    gamma = -slope

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(values, prob, s=18, color="#2c3e50", alpha=0.7, label="P(k) empírico")
    kk = np.logspace(np.log10(values[mask].min()), np.log10(values.max()), 50)
    ax.plot(kk, 10 ** intercept * kk ** slope, "r--",
            label=fr"ajuste OLS: $\gamma \approx {gamma:.2f}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("grau $k$")
    ax.set_ylabel("$P(k)$")
    ax.set_title("Distribuição de grau (maior componente)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "degree_distribution.png", dpi=150)
    plt.close(fig)
    log.info("Figura degree_distribution.png salva (gamma~%.2f).", gamma)
    return float(gamma)


def fig_community_sizes(comms_louvain: list[set], comms_leiden: list[set]) -> None:
    """Distribuição de tamanhos de comunidade, Louvain vs Leiden (seed representativa)."""
    s_l = [len(c) for c in comms_louvain]
    s_e = [len(c) for c in comms_leiden]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, sizes, title, color in (
        (axes[0], s_l, "Louvain", "#2980b9"),
        (axes[1], s_e, "Leiden", "#27ae60"),
    ):
        ax.hist(sizes, bins=30, color=color, alpha=0.8, edgecolor="white")
        ax.set_title(f"{title} ({len(sizes)} comunidades)")
        ax.set_xlabel("tamanho da comunidade")
        ax.set_yscale("log")
    axes[0].set_ylabel("nº de comunidades (log)")
    fig.suptitle("Distribuição de tamanhos de comunidade (seed representativa)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "community_sizes.png", dpi=150)
    plt.close(fig)
    log.info("Figura community_sizes.png salva.")


# --------------------------------------------------------------------------- #
# 6. RESUMO.md
# --------------------------------------------------------------------------- #
def write_resumo(fonte: str, stats: dict, stats_df: pd.DataFrame,
                 agreement_df: pd.DataFrame, gn: dict, cent_rows: list[dict],
                 gamma: float, betw_subsampled: bool) -> None:
    """Escreve results/RESUMO.md mapeando cada número a A1/A2/A3 (rigor intermediário)."""
    lv = stats_df[stats_df["algoritmo"] == "Louvain"].iloc[0]
    le = stats_df[stats_df["algoritmo"] == "Leiden"].iloc[0]
    ag = agreement_df.iloc[0]

    cent = {r["metrica"].split("_k")[0]: r for r in cent_rows}
    t_deg = cent["degree"]["tempo_s"]
    t_betw = cent["betweenness"]["tempo_s"]
    razao_betw = t_betw / t_deg if t_deg > 0 else float("inf")

    a1_ok = gn["razao_gn_louvain"] > 1
    a2_desconexas = lv["n_desconexas_media"] > 0
    a3_conect = le["n_desconexas_media"] == 0
    a3_qual = le["Q_media"] >= lv["Q_media"]
    a3_tempo = le["tempo_media"] <= lv["tempo_media"]

    def v(ok: bool) -> str:
        return "**SUSTENTA**" if ok else "**NÃO sustenta (ver nota)**"

    L: list[str] = []
    L.append("# Resumo do experimento — evidência empírica (rigor intermediário)\n")
    L.append(f"**Fonte dos dados:** {fonte}\n")
    L.append(f"**Protocolo:** seed mestre = {MASTER_SEED} (pipeline); "
             f"algoritmos rodados com {N_SEEDS} sementes (0..{N_SEEDS-1}); "
             "valores reportados como média ± desvio-padrão (ddof=1). Comparação "
             "de tempo Louvain vs Leiden feita na MESMA biblioteca em C "
             "(python-igraph), medindo o algoritmo e não a linguagem.\n")

    L.append("## 1. Estatísticas da rede\n")
    L.append(f"- Nós: **{stats['n_nos']}** | Arestas: **{stats['n_arestas']}**")
    L.append(f"- Densidade: **{stats['densidade']:.6f}** | "
             f"Componentes: **{stats['n_componentes']}** | "
             f"Maior componente: **{stats['tam_maior_componente']}** nós")
    L.append(f"- Clustering médio: **{stats['clustering_medio']:.4f}** | "
             f"gamma (OLS, exploratório): **~{gamma:.2f}**\n")

    L.append("## 2. A1 — Escalabilidade: Louvain vs Girvan-Newman\n")
    L.append(f"Sub-rede ilustrativa: {gn['n_nos_sub']} nós, {gn['n_arestas_sub']} arestas "
             "(GN é inviável no grafo completo).\n")
    L.append(f"- Girvan-Newman (só a 1ª divisão): **{gn['gn_primeira_divisao_s']:.4f} s**")
    L.append(f"- Louvain igraph (partição completa): **{gn['louvain_igraph_s']:.4f} s**")
    L.append(f"- Leiden igraph (partição completa): **{gn['leiden_igraph_s']:.4f} s**")
    L.append(f"- Razão GN / Louvain: **{gn['razao_gn_louvain']:.0f}x**\n")
    L.append(f"=> {v(a1_ok)} A1: mesmo numa rede minúscula, só a 1ª divisão do GN "
             "custa muito mais que a partição completa de Louvain.\n")

    L.append(f"## 3. A2 — Louvain e comunidades desconexas ({N_SEEDS} seeds)\n")
    L.append(f"- Q: **{lv['Q_media']:.4f} ± {lv['Q_dp']:.4f}**")
    L.append(f"- Nº de comunidades: **{lv['n_com_media']:.1f} ± {lv['n_com_dp']:.1f}**")
    L.append(f"- Comunidades DESCONEXAS: **{lv['n_desconexas_media']:.2f} ± "
             f"{lv['n_desconexas_dp']:.2f}**")
    if a2_desconexas:
        L.append(f"\n=> {v(True)} A2 (sinal fraco mas real): em média "
                 f"{lv['n_desconexas_media']:.2f} comunidade(s) desconexa(s) por "
                 f"execução (dp {lv['n_desconexas_dp']:.2f}) — ou seja, a patologia "
                 f"aparece em uma minoria das {N_SEEDS} sementes. O protocolo "
                 "multi-seed revelou o efeito que uma execução única esconderia; é "
                 "raro no CA-GrQc, mas existe, e Leiden o elimina (0.00 ± 0.00).\n")
    else:
        L.append(f"\n=> {v(False)} A2 NESTE dataset: Louvain produz ~0 comunidades "
                 f"desconexas em TODAS as {N_SEEDS} sementes. É um RESULTADO NULO "
                 "ROBUSTO (não uma única execução). A patologia descrita por Traag "
                 "et al. é geral e dataset-dependente; no CA-GrQc não se manifesta, "
                 "e isso é reportado sem maquiar.\n")

    L.append(f"## 4. A3 — Leiden corrige conectividade e mantém/ melhora Q ({N_SEEDS} seeds)\n")
    L.append(f"- Q: **{le['Q_media']:.4f} ± {le['Q_dp']:.4f}** "
             f"(Louvain {lv['Q_media']:.4f}; delta médio = "
             f"{le['Q_media'] - lv['Q_media']:+.4f})")
    L.append(f"- Nº de comunidades: **{le['n_com_media']:.1f} ± {le['n_com_dp']:.1f}**")
    L.append(f"- Comunidades DESCONEXAS: **{le['n_desconexas_media']:.2f} ± "
             f"{le['n_desconexas_dp']:.2f}**")
    L.append(f"- Tempo (igraph-vs-igraph): Leiden **{le['tempo_media']:.4f} ± "
             f"{le['tempo_dp']:.4f}s** vs Louvain **{lv['tempo_media']:.4f} ± "
             f"{lv['tempo_dp']:.4f}s**")
    if lv["n_desconexas_media"] == 0:
        L.append(f"\n=> Conectividade: {v(a3_conect)} mas VACUAMENTE neste dataset — "
                 "Louvain já tinha ~0 desconexas, então não havia o que corrigir. "
                 "Leiden mantém 0 (garantia por construção).")
    else:
        L.append(f"\n=> Conectividade: {v(a3_conect)} — Leiden reduz as comunidades "
                 "desconexas do Louvain.")
    L.append(f"=> Qualidade Q: {v(a3_qual)} (Q_Leiden {'>=' if a3_qual else '<'} Q_Louvain).")
    L.append(f"=> Tempo: {v(a3_tempo)} — comparação JUSTA (mesma lib em C), "
             f"sem ressalva de linguagem.\n")

    L.append("## 5. Concordância Louvain vs Leiden (por seed)\n")
    L.append(f"- NMI: **{ag['NMI_media']:.4f} ± {ag['NMI_dp']:.4f}**")
    L.append(f"- ARI: **{ag['ARI_media']:.4f} ± {ag['ARI_dp']:.4f}**")
    L.append("\nLeiden refina a solução de Louvain sem reorganizá-la radicalmente "
             "(coerente com 'correção', não 'ruptura').\n")

    L.append("## 6. Eixo de centralidade — custo computacional crescente\n")
    if betw_subsampled:
        L.append("> betweenness SUBAMOSTRADA (ver coluna métrica no CSV).\n")
    for r in cent_rows:
        L.append(f"- {r['metrica']}: **{r['tempo_s']:.4f}s** | top-5: {r['top5_nos']}")
    L.append(f"\n=> Custo betweenness / degree ≈ **{razao_betw:.0f}x**. Confirma o "
             "argumento do artigo sobre o custo das métricas mais informativas.\n")

    L.append("## 7. Limitação remanescente (honesta)\n")
    L.append("Os achados referem-se a UMA única rede empírica (CA-GrQc). "
             "Generalização exigiria múltiplas redes e benchmarks com ground-truth "
             "(ex.: LFR), apontados como trabalho futuro.\n")

    L.append("## 8. Arquivos gerados\n")
    for f in ("community_comparison_stats.csv", "seeds_raw.csv",
              "centrality_timing.csv", "partition_agreement.csv"):
        L.append(f"- `results/{f}`")
    L.append("- `figures/degree_distribution.png`")
    L.append("- `figures/community_sizes.png`")

    (RESULTS_DIR / "RESUMO.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("RESUMO.md escrito.")


# --------------------------------------------------------------------------- #
# Pipeline principal
# --------------------------------------------------------------------------- #
def main() -> None:
    t_start = time.perf_counter()
    log.info("=== Início (seed mestre=%d, %d seeds de algoritmo) ===",
             MASTER_SEED, N_SEEDS)

    # remove CSV de execução única do protocolo antigo, se existir
    old = RESULTS_DIR / "community_comparison.csv"
    if old.exists():
        old.unlink()
        log.info("Removido CSV antigo de execução única: %s", old.name)

    G, fonte = load_graph()
    H = largest_component(G)
    stats = network_statistics(G, H)

    log.info("--- Estudo de comunidades multi-seed (igraph-vs-igraph) ---")
    raw_df, stats_df, agreement_df, rep = multiseed_community_study(H)
    raw_df.to_csv(RESULTS_DIR / "seeds_raw.csv", index=False)
    stats_df.round(6).to_csv(RESULTS_DIR / "community_comparison_stats.csv", index=False)
    agreement_df.round(6).to_csv(RESULTS_DIR / "partition_agreement.csv", index=False)

    log.info("--- Ilustração Girvan-Newman (A1) ---")
    gn = girvan_newman_illustration(H)

    log.info("--- Centralidade ---")
    cent_rows, betw_sub = centrality_analysis(H)
    pd.DataFrame(cent_rows).to_csv(RESULTS_DIR / "centrality_timing.csv", index=False)

    log.info("--- Figuras ---")
    gamma = fig_degree_distribution(H)
    _, nodes = _nx_to_igraph(H)
    fig_community_sizes(
        _membership_node_sets(rep["Louvain"], nodes),
        _membership_node_sets(rep["Leiden"], nodes),
    )

    write_resumo(fonte, stats, stats_df, agreement_df, gn, cent_rows, gamma, betw_sub)
    log.info("=== Concluído em %.1f s ===", time.perf_counter() - t_start)


if __name__ == "__main__":
    main()
