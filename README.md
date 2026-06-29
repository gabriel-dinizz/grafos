# Dos algoritmos clássicos às redes neurais em grafos

Artigo científico e experimento computacional reprodutível sobre **análise
estrutural de redes complexas**: limites e fronteiras dos métodos clássicos
(centralidade e detecção de comunidades) na transição rumo às redes neurais em
grafos.

**Autor:** Gabriel Diniz Cremel (Uniavan, Balneário Camboriú, SC, Brasil)

## Estrutura do repositório

| Caminho | Conteúdo |
|---------|----------|
| `main.tex` | Artigo completo em LaTeX (duas colunas, bibliografia IEEE inline) |
| `main.pdf` | PDF compilado do artigo |
| `experiment.py` | Experimento computacional reprodutível |
| `requirements.txt` | Dependências Python do experimento |
| `results/` | Saídas numéricas do experimento (CSV) e `RESUMO.md` |
| `figures/` | Figuras geradas (distribuição de grau, tamanhos de comunidade) |
| `.vscode/settings.json` | Configuração do LaTeX Workshop (PATH do MacTeX) |

Arquivos ignorados pelo Git (`.gitignore`): ambiente virtual `.venv/`, cache do
dataset `data/`, e artefatos de build do LaTeX.

## Como compilar o artigo

Requer uma distribuição TeX (ex.: MacTeX / TeX Live). A bibliografia é inline
(`thebibliography`), então não há passo de BibTeX.

```bash
latexmk -pdf main.tex
# ou, sem latexmk:
pdflatex main.tex && pdflatex main.tex
```

## Como reproduzir o experimento

Python 3.11+. Todas as sementes são fixas para reprodutibilidade total.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python experiment.py
```

O script roda de ponta a ponta com um único comando. Ele baixa o dataset
**CA-GrQc** (SNAP, co-autoria arXiv GR-QC) com cache local; se o download
falhar, usa um grafo sintético Barabási-Albert como fallback (registrado no
resumo). Saídas geradas:

- `results/community_comparison_stats.csv` — Louvain vs Leiden, média ± desvio-padrão sobre 20 sementes.
- `results/seeds_raw.csv` — valores brutos por (algoritmo, seed).
- `results/centrality_timing.csv` — tempo de cada métrica de centralidade.
- `results/partition_agreement.csv` — NMI e ARI entre Louvain e Leiden.
- `results/RESUMO.md` — resumo legível, mapeando cada número às afirmações do artigo.
- `figures/degree_distribution.png`, `figures/community_sizes.png`.

## Protocolo experimental (rigor intermediário)

- **Comparação de tempo justa:** Louvain (`community_multilevel`) e Leiden
  (`community_leiden`, objetivo de modularidade) rodam na mesma biblioteca em C
  (python-igraph), medindo o algoritmo e não a linguagem.
- **Estatística:** 20 sementes por algoritmo; média ± desvio-padrão (ddof=1).
- **Centralidade:** determinística, medida uma vez (degree, closeness,
  betweenness, PageRank) via networkx.

## Principais achados (honestos)

- **A1 (escalabilidade):** Girvan-Newman é da ordem de 10³ vezes mais lento que
  Louvain mesmo numa rede minúscula; inviável no grafo completo.
- **A2 (desconexão no Louvain):** rara, porém real. Em 1 das 20 sementes o
  Louvain gerou 1 comunidade desconexa (0,05 ± 0,22). O protocolo multi-semente
  revelou o efeito que uma execução única ocultaria.
- **A3 (correções do Leiden):** modularidade estritamente maior e zero
  comunidades desconexas em todas as execuções. Na comparação justa, porém,
  Leiden foi ~3,6x mais lento que Louvain nesta rede de porte modesto: a
  vantagem está na qualidade e na conectividade garantida, não na velocidade.
- **Custo de centralidade:** betweenness/degree da ordem de 3 × 10⁴, ilustrando
  por que a fronteira atual migra para aproximação e amostragem.

**Limitação:** os achados referem-se a uma única rede empírica (CA-GrQc).
Generalização exigiria múltiplas redes e benchmarks com ground-truth (ex.: LFR).

## Licença

Licenciamento duplo:

- **Código** (`experiment.py` e scripts): [MIT](LICENSE).
- **Texto do artigo e figuras** (`main.tex`, `main.pdf`, `figures/`):
  Creative Commons Atribuição 4.0 Internacional
  ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)).

Em ambos os casos, basta citar o autor (Gabriel Diniz Cremel) ao reutilizar.
