# Open model lineage: who seeds open AI?

Data and code for the preprint **"Who Seeds Open AI? A Census of 3.27 Million Hugging Face Models Shows the Ecosystem Moving from US to Chinese Roots"** (Akil Hassane, November 2026).

The complete public model listing of the Hugging Face Hub was crawled on 26 November 2026 (3,271,721 models). The family tree was rebuilt from the `base_model` metadata of every model card: 986,945 parent links, 950,468 derivative models, 47,750 roots. Every derivative was then traced to its root, and every root to the organisation that released it and that organisation's headquarters country.

## Main results

- Alibaba, Meta and Google are the roots of 55.0% of all derivative models. The Gini coefficient over root organisations is 0.975.
- Among accounts uploading derivatives, the share building on US roots fell from 64.7% (2023) to 35.7% (2026). The share building on Chinese roots rose from 1.3% to 41.3%. The crossover holds when counting models, accounts, or models capped at 10 per account and family per month.
- Chinese-rooted derivatives receive 49.0% of last-month derivative downloads. US-rooted ones receive 23.5%.
- 29.8% to 38.3% of descendants of Llama 3.x models declare a permissive licence such as Apache-2.0 or MIT.

## Contents

| Path | What |
|---|---|
| `code/01_crawl_hub.py` | Crawls the full model listing (resumable) |
| `code/02_graph.py` | Builds nodes and parent links from `base_model:` tags |
| `code/03_roots.py` | Resolves every model to its root(s) and depth |
| `code/04_analyse.py` | Organisation and country attribution, time series, concentration, licences |
| `code/root_orgs.csv` | Hand-made mapping of publisher namespaces to organisation and country |
| `code/05_figures.py`, `06_extra.py`, `07_tables.py` | Figures, extra numbers, tables |
| `results/` | All aggregates quoted in the paper (`summary.json`, `extra.json`, CSVs) |
| `figures/` | Figures (PNG and PDF) |
| `paper/` | The preprint |

The per-model lineage graph (`nodes.csv.gz`, `edges.csv.gz`, `roots_of.csv.gz`) is too large for this repository. It is in the Zenodo record and in the Hugging Face dataset linked below.

## Reproduce

```
python code/01_crawl_hub.py data/hub
python code/02_graph.py data
python code/03_roots.py data
python code/04_analyse.py
python code/05_figures.py
```

A new crawl gives a newer snapshot, so the numbers will differ.

## Licence

Data: CC BY 4.0. Code: MIT. Model metadata comes from the public Hugging Face Hub API.
