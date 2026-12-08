# LMIC new-dataset classifier — TF-IDF + Logistic Regression baseline

Classifies PubMed articles from Filter B as eligible / not eligible (human health, LMIC data collection, new dataset).

| File | Role |
|---|---|
| `tfidf_logreg_baseline.ipynb` | Full analysis: preprocessing, nested CV, learning curves, threshold, error analysis, final model |
| `lmic/modeling.py` | Pipeline, grid, metrics, nested-CV protocol (reuse it for the other models) |
| `lmic/pubmed.py` | Fetches titles/abstracts from PubMed (E-utilities) |
| `lmic/predict.py` | `load_model`, `classify_articles` |
| `classify_batch.py` | Batch classification of PMID lists → CSV (resumable, refuses >5,000 PMIDs without `--full`) |
| `data/annotations.csv` | Manual labels (copy of "Ml papers - Feuille 1.csv": pmid, url, empty, label) |
| `data/validation_sample_pmids.txt` | 100 new random PMIDs (seed 2026, training PMIDs excluded) to annotate blind |
| `outputs/` | Figures and tables for reporting |

## Setup
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m ipykernel install --user --name lmic-venv
```
