"""Classify PubMed articles in batches with the saved TF-IDF + Logistic Regression model.

Usage
-----
# 1) Validation on an independent, annotated sample (recommended first step):
python classify_batch.py --pmids data/validation_sample_pmids.txt --out outputs/validation_predictions.csv

# 2) Full run on the ~311k Filter B PMIDs -- only after step 1 has been checked:
python classify_batch.py --pmids ../all_pmids.txt --out outputs/predictions_filter_b.csv --full

The output CSV is written batch by batch and the script resumes where it stopped
(PMIDs already present in --out are skipped).
"""
import argparse
import os
from pathlib import Path

import pandas as pd

from lmic.predict import classify_articles, load_model
from lmic.pubmed import fetch_pubmed

SAFETY_LIMIT = 5000  # refuse larger runs unless --full is given


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pmids", required=True, help="text file, one PMID per line")
    ap.add_argument("--out", required=True, help="output CSV")
    ap.add_argument("--model", default="models/tfidf_logreg.joblib")
    ap.add_argument("--batch-size", type=int, default=500, help="PMIDs per PubMed request")
    ap.add_argument("--full", action="store_true",
                    help=f"allow runs larger than {SAFETY_LIMIT} PMIDs")
    args = ap.parse_args()

    pmids = [int(l) for l in Path(args.pmids).read_text().split() if l.strip()]
    if len(pmids) > SAFETY_LIMIT and not args.full:
        raise SystemExit(f"{len(pmids)} PMIDs > {SAFETY_LIMIT}. Validate the model on an "
                         "independent annotated sample first, then re-run with --full.")

    bundle = load_model(args.model)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set(pd.read_csv(out, usecols=["pmid"])["pmid"]) if out.exists() else set()
    todo = [p for p in pmids if p not in done]
    print(f"{len(pmids)} PMIDs, {len(done)} already done, {len(todo)} to classify "
          f"(threshold={bundle['threshold']:.3f})")

    api_key = os.environ.get("NCBI_API_KEY")  # optional: raises NCBI rate limit to 10 req/s
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start:start + args.batch_size]
        articles = fetch_pubmed(batch, batch_size=args.batch_size, api_key=api_key,
                                sleep=0.12 if api_key else 0.4, verbose=False)
        missing = sorted(set(batch) - set(articles["pmid"]))
        preds = classify_articles(articles, bundle)
        if missing:  # keep track of PMIDs PubMed did not return
            preds = pd.concat([preds, pd.DataFrame({"pmid": missing})], ignore_index=True)
        preds.to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"  {min(start + args.batch_size, len(todo))}/{len(todo)} "
              f"(missing from PubMed in this batch: {len(missing)})")


if __name__ == "__main__":
    main()
