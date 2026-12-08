"""Load the saved model and classify new articles."""
import joblib
import pandas as pd

from .modeling import build_texts


def load_model(path):
    """Returns the saved bundle: {'pipeline', 'threshold', 'params', ...}."""
    return joblib.load(path)


def classify_articles(df, bundle, threshold=None):
    """Classify articles given a DataFrame with columns pmid, title, abstract.

    Returns pmid, probability of being eligible, binary prediction (1 = eligible)
    and a flag for articles without abstract (prediction based on title only,
    hence less reliable).
    """
    thr = bundle["threshold"] if threshold is None else threshold
    proba = bundle["pipeline"].predict_proba(build_texts(df))[:, 1]
    return pd.DataFrame({
        "pmid": df["pmid"].values,
        "proba_eligible": proba,
        "pred_eligible": (proba >= thr).astype(int),
        "no_abstract": df["abstract"].fillna("").str.len().eq(0).values,
    })
