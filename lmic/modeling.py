"""Model definition, metrics and evaluation helpers shared by the notebook and the batch script.

The same protocol (outer folds, metrics, threshold rule) must be reused for the other
models we will compare later, so it lives here rather than inside the notebook.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42


# --------------------------------------------------------------------------- text input
def build_text(title, abstract):
    """Model input = title + abstract. Missing parts become empty strings."""
    title = "" if pd.isna(title) else str(title)
    abstract = "" if pd.isna(abstract) else str(abstract)
    return f"{title}. {abstract}".strip()


def build_texts(df):
    return [build_text(t, a) for t, a in zip(df["title"], df["abstract"])]


# --------------------------------------------------------------------------- model
def make_pipeline():
    """TF-IDF + Logistic Regression.

    - stop_words=None: scikit-learn's English stop list removes negations
      ("no", "not", "without") which matter here ("no new data were collected").
    - lowercase + unicode accent stripping only; geographic terms are kept untouched.
    - sublinear_tf dampens very repeated words in long abstracts.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True, strip_accents="unicode", stop_words=None, sublinear_tf=True,
        )),
        ("clf", LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
    ])


# A deliberately small grid: 2 x 2 x 2 x 3 x 2 = 48 combinations.
PARAM_GRID = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "tfidf__max_features": [None, 5000],
    "clf__C": [0.1, 1.0, 10.0],
    "clf__class_weight": [None, "balanced"],
}

# Hyperparameters are selected on PR-AUC (threshold-free ranking quality);
# the decision threshold is tuned separately, favouring recall (see select_threshold).
INNER_SCORING = "average_precision"


def make_search(n_splits=5, n_jobs=-1):
    inner_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    return GridSearchCV(make_pipeline(), PARAM_GRID, scoring=INNER_SCORING,
                        cv=inner_cv, n_jobs=n_jobs, refit=True)


# --------------------------------------------------------------------------- metrics
def compute_metrics(y_true, proba, threshold=0.5):
    y_pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "f2": fbeta_score(y_true, y_pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def summarize(metrics_df):
    """Mean and standard deviation across folds."""
    return metrics_df.agg(["mean", "std"]).T


# --------------------------------------------------------------------------- threshold
def select_threshold(y_true, proba, method="f2", min_recall=0.90):
    """Choose a decision threshold from validation probabilities.

    method="f2":     threshold maximising F2 (recall weighted 4x more than precision).
    method="recall": highest threshold whose recall >= min_recall (best precision
                     under a recall constraint).
    Must only ever be called on data that is NOT used for the final evaluation.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # align with thresholds
    if method == "f2":
        f2 = 5 * precision * recall / np.clip(4 * precision + recall, 1e-12, None)
        return float(thresholds[np.argmax(f2)])
    if method == "recall":
        ok = np.where(recall >= min_recall)[0]
        return float(thresholds[ok.max()]) if len(ok) else float(thresholds.min())
    raise ValueError(method)


def inner_threshold(estimator, X, y, cv, method="f2", min_recall=0.90):
    """Threshold from out-of-fold probabilities on the (outer) training set only."""
    proba = cross_val_predict(clone(estimator), X, y, cv=cv, method="predict_proba")[:, 1]
    return select_threshold(y, proba, method=method, min_recall=min_recall)


# --------------------------------------------------------------------------- nested CV
def nested_cv(X, y, outer_cv, threshold_method="f2", min_recall=0.90, n_jobs=-1, verbose=True):
    """Nested cross-validation.

    For every outer fold, on the outer-training part only:
      1. GridSearchCV (inner stratified 5-fold) picks the hyperparameters;
      2. the decision threshold is selected from inner out-of-fold probabilities.
    The outer-test part is used once, for evaluation. TF-IDF is refitted inside
    each fit, so the vocabulary/IDF never see the test documents (no leakage).
    """
    X, y = np.asarray(X, dtype=object), np.asarray(y)
    oof_proba = np.full(len(y), np.nan)
    oof_fold = np.full(len(y), -1)
    oof_thr = np.full(len(y), np.nan)
    rows, folds, inner = [], [], []

    for k, (tr, te) in enumerate(outer_cv.split(X, y)):
        search = make_search(n_jobs=n_jobs).fit(X[tr], y[tr])
        # Inner out-of-fold probabilities (outer-training data only) -> threshold.
        inner_proba = cross_val_predict(clone(search.best_estimator_), X[tr], y[tr],
                                        cv=search.cv, method="predict_proba")[:, 1]
        thr = select_threshold(y[tr], inner_proba, method=threshold_method, min_recall=min_recall)
        proba = search.predict_proba(X[te])[:, 1]
        inner.append({"fold": k, "train_idx": tr, "test_idx": te, "inner_proba": inner_proba,
                      "test_proba": proba, "params": search.best_params_})

        oof_proba[te], oof_fold[te], oof_thr[te] = proba, k, thr
        for name, t in [("default_0.5", 0.5), ("tuned", thr)]:
            rows.append({"fold": k, "threshold_type": name, "threshold": t,
                         **compute_metrics(y[te], proba, t)})
        folds.append({"fold": k, "n_train": len(tr), "n_test": len(te),
                      "n_pos_test": int(y[te].sum()), "inner_pr_auc": search.best_score_,
                      "threshold": thr, **search.best_params_})
        if verbose:
            print(f"fold {k}: inner PR-AUC={search.best_score_:.3f}  threshold={thr:.3f}  "
                  f"params={search.best_params_}")

    return {
        "metrics": pd.DataFrame(rows),
        "folds": pd.DataFrame(folds),
        "oof_proba": oof_proba,
        "oof_fold": oof_fold,
        "oof_threshold": oof_thr,
        "inner": inner,
    }


# --------------------------------------------------------------------------- learning curve
def learning_curve_fixed(X, y, outer_cv, params, sizes, n_repeats=10, seed=RANDOM_STATE):
    """Train on stratified subsamples of each outer-training fold, evaluate on the
    same outer-test folds. Hyperparameters are fixed (`params`) and threshold = 0.5,
    so the curve isolates the effect of the number of training articles."""
    X, y = np.asarray(X, dtype=object), np.asarray(y)
    rng = np.random.default_rng(seed)
    rows = []
    for k, (tr, te) in enumerate(outer_cv.split(X, y)):
        for n in sizes:
            n_eff = min(n, len(tr))
            # At the maximum size every repetition would be identical: run it once.
            reps = 1 if n_eff == len(tr) else n_repeats
            for r in range(reps):
                sub = _stratified_subsample(y[tr], n_eff, rng)
                model = make_pipeline().set_params(**params).fit(X[tr][sub], y[tr][sub])
                proba = model.predict_proba(X[te])[:, 1]
                rows.append({"fold": k, "repeat": r, "n_train": n_eff,
                             **compute_metrics(y[te], proba, 0.5)})
    return pd.DataFrame(rows)


def _stratified_subsample(y, n, rng):
    """Indices of a subsample of size n keeping the class proportions of y."""
    if n >= len(y):
        return np.arange(len(y))
    idx = []
    classes = np.unique(y)
    n_per = {c: int(round(n * np.mean(y == c))) for c in classes}
    n_per[classes[-1]] = n - sum(n_per[c] for c in classes[:-1])  # exact total
    for c in classes:
        idx.extend(rng.choice(np.where(y == c)[0], size=n_per[c], replace=False))
    return np.array(idx)


# --------------------------------------------------------------------------- interpretability
def top_coefficients(pipeline, n=25):
    """Most positive (-> eligible) and most negative (-> not eligible) n-grams."""
    vocab = pipeline.named_steps["tfidf"].get_feature_names_out()
    coef = pipeline.named_steps["clf"].coef_.ravel()
    order = np.argsort(coef)
    neg = pd.DataFrame({"term": vocab[order[:n]], "coef": coef[order[:n]]})
    pos = pd.DataFrame({"term": vocab[order[::-1][:n]], "coef": coef[order[::-1][:n]]})
    return pos, neg


def confusion(y_true, proba, threshold):
    return confusion_matrix(y_true, (proba >= threshold).astype(int), labels=[0, 1])


def clean_params(params):
    """Convert hyperparameters read back from a DataFrame (NaN, numpy floats) to sklearn-ready values."""
    out = {}
    for k, v in params.items():
        if v is None or (isinstance(v, float) and np.isnan(v)):
            v = None
        elif k in ("tfidf__min_df", "tfidf__max_features"):
            v = int(v)
        out[k] = v
    return out
