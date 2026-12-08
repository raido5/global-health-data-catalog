"""V2 / V3 pipelines and a common evaluation protocol for V1, V2 and V3.

V1 (lmic/modeling.py) is imported unchanged. Every version is evaluated with the same
outer folds, the same inner CV, the same hyperparameter budget (48 combinations, selected
on PR-AUC) and the same threshold rules.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, fbeta_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from . import modeling as v1
from .features import handcrafted_feature_names, handcrafted_features

RANDOM_STATE = v1.RANDOM_STATE
RECALL_TARGETS = (0.90, 0.95, 0.98)
INPUT_COLUMNS = ["title", "abstract", "pub_types", "text"]


# --------------------------------------------------------------------------- pipelines
def _tfidf(**kw):
    # Same text settings as V1: no stop-word removal (keeps negations), accents stripped.
    return TfidfVectorizer(lowercase=True, strip_accents="unicode", stop_words=None,
                           sublinear_tf=True, **kw)


def _hand():
    return FunctionTransformer(handcrafted_features, feature_names_out=handcrafted_feature_names)


def _clf():
    return LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)


def make_pipeline_v2():
    """V1 text representation (TF-IDF on title + abstract) + handcrafted hints."""
    features = ColumnTransformer([
        ("tfidf", _tfidf(), "text"),
        ("hand", _hand(), ["title", "abstract", "pub_types"]),
    ])
    return Pipeline([("features", features), ("clf", _clf())])


def make_pipeline_v3():
    """Separate TF-IDF for title and abstract + handcrafted hints."""
    features = ColumnTransformer([
        ("tfidf_title", _tfidf(ngram_range=(1, 2), min_df=1), "title"),
        ("tfidf_abstract", _tfidf(), "abstract"),
        ("hand", _hand(), ["title", "abstract", "pub_types"]),
    ])
    return Pipeline([("features", features), ("clf", _clf())])


# Same 48-combination budget as V1; for V3 the grid applies to the abstract vectorizer
# (the short title vectorizer is fixed: uni+bigrams, min_df=1).
_CLF_GRID = {"clf__C": [0.1, 1.0, 10.0], "clf__class_weight": [None, "balanced"]}
_TFIDF_GRID = {"ngram_range": [(1, 1), (1, 2)], "min_df": [1, 2], "max_features": [None, 5000]}

PARAM_GRID_V2 = {**{f"features__tfidf__{k}": v for k, v in _TFIDF_GRID.items()}, **_CLF_GRID}
PARAM_GRID_V3 = {**{f"features__tfidf_abstract__{k}": v for k, v in _TFIDF_GRID.items()}, **_CLF_GRID}

VERSIONS = {
    "V1": {"make": v1.make_pipeline, "grid": v1.PARAM_GRID, "input": "text"},
    "V2": {"make": make_pipeline_v2, "grid": PARAM_GRID_V2, "input": "frame"},
    "V3": {"make": make_pipeline_v3, "grid": PARAM_GRID_V3, "input": "frame"},
}


def model_input(df, version):
    """V1 takes the raw text array; V2/V3 take a DataFrame with title/abstract/pub_types/text."""
    if VERSIONS[version]["input"] == "text":
        return df["text"].to_numpy(dtype=object)
    return df[INPUT_COLUMNS].reset_index(drop=True)


def make_search(version, n_jobs=-1):
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    spec = VERSIONS[version]
    return GridSearchCV(spec["make"](), spec["grid"], scoring="average_precision",
                        cv=inner_cv, n_jobs=n_jobs, refit=True)


# --------------------------------------------------------------------------- thresholds
def threshold_max_precision(y_true, proba, min_recall):
    """Threshold maximising precision subject to recall >= min_recall (ties -> highest threshold).

    Always feasible: the lowest threshold gives recall = 1.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    ok = recall >= min_recall
    best = np.flatnonzero(ok & (precision >= precision[ok].max() - 1e-12))
    return float(thresholds[best].max())


def rule_thresholds(y_inner, inner_proba, targets=RECALL_TARGETS):
    """All threshold rules, computed from inner (validation) probabilities only."""
    out = {"0.5 (default)": 0.5, "max F2 (V1 rule)": v1.select_threshold(y_inner, inner_proba, "f2")}
    out.update({f"max precision | recall ≥ {t:.0%}": threshold_max_precision(y_inner, inner_proba, t)
                for t in targets})
    return out


# --------------------------------------------------------------------------- metrics
def metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "pr_auc": average_precision_score(y_true, proba),
        "eliminated_pct": 100 * (1 - pred.mean()),  # share of articles the filter would discard
    }


def _take(X, idx):
    return X.iloc[idx].reset_index(drop=True) if isinstance(X, pd.DataFrame) else X[idx]


# --------------------------------------------------------------------------- nested CV
def nested_cv(version, df, y, outer_cv, n_jobs=-1, verbose=True):
    """Nested CV for one version. Returns per-fold metrics for every threshold rule,
    out-of-fold probabilities and the selected hyperparameters."""
    X, y = model_input(df, version), np.asarray(y)
    oof = np.full(len(y), np.nan)
    rows, folds, thr_by_fold = [], [], {}
    for k, (tr, te) in enumerate(outer_cv.split(np.zeros(len(y)), y)):
        search = make_search(version, n_jobs=n_jobs).fit(_take(X, tr), y[tr])
        inner_proba = cross_val_predict(clone(search.best_estimator_), _take(X, tr), y[tr],
                                        cv=search.cv, method="predict_proba")[:, 1]
        test_proba = search.predict_proba(_take(X, te))[:, 1]
        oof[te] = test_proba
        thr_by_fold[k] = rule_thresholds(y[tr], inner_proba)
        for rule, t in thr_by_fold[k].items():
            rows.append({"version": version, "fold": k, "rule": rule, "threshold": t,
                         **metrics(y[te], test_proba, t)})
        folds.append({"version": version, "fold": k, "inner_pr_auc": search.best_score_,
                      "best_params": search.best_params_,
                      **{p.split("__")[-1] if p.startswith("clf") else p.split("__", 2)[-1]: v
                         for p, v in search.best_params_.items()}})
        if verbose:
            print(f"{version} fold {k}: inner PR-AUC={search.best_score_:.3f}")
    return {"metrics": pd.DataFrame(rows), "folds": pd.DataFrame(folds), "oof_proba": oof,
            "thresholds": thr_by_fold}


def fold_indices(outer_cv, y):
    return [te for _, te in outer_cv.split(np.zeros(len(y)), y)]


# --------------------------------------------------------------------------- learning curve
def learning_curve(version, df, y, outer_cv, params, sizes, n_repeats=10, min_recall=0.90,
                   seed=RANDOM_STATE):
    """Stratified subsamples of each outer-training fold, same outer-test folds.

    Hyperparameters fixed (`params`); the decision threshold is re-selected inside every
    subsample (inner 5-fold OOF, max precision | recall >= min_recall), so the curve reflects
    the whole procedure, not only the ranking.
    """
    X, y = model_input(df, version), np.asarray(y)
    rng = np.random.default_rng(seed)
    make = VERSIONS[version]["make"]
    rows = []
    for k, (tr, te) in enumerate(outer_cv.split(np.zeros(len(y)), y)):
        for n in sizes:
            n_eff = min(n, len(tr))
            for r in range(1 if n_eff == len(tr) else n_repeats):
                sub = tr[v1._stratified_subsample(y[tr], n_eff, rng)]
                model = make().set_params(**params)
                inner_cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + r)
                inner_p = cross_val_predict(model, _take(X, sub), y[sub], cv=inner_cv,
                                            method="predict_proba")[:, 1]
                thr = threshold_max_precision(y[sub], inner_p, min_recall)
                proba = clone(model).fit(_take(X, sub), y[sub]).predict_proba(_take(X, te))[:, 1]
                rows.append({"version": version, "fold": k, "repeat": r, "n_train": n_eff,
                             **metrics(y[te], proba, thr)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- final model
def fit_final(version, df, y, min_recall=0.95):
    """Grid search on all annotated data + threshold from 5-fold OOF probabilities."""
    X = model_input(df, version)
    search = make_search(version).fit(X, y)
    inner = cross_val_predict(clone(search.best_estimator_), X, y, cv=search.cv,
                              method="predict_proba")[:, 1]
    return {"pipeline": search.best_estimator_, "params": search.best_params_,
            "threshold": threshold_max_precision(y, inner, min_recall),
            "threshold_rule": f"max precision | recall >= {min_recall:.0%} (5-fold OOF, all data)",
            "version": version, "input_columns": INPUT_COLUMNS}


def classify(df, bundle):
    """Classify articles (DataFrame with pmid, title, abstract, pub_types) with a V2/V3 bundle."""
    frame = df.copy()
    frame["pub_types"] = frame.get("pub_types", pd.Series("", index=frame.index)).fillna("")
    frame["text"] = v1.build_texts(frame)
    proba = bundle["pipeline"].predict_proba(model_input(frame, bundle["version"]))[:, 1]
    return pd.DataFrame({"pmid": frame["pmid"].values, "proba_eligible": proba,
                         "pred_eligible": (proba >= bundle["threshold"]).astype(int)})
