"""Shared scaffold cross-validation for Tox21 traditional ML.

Baseline and HPO use the same endpoint-specific folds and scoring logic.
This module deliberately accepts development data only. Final holdout
training and evaluation belong in evaluation.py.
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .models import make_model


def evaluate_endpoint_cv(
    train_df,
    X_train_all,
    target,
    folds,
    model_name,
    *,
    params=None,
    random_state,
    n_jobs=2,
):
    """Train a fresh model per fold and return one metric row per fold.

    folds: sequence of (training, validation) positional index pairs into
    the original development DataFrame, as returned by make_endpoint_cv_folds.
    Missing labels are excluded when generating folds. Invalid folds raise
    rather than reducing the number of folds used to compare configurations.
    """
    if not train_df.index.is_unique or not X_train_all.index.equals(train_df.index):
        raise ValueError("Development features and labels must have identical, unique indices.")
    if not train_df[target].dropna().isin([0, 1]).all():
        raise ValueError(f"{target}: labels must be binary or missing.")
    if train_df["scaffold"].isna().any():
        raise ValueError("Missing scaffold IDs in development data.")

    folds = tuple(folds)
    labeled = np.flatnonzero(train_df[target].notna().to_numpy())
    if len(folds) < 2 or not np.array_equal(
        np.sort(np.concatenate([va for _, va in folds])), labeled
    ):
        raise ValueError(f"{target}: invalid validation coverage.")
    # Validate all folds before starting any model fitting.
    for fold, (tr, va) in enumerate(folds, start=1):
        expected_tr = np.setdiff1d(labeled, va)
        if not np.array_equal(np.sort(tr), expected_tr):
            raise ValueError(f"{target}, fold {fold}: invalid training partition.")
        if not set(train_df.iloc[tr]["scaffold"]).isdisjoint(train_df.iloc[va]["scaffold"]):
            raise ValueError(f"{target}, fold {fold}: scaffold overlap.")
        for idx in (tr, va):
            if train_df.iloc[idx][target].nunique() != 2:
                raise ValueError(f"{target}, fold {fold}: ROC-AUC requires both classes.")

    rows = []
    for fold, (tr_idx, va_idx) in enumerate(folds, start=1):
        X_tr, X_val = X_train_all.iloc[tr_idx], X_train_all.iloc[va_idx]
        y_tr = train_df.iloc[tr_idx][target].astype(int).to_numpy()
        y_val = train_df.iloc[va_idx][target].astype(int).to_numpy()

        model = make_model( # 매 fold마다 fresh model 생성, LR의 scaler도 매번 해당 training fold에서만 fit되므로 data leakage를 방지
            model_name, params=params, random_state=random_state, n_jobs=n_jobs
        )
        start = perf_counter()
        model.fit(X_tr, y_tr)
        fit_seconds = perf_counter() - start    # 시간 측정
        start = perf_counter()
        y_prob = model.predict_proba(X_val)[:, 1]
        roc_auc = roc_auc_score(y_val, y_prob)
        ap = average_precision_score(y_val, y_prob)
        score_seconds = perf_counter() - start
        rows.append({
            "model": model_name,
            "target": target,
            "fold": fold,
            "train_n": len(y_tr),
            "val_n": len(y_val),
            "roc_auc": roc_auc,
            "ap": ap,
            "fit_seconds": fit_seconds,
            "score_seconds": score_seconds,
        })

    return pd.DataFrame(rows)


def summarize_cv_scores(fold_results_df):
    """Summarize folds for one configuration per (model, endpoint).

    Each fold receives equal weight, as in the original RF tuner.
    Standard deviations use ddof=1 (pandas default).
    """
    if fold_results_df.empty or fold_results_df.duplicated(["model", "target", "fold"]).any():
        raise ValueError("Expected one result per model, endpoint and fold.")
    return (
        fold_results_df.groupby(["model", "target"], sort=False, as_index=False)
        .agg(
            n_folds=("fold", "size"),
            cv_roc_auc_mean=("roc_auc", "mean"),
            cv_roc_auc_std=("roc_auc", "std"),
            cv_ap_mean=("ap", "mean"),
            cv_ap_std=("ap", "std"),
            fit_seconds_total=("fit_seconds", "sum"),
            score_seconds_total=("score_seconds", "sum"),
        )
    )
