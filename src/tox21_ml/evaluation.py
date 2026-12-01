"""Final training and independent holdout scoring for Tox21 traditional ML.

Training and holdout prediction are separate operations. Both reuse the raw
combined feature layout and the same model factory as baseline and HPO.
"""

from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import DESCRIPTOR_COLS
from .models import N_FP_BITS, make_model


def _validate_partition(df, X, target_cols): # Feature 및 label 검증
    """Check feature/label alignment and endpoint labels before fitting/scoring."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a feature DataFrame with the original column order.")
    if not df.index.is_unique or not X.index.equals(df.index):
        raise ValueError("Features and labels must have identical, unique row indices.")
    expected_cols = [f"fp_{i}" for i in range(N_FP_BITS)] + DESCRIPTOR_COLS
    if X.columns.tolist() != expected_cols:
        raise ValueError("Unexpected combined feature layout.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Non-finite features.")
    if not df["canonical_smiles"].is_unique or df["canonical_smiles"].isna().any():
        raise ValueError("Molecule identifiers must be unique and nonmissing.")
    if df["scaffold"].isna().any():
        raise ValueError("Missing scaffold identifiers.")
    for target in target_cols:
        labels = df[target].dropna()
        if not labels.isin([0, 1]).all() or labels.nunique() != 2:
            raise ValueError(f"{target}: expected both binary classes among valid labels.")


def train_final_models( # 전체 development 데이터 학습
    train_df, X_train_all, target_cols, best_params_by_model, *,
    random_state, n_jobs=2,
):
    """Fit one fresh model per algorithm/endpoint using all labeled development rows.

    No validation, test data, early stopping, CV or parameter search is used.
    Returns a training summary and a nested dict: fitted_models[model][target].
    The LR pipeline is retained intact, including its fitted descriptor scaler.
    """
    target_cols = list(target_cols)
    if not target_cols or len(set(target_cols)) != len(target_cols):
        raise ValueError("Expected nonempty, unique endpoint names.")
    _validate_partition(train_df, X_train_all, target_cols)
    if not best_params_by_model:
        raise ValueError("No frozen model configurations.")
    # Validate all configuration keys before training.
    for model_name, by_target in best_params_by_model.items():
        if model_name not in ("LR", "RF", "LightGBM") or set(by_target) != set(target_cols):
            raise ValueError(f"Incomplete or unexpected configuration: {model_name}")
        if any(not isinstance(p, dict) for p in by_target.values()):
            raise ValueError(f"{model_name}: parameters must be dictionaries.")

    rows, fitted_models = [], {}
    for model_name, by_target in best_params_by_model.items():
        fitted_models[model_name] = {}
        for target in target_cols:
            mask = train_df[target].notna()
            X_tr = X_train_all.loc[mask]
            y_tr = train_df.loc[mask, target].astype(int).to_numpy()
            model = make_model(model_name, params=by_target[target],
                               random_state=random_state, n_jobs=n_jobs)
            start = perf_counter()
            model.fit(X_tr, y_tr)
            elapsed = perf_counter() - start
            if not np.array_equal(model.classes_, [0, 1]):
                raise ValueError(f"Unexpected class ordering: {model_name} | {target}")
            fitted_models[model_name][target] = model
            rows.append({"model": model_name, "target": target,
                         "n_train": len(y_tr), "n_positive": int(y_tr.sum()),
                         "n_negative": int(len(y_tr) - y_tr.sum()),
                         "fit_seconds": elapsed})
            print(f"{model_name} | {target}: fitted ({len(y_tr)} samples, {elapsed:.2f}s)", flush=True)
    return pd.DataFrame(rows), fitted_models


def evaluate_on_holdout(test_df, X_test_all, target_cols, fitted_models):
    """Score already-fitted models. Never fits or changes a model.

    Returns endpoint-level ROC-AUC/AP and molecule-level predictions for valid
    endpoint labels. Single-class endpoints raise instead of silently changing
    the macro-average endpoint set.
    """
    target_cols = list(target_cols)
    if not target_cols or len(set(target_cols)) != len(target_cols) or not fitted_models:
        raise ValueError("Expected nonempty endpoints and fitted models.")
    _validate_partition(test_df, X_test_all, target_cols)
    for model_name, by_target in fitted_models.items():
        if set(by_target) != set(target_cols):
            raise ValueError(f"Incomplete fitted models: {model_name}")
        for target, model in by_target.items():
            if not np.array_equal(model.classes_, [0, 1]):
                raise ValueError(f"Unexpected class ordering: {model_name} | {target}")
    rows, predictions = [], []
    for model_name, by_target in fitted_models.items():
        for target in target_cols:
            mask = test_df[target].notna()
            X_te = X_test_all.loc[mask]
            y_te = test_df.loc[mask, target].astype(int).to_numpy()
            start = perf_counter()
            y_prob = by_target[target].predict_proba(X_te)[:, 1]
            if y_prob.shape != y_te.shape or not np.isfinite(y_prob).all() or not ((y_prob >= 0) & (y_prob <= 1)).all():
                raise ValueError(f"Invalid prediction probabilities: {model_name} | {target}")
            roc = roc_auc_score(y_te, y_prob)
            ap = average_precision_score(y_te, y_prob)
            rows.append({"model": model_name, "target": target, "n_test": len(y_te),
                         "test_positive_ratio": float(y_te.mean()), "test_roc_auc": roc,
                         "test_ap": ap, "score_seconds": perf_counter() - start})
            predictions.append(pd.DataFrame({"model": model_name, "target": target,
                "canonical_smiles": test_df.loc[mask, "canonical_smiles"].to_numpy(),
                "scaffold": test_df.loc[mask, "scaffold"].to_numpy(),
                "y_true": y_te, "y_prob": y_prob}))
    return pd.DataFrame(rows), pd.concat(predictions, ignore_index=True)
