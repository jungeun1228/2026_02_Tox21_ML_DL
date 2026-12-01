"""Endpoint-wise Optuna HPO on fixed development-only scaffold CV.

Uses the same model factory and CV evaluator as the baseline. Each model/target
pair has its own persistent study; completed trials count toward the requested
TOTAL budget. Run one process at a time against the SQLite database.
"""

import hashlib
import inspect
import json
from pathlib import Path
from time import perf_counter

import lightgbm
import numpy as np
import optuna
import pandas as pd
import sklearn
from optuna.trial import TrialState

from .experiments import evaluate_endpoint_cv, summarize_cv_scores
from .models import make_model


SEARCH_VERSION = "v1"
N_STARTUP_TRIALS = 10

# Include the exact current baseline and a small set of existing alternatives.
# Parameters not listed here retain their defaults in models.py.
INITIAL_CONFIGS = {
    "LR": [
        {"C": 1.0, "penalty": "l2", "class_weight": "balanced"},    # Logistic Regression에서 C는 Regularization(정규화)의 강도를 조절하는 하이퍼파라미터
        {"C": 0.1, "penalty": "l2", "class_weight": "balanced"},    # 작은 C → 가중치에 대한 제약이 강함 (strong regularization) / 큰 C → 가중치에 대한 제약이 약함 (weak regularization)
        {"C": 10.0, "penalty": "l2", "class_weight": "balanced"},
    ],
    "RF": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1,
         "max_features": "sqrt", "class_weight": "balanced"},
        {"n_estimators": 500, "max_depth": 20, "min_samples_leaf": 2,
         "max_features": "sqrt", "class_weight": "balanced"},
    ],
    "LightGBM": [
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": -1,
         "num_leaves": 31, "min_child_samples": 20, "subsample": 0.8,
         "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 0.0,
         "class_weight": "balanced"},
        {"n_estimators": 500, "learning_rate": 0.03, "max_depth": -1,
         "num_leaves": 64, "min_child_samples": 20, "subsample": 0.8,
         "colsample_bytree": 0.8, "reg_alpha": 0.0, "reg_lambda": 0.0,
         "class_weight": "balanced"},
    ],
}


def suggest_params(trial, model_name):  # 모델별 hyperparameter 탐색 공간
    """Suggest estimator overrides compatible with make_model()."""
    if model_name == "LR":
        return {
            "C": trial.suggest_float("C", 1e-4, 100.0, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l1", "l2"]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "RF":
        return {
            "n_estimators": trial.suggest_categorical("n_estimators", [200, 300, 500]),
            "max_depth": trial.suggest_categorical("max_depth", [None, 10, 12, 15, 20, 30]),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.1, 0.3]),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    if model_name == "LightGBM":
        max_depth = trial.suggest_categorical("max_depth", [-1, 3, 4, 5, 6, 8])
        max_leaves = 64 if max_depth == -1 else min(64, 2 ** max_depth)
        reg_values = [0.0, 0.001, 0.01, 0.1, 1.0, 10.0]
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": max_depth,
            "num_leaves": trial.suggest_int("num_leaves", 7, max_leaves),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_categorical("reg_alpha", reg_values),
            "reg_lambda": trial.suggest_categorical("reg_lambda", reg_values),
            "class_weight": trial.suggest_categorical("class_weight", [None, "balanced"]),
        }
    raise ValueError(f"Unknown model: {model_name!r}")


def _study_signature(train_df, X_train_all, target, folds, model_name, random_state, n_jobs):
    """Guard against silently mixing incompatible data, folds or settings."""
    digest = hashlib.sha256()
    metadata = {
        "search_version": SEARCH_VERSION,
        "model": model_name,
        "target": target,
        "random_state": int(random_state),
        "n_jobs": int(n_jobs),
        "startup_trials": N_STARTUP_TRIALS,
        "initial_configs": INITIAL_CONFIGS[model_name],
        "feature_columns": list(X_train_all.columns),
        "feature_dtypes": X_train_all.dtypes.astype(str).tolist(),
        "versions": {"sklearn": sklearn.__version__, "lightgbm": lightgbm.__version__,
                     "optuna": optuna.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
    }
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    for frame in (X_train_all, train_df[["canonical_smiles", "scaffold", target]]):
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    for tr, va in folds:
        for indices in (tr, va):
            arr = np.asarray(indices, dtype=np.int64)
            digest.update(np.asarray([len(arr)], dtype=np.int64).tobytes())
            digest.update(arr.tobytes())
    for fn in (make_model, evaluate_endpoint_cv, summarize_cv_scores, suggest_params):
        digest.update(inspect.getsource(fn).encode())
    return digest.hexdigest()


def tune_endpoint_optuna(
    train_df, X_train_all, target, folds, model_name, *,
    total_trials, storage_path, random_state, n_jobs=2,
):
    """Run or resume one study, up to total_trials COMPLETE trials.

    No pruning or early stopping: every successful trial scores all five
    development folds. SQLite persists completed trials and their metrics.
    Interrupted/failed trials do not count toward the completion budget.
    """
    if model_name not in INITIAL_CONFIGS:
        raise ValueError(f"Unknown model: {model_name!r}")
    if not isinstance(total_trials, int) or total_trials < 1:
        raise ValueError("total_trials must be a positive integer.")
    if not train_df.index.is_unique or not X_train_all.index.equals(train_df.index):
        raise ValueError("Development feature/label indices must match.")
    folds = tuple(folds)
    if len(folds) != 5:
        raise ValueError("This HPO protocol requires exactly five folds.")

    path = Path(storage_path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{path.as_posix()}"
    study_name = f"{SEARCH_VERSION}__{model_name}__{target}"
    signature = _study_signature(train_df, X_train_all, target, folds,
                                 model_name, random_state, n_jobs)
    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=random_state, n_startup_trials=N_STARTUP_TRIALS),
        pruner=optuna.pruners.NopPruner(),
    )
    saved_signature = study.user_attrs.get("run_signature")
    if saved_signature is None and not study.trials:
        study.set_user_attr("run_signature", signature)
    elif saved_signature != signature:
        raise ValueError(f"Incompatible existing study {study_name}. Use a new database for changed inputs/settings.")

    # Queue the baseline and existing alternatives; do not queue them twice.
    # On a fresh study, wait until each initial configuration is evaluated.
    if not study.trials:
        for params in INITIAL_CONFIGS[model_name]:
            study.enqueue_trial(params)

    completed = sum(t.state == TrialState.COMPLETE for t in study.trials)
    remaining = max(0, total_trials - completed)
    if completed > total_trials:
        print(f"{study_name}: already has {completed} completed trials (requested {total_trials}).")
    print(f"{study_name}: {completed} complete, {remaining} to run", flush=True)
    # After restart, use a deterministic offset to avoid replaying the initial
    # random sampler sequence. Resume preserves results, not exact RNG state.
    if any(t.state != TrialState.WAITING for t in study.trials):
        study = optuna.load_study(
            study_name=study_name, storage=storage,
            sampler=optuna.samplers.TPESampler(
                seed=(int(random_state) + len(study.trials)) % (2 ** 32),
                n_startup_trials=N_STARTUP_TRIALS,
            ),
            pruner=optuna.pruners.NopPruner(),
        )

    def objective(trial):
        params = suggest_params(trial, model_name)
        start = perf_counter()
        fold_df = evaluate_endpoint_cv(
            train_df=train_df, X_train_all=X_train_all, target=target,
            folds=folds, model_name=model_name, params=params,
            random_state=random_state, n_jobs=n_jobs,
        )
        summary = summarize_cv_scores(fold_df).iloc[0]
        if int(summary["n_folds"]) != 5 or not np.isfinite(fold_df[["roc_auc", "ap"]]).all().all():
            raise ValueError("Expected five finite ROC-AUC/AP fold results.")
        for key in ("cv_roc_auc_mean", "cv_roc_auc_std", "cv_ap_mean", "cv_ap_std",
                    "fit_seconds_total", "score_seconds_total"):
            trial.set_user_attr(key, float(summary[key]))
        trial.set_user_attr("elapsed_seconds", perf_counter() - start)
        trial.set_user_attr("fold_scores", fold_df[["fold", "roc_auc", "ap"]].to_dict("records"))
        return float(summary["cv_roc_auc_mean"])

    if remaining:
        study.optimize(objective, n_trials=remaining, n_jobs=1)
    return study


def summarize_optuna_study(study, model_name, target):
    """Return best-trial metrics and estimator overrides for later refitting."""
    complete = [t for t in study.trials if t.state == TrialState.COMPLETE]
    best = study.best_trial
    return {
        "model": model_name,
        "target": target,
        "n_completed_trials": len(complete),
        "best_trial": best.number,
        "cv_roc_auc_mean": float(best.value),
        "cv_roc_auc_std": best.user_attrs["cv_roc_auc_std"],
        "cv_ap_mean": best.user_attrs["cv_ap_mean"],
        "cv_ap_std": best.user_attrs["cv_ap_std"],
        "total_trial_seconds": sum(t.user_attrs["elapsed_seconds"] for t in complete),
        "best_params": json.dumps(best.params, sort_keys=True),
    }
