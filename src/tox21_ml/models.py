"""Model definitions for the Tox21 traditional-ML project.

All models use the same raw feature layout: 2048 Morgan fingerprint bits
followed by 11 RDKit descriptors. Only LR scales the descriptors, and its
pipeline fits the scaler on the data supplied to fit().
"""

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier


N_FP_BITS = 2048
N_DESCRIPTORS = 11
N_FEATURES = N_FP_BITS + N_DESCRIPTORS


def make_model(model_name, params=None, *, random_state, n_jobs=2):
    """Return a fresh, unfitted model with optional parameter overrides.

    Parameters
    ----------
    model_name : str
        One of "LR", "RF", or "LightGBM".
    params : dict or None
        Estimator parameters (without pipeline prefixes), overriding the
        original baseline settings. Seed and thread count are supplied
        separately via random_state and n_jobs.
    random_state : int
        Model seed, supplied explicitly by the caller.
    n_jobs : int
        Number of CPU workers for RF and LightGBM. LR uses liblinear by default.

    Notes
    -----
    Inputs may be DataFrames or numpy arrays, with columns in the original
    feature order (fp_0 ... fp_2047, then the 11 RDKit descriptors).
    """
    overrides = dict(params or {})
    if {"random_state", "n_jobs"} & overrides.keys():
        raise ValueError("Pass random_state and n_jobs as separate arguments.")

    if model_name == "LR":
        settings = {
            "max_iter": 2000,
            "class_weight": "balanced", # correct class imbalance
            "solver": "liblinear",  # select algorithm for Logistic Regression - liblinear: good for binary vs. lbfgs: multi-class vs. saga: 대용량+ L1
        }
        settings.update(overrides)

        # Keep binary fingerprints unchanged; scale only RDKit descriptors.
        preprocessing = ColumnTransformer(  # 두종류의 feature를 다르게 전처리하기 위해 ColumnTransformer 사용
            transformers=[
                ("fingerprints", "passthrough", slice(0, N_FP_BITS)),
                ("descriptors", StandardScaler(), slice(N_FP_BITS, N_FEATURES)),    # descriptor만 scaling
            ],
            remainder="drop",
        )

        return Pipeline([   # 전처리랑 모델 학습을 하나의 pipeline으로 묶음 -> Pipeline이 호출되는 메서드(fit() 또는 predict_proba())에 따라 preprocessing의 동작을 자동으로 결정: fit이면 fit_transform(), predict_proba이면 transform() 호출
            ("preprocessing", preprocessing),
            ("classifier", LogisticRegression(
                random_state=random_state, **settings
            )),
        ])

    if model_name == "RF":
        settings = {
            "n_estimators": 300,   # number of trees
            "max_depth": None, # no limit for max depth of trees
            "class_weight": "balanced", # correct class imbalance
        }
        settings.update(overrides)
        return RandomForestClassifier(
            random_state=random_state, n_jobs=n_jobs, **settings                  #  n_jobs=-1 : use all possible CPU core
        )

    if model_name == "LightGBM":
        settings = {
            "n_estimators": 300,    # tree # = 300
            "learning_rate": 0.05,  # not too aggressive (각 트리가 얼마나 조심스럽게 학습할지, 한번에 크게 고칠까 조금씩 고칠까)  # ** 낮은 learning rate -> n_estimators (트리개수) 증가해야 (조금씩 수정-> 천천히 학습 -> 많은 트리 필요)
            "num_leaves": 31,   # LightGBM 핵심: 트리 복잡도
            "max_depth": -1,    # 제한 없음 (LightGBM은 leaf-wise라서 depth보다 leaf가 중요 -> 그래서 보통 -1로 설정 or 10-20정도)
            "subsample": 0.8,   # row sampling (데이터의 일부만 사용해서 트리 학습) -> 과적합 방지 (regularization)
            "subsample_freq": 1,     
            "colsample_bytree": 0.8,    # feature sampling (feature 일부만 사용해서 split)-> 과적합 방지 (regularization)
            "class_weight": "balanced",
            "verbosity": -1,    # 로그 출력 안함
        }
        settings.update(overrides)
        return LGBMClassifier(
            random_state=random_state, n_jobs=n_jobs, **settings
        )

    raise ValueError(f"Unknown model_name: {model_name!r}. Use LR, RF or LightGBM.")
