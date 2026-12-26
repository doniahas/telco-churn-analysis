"""Leakage-free churn models: split, pipelines, tuning and evaluation.

The held-out test set is created once by ``split_data``. Every choice (features,
hyperparameters, model, threshold) is made with the training part only.
"""

import numpy as np
import pandas as pd
import xgboost
from sklearn.base import BaseEstimator, clone
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from telco_churn.features import (
    Role,
    check_model_columns,
    columns_with_role,
    select_primary_features,
)
from telco_churn.validation import TARGET_COLUMN

SEED = 42
TEST_SIZE = 0.2
N_JOBS = 4
SELECTION_METRIC = "average_precision"
SCORING = {
    "average_precision": "average_precision",
    "roc_auc": "roc_auc",
    "neg_brier_score": "neg_brier_score",
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
}


def target(df: pd.DataFrame) -> pd.Series:
    """Return 1 for churned customers and 0 for the others."""
    return df[TARGET_COLUMN].eq("Yes").astype(int).rename("churned")


def split_data(df: pd.DataFrame):
    """Return X_train, X_test, y_train, y_test: a fixed, stratified 80/20 split."""
    return train_test_split(
        select_primary_features(df),
        target(df),
        test_size=TEST_SIZE,
        stratify=target(df),
        random_state=SEED,
    )


def cross_validator(seed: int = SEED, folds: int = 5) -> StratifiedKFold:
    return StratifiedKFold(folds, shuffle=True, random_state=seed)


def make_pipeline(model: BaseEstimator) -> Pipeline:
    """Scale numbers and one-hot encode text inside the pipeline, then fit the model.

    Binary columns become one 0/1 column. Everything is learned from the rows
    passed to ``fit``, so cross-validation never sees its validation fold early.
    """
    preprocess = make_column_transformer(
        (StandardScaler(), make_column_selector(dtype_include="number")),
        (
            OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
            make_column_selector(dtype_exclude="number"),
        ),
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def candidates() -> dict[str, tuple[Pipeline, dict]]:
    """Return each candidate model with its small, fixed tuning grid.

    Ordered from simplest to most complex, which decides near-ties.
    """
    return {
        "Baseline": (make_pipeline(DummyClassifier(strategy="prior")), {}),
        "Logistic regression": (
            make_pipeline(LogisticRegression(max_iter=5000)),
            {"model__alpha": [100, 10, 1, 0.1, 0.01]},
        ),
        "kNN": (
            make_pipeline(KNeighborsClassifier()),
            {
                "model__n_neighbors": [5, 11, 23, 35, 51, 75, 101],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
        ),
        "Random forest": (
            make_pipeline(RandomForestClassifier(300, random_state=SEED)),
            {"model__min_samples_leaf": [2, 5, 10], "model__max_features": ["sqrt", 0.4]},
        ),
        "XGBoost": (
            make_pipeline(
                # No subsample or colsample_*: XGBoost draws those samples with C++ library
                # functions whose results differ between Windows and Linux for the same seed.
                XGBClassifier(learning_rate=0.05, random_state=SEED, n_jobs=1)
            ),
            {"model__n_estimators": [150, 300, 500], "model__max_depth": [2, 3, 4]},
        ),
    }


def make_search(pipeline: Pipeline, grid: dict, n_jobs: int = 1) -> GridSearchCV:
    """Return an unfitted grid search with its own stratified 5-fold CV."""
    # A different seed from the outer folds, so inner and outer splits are unrelated.
    inner = cross_validator(SEED + 1)
    return GridSearchCV(pipeline, grid, scoring=SELECTION_METRIC, cv=inner, n_jobs=n_jobs)


def tune(pipeline: Pipeline, grid: dict, X, y, n_jobs: int = N_JOBS) -> GridSearchCV:
    """Grid-search on the rows given, refit on all of them and check the model matrix."""
    search = make_search(pipeline, grid, n_jobs).fit(X, y)
    check_model_columns(search.best_estimator_[:-1].get_feature_names_out())
    return search


def cv_scores(estimator, X, y, *, seed: int = SEED, n_jobs: int = N_JOBS):
    """Return one row of scores per fold, and the estimators fitted on the folds.

    Passing the result of ``make_search`` gives nested cross-validation: tuning is
    repeated inside each training fold, so the score is not flattered by tuning.
    """
    result = cross_validate(
        estimator,
        X,
        y,
        cv=cross_validator(seed),
        scoring=SCORING,
        n_jobs=n_jobs,
        return_estimator=True,
    )
    scores = pd.DataFrame({name: result[f"test_{name}"] for name in SCORING})
    scores["brier"] = -scores.pop("neg_brier_score")
    return scores.rename_axis("fold"), result["estimator"]


def out_of_fold(estimator, X, y, *, n_jobs: int = N_JOBS) -> np.ndarray:
    """Return a churn probability for each row from a model that never saw that row."""
    return cross_val_predict(
        clone(estimator), X, y, cv=cross_validator(), method="predict_proba", n_jobs=n_jobs
    )[:, 1]


def best_f1_threshold(y, probability) -> float:
    """Return the threshold (0.05 to 0.95) with the highest F1. Use training scores only."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    scores = [f1_score(y, np.asarray(probability) >= threshold) for threshold in grid]
    return float(grid[int(np.argmax(scores))])


def choose_model(summary: pd.DataFrame) -> str:
    """Return the simplest model within one standard error of the best score.

    ``summary`` has one row per model, ordered from simplest to most complex, with
    the columns ``mean`` and ``se`` of the selection metric.
    """
    best = summary["mean"].idxmax()
    cutoff = summary.loc[best, "mean"] - summary.loc[best, "se"]
    return summary.index[summary["mean"] >= cutoff][0]


def calibration_error(y, probability, bins: int = 10) -> float:
    """Average gap between predicted and observed churn over equal-sized risk groups."""
    frame = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(probability)})
    groups = frame.groupby(frame["p"].rank(method="first").mul(bins).div(len(frame)).apply(np.ceil))
    gaps = groups["y"].mean().sub(groups["p"].mean()).abs()
    return float((gaps * groups.size()).sum() / len(frame))


def evaluate(y, probability, threshold: float = 0.5) -> dict[str, float]:
    """Return all reported metrics for predicted probabilities at one threshold."""
    predicted = (np.asarray(probability) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted)),
        "f1": float(f1_score(y, predicted)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, np.clip(probability, 1e-6, 1 - 1e-6), labels=[0, 1])),
        "calibration_error": calibration_error(y, probability),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def score_customers(df: pd.DataFrame, decisions: dict) -> pd.DataFrame:
    """Give every customer a churn probability from a model that never saw that customer.

    ``decisions`` is the saved model choice from the modelling notebook. Training
    customers get out-of-fold scores and test customers get held-out scores. The
    ``source`` column says which.
    """
    X_train, X_test, y_train, _ = split_data(df)
    pipeline = candidates()[decisions["model"]][0]
    pipeline.set_params(**{f"model__{k}": v for k, v in decisions["parameters"].items()})
    train = pd.DataFrame(
        {"probability": out_of_fold(pipeline, X_train, y_train), "source": "Out-of-fold"},
        index=X_train.index,
    )
    held_out = pipeline.fit(X_train, y_train).predict_proba(X_test)[:, 1]
    test = pd.DataFrame({"probability": held_out, "source": "Held-out"}, index=X_test.index)
    return pd.concat([train, test]).loc[df.index]


# --- Explaining the selected model -----------------------------------------------------------


def source_column(name: str) -> str:
    """Return the source column behind an encoded one ("Contract_One Year" -> "Contract")."""
    matches = [c for c in columns_with_role(Role.APPROVED) if name == c or name.startswith(f"{c}_")]
    return max(matches, key=len)


def shap_contributions(pipeline: Pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Return SHAP values per customer and source feature, and the base value (log-odds).

    XGBoost computes exact tree SHAP values itself. The values of one-hot columns are
    added up, so each source feature has one number. Rows plus base = predicted log-odds.
    """
    matrix = pipeline[:-1].transform(X)
    booster = pipeline[-1].get_booster()
    values = booster.predict(xgboost.DMatrix(matrix), pred_contribs=True)
    names = [source_column(name) for name in pipeline[:-1].get_feature_names_out()]
    contributions = pd.DataFrame(values[:, :-1], index=X.index).T.groupby(names).sum().T
    return contributions[list(X.columns)], float(values[0, -1])


# --- Feature availability experiment: deliberately includes columns the policy prohibits ------

# Everything except the numeric and yes/no columns the experiment uses.
EXPERIMENT_DROPPED = [
    "Customer ID", "Gender", "Under 30", "Senior Citizen", "Married", "Dependents", "Country",
    "State", "City", "Zip Code", "Quarter", "Referred a Friend", "Offer", "Internet Type",
    "Streaming Music", "Unlimited Data", "Contract", "Payment Method", "Customer Status",
    "Churn Category", "Churn Reason",
]  # fmt: skip
OUTCOME_SCORES = ["Churn Score", "Satisfaction Score"]


def experiment_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 28 features of the experiment, **including leaking columns**.

    Never use these for a new model: ``check_model_columns`` rejects them.
    """
    features = df.drop(columns=[*EXPERIMENT_DROPPED, TARGET_COLUMN])
    yes_no = features.columns.difference(features.select_dtypes("number").columns)
    return features.assign(**{column: features[column].eq("Yes").astype(int) for column in yes_no})


def availability_experiment(df: pd.DataFrame, *, neighbors: int = 5, drop=()) -> dict[str, float]:
    """Evaluate a simple kNN on the experiment's features, optionally without some columns."""
    features = experiment_features(df).drop(columns=list(drop))
    X_train, X_test, y_train, y_test = train_test_split(
        features, target(df), test_size=0.2, random_state=42
    )
    scaler = StandardScaler().fit(X_train)
    knn = KNeighborsClassifier(neighbors).fit(scaler.transform(X_train), y_train)
    return evaluate(y_test, knn.predict_proba(scaler.transform(X_test))[:, 1])
