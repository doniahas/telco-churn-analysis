"""Train/test separation, leakage protection, reproducibility and model outputs."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn import modeling
from telco_churn.features import (
    REDUNDANT_FEATURES,
    SNAPSHOT_FEATURES,
    FeaturePolicyError,
    Role,
    check_model_columns,
    columns_with_role,
    select_primary_features,
)


@pytest.fixture(scope="module")
def split(population):
    return modeling.split_data(population)


@pytest.fixture(scope="module")
def boosted(split):
    X_train, _, y_train, _ = split
    pipeline, _ = modeling.candidates()["XGBoost"]
    return pipeline.set_params(model__n_estimators=20).fit(X_train, y_train)


def test_invented_population_is_valid(population):
    from telco_churn.validation import find_issues

    assert find_issues(population) == []


def test_primary_features_exclude_redundant_and_prohibited_columns(population):
    columns = set(select_primary_features(population).columns)
    approved = set(columns_with_role(Role.APPROVED))
    assert len(columns) == 26
    assert columns == approved - set(REDUNDANT_FEATURES)
    assert set(SNAPSHOT_FEATURES) < columns


def test_target_counts_churned_customers(customers):
    assert modeling.target(customers).tolist() == [0, 1, 0, 0]


def test_split_is_disjoint_stratified_and_repeatable(population, split):
    X_train, X_test, y_train, y_test = split
    assert X_train.index.intersection(X_test.index).empty
    assert len(X_train) + len(X_test) == len(population)
    assert len(X_test) == 80
    assert abs(y_train.mean() - y_test.mean()) < 0.01
    again = modeling.split_data(population)
    assert X_test.index.equals(again[1].index)


def test_preprocessing_learns_from_training_rows_only(split):
    """Extreme test values must not change the scaler: it is fitted on training rows."""
    X_train, X_test, y_train, _ = split
    pipeline = modeling.make_pipeline(LogisticRegression()).fit(X_train, y_train)
    before = pipeline[:-1].transform(X_train)
    pipeline[:-1].transform(X_test.assign(Age=10_000))
    np.testing.assert_array_equal(before, pipeline[:-1].transform(X_train))
    numeric = X_train.select_dtypes("number").columns
    np.testing.assert_allclose(before[:, : len(numeric)].mean(axis=0), 0, atol=1e-9)


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_unseen_category_does_not_break_prediction(split):
    X_train, X_test, y_train, _ = split
    pipeline = modeling.make_pipeline(LogisticRegression()).fit(X_train, y_train)
    assert len(pipeline.predict_proba(X_test.assign(Offer="Offer Z"))) == len(X_test)


def test_tune_rejects_a_leaking_column(population, split):
    X_train, _, y_train, _ = split
    leaking = X_train.assign(**{"Churn Score": population.loc[X_train.index, "Churn Score"]})
    with pytest.raises(FeaturePolicyError, match="Churn Score"):
        modeling.tune(modeling.make_pipeline(LogisticRegression()), {}, leaking, y_train, n_jobs=1)


@pytest.mark.parametrize("name", list(modeling.candidates()))
def test_every_candidate_gives_valid_repeatable_probabilities(name, split):
    X_train, X_test, y_train, _ = split
    results = []
    for _ in range(2):
        pipeline, _ = modeling.candidates()[name]
        if name == "Random forest":
            pipeline.set_params(model__n_estimators=20)
        if name == "kNN":
            pipeline.set_params(model__n_neighbors=11)
        results.append(pipeline.fit(X_train, y_train).predict_proba(X_test)[:, 1])
        check_model_columns(pipeline[:-1].get_feature_names_out())
    np.testing.assert_array_equal(*results)
    assert ((results[0] >= 0) & (results[0] <= 1)).all()


def test_boosting_never_samples_rows_or_columns():
    """XGBoost's samplers give other rows and columns on Windows than on Linux for the same seed."""
    pipeline, grid = modeling.candidates()["XGBoost"]
    parameters = pipeline[-1].get_params()
    samplers = {n for n in parameters if n.startswith("colsample_")} | {"subsample"}
    assert len(samplers) == 4
    assert {parameters[name] for name in samplers} <= {None, 1}
    assert not samplers & {name.removeprefix("model__") for name in grid}


def test_boosting_does_not_depend_on_threads_or_seed(split):
    """Without random sampling, neither the thread count nor the seed may change a prediction."""
    X_train, X_test, y_train, _ = split
    results = []
    for changes in ({}, {"model__n_jobs": 4}, {"model__random_state": 7}):
        pipeline = modeling.candidates()["XGBoost"][0].set_params(**changes)
        results.append(pipeline.fit(X_train, y_train).predict_proba(X_test)[:, 1])
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_out_of_fold_scores_cover_every_row_and_beat_chance(split):
    X_train, _, y_train, _ = split
    pipeline = modeling.make_pipeline(LogisticRegression())
    probability = modeling.out_of_fold(pipeline, X_train, y_train, n_jobs=1)
    assert len(probability) == len(X_train)
    assert modeling.evaluate(y_train, probability)["roc_auc"] > 0.6
    assert not hasattr(pipeline[-1], "coef_"), "the estimator passed in must stay unfitted"


def test_shuffled_labels_give_chance_performance(split):
    X_train, _, y_train, _ = split
    shuffled = pd.Series(
        np.random.default_rng(1).permutation(y_train.to_numpy()), index=y_train.index
    )
    scores, _ = modeling.cv_scores(
        modeling.make_pipeline(LogisticRegression(alpha=100)), X_train, shuffled, n_jobs=1
    )
    assert 0.35 < scores["roc_auc"].mean() < 0.65


def test_simplest_model_within_one_standard_error_wins():
    summary = pd.DataFrame(
        {"mean": [0.30, 0.75, 0.78, 0.80], "se": [0.0, 0.02, 0.02, 0.03]},
        index=["Baseline", "Logistic regression", "Random forest", "XGBoost"],
    )
    assert modeling.choose_model(summary) == "Random forest"
    summary.loc["XGBoost", "se"] = 0.01
    assert modeling.choose_model(summary) == "XGBoost"


def test_evaluate_known_values():
    result = modeling.evaluate([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    assert result["accuracy"] == result["precision"] == result["recall"] == 0.5
    assert result["roc_auc"] == 0.75
    assert result["brier"] == pytest.approx((0.01 + 0.36 + 0.36 + 0.01) / 4)


def test_calibration_error_is_zero_for_perfect_groups_and_large_for_bad_ones():
    y = np.array([0] * 50 + [1] * 50)
    assert modeling.calibration_error(y, y.astype(float)) == 0
    assert modeling.calibration_error(y, np.full(100, 1.0)) == pytest.approx(0.5)


def test_best_f1_threshold():
    assert 0.3 < modeling.best_f1_threshold([0, 0, 0, 1, 1], [0.1, 0.2, 0.3, 0.6, 0.7]) <= 0.6


def test_encoded_names_map_back_to_their_source():
    assert modeling.source_column("Contract_One Year") == "Contract"
    assert modeling.source_column("Internet Type_None") == "Internet Type"
    assert modeling.source_column("Dependents_Yes") == "Dependents"
    assert modeling.source_column("Age") == "Age"


def test_shap_values_add_up_to_the_prediction(split, boosted):
    X_test = split[1]
    contributions, base = modeling.shap_contributions(boosted, X_test)
    assert list(contributions.columns) == list(X_test.columns)
    probability = 1 / (1 + np.exp(-(contributions.sum(axis=1) + base)))
    np.testing.assert_allclose(probability, boosted.predict_proba(X_test)[:, 1], atol=1e-4)


def test_experiment_features_contain_the_leak_and_are_rejected(population):
    features = modeling.experiment_features(population)
    assert features.shape[1] == 28
    assert set(modeling.OUTCOME_SCORES) < set(features.columns)
    with pytest.raises(FeaturePolicyError):
        check_model_columns(features.columns)


def test_outcome_scores_inflate_the_experiment(population):
    leaking = modeling.availability_experiment(population)
    clean = modeling.availability_experiment(population, drop=modeling.OUTCOME_SCORES)
    assert leaking["accuracy"] > clean["accuracy"]


def test_every_customer_is_scored_once_with_a_labelled_source(population):
    decisions = {"model": "XGBoost", "parameters": {"max_depth": 2, "n_estimators": 20}}
    scores = modeling.score_customers(population, decisions)
    assert scores.index.equals(population.index)
    assert scores["source"].value_counts().to_dict() == {"Out-of-fold": 320, "Held-out": 80}
    assert scores["probability"].between(0, 1).all()
