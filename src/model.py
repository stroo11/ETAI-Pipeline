"""Model construction -- and, since week 5, the one place where preprocessing + model are assembled into the estimator that is cross-validated, tuned and refit."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing import AnomalyScore, build_preprocessor
from src.selection import VoteSelector, build_selector  # noqa: F401


def oblique_random_forest(n_estimators: int = 100, n_components: int = 10, density="auto",
                          random_state=None, n_jobs=None, **tree_params):
    """
    A forest of oblique trees: each tree is fit on a bootstrap sample, on `n_components`
    random sparse linear combinations of the features (a new set per tree), so its splits are
    hyperplanes. `tree_params` go to every tree (`max_features` defaults to "sqrt"). Tuned as
    `model__estimator__tree__<param>` and `model__estimator__project__<param>`.
    """
    tree_params.setdefault("max_features", "sqrt")
    oblique_tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(estimator=oblique_tree, n_estimators=n_estimators,
                             random_state=random_state, n_jobs=n_jobs)


def adaboost(max_depth: int = 1, **params):
    """
    AdaBoost over decision trees of depth `max_depth` (1 = stumps); `params` go to
    AdaBoostClassifier. The trees' depth is tuned as `model__estimator__max_depth`.
    """
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=max_depth), **params)


_MODELS = {
    # week 4: always predicts the most frequent class -- the floor every real model must beat
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    # week 7: a fast probabilistic baseline (assumes features independent given the class)
    "naive_bayes": GaussianNB,
    "decision_tree": DecisionTreeClassifier,
    # week 4: an ensemble of decision trees, each trained on a bootstrap sample of the rows with a
    # random subset of features at every split; predictions are averaged (majority vote)
    "random_forest": RandomForestClassifier,
    # week 6: a forest whose splits are random linear combinations of features; AdaBoost over shallow trees
    "oblique_random_forest": oblique_random_forest,
    "adaboost": adaboost,
    # week 7: regression trees fit to the gradient of the log-loss, summed in log-odds; the binned (fast) version
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    # week 8: gradient boosting with brakes inside every split (gamma, reg_alpha, reg_lambda, min_child_weight)
    "xgboost": XGBClassifier,
}


class DropAnomalies(ClassifierMixin, BaseEstimator):
    """
    Week 11 (challenge): wraps the model so that, at FIT time only, the `share` most anomalous training rows (by an
    Isolation Forest fitted on those same training rows) are left out. Prediction passes every row straight to the
    model: validation rows and new people are never dropped -- every person still gets a prediction. Inside the
    Pipeline it is re-fitted on each fold's training rows, so nothing leaks. The model's hyperparameters are then
    addressed as `model__estimator__<param>`.
    """

    def __init__(self, estimator=None, share: float = 0.05, random_state=None):
        self.estimator = estimator
        self.share = share
        self.random_state = random_state

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        scores = -IsolationForest(random_state=self.random_state).fit(X).score_samples(X)
        keep = scores <= np.quantile(scores, 1 - self.share)
        self.n_dropped_ = int((~keep).sum())
        self.estimator_ = clone(self.estimator).fit(X[keep], y[keep])
        self.classes_ = self.estimator_.classes_
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.estimator_.predict(np.asarray(X))


def build_model(model_config: dict):
    model_type = model_config["type"]
    params = model_config.get("params") or {}

    if model_type not in _MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Options: {list(_MODELS)}")

    return _MODELS[model_type](**params)


def build_pipeline(preprocessing_config: dict, model_config: dict, selection_config: dict = None,
                   memory=None, anomaly_config: dict = None) -> Pipeline:
    """
    The estimator that is cross-validated, tuned and refit: preprocessing, the anomaly score
    (week 11, if `anomaly_config["method"]` is not "none"), feature selection (if
    `selection_config["enabled"]`) and model as one Pipeline, so every learned step is re-fit
    on the training part of each fold. Step names address hyperparameters from outside
    (`model__max_depth`, `select__min_votes`, `anomaly__n_neighbors`). `memory` (a folder)
    caches the fitted preprocessing, anomaly and selection steps: a fit on the same rows with
    the same settings is reused instead of repeated, so tuning the model doesn't refit them in
    every trial. With `anomaly_config["drop_training_share"]` > 0 the model is wrapped in
    `DropAnomalies` (anomalous rows left out of training only).
    """
    steps = [("prep", build_preprocessor(preprocessing_config))]
    anomaly_config = anomaly_config or {}
    if anomaly_config.get("method", "none") != "none":
        steps.append(("anomaly", AnomalyScore(method=anomaly_config["method"],
                                              n_neighbors=anomaly_config.get("n_neighbors", 20),
                                              random_state=anomaly_config.get("random_state"))))
    if selection_config and selection_config.get("enabled", False):
        steps.append(("select", build_selector(selection_config)))
    model = build_model(model_config)
    if anomaly_config.get("drop_training_share", 0):
        model = DropAnomalies(model, share=anomaly_config["drop_training_share"],
                              random_state=anomaly_config.get("random_state"))
    steps.append(("model", model))
    return Pipeline(steps, memory=memory)
