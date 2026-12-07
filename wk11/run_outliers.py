"""
Week 11 -- outliers: the required checks and the challenges. Numbers for the README go to wk11/outlier_results.json
(git-ignored). Every run goes through main.run (the exact `python main.py` code path) on the same folds.

    python wk11/run_outliers.py                  # everything
    python wk11/run_outliers.py describe runs    # only some parts

describe  how often the most unusual people reoffend (top 5% by Isolation Forest / LOF score vs everyone else)
runs      anomaly none / isolation_forest / lof, tuning off -- the configured model and a logistic regression
extras    drop the 5% most anomalous TRAINING rows; cap with QuantileClipper; log1p on the counts
tuned     tuned + nested CV: no anomaly score vs LOF with anomaly__n_neighbors in the search space
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from main import load_config, load_development_set, run  # noqa: E402
from src.preprocessing import build_preprocessor  # noqa: E402

COUNTS = ["juv_fel_count", "juv_misd_count", "juv_other_count", "priors_count"]


def describe(base, X, y):
    """Descriptive only (no score is reported from it): detectors fitted on the preprocessed development rows."""
    Z = build_preprocessor(base["preprocessing"]).fit_transform(X, y)
    scores = {"isolation_forest": -IsolationForest(random_state=42).fit(Z).score_samples(Z),
              "lof": -LocalOutlierFactor(n_neighbors=20).fit(Z).negative_outlier_factor_}
    out = {"base_rate": float(y.mean())}
    for name, s in scores.items():
        for share in [0.05, 0.01]:
            top = s >= np.quantile(s, 1 - share)
            out[f"{name}/top{int(share * 100)}"] = {
                "n": int(top.sum()), "reoffend_top": float(y[top].mean()), "reoffend_rest": float(y[~top].mean()),
                "mean_priors_top": float(X.loc[top, "priors_count"].mean()),
                "mean_priors_rest": float(X.loc[~top, "priors_count"].mean()),
                "mean_age_top": float(X.loc[top, "age"].mean()), "mean_age_rest": float(X.loc[~top, "age"].mean()),
                "any_juvenile_top": float((X.loc[top, COUNTS[:3]].fillna(0).sum(axis=1) > 0).mean()),
                "any_juvenile_rest": float((X.loc[~top, COUNTS[:3]].fillna(0).sum(axis=1) > 0).mean()),
            }
    top_if = scores["isolation_forest"] >= np.quantile(scores["isolation_forest"], 0.95)
    top_lof = scores["lof"] >= np.quantile(scores["lof"], 0.95)
    out["overlap_top5"] = int((top_if & top_lof).sum())
    out["spearman"] = float(np.corrcoef(np.argsort(np.argsort(scores["isolation_forest"])),
                                        np.argsort(np.argsort(scores["lof"])))[0, 1])
    print("### describe: done", flush=True)
    return out


def one_run(base, model, anomaly="none", tuned=False, drop=0.0, clip=None, log=None, k_search=False):
    config = copy.deepcopy(base)
    config["tuning"]["enabled"] = tuned
    config["output"].pop("model_path", None)
    config["anomaly"].update(method=anomaly, drop_training_share=drop)
    if not k_search:
        config["anomaly"]["search_space"] = {}
    config["preprocessing"]["clip_quantiles"] = clip
    config["preprocessing"]["log_features"] = log or []
    if model == "logistic_regression":
        config["model"] = {"type": "logistic_regression", "params": {"max_iter": 2000}}
        config["feature_selection"]["enabled"] = False
    t0 = time.time()
    _, s = run(config)
    scores = s.get("nested_scores", s["default_scores"])
    out = {"roc_auc": [float(scores["roc_auc"].mean()), float(scores["roc_auc"].std(ddof=1))],
           "accuracy": float(scores["accuracy"].mean()), "folds": scores["roc_auc"].tolist(),
           "kept_features": s["kept_features"], "seconds": round(time.time() - t0, 1)}
    if "study" in s:
        out["best_params"] = s["study"].best_params
        out["per_fold_k"] = scores["anomaly__n_neighbors"].tolist() if "anomaly__n_neighbors" in scores else None
    return out


def runs(base):
    out = {}
    for model in ["config_model", "logistic_regression"]:
        for anomaly in ["none", "isolation_forest", "lof"]:
            out[f"{model}/{anomaly}"] = one_run(base, model, anomaly)
            print(f"### runs {model}/{anomaly}: done", flush=True)
    return out


def extras(base):
    out = {}
    for model in ["config_model", "logistic_regression"]:
        out[f"{model}/drop5"] = one_run(base, model, drop=0.05)
        out[f"{model}/clip"] = one_run(base, model, clip=[0.01, 0.99])
        out[f"{model}/log1p"] = one_run(base, model, log=COUNTS)
        print(f"### extras {model}: done", flush=True)
    return out


def tuned(base):
    out = {"none": one_run(base, "config_model", "none", tuned=True),
           "lof_k_tuned": one_run(base, "config_model", "lof", tuned=True, k_search=True)}
    print("### tuned: done", flush=True)
    return out


def main(parts):
    os.chdir(ROOT)
    base = load_config("config.yaml")
    X, y, _ = load_development_set(base)
    out_path = ROOT / "wk11" / "outlier_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for part in parts:
        t0 = time.time()
        results[part] = {"describe": lambda: describe(base, X, y), "runs": lambda: runs(base),
                         "extras": lambda: extras(base), "tuned": lambda: tuned(base)}[part]()
        results[part]["_seconds"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"\n### {part}: saved ({results[part]['_seconds']}s)\n", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["describe", "runs", "extras", "tuned"])
