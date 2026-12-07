"""
Week 12 -- data with dates: what each leak is worth, measured through our own pipeline (main.run, the exact
`python main.py config_beijing.yaml` code path). Numbers for the README go to wk12/time_results.json (git-ignored).

    python wk12/run_time.py              # everything
    python wk12/run_time.py splits       # only some parts

splits    shuffled stratified folds vs time-ordered folds without and with the 7-day gap (honest features)
leaks     time folds + gap; honest data vs interpolate() fills vs a centred window (data built by make_beijing_daily)
features  is pm25_past7 (the past-only window) worth having? same time folds, with and without it
tuned     logistic regression and XGBoost, tuned, nested CV on time-ordered folds (inner folds time-ordered too)
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "wk12"))

from main import load_config, run  # noqa: E402
from make_beijing_daily import build_daily  # noqa: E402

XGB = {"type": "xgboost", "params": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4,
                                    "random_state": 42, "n_jobs": 1}}


def one_run(base, model=None, tuned=False, cv=None, data=None, drop_features=None):
    config = copy.deepcopy(base)
    config["tuning"]["enabled"] = tuned
    config["output"].pop("model_path", None)
    if model:
        config["model"] = model
    if cv:
        config["cv"].update(cv)
    if data:
        config["data"]["path"] = data
    if drop_features:
        config["preprocessing"]["numeric_features"] = [f for f in config["preprocessing"]["numeric_features"]
                                                       if f not in drop_features]
    t0 = time.time()
    _, s = run(config)
    scores = s.get("nested_scores", s["default_scores"])
    out = {"roc_auc": [float(scores["roc_auc"].mean()), float(scores["roc_auc"].std(ddof=1))],
           "accuracy": float(scores["accuracy"].mean()), "folds": scores["roc_auc"].tolist(),
           "seconds": round(time.time() - t0, 1)}
    if "study" in s:
        out["best_params"] = s["study"].best_params
    return out


def splits(base):
    out = {}
    for name, model in [("logistic_regression", None), ("xgboost", XGB)]:
        out[f"{name}/shuffled"] = one_run(base, model, cv={"method": "stratified", "shuffle": True})
        out[f"{name}/time_no_gap"] = one_run(base, model, cv={"gap_days": 0})
        out[f"{name}/time_gap7"] = one_run(base, model)
        print(f"### splits {name}: done", flush=True)
    return out


def leaks(base):
    folder = ROOT / "results" / "beijing" / "_variants"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}
    for leak in ["interpolate", "centred"]:
        paths[leak] = folder / f"beijing_daily_{leak}.csv"
        build_daily(ROOT / "data" / "beijing_pm25_hourly.csv", leak=leak).to_csv(paths[leak], index=False)
    out = {}
    for name, model in [("logistic_regression", None), ("xgboost", XGB)]:
        out[f"{name}/honest"] = one_run(base, model)
        out[f"{name}/interpolate"] = one_run(base, model, data=str(paths["interpolate"].relative_to(ROOT)))
        out[f"{name}/centred"] = one_run(base, model, data=str(paths["centred"].relative_to(ROOT)))
        print(f"### leaks {name}: done", flush=True)
    return out


def features(base):
    out = {}
    for name, model in [("logistic_regression", None), ("xgboost", XGB)]:
        out[f"{name}/with_past7"] = one_run(base, model)
        out[f"{name}/without_past7"] = one_run(base, model, drop_features=["pm25_past7"])
        print(f"### features {name}: done", flush=True)
    return out


def tuned(base):
    out = {"logistic_regression": one_run(base, tuned=True), "xgboost": one_run(base, XGB, tuned=True)}
    print("### tuned: done", flush=True)
    return out


def main(parts):
    os.chdir(ROOT)
    base = load_config("config_beijing.yaml")
    out_path = ROOT / "wk12" / "time_results.json"
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for part in parts:
        t0 = time.time()
        results[part] = {"splits": lambda: splits(base), "leaks": lambda: leaks(base),
                         "features": lambda: features(base), "tuned": lambda: tuned(base)}[part]()
        results[part]["_seconds"] = round(time.time() - t0, 1)
        out_path.write_text(json.dumps(results, indent=2, default=str))
        print(f"\n### {part}: saved ({results[part]['_seconds']}s)\n", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["splits", "leaks", "features", "tuned"])
