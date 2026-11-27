"""Compare default SVM, grid search and random search on a held-out Digits test set."""

import csv
import json
import platform
from itertools import product
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import scipy
import sklearn
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from plot_results import make_figures


ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42
RANDOM_SEEDS = (42, 7, 2026)
FOLDS = 5
TRIALS = 40
SUPPORT_LIMIT = 0.65
C_BOUNDS = (0.1, 100.0)
GAMMA_BOUNDS = (0.0001, 0.1)
WEIGHTS = (None, "balanced")
GRID_C = np.geomspace(*C_BOUNDS, 5).tolist()
GRID_GAMMA = np.geomspace(*GAMMA_BOUNDS, 4).tolist()


def model_for(config):
    return make_pipeline(
        StandardScaler(),
        SVC(C=config["C"], gamma=config["gamma"], class_weight=config["class_weight"]),
    )


def support_ratio(model, n_samples):
    # SVC counts each distinct support vector once, including in the multiclass case.
    return int(model.named_steps["svc"].support_.size) / n_samples


def search(configs, method, seed, X_dev, y_dev, folds):
    records = []
    search_start = perf_counter()
    for trial, (C, gamma, weight) in enumerate(configs, start=1):
        evaluation_start = perf_counter()
        config = {"C": C, "gamma": gamma, "class_weight": weight}
        fold_accuracy, fold_support = [], []
        fit_seconds = 0.0
        for train, valid in folds:
            model = model_for(config)
            fit_start = perf_counter()
            model.fit(X_dev[train], y_dev[train])
            fit_seconds += perf_counter() - fit_start
            fold_accuracy.append(model.score(X_dev[valid], y_dev[valid]))
            fold_support.append(support_ratio(model, len(train)))
        records.append({
            "method": method,
            "seed": seed,
            "trial": trial,
            **config,
            "cv_accuracy_mean": float(np.mean(fold_accuracy)),
            "cv_accuracy_std": float(np.std(fold_accuracy, ddof=0)),
            "support_ratio_mean": float(np.mean(fold_support)),
            "support_ratio_max": max(fold_support),
            "cv_feasible": max(fold_support) <= SUPPORT_LIMIT,
            "fit_seconds": fit_seconds,
            "evaluation_seconds": perf_counter() - evaluation_start,
            **{f"fold_{i}_accuracy": value for i, value in enumerate(fold_accuracy, 1)},
            **{f"fold_{i}_support_ratio": value for i, value in enumerate(fold_support, 1)},
        })
    return records, perf_counter() - search_start


def random_configs(seed):
    rng = np.random.default_rng(seed)
    for _ in range(TRIALS):
        C = float(10 ** rng.uniform(*np.log10(C_BOUNDS)))
        gamma = float(10 ** rng.uniform(*np.log10(GAMMA_BOUNDS)))
        yield C, gamma, WEIGHTS[rng.integers(len(WEIGHTS))]


def rank(record):
    return (-record["cv_accuracy_mean"], record["support_ratio_mean"], record["trial"])


def select_and_refit(records, X_dev, y_dev):
    """Order feasible CV configurations, then recheck feasibility using all development data."""
    feasible = [record for record in records if record["cv_feasible"]]
    feasible.sort(key=rank)
    attempts = []
    for record in feasible:
        model = model_for(record)
        started = perf_counter()
        model.fit(X_dev, y_dev)
        ratio = support_ratio(model, len(y_dev))
        attempt = {
            "trial": record["trial"],
            "support_ratio": ratio,
            "feasible": ratio <= SUPPORT_LIMIT,
            "fit_seconds": perf_counter() - started,
        }
        attempts.append(attempt)
        if attempt["feasible"]:
            return record, model, attempts
    raise RuntimeError(f"No feasible configuration for {records[0]['method']}; test set stays unused.")


def evaluate(model, X_test, y_test, refit):
    started = perf_counter()
    predictions = model.predict(X_test)
    duration = perf_counter() - started
    result = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "support_count": int(model.named_steps["svc"].support_.size),
        **{key: refit[key] for key in ("support_ratio", "feasible", "fit_seconds")},
        "predict_seconds": duration,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=range(10)).tolist(),
    }
    return result, predictions


def counts(labels):
    return {str(label): int(np.count_nonzero(labels == label)) for label in range(10)}


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def run_experiment():
    data = load_digits()
    dev, test = train_test_split(
        np.arange(len(data.target)), test_size=0.20, stratify=data.target, random_state=SPLIT_SEED
    )
    X_dev, y_dev = data.data[dev], data.target[dev]
    cv = StratifiedKFold(n_splits=FOLDS, shuffle=True, random_state=SPLIT_SEED)
    folds = list(cv.split(X_dev, y_dev))
    all_trials, methods, models, sensitivity = [], {}, {}, []

    with threadpool_limits(limits=1):
        primary_runs = [
            ("baseline", None, [(1.0, "scale", None)]),
            ("grid", None, product(GRID_C, GRID_GAMMA, WEIGHTS)),
            ("random", RANDOM_SEEDS[0], random_configs(RANDOM_SEEDS[0])),
        ]
        diagnostic_runs = [("random", seed, random_configs(seed)) for seed in RANDOM_SEEDS[1:]]
        for method, seed, configs in primary_runs + diagnostic_runs:
            records, seconds = search(configs, method, seed, X_dev, y_dev, folds)
            all_trials.extend(records)
            winner, model, attempts = select_and_refit(records, X_dev, y_dev)
            run = {
                "trial_count": len(records),
                "feasible_count": sum(trial["cv_feasible"] for trial in records),
                "search_seconds": seconds,
                "winner": winner,
                "refit_attempts": attempts,
            }
            if method == "random":
                sensitivity.append(run)
            if method != "random" or seed == RANDOM_SEEDS[0]:
                models[method] = model
                methods[method] = run
            print(f"{method:8} seed={str(seed):4} | {seconds:6.2f}s | CV {winner['cv_accuracy_mean']:.4%}", flush=True)

        # The method order breaks any exact ties that remain after `rank`.
        selected_method = min(methods, key=lambda method: rank(methods[method]["winner"]))
        selected = methods[selected_method]["winner"]
        X_test, y_test = data.data[test], data.target[test]
        test_results, predictions = {}, {}
        for method, model in models.items():
            refit = methods[method]["refit_attempts"][-1]
            test_results[method], predictions[method] = evaluate(model, X_test, y_test, refit)
        test_results["selected"] = test_results[selected_method]
        predictions["selected"] = predictions[selected_method]

    trial_winners = [run["winner"]["cv_accuracy_mean"] for run in sensitivity]
    summary = {
        "design": {
            "objective": "maximize mean stratified 5-fold development CV accuracy",
            "support_limit": SUPPORT_LIMIT,
            "constraint": "maximum support-vector fraction across CV folds, then recheck on full development set",
            "support_ratio_definition": "number of distinct support vectors / training examples for the same fit",
            "tie_break": ["higher mean CV accuracy", "lower mean support ratio", "earlier trial", "method order baseline, grid, random"],
            "split_seed": SPLIT_SEED,
            "test_fraction": 0.20,
            "cv_folds": FOLDS,
            "cv_seed": SPLIT_SEED,
            "random_seeds": list(RANDOM_SEEDS),
            "primary_random_seed": RANDOM_SEEDS[0],
            "budget_per_search": TRIALS,
            "C_bounds": list(C_BOUNDS),
            "gamma_bounds": list(GAMMA_BOUNDS),
            "class_weight_choices": list(WEIGHTS),
            "grid_C": GRID_C,
            "grid_gamma": GRID_GAMMA,
            "fold_dev_sizes": [{"train": len(train), "validation": len(valid)} for train, valid in folds],
        },
        "dataset": {
            "name": "scikit-learn Digits",
            "loader": "sklearn.datasets.load_digits",
            "source": "https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
            "source_collection": "https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits",
            "samples": len(data.target),
            "features": data.data.shape[1],
            "image_shape": list(data.images.shape[1:]),
            "dev_samples": len(dev),
            "test_samples": len(test),
            "class_counts": counts(data.target),
            "dev_class_counts": counts(y_dev),
            "test_class_counts": counts(y_test),
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__,
            "os": f"{platform.system()} {platform.release()}",
            "cpu": platform.processor(),
            "threadpool_limit": 1,
        },
        "methods": methods,
        "sensitivity": sensitivity,
        "sensitivity_cv_accuracy_mean": float(np.mean(trial_winners)),
        "sensitivity_cv_accuracy_std": float(np.std(trial_winners, ddof=0)),
        "selected": selected,
        "test": test_results,
    }

    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    write_csv(results / "trials.csv", all_trials)
    write_csv(results / "test_predictions.csv", [
        {"row_index": row.item(), "actual": y_test[i].item(),
         **{method: values[i].item() for method, values in predictions.items()}}
        for i, row in enumerate(test)
    ])
    (results / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Selected: {selected_method}. Test accuracy: {test_results['selected']['accuracy']:.4%}", flush=True)


if __name__ == "__main__":
    run_experiment()
    make_figures()
