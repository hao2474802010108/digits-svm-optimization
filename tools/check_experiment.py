"""Read project outputs and independently check the recorded experiment stages."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean, pstdev

import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parents[1]


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def read_summary(root):
    return json.loads((root / "results" / "summary.json").read_text(encoding="utf-8"))


def support_count(model):
    return len(model[-1].support_)


def model_for(row):
    return make_pipeline(StandardScaler(), SVC(
        C=row["C"], gamma=row["gamma"], class_weight=row["class_weight"], kernel="rbf"
    ))


def split_dataset(design):
    digits = load_digits()
    dev, test = train_test_split(
        np.arange(len(digits.target)), test_size=design["test_fraction"],
        stratify=digits.target, random_state=design["split_seed"],
    )
    return digits, dev, test


def test_check(stage, winner, summary, data):
    digits, dev, test = data
    predictions = csv_rows(PROJECT / "results" / "test_predictions.csv")
    np.testing.assert_array_equal(test, [int(row["row_index"]) for row in predictions])
    truth = digits.target[test]
    np.testing.assert_array_equal(truth, [int(row["actual"]) for row in predictions])
    model = model_for(winner).fit(digits.data[dev], digits.target[dev])
    guessed = model.predict(digits.data[test])
    np.testing.assert_array_equal(guessed, [int(row[stage]) for row in predictions])
    recorded = summary["test"][stage]
    count = support_count(model)
    assert count == recorded["support_count"]
    assert count / len(dev) == recorded["support_ratio"] <= summary["design"]["support_limit"]
    assert f1_score(truth, guessed, average="macro") == recorded["f1_macro"]
    assert confusion_matrix(truth, guessed, labels=np.arange(10)).tolist() == recorded["confusion_matrix"]
    correct = int(np.count_nonzero(truth == guessed))
    assert correct / len(test) == recorded["accuracy"]
    print(f"Chạy mô hình: {correct}/{len(test)} đúng ({recorded['accuracy']:.4%}); macro-F1 {recorded['f1_macro']:.6f}")
    print(f"Huấn luyện lại: {count}/{len(dev)} véc-tơ hỗ trợ ({recorded['support_ratio']:.4%})")


def check_baseline(summary, data):
    print("BASELINE | Huấn luyện lại 5 fold và một lần trên toàn tập phát triển")
    digits, dev, test = data
    design = summary["design"]
    winner = summary["methods"]["baseline"]["winner"]
    cv = StratifiedKFold(n_splits=design["cv_folds"], shuffle=True, random_state=design["cv_seed"])
    accuracies, ratios = [], []
    for index, (train, valid) in enumerate(cv.split(digits.data[dev], digits.target[dev]), 1):
        train_rows, valid_rows = dev[train], dev[valid]
        model = model_for(winner).fit(digits.data[train_rows], digits.target[train_rows])
        accuracy = model.score(digits.data[valid_rows], digits.target[valid_rows])
        ratio = support_count(model) / len(train_rows)
        assert accuracy == winner[f"fold_{index}_accuracy"]
        assert ratio == winner[f"fold_{index}_support_ratio"]
        accuracies.append(accuracy)
        ratios.append(ratio)
    assert isclose(fmean(accuracies), winner["cv_accuracy_mean"], abs_tol=1e-14)
    assert max(ratios) == winner["support_ratio_max"]
    print(f"Digits: {len(dev)} mẫu phát triển; {len(test)} mẫu test; chia phân tầng, seed {design['split_seed']}")
    print(f"SVC RBF: C={winner['C']:g}; gamma={winner['gamma']}; class_weight={winner['class_weight']}")
    print("Accuracy 5 fold: " + ", ".join(f"{value:.4%}" for value in accuracies))
    print("Tỷ lệ hỗ trợ 5 fold: " + ", ".join(f"{value:.4%}" for value in ratios))
    print(f"CV trung bình: {fmean(accuracies):.4%}; tỷ lệ hỗ trợ tối đa: {max(ratios):.4%}")
    test_check("baseline", winner, summary, data)
    print("KHỚP với log gốc và toàn bộ dự đoán baseline.")


def validation_values(trial, n_folds, limit):
    metrics = [float(trial[f"fold_{i}_accuracy"]) for i in range(1, n_folds + 1)]
    supports = [float(trial[f"fold_{i}_support_ratio"]) for i in range(1, n_folds + 1)]
    for key, value in (("cv_accuracy_mean", fmean(metrics)), ("cv_accuracy_std", pstdev(metrics)),
                       ("support_ratio_mean", fmean(supports)), ("support_ratio_max", max(supports))):
        assert isclose(value, float(trial[key]), rel_tol=0, abs_tol=1e-14), (trial["trial"], key)
    feasible = max(supports) <= limit
    assert feasible == (trial["cv_feasible"] == "True")
    return feasible


def rank_search_log(trials, design, method, recorded_run):
    recorded = recorded_run["winner"]
    seed = "" if recorded["seed"] is None else str(recorded["seed"])
    rows = [row for row in trials if row["method"] == method and row["seed"] == seed]
    feasible = [row for row in rows if validation_values(row, design["cv_folds"], design["support_limit"])]
    assert len(rows) == design["budget_per_search"] == recorded_run["trial_count"]
    assert len(feasible) == recorded_run["feasible_count"]
    ranked = sorted(feasible, key=lambda row: (-float(row["cv_accuracy_mean"]),
                                              float(row["support_ratio_mean"]), int(row["trial"])))
    assert int(ranked[0]["trial"]) == recorded["trial"]
    assert float(ranked[0]["C"]) == recorded["C"] and float(ranked[0]["gamma"]) == recorded["gamma"]
    assert (ranked[0]["class_weight"] or None) == recorded["class_weight"]
    assert float(ranked[0]["cv_accuracy_mean"]) == recorded["cv_accuracy_mean"]
    return recorded, len(rows), len(feasible)


def check_searches(summary):
    print("TÌM KIẾM | Tính lại tính khả thi và thứ hạng từ log CV đã lưu")
    design = summary["design"]
    trials = csv_rows(PROJECT / "results" / "trials.csv")
    print(f"Mỗi phương pháp: {design['budget_per_search']} cấu hình × {design['cv_folds']} fold; ngưỡng hỗ trợ {design['support_limit']:.0%}")
    names = {"grid": "Grid Search", "random": "Random Search"}
    for method in names:
        recorded, total, feasible = rank_search_log(trials, design, method, summary["methods"][method])
        print(f"{names[method]}: {feasible}/{total} khả thi; lượt {recorded['trial']}, CV {recorded['cv_accuracy_mean']:.4%}")
        print(f"  C={recorded['C']:.9g}; gamma={recorded['gamma']:.9g}; class_weight={recorded['class_weight']}")
    diagnostic = [rank_search_log(trials, design, "random", run)[0] for run in summary["sensitivity"]]
    scores = [row["cv_accuracy_mean"] for row in diagnostic]
    assert isclose(fmean(scores), summary["sensitivity_cv_accuracy_mean"], abs_tol=1e-14)
    assert isclose(pstdev(scores), summary["sensitivity_cv_accuracy_std"], abs_tol=1e-14)
    print("Random theo seed: " + "; ".join(f"{row['seed']} → {row['cv_accuracy_mean']:.4%}" for row in diagnostic))
    print(f"Trung bình {fmean(scores):.4%}; độ lệch chuẩn {100 * pstdev(scores):.4f} điểm %.")
    print(f"KHỚP với thứ hạng và độ ổn định đã lưu. Seed chính của Random là {design['primary_random_seed']}.")


def check_selected(summary, data):
    print("CẤU HÌNH CHỌN | Đối chiếu theo CV và tính lại chỉ số trên dự đoán đã lưu")
    contenders = [summary["methods"][name]["winner"] for name in ("baseline", "grid", "random")]
    winner = min(contenders, key=lambda row: (-row["cv_accuracy_mean"], row["support_ratio_mean"], row["trial"]))
    assert winner == summary["selected"]
    assert winner["method"] == "random"
    saved = csv_rows(PROJECT / "results" / "test_predictions.csv")
    labels = [int(row["actual"]) for row in saved]
    predictions = [int(row["selected"]) for row in saved]
    assert len(saved) == summary["dataset"]["test_samples"]
    assert predictions == [int(row[winner["method"]]) for row in saved]
    correct = sum(actual == guess for actual, guess in zip(labels, predictions, strict=True))
    f1 = f1_score(labels, predictions, average="macro")
    accuracy = correct / len(saved)
    assert accuracy == summary["test"]["selected"]["accuracy"]
    assert f1 == summary["test"]["selected"]["f1_macro"]
    print(f"Random Search, seed {winner['seed']}, lượt {winner['trial']}; CV {winner['cv_accuracy_mean']:.4%}")
    print(f"C={winner['C']:.9g}; gamma={winner['gamma']:.9g}; class_weight={winner['class_weight']}")
    print(f"CSV: {correct}/{len(saved)} dự đoán đúng; accuracy {accuracy:.4%}; macro-F1 {f1:.6f}")
    test_check("selected", winner, summary, data)
    print(f"KHỚP. Huấn luyện lại cho cùng {len(saved)} dự đoán.")


def main():
    if not __debug__:
        raise SystemExit("Run the verification without Python optimization (-O).")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("baseline", "search", "test"))
    stage = parser.parse_args().stage
    summary = read_summary(PROJECT)
    if stage == "search":
        check_searches(summary)
        return
    data = split_dataset(summary["design"])
    with threadpool_limits(limits=1):
        if stage == "baseline":
            check_baseline(summary, data)
        else:
            check_selected(summary, data)


if __name__ == "__main__":
    main()
