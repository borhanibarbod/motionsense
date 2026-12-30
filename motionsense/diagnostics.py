"""Held-out development-subject feature-family sensitivity and descriptive test errors."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .data import LABELS, verified_dataset
from .experiments import candidates, splits


def feature_families(names):
    families = defaultdict(list)
    for i, name in enumerate(names):
        families["angle" if name.startswith("angle(") else name.split("-", 1)[0]].append(i)
    return dict(families)


def run(data, root):
    root = Path(root)
    report = json.loads((root / "results/evaluation.json").read_text())
    (x, y, subjects, names), (_, yt, gt, _) = verified_dataset(data, root)
    families = feature_families(names)
    output = {"method": "joint feature-family permutation on held-out development subjects",
              "folds": 3, "max_windows_per_fold": 360, "repeats": 2,
              "seed": 73, "models": {}, "test_errors": {}}
    rng = np.random.default_rng(73)
    fold_data = []
    for train, val in splits(x, y, subjects, 3, 73):
        # Sample the same rows for both models. Stratify by activity, not predictions.
        selected = np.concatenate([rng.choice(val[y[val] == label], size=min(60, (y[val] == label).sum()), replace=False) for label in LABELS])
        permutations = [rng.permutation(len(selected)) for _ in range(2)]
        fold_data.append((train, selected, permutations))
    for key in report["selected_models"]:
        drops = defaultdict(list)
        baselines = []
        for fold, (train, sample, permutations) in enumerate(fold_data, 1):
            model = candidates()[key].fit(x[train], y[train])
            xv, yv = x[sample], y[sample]
            baseline = f1_score(yv, model.predict(xv), average="macro", labels=LABELS)
            baselines.append({"fold": fold, "macro_f1": float(baseline),
                              "subjects": sorted(set(subjects[sample].tolist())), "windows": len(sample)})
            for family, indices in families.items():
                for order in permutations:
                    changed = xv.copy()
                    changed[:, indices] = xv[order][:, indices]
                    score = f1_score(yv, model.predict(changed), average="macro", labels=LABELS)
                    drops[family].append(float(baseline - score))
            print(key, "fold", fold, flush=True)
        output["models"][key] = {"baselines": baselines, "families": sorted(
            [{"family": family, "features": len(families[family]), "mean_f1_drop": float(np.mean(values)),
              "std_f1_drop": float(np.std(values)), "observations": values} for family, values in drops.items()],
            key=lambda item: -item["mean_f1_drop"])}
        pred = pd.read_csv(root / "results" / f"{key}_predictions.csv")
        if not np.array_equal(pred.row_index, np.arange(len(yt))) or not np.array_equal(pred.actual, yt) or not np.array_equal(pred.subject, gt):
            raise ValueError("Prediction provenance mismatch")
        wrong = pred[pred.actual != pred.predicted]
        counts = wrong.groupby(["actual", "predicted"]).size().sort_values(ascending=False)
        output["test_errors"][key] = {"errors": len(wrong), "windows": len(pred),
            "confusions": [{"actual": actual, "predicted": predicted, "count": int(count)} for (actual, predicted), count in counts.items()]}
    (root / "results/diagnostics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--root", default=".")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.data, args.root)
