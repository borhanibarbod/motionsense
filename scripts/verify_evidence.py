"""Recompute fixed test metrics without retraining or relying on stored summary values."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from math import isclose

ROOT = Path(__file__).resolve().parents[1]


def verify(root):
    root = Path(root)
    r = json.loads((root / "results/evaluation.json").read_text())
    benchmark = json.loads((root / "results/onnx_benchmark.json").read_text())
    labels = r["labels"]
    for name, meta in r["selected_models"].items():
        bench = benchmark["models"][name]
        for suffix, expected in [("joblib", meta["artifact_sha256"]), ("onnx", bench["onnx_sha256"])]:
            artifact = root / "models" / f"{name}.{suffix}"
            assert hashlib.sha256(artifact.read_bytes()).hexdigest() == expected, artifact
        with (root / "results" / f"{name}_predictions.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == r["dataset"]["test_rows"]
        assert [int(row["row_index"]) for row in rows] == list(range(len(rows)))
        assert {row["actual"] for row in rows} == set(labels)
        assert {row["predicted"] for row in rows} <= set(labels)
        counts = Counter((row["actual"], row["predicted"]) for row in rows)
        matrix = [[counts[a,b] for b in labels] for a in labels]
        test = meta["test"]
        assert matrix == test["confusion_matrix"]
        accuracy = sum(counts[a,a] for a in labels) / len(rows)
        f1 = []
        for a in labels:
            tp = counts[a,a]
            actual = sum(counts[a,b] for b in labels)
            predicted = sum(counts[b,a] for b in labels)
            f1.append(2*tp/(actual+predicted) if actual+predicted else 0)
        assert isclose(accuracy, test["accuracy"], rel_tol=1e-12)
        assert isclose(sum(f1)/len(f1), test["macro_f1"], rel_tol=1e-12)
        assert bench["joblib_sha256"] == meta["artifact_sha256"]
        assert bench["train_mismatch"] == bench["test_mismatch"] == 0
        print(f"{name}: {len(rows)} rows; accuracy={accuracy:.6f}; macro F1={sum(f1)/len(f1):.6f}; artifact checksums verified")
    pca = json.loads((root / "results/pca.json").read_text())
    assert pca["artifact_sha256"] == r["selected_models"][pca["model"]]["artifact_sha256"]
    assert isclose(pca["cumulative_variance"][-1], r["selected_models"][pca["model"]]["explained_variance"], rel_tol=1e-12)
    assert all(not (set(fold["training_subjects"]) & set(fold["validation_subjects"])) for fold in r["nested"])
    print("Evidence consistency checks passed")


if __name__ == "__main__":
    verify(ROOT)
