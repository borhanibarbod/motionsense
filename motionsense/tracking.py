"""Record a completed evaluation in a local MLflow experiment.

Recorded metrics are imported as results, not represented as new training.
"""
import argparse
import hashlib
import json
from pathlib import Path

from .data import sha256


def record(root, store):
    import mlflow
    root, store = Path(root).resolve(), Path(store).resolve()
    store.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(store / 'tracking.db').as_posix()}"
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()
    experiment = client.get_experiment_by_name("MotionSense HAR")
    if experiment is None:
        experiment_id = client.create_experiment("MotionSense HAR", artifact_location=(store / "artifacts").as_uri())
    else:
        experiment_id = experiment.experiment_id
    experiment = mlflow.set_experiment(experiment_id=experiment_id)
    report_path = root / "results/evaluation.json"
    report = json.loads(report_path.read_text())
    evidence_files = ("evaluation.json", "dataset_identity.json", "feature_schema.json", "diagnostics.json", "onnx_benchmark.json", "pca.json")
    evidence = {name: sha256(root / "results" / name) for name in evidence_files if (root / "results" / name).is_file()}
    digest = hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).hexdigest()
    # Return the existing completed import if it has the same result checksum.
    existing = client.search_runs([experiment.experiment_id], filter_string=f"tags.evidence_sha256 = '{digest}' AND attributes.status = 'FINISHED'")
    parents = [item for item in existing if item.data.tags.get("record_type") == "evaluation_import"]
    if parents:
        return parents[0].info.run_id

    def log_ranking(name, ranking):
        for row in ranking:
            with mlflow.start_run(run_name=f"{name}/{row['candidate']}", nested=True):
                mlflow.set_tags({"record_type": "candidate_result", "phase": name})
                mlflow.log_param("candidate", row["candidate"])
                mlflow.log_metrics({"cv_macro_f1": row["macro_f1"], "cv_f1_std": row["f1_std"],
                                    "cv_accuracy": row["accuracy"], "mean_fit_seconds": row["mean_fit_seconds"]})
                for step, score in enumerate(row["fold_macro_f1"], 1):
                    mlflow.log_metric("fold_macro_f1", score, step=step)

    with mlflow.start_run(run_name="subject-aware evaluation") as parent:
        mlflow.set_tags({"record_type": "evaluation_import", "evidence_sha256": digest, "report_sha256": sha256(report_path),
                         "historical_test_exposure": "true"})
        mlflow.log_params({"seed": report["seed"], "winner": report["winner"],
                           "best_pca": report["best_compressed"], **report["protocol"]})
        mlflow.log_metrics({"nested_macro_f1": report["nested_oof"]["macro_f1"],
                            "nested_accuracy": report["nested_oof"]["accuracy"]})
        for outer in report["nested"]:
            fold = outer["outer_fold"]
            mlflow.log_metric("outer_macro_f1", outer["outer_macro_f1"], step=fold)
            log_ranking(f"inner-fold-{fold}", outer["inner_ranking"])
        log_ranking("development", report["development"])
        for name, meta in report["selected_models"].items():
            with mlflow.start_run(run_name=f"selected/{name}", nested=True):
                mlflow.set_tag("record_type", "selected_model_evaluation")
                mlflow.log_params({"candidate": name, "features": meta["features"], "artifact_sha256": meta["artifact_sha256"]})
                mlflow.log_metrics({"test_accuracy": meta["test"]["accuracy"], "test_macro_f1": meta["test"]["macro_f1"],
                                    "fit_seconds": meta["fit_seconds"], "artifact_bytes": meta["artifact_bytes"],
                                    "inference_p50_ms": meta["inference_ms"]["p50"]})
                artifact = root / "models" / f"{name}.joblib"
                if sha256(artifact) != meta["artifact_sha256"]:
                    raise ValueError("Model checksum mismatch")
                mlflow.log_artifact(str(artifact), artifact_path="model")
        for filename in evidence_files:
            path = root / "results" / filename
            if path.is_file():
                mlflow.log_artifact(str(path), artifact_path="evidence")
        return parent.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    parser.add_argument("--store", default=".tracking")
    args = parser.parse_args()
    print("MLflow evaluation run:", record(args.root, args.store))
