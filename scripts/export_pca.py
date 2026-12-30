"""Export the fitted PCA variance ratios from the verified selected artifact."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from motionsense.data import sha256


def export(root):
    root = Path(root)
    report = json.loads((root / "results/evaluation.json").read_text())
    name = report["best_compressed"]
    artifact = root / "models" / f"{name}.joblib"
    digest = sha256(artifact)
    if digest != report["selected_models"][name]["artifact_sha256"]:
        raise ValueError("Model checksum mismatch")
    pca = joblib.load(artifact).named_steps["reduce"]
    values = np.cumsum(pca.explained_variance_ratio_).tolist()
    payload = {"model": name, "artifact_sha256": digest, "components": len(values),
               "input_features": int(pca.n_features_in_), "cumulative_variance": values}
    (root / "results/pca.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    export(parser.parse_args().root)
