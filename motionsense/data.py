"""Read feature vectors in their original, positional UCI order."""
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ("LAYING", "SITTING", "STANDING", "WALKING", "WALKING_DOWNSTAIRS", "WALKING_UPSTAIRS")
UCI_LABEL = {1: "WALKING", 2: "WALKING_UPSTAIRS", 3: "WALKING_DOWNSTAIRS", 4: "SITTING", 5: "STANDING", 6: "LAYING"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = next(csv.reader(f))
    if len(header) != 563 or header[-2:] != ["subject", "Activity"]:
        raise ValueError("Expected 561 ordered features, subject, Activity")
    df = pd.read_csv(path, header=0, names=[f"f{i:03d}" for i in range(561)] + ["subject", "Activity"])
    x = df.iloc[:, :561].to_numpy(dtype=np.float64)
    y = df.Activity.to_numpy()
    group = df.subject.to_numpy()
    if not np.isfinite(x).all() or not np.isfinite(group).all() or np.any(np.abs(x)>1):
        raise ValueError("Non-finite or out-of-range data")
    if set(y) != set(LABELS) or not np.all(group == group.astype(int)) or not np.isin(group, np.arange(1, 31)).all():
        raise ValueError("Invalid activity labels or subject identifiers")
    return x, y, group.astype(int), header[:-2]


def load_dataset(directory):
    p = Path(directory)
    tr, te = (load_split(p / name) for name in ("train.csv", "test.csv"))
    if tr[3] != te[3] or set(tr[2]) & set(te[2]):
        raise ValueError("Feature mismatch or subject leakage")
    if (len(tr[0]), len(te[0]), len(set(tr[2])), len(set(te[2]))) != (7352, 2947, 21, 9):
        raise ValueError("Unexpected UCI HAR split dimensions")
    combined = np.concatenate([tr[0], te[0]])
    if pd.DataFrame(combined).duplicated().any():
        raise ValueError("Duplicate feature vectors")
    return tr, te


def feature_vector(values):
    x = np.asarray(values, dtype=np.float64)
    if x.shape != (561,) or not np.isfinite(x).all() or np.any(np.abs(x)>1):
        raise ValueError("Expected 561 finite normalized features in [-1, 1] in schema order")
    return x.reshape(1, -1)


def semantic_digest(split):
    """Hash ordered names, values, labels and subjects independent of CSV formatting."""
    import json
    x, y, groups, names = split
    digest = hashlib.sha256()
    digest.update(json.dumps({"names": names, "labels": y.tolist()}, ensure_ascii=True, separators=(",", ":")).encode("ascii"))
    digest.update(np.asarray(groups, dtype="<i8").tobytes(order="C"))
    digest.update(np.asarray(x, dtype="<f8").tobytes(order="C"))
    return digest.hexdigest()


def verified_dataset(directory, root):
    import json
    splits = load_dataset(directory)
    expected = json.loads((Path(root) / "results/dataset_identity.json").read_text())
    for name, split in zip(("train", "test"), splits):
        if semantic_digest(split) != expected[name]:
            raise ValueError("Dataset content differs from the recorded evaluation")
    return splits
