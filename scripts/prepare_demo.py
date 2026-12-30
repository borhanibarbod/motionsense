"""Build twelve deterministic test-window examples with aligned inertial signals."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile
import hashlib
import numpy as np

from download_data import SHA


def build(archive, output):
    source=Path(archive).read_bytes()
    if hashlib.sha256(source).hexdigest()!=SHA:
        raise ValueError("UCI archive checksum mismatch")
    with ZipFile(BytesIO(source)) as outer, ZipFile(BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        base="UCI HAR Dataset/"
        def load(name):
            return np.loadtxt(BytesIO(inner.read(base+name)))
        labels=dict(line.split() for line in inner.read(base+"activity_labels.txt").decode().splitlines())
        x=load("test/X_test.txt")
        y=load("test/y_test.txt").astype(int)
        g=load("test/subject_test.txt").astype(int)
        names=[f"{kind}_{axis}" for kind in ("body_acc","body_gyro","total_acc") for axis in "xyz"]
        signals={name:load(f"test/Inertial Signals/{name}_test.txt") for name in names}
        if not all(v.shape==(len(x),128) and np.isfinite(v).all() for v in signals.values()):
            raise ValueError("Inertial signal window mismatch")
        rows=[]
        for label in sorted(set(y)):
            idx=np.flatnonzero(y==label)
            for i in (idx[0],idx[len(idx)//2]):
                rows.append(dict(id=f"test-{i}",test_index=int(i),subject=int(g[i]),actual=labels[str(label)],features=x[i].tolist(),signals={name:v[i].tolist() for name,v in signals.items()}))
        Path(output).write_text(json.dumps({"source":"UCI HAR (CC BY 4.0)", "sample_rate_hz":50, "window_samples":128,"selection":"first and middle official test window of each class, independent of model predictions","samples":rows},separators=(",",":")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",required=True)
    p.add_argument("--output",default="results/demo_samples.json")
    args=p.parse_args()
    build(args.archive,args.output)
