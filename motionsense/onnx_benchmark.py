"""Export both fixed models, check complete split parity, benchmark in separate CPU processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns

import numpy as np

from .data import sha256


def worker(path, engine, data, count):
    import psutil
    from threadpoolctl import threadpool_limits
    process = psutil.Process()
    initial = process.memory_info().rss
    data = np.load(data, allow_pickle=False)
    x = data["x"]
    if engine == "onnx":
        import onnxruntime as ort
        config = ort.SessionOptions()
        config.intra_op_num_threads = config.inter_op_num_threads = 1
        session = ort.InferenceSession(str(path), sess_options=config, providers=["CPUExecutionProvider"])
        matrix = x.astype(np.float32)
        name = session.get_inputs()[0].name
        def predict(rows):
            return session.run([session.get_outputs()[0].name], {name: rows})[0]
    else:
        import joblib
        matrix = x
        model = joblib.load(path)
        predict = model.predict
    loaded = process.memory_info().rss
    with threadpool_limits(limits=1):
        predicted = np.asarray(predict(matrix)).reshape(-1).astype(str)
        for j in range(20):
            predict(matrix[j:j+1])
        rng = np.random.default_rng(42)
        indices = rng.choice(count, size=200, replace=False)
        elapsed = []
        for _ in range(3):
            for j in indices:
                start = perf_counter_ns()
                predict(matrix[j:j+1])
                elapsed.append((perf_counter_ns() - start) / 1e6)
        # Includes loaded runtime and full-split batch prediction; not peak RSS.
        final = process.memory_info().rss
    print(json.dumps({"predictions": predicted.tolist(), "p50_ms": float(np.median(elapsed)),
                      "p95_ms": float(np.percentile(elapsed, 95)), "measurements": len(elapsed),
                      "rss_initial_bytes": initial, "rss_loaded_bytes": loaded, "rss_after_bytes": final}))



def export_polynomial_ovr(model):
    """Represent sklearn's multiclass decision rule explicitly, not normalized margins."""
    import onnx
    from onnx import helper, numpy_helper, TensorProto
    scaler = model.named_steps["scale"]
    classifier = model.named_steps["model"]
    if scaler.clip or model.named_steps["reduce"] != "passthrough" or classifier.multilabel_:
        raise ValueError("Unexpected polynomial pipeline")
    nodes, initializers = [], []
    def constant(name, value):
        initializers.append(numpy_helper.from_array(np.asarray(value, dtype=np.float32), name=name))
        return name
    nodes.extend([helper.make_node("Mul", ["features", constant("scale", scaler.scale_)], ["scaled_mul"]),
                  helper.make_node("Add", ["scaled_mul", constant("offset", scaler.min_)], ["scaled"])])
    margins = []
    for i, estimator in enumerate(classifier.estimators_):
        if estimator.kernel != "poly" or estimator.probability or len(estimator.classes_) != 2 or not np.array_equal(estimator.classes_, [0, 1]):
            raise ValueError("Unexpected binary SVM")
        prefix = f"svm{i}_"
        def op(kind, inputs, name):
            result = prefix + name
            nodes.append(helper.make_node(kind, inputs, [result]))
            return result
        dot = op("MatMul", ["scaled", constant(prefix+"support", estimator.support_vectors_.T)], "dot")
        scaled = op("Mul", [dot, constant(prefix+"gamma", estimator._gamma)], "gamma_dot")
        biased = op("Add", [scaled, constant(prefix+"coef0", estimator.coef0)], "biased")
        kernel = op("Pow", [biased, constant(prefix+"degree", estimator.degree)], "kernel")
        margin = op("MatMul", [kernel, constant(prefix+"dual", estimator.dual_coef_.T)], "weighted")
        margins.append(op("Add", [margin, constant(prefix+"intercept", estimator.intercept_)], "margin"))
    nodes += [helper.make_node("Concat", margins, ["margins"], axis=1),
              helper.make_node("ArgMax", ["margins"], ["class_index"], axis=1, keepdims=0, select_last_index=1),
              helper.make_node("Gather", ["classes", "class_index"], ["label"], axis=0)]
    initializers.append(helper.make_tensor("classes", TensorProto.STRING, [len(classifier.classes_)],
                                           classifier.classes_.tolist()))
    graph = helper.make_graph(nodes, "poly_ovr_decision", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, 561])],
        [helper.make_tensor_value_info("label", TensorProto.STRING, [None])], initializers)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)

def run(data, root):
    import joblib
    import onnx
    import onnxruntime as ort
    import skl2onnx
    from skl2onnx.common.data_types import FloatTensorType
    from .data import verified_dataset
    root = Path(root).resolve()
    report = json.loads((root / "results/evaluation.json").read_text())
    (x, _, _, _), (xt, _, _, _) = verified_dataset(data, root)
    output = {"protocol": {"threads": 1, "single_window_warmup": 20, "timed_training_windows": 200,
                           "repeats": 3, "full_parity_train_windows": len(x), "full_parity_test_windows": len(xt),
                           "precision": "float32 ONNX input; float64 sklearn input; conversion excluded from timing",
                           "memory": "process RSS snapshots, not peak or isolated model RAM"},
              "versions": {"onnx": onnx.__version__, "onnxruntime": ort.__version__, "skl2onnx": skl2onnx.__version__},
              "models": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.savez(tmp / "features.npz", x=np.vstack([x, xt]))
        for key, meta in report["selected_models"].items():
            source = root / "models" / (key + ".joblib")
            if sha256(source) != meta["artifact_sha256"]:
                raise ValueError("Artifact checksum mismatch")
            model = joblib.load(source)
            destination = root / "models" / (key + ".onnx")
            # Drop identity placeholders only in the export view of this fitted pipeline.
            from sklearn.pipeline import Pipeline
            export_model = Pipeline([(name, step) for name, step in model.steps if step != "passthrough"])
            if key == "poly_c01":
                converted = export_polynomial_ovr(model)
                method = "explicit polynomial kernel and OvR margin argmax"
            else:
                converted = skl2onnx.convert_sklearn(export_model, initial_types=[("features", FloatTensorType([None, 561]))],
                                                     target_opset=17)
                method = "skl2onnx fitted pipeline"
            onnx.checker.check_model(converted)
            destination.write_bytes(converted.SerializeToString())
            results = {}
            for engine, path in (("sklearn", source), ("onnx", destination)):
                env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                result = subprocess.run([sys.executable, "-m", "motionsense.onnx_benchmark", "--worker", str(path),
                                         engine, str(tmp / "features.npz"), str(len(x))], check=True,
                                        capture_output=True, text=True, env=env)
                results[engine] = json.loads(result.stdout)
            a = np.asarray(results["sklearn"].pop("predictions"))
            b = np.asarray(results["onnx"].pop("predictions"))
            train_mismatch = int(np.count_nonzero(a[:len(x)] != b[:len(x)]))
            test_mismatch = int(np.count_nonzero(a[len(x):] != b[len(x):]))
            import pandas as pd
            expected = pd.read_csv(root / "results" / f"{key}_predictions.csv").predicted.to_numpy()
            if not np.array_equal(a[len(x):], expected):
                raise RuntimeError("sklearn predictions differ from recorded evaluation")
            output["models"][key] = {"export_method": method, "train_mismatch": train_mismatch, "test_mismatch": test_mismatch,
                "onnx_sha256": sha256(destination), "onnx_bytes": destination.stat().st_size,
                "joblib_bytes": source.stat().st_size, "joblib_sha256": meta["artifact_sha256"], **results}
            print(key, "mismatches", train_mismatch, test_mismatch, flush=True)
    (root / "results/onnx_benchmark.json").write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worker", nargs=4)
    p.add_argument("--data")
    p.add_argument("--root", default=".")
    args = p.parse_args()
    if args.worker:
        path, engine, data, count = args.worker
        worker(path, engine, data, int(count))
    elif args.data:
        run(args.data, args.root)
    else:
        p.error("--data is required")
