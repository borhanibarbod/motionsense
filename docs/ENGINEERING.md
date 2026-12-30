# Diagnostics, tracking and export

## Feature-family sensitivity

`python -m motionsense.diagnostics --data data` refits each fixed model on
three subject-disjoint development folds. It evaluates a deterministic,
activity-balanced subset of up to 360 held-out windows per fold. Each
family's columns are jointly permuted twice; the report records the
macro-F1 drop relative to unpermuted windows. It is a sensitivity measure,
not a causal attribution or an explanation of an individual prediction.
Correlated features can mask or amplify permutation effects, and the
perturbation may create unrealistic combinations. These development
folds use models selected on the development dataset, not an independent
evaluation. The official test confusion pairs are descriptive only.

The semantic dataset checksum includes every ordered feature, label and
subject ID; equivalent CSV serializations are accepted. The original
byte-level hashes are retained in the evaluation report.

## Runtime parity and performance

`python -m motionsense.onnx_benchmark --data data` exports the fixed
scikit-learn pipelines, validates the ONNX graphs, then compares labels
on all official train and test windows. Polynomial OvR uses an explicit
ONNX graph of MinMax scaling, polynomial kernels, binary SVM decision
margins and multiclass argmax (last class wins ties, as in sklearn).
The standard conversion did not reproduce the OvR decision rule; the
RBF/PCA pipeline uses skl2onnx. No score is exposed as a probability.

The benchmark measures 200 randomly selected training windows three
times after 20 warm-up predictions, using separate processes, both
runtimes pinned to one CPU thread. Float32 input casting, file loading,
networking and conversion are outside the timed section. RSS snapshots
include runtime libraries, input arrays and allocator caches, and are
not peak memory measurements. ONNX used less RSS at model load but
more after full-batch inference in this run; no general RAM reduction
is claimed. Equal labels on these windows do not guarantee parity on
arbitrary new inputs. The API rejects exports whose recorded source
model or ONNX checksum differs, and does not offer non-parity exports.

## MLflow

Install `requirements-engineering.txt`, then run:

```bash
python -m motionsense.tracking
mlflow ui --backend-store-uri sqlite:///.tracking/tracking.db --host 127.0.0.1 --port 5000
```

The tracking command records completed experiment evidence in a local
SQLite store: parent evaluation, all fold search candidates, final
development candidates and both selected model evaluations. Artifacts
and reports are logged under the run; the import is idempotent for the
same evidence digest. Import timestamps are not training timestamps.
No remote service or MLflow model registry is required. The local store
is excluded from Git; recreate it on another machine with this command.

After retraining, regenerate diagnostics and ONNX exports before running
tests or starting the service. A changed model checksum prevents loading
stale ONNX models.

For runtime installation, use the tested constraints file. The engineering
environment is separate because MLflow has additional dependency requirements.
Keep the optional MLflow UI bound to localhost; it is not part of the
inference container.
