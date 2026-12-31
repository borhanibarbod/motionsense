# MotionSense

Human activity recognition from smartphone sensor features, with subject-aware model selection, dimensionality reduction, ONNX inference and an interactive local workbench.

## Run the workbench

With Docker Desktop running:

```bash
docker compose up --build -d
```

Open **http://localhost:8080**. The service binds to loopback only; stop it
when finished with `docker compose down`.

Alternatively, run directly with Python 3.12 from the repository root (Docker is not required). Use the virtual environment's interpreter so dependencies are not installed into the system Python.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c constraints-runtime.txt -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn motionsense.api:app --host 127.0.0.1 --port 8080
```

**Linux/macOS**

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -c constraints-runtime.txt -r requirements.txt
.venv/bin/python -m uvicorn motionsense.api:app --host 127.0.0.1 --port 8080
```

Open **http://localhost:8080** and press `Ctrl+C` in the terminal to stop the local server.

The workbench includes activity illustrations, real recorded signal replay,
model comparison, class and subject evaluation, PCA analysis and experiment
results. Contextual help, interactive waveforms and a graphics fallback are included. It runs locally with the bundled model artifacts and browser assets.
No camera or live pose estimation is implemented.

![Activity lab](docs/images/activity-dark.png)

[Model comparison](docs/images/models.png) · [Evaluation](docs/images/evaluation.png) · [Feature analysis](docs/images/features.png)

See [architecture](docs/ARCHITECTURE.md) and [workbench development](docs/UI.md) for the system design and browser build/tests.

## Data and training

Python 3.12. The data preparation script downloads and checks the official UCI HAR archive. It preserves the original feature order and the official train/test partitions.

```bash
python -m venv .venv
# Activate the virtual environment first.
python -m pip install -r requirements-engineering.txt
python scripts/download_data.py --output data --save-archive data/uci.zip
python scripts/prepare_demo.py --archive data/uci.zip
python -m motionsense.experiments --data data --output . --jobs 3
python -m motionsense.diagnostics --data data
python -m motionsense.onnx_benchmark --data data
python -m scripts.export_pca
python -m motionsense.tracking
python -m unittest discover -s tests -v
python scripts/verify_evidence.py
```

The training procedure uses nested subject-disjoint cross-validation (3 outer, 3 inner folds) on the training partition and a separate five-fold development search to choose the final model and the best PCA candidate. Every transformation is fit within its own training fold. The optimization metric is macro F1. The predefined candidate set includes an original polynomial SVM, other classical classifiers and PCA variants. The official test partition was explored in prior coursework, so the reported test results should be interpreted with this limitation.

## Results

| Model | Development macro F1 | Official test macro F1 | Test accuracy | Model size | Median inference |
|---|---:|---:|---:|---:|---:|
| Polynomial SVM (OvR) | 94.80% | 96.38% | 96.37% | 6.25 MiB | 1.99 ms |
| RBF SVM + PCA | 91.43% | 93.96% | 94.10% | 1.84 MiB | 0.41 ms |

Nested out-of-fold macro F1: **93.56%**. The PCA model retains 102 components
and 95.08% of training variance. Timings are local CPU measurements of
individual predictions, not end-to-end API latency. The two candidates were
selected using development folds, not their test scores. See the
[evaluation protocol](docs/PROTOCOL.md) and [recorded results](results/evaluation.json).

## ONNX deployment

Both ONNX exports matched all 10,299 recorded sklearn predictions on the UCI
train and test partitions. Float32 inference is not guaranteed identical on
unseen inputs. A separate benchmark used 600 single-window measurements per
runtime and model on one CPU thread.

| Model | sklearn median | ONNX median | ONNX size |
|---|---:|---:|---:|
| Polynomial SVM | 1.030 ms | 0.081 ms | 3.54 MiB |
| RBF SVM + PCA | 0.569 ms | 0.302 ms | 1.16 MiB |

See [deployment and diagnostics](docs/ENGINEERING.md) for the methodology and
limitations. The API uses sklearn by default; set `"engine": "onnx"` in
the prediction body to use a verified ONNX artifact.

## API reference

```bash
python -m uvicorn motionsense.api:app --host 127.0.0.1 --port 8080
```

Open http://127.0.0.1:8080/docs for the interactive local API reference. The service uses the included trained artifacts and evaluation report. Retraining is optional for local inference; install requirements.txt first. It accepts an ordered vector of 561 finite sensor features normalized to [-1, 1]. It does not ingest raw accelerometer samples or output calibrated probabilities. The 3D figure is an activity illustration, not a reconstructed pose. The demo endpoint returns twelve deterministic source windows, each with aligned 128-point inertial signals for replay.

## Dataset

See [data provenance and attribution](docs/DATA.md).

## License

Project code is available under the [MIT License](LICENSE).
The UCI HAR dataset and derived demo records retain their CC BY 4.0
attribution; see [data provenance](docs/DATA.md). Bundled third-party
components retain their own license notices in `motionsense/static`.
