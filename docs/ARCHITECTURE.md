# Architecture

```mermaid
flowchart TD
    A["Official UCI data"] --> B["Subject-aware training"]
    B --> C["Fitted sklearn pipelines"]
    C --> D["ONNX export and parity"]
    B --> E["Evaluation evidence"]
    C --> F["Local FastAPI"]
    D --> F
    E --> F
    E --> G["MLflow local import"]
    F --> H["Browser workbench"]
    A --> I["Aligned demo windows"]
    I --> F
```

The browser consumes evidence endpoints and sends ordered feature vectors
to the prediction endpoint. It does not execute model training. Python
loads trusted, checksum-verified local model artifacts only. ONNX
inference is offered only for exports that matched the recorded labels.
The browser's activity illustration is independent of the sensor
waveforms; playback synchronizes time, not estimated joint coordinates.

This is a single-machine demonstration, not an authenticated public API.
Do not accept untrusted joblib artifacts or expose the local service directly
to the Internet. Docker Compose maps the port to localhost.
