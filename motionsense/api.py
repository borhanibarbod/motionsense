"""Local inference API. Loads only the artifacts produced by this project."""
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import Annotated, Literal
from time import perf_counter_ns

import joblib
import sklearn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from threadpoolctl import threadpool_limits

from .data import feature_vector, sha256


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str | None = None
    engine: Literal["sklearn", "onnx"] = "sklearn"
    features: list[Annotated[float, Field(strict=True, allow_inf_nan=False, ge=-1, le=1)]] = Field(min_length=561, max_length=561)


def create_app(root=None):
    root = Path(root or os.environ.get("HAR_PROJECT_ROOT", Path(__file__).resolve().parents[1]))

    @asynccontextmanager
    async def lifespan(app):
        report = json.loads((root / "results/evaluation.json").read_text())
        schema = json.loads((root / "results/feature_schema.json").read_text())
        if report["runtime"]["sklearn"] != sklearn.__version__:
            raise RuntimeError("Model environment mismatch. Install the pinned dependencies.")
        models = {}
        for name, meta in report["selected_models"].items():
            if not name.replace("_", "").isalnum():
                raise RuntimeError("Invalid artifact identifier")
            artifact = root / "models" / (name + ".joblib")
            if sha256(artifact) != meta["artifact_sha256"]:
                raise RuntimeError("Artifact checksum mismatch")
            # Never load user-submitted or untrusted pickle/joblib files.
            models[name] = joblib.load(artifact)
        app.state.models = models
        app.state.onnx_models = {}
        benchmark_path = root / "results/onnx_benchmark.json"
        app.state.benchmark = json.loads(benchmark_path.read_text()) if benchmark_path.is_file() else None
        if app.state.benchmark is not None:
            import onnxruntime as ort
            if ort.__version__ != app.state.benchmark["versions"]["onnxruntime"]:
                raise RuntimeError("ONNX Runtime version mismatch")
            for name, meta in app.state.benchmark["models"].items():
                if name not in models or report["selected_models"][name]["artifact_sha256"] != meta["joblib_sha256"]:
                    raise RuntimeError("Stale ONNX benchmark; regenerate exports")
                if meta["train_mismatch"] or meta["test_mismatch"]:
                    continue
                path = root / "models" / (name + ".onnx")
                if sha256(path) != meta["onnx_sha256"]:
                    raise RuntimeError("ONNX artifact checksum mismatch")
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                app.state.onnx_models[name] = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        diagnostic_path = root / "results/diagnostics.json"
        app.state.diagnostics = json.loads(diagnostic_path.read_text()) if diagnostic_path.is_file() else None
        pca_path = root / "results/pca.json"
        app.state.pca = json.loads(pca_path.read_text()) if pca_path.is_file() else None
        if app.state.pca is not None:
            pca = app.state.pca
            if pca["artifact_sha256"] != report["selected_models"][pca["model"]]["artifact_sha256"]:
                raise RuntimeError("Stale PCA report; regenerate it")
        app.state.report = report
        app.state.schema = schema
        demo_path = root / "results/demo_samples.json"
        app.state.samples = json.loads(demo_path.read_text()) if demo_path.is_file() else None
        with threadpool_limits(limits=1):
            yield

    app = FastAPI(title="MotionSense HAR", version="0.3.0", lifespan=lifespan, docs_url=None, redoc_url=None)

    web = Path(__file__).resolve().parent / "static"
    if (web / "index.html").is_file():
        app.mount("/static", StaticFiles(directory=web), name="static")

        @app.get("/docs", include_in_schema=False)
        def local_docs():
            return get_swagger_ui_html(openapi_url=app.openapi_url, title="MotionSense API",
                                       swagger_js_url="/static/swagger-ui-bundle.js",
                                       swagger_css_url="/static/swagger-ui.css",
                                       swagger_favicon_url="/static/favicon-32x32.png",
                                       swagger_ui_parameters={"validatorUrl": None})

        @app.get("/", include_in_schema=False)
        def workbench():
            return FileResponse(web / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/pca")
    def pca():
        if app.state.pca is None:
            raise HTTPException(status_code=404, detail="PCA report unavailable")
        return app.state.pca

    @app.get("/health")
    def health():
        return {"status":"ok","models":list(app.state.models),"onnx_models":list(app.state.onnx_models)}

    @app.get("/schema")
    def schema():
        return app.state.schema

    @app.get("/evaluation")
    def evaluation():
        return app.state.report

    @app.get("/diagnostics")
    def diagnostics():
        if app.state.diagnostics is None:
            raise HTTPException(status_code=404, detail="Diagnostics unavailable")
        return app.state.diagnostics

    @app.get("/benchmark")
    def benchmark():
        if app.state.benchmark is None:
            raise HTTPException(status_code=404, detail="Benchmark unavailable")
        return app.state.benchmark

    @app.get("/samples")
    def samples():
        if app.state.samples is None:
            raise HTTPException(status_code=404, detail="Demo samples unavailable")
        return app.state.samples

    @app.post("/predict")
    def predict(body: PredictRequest):
        name = body.model or app.state.report["winner"]
        if name not in app.state.models:
            raise HTTPException(status_code=404, detail="Unknown model")
        try:
            vector=feature_vector(body.features)
        except (ValueError, TypeError) as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        if body.engine == "onnx" and name not in app.state.onnx_models:
            raise HTTPException(status_code=404, detail="ONNX model not available")
        start=perf_counter_ns()
        if body.engine == "onnx":
            import numpy as np
            session = app.state.onnx_models[name]
            label = str(session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: vector.astype(np.float32)})[0][0])
        else:
            label=str(app.state.models[name].predict(vector)[0])
        duration=(perf_counter_ns()-start)/1e6
        return {"activity":label,"model":name,"engine":body.engine,"inference_ms":duration}

    return app


app = create_app()
