FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
WORKDIR /app
COPY requirements.txt constraints-runtime.txt .
RUN pip install --no-cache-dir -c constraints-runtime.txt -r requirements.txt && pip check
COPY motionsense motionsense
COPY results/evaluation.json results/feature_schema.json results/demo_samples.json results/diagnostics.json results/onnx_benchmark.json results/pca.json results/
COPY models models
USER 10001:10001
EXPOSE 8080
CMD ["python", "-m", "uvicorn", "motionsense.api:app", "--host", "0.0.0.0", "--port", "8080"]
