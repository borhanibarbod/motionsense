import csv
import json
import tempfile
import shutil
from pathlib import Path
import unittest
from fastapi.testclient import TestClient
from motionsense.api import create_app
from motionsense.data import LABELS

ROOT=Path(__file__).resolve().parents[1]


class ApiTests(unittest.TestCase):
    def test_predict_and_validation(self):
        with TestClient(create_app(ROOT)) as client:
            self.assertEqual(client.get("/health").status_code,200)
            self.assertEqual(len(client.get("/schema").json()["features"]),561)
            samples=client.get("/samples").json()["samples"]
            self.assertEqual(len(samples),12)
            self.assertTrue(all(len(s["features"])==561 and len(s["signals"]["body_acc_x"])==128 for s in samples))
            for model in client.get("/health").json()["models"]:
                with (ROOT/"results"/f"{model}_predictions.csv").open(newline="") as f:
                    expected={int(r["row_index"]):r["predicted"] for r in csv.DictReader(f)}
                for sample in samples:
                    for engine in ("sklearn", "onnx"):
                        response=client.post("/predict",json={"model":model,"engine":engine,"features":sample["features"]})
                        self.assertEqual(response.status_code,200)
                        self.assertIn(response.json()["activity"],LABELS)
                        self.assertEqual(response.json()["model"],model)
                        self.assertEqual(response.json()["engine"],engine)
                        self.assertEqual(response.json()["activity"],expected[sample["test_index"]])
            self.assertEqual(client.post("/predict",json={"features":[0]*560}).status_code,422)
            self.assertEqual(client.post("/predict",json={"features":[2]*561}).status_code,422)
            self.assertEqual(client.post("/predict",json={"features":["0"]*561}).status_code,422)
            self.assertEqual(client.post("/predict",json={"features":[0]*561,"model":"missing"}).status_code,404)
            self.assertEqual(client.post("/predict",json={"features":[0]*561,"extra":1}).status_code,422)
            self.assertEqual(client.get("/evaluation").status_code,200)
            self.assertEqual(client.get("/diagnostics").status_code,200)
            self.assertEqual(client.get("/benchmark").status_code,200)
            pca=client.get("/pca").json()
            self.assertEqual(pca["components"],len(pca["cumulative_variance"]))
            self.assertTrue(all(a<=b for a,b in zip(pca["cumulative_variance"],pca["cumulative_variance"][1:])))
            report=client.get("/evaluation").json()
            self.assertAlmostEqual(pca["cumulative_variance"][-1],report["selected_models"][pca["model"]]["explained_variance"])
            self.assertEqual(client.get("/").status_code,200)
            self.assertEqual(client.get("/static/app.js").status_code,200)
            self.assertIn("/static/swagger-ui-bundle.js",client.get("/docs").text)
            self.assertEqual(client.post("/predict",json={"features":[0]*561,"engine":"invalid"}).status_code,422)

    def test_tampered_onnx_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(ROOT/"results", root/"results")
            shutil.copytree(ROOT/"models", root/"models")
            name=next(iter(json.loads((root/"results/onnx_benchmark.json").read_text())["models"]))
            (root/"models"/f"{name}.onnx").write_bytes(b"invalid")
            with self.assertRaisesRegex(RuntimeError,"ONNX artifact checksum mismatch"):
                with TestClient(create_app(root)):
                    pass

    def test_tampered_artifact_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"results").mkdir()
            (root/"models").mkdir()
            for name in ("evaluation.json","feature_schema.json"):
                (root/"results"/name).write_bytes((ROOT/"results"/name).read_bytes())
            report=json.loads((root/"results/evaluation.json").read_text())
            for name in report["selected_models"]:
                (root/"models"/f"{name}.joblib").write_bytes(b"invalid")
            with self.assertRaisesRegex(RuntimeError,"checksum mismatch"):
                with TestClient(create_app(root)):
                    pass
