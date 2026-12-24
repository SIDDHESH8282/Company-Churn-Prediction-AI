"""
Comprehensive end-to-end test suite for ChurnGuard AI backend API.
Runs with either pytest or standard library: `python backend/tests/test_api.py`.
"""
import io
import sys
import unittest
from pathlib import Path
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import app  # noqa: E402


class TestChurnGuardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)

    def test_01_health(self):
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["status"], "ok")
        self.assertTrue(d["database_connected"])
        self.assertEqual(d["active_dataset"], "IBM Telco Customer Churn")
        self.assertFalse(d["active_dataset_synthetic"])
        self.assertIsNotNone(d["active_model"])
        print("PASS health:", d["active_model"], "openai:", d["openai_configured"])

    def test_02_dashboard_summary(self):
        res = self.client.get("/api/dashboard/summary")
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertTrue(d["has_data"])
        self.assertEqual(d["kpis"]["total_customers"], 7043)
        self.assertGreater(d["kpis"]["model_roc_auc"], 0.80)
        self.assertEqual(len(d["charts"]["risk_distribution"]), 4)
        self.assertEqual(len(d["charts"]["by_contract"]), 3)
        print("PASS dashboard KPIs:", d["kpis"])

    def test_03_customers_explorer_and_export(self):
        res = self.client.get("/api/customers?page=1&page_size=15&sort_by=predicted_churn_prob&sort_dir=desc")
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertEqual(d["total"], 7043)
        self.assertEqual(len(d["items"]), 15)
        first = d["items"][0]
        self.assertIsNotNone(first["predicted_churn_prob"])

        # Filter Critical
        crit = self.client.get("/api/customers?risk_category=Critical&page_size=10").json()
        self.assertGreater(crit["total"], 0)
        for item in crit["items"]:
            self.assertEqual(item["predicted_risk_category"], "Critical")

        # Profile lookup
        det = self.client.get(f"/api/customers/{first['id']}")
        self.assertEqual(det.status_code, 200)
        self.assertEqual(det.json()["external_customer_id"], first["external_customer_id"])

        # CSV export
        exp = self.client.get("/api/customers/export?risk_category=Critical")
        self.assertEqual(exp.status_code, 200)
        self.assertIn("customer_id", exp.text)
        print("PASS customers explorer + export:", crit["total"], "critical customers")

    def test_04_explanation(self):
        cust = self.client.get("/api/customers?page=1&page_size=5&sort_by=predicted_churn_prob&sort_dir=desc").json()["items"][0]
        res = self.client.get(f"/api/customers/{cust['id']}/explanation")
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertGreater(d["churn_probability"], 0.7)
        self.assertGreater(len(d["all_contributions"]), 5)
        self.assertIn("disclosure", d)
        print("PASS explanation:", d["explainer_type"], "fallback:", d["is_fallback"], "prob:", d["churn_probability"])

    def test_05_retention_advice_fallback(self):
        cust = self.client.get("/api/customers?page=1&page_size=5&sort_by=predicted_churn_prob&sort_dir=desc").json()["items"][0]
        res = self.client.post(f"/api/customers/{cust['id']}/retention-advice", json={"force_refresh": True})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertIn(d["generation_mode"], {"openai", "deterministic_fallback"})
        self.assertGreaterEqual(len(d["recommendations"]), 1)
        self.assertGreater(len(d["suggested_message"]), 20)
        self.assertIn("guarantee", d["disclaimer"].lower())
        print("PASS retention advice mode:", d["generation_mode"])

    def test_06_single_and_batch_predictions(self):
        high_risk = {
            "external_customer_id": "TEST-HIGH-RISK",
            "gender": "Female",
            "senior_citizen": 0,
            "partner": "No",
            "dependents": "No",
            "tenure": 3,
            "phone_service": "Yes",
            "multiple_lines": "No",
            "internet_service": "Fiber optic",
            "online_security": "No",
            "online_backup": "No",
            "device_protection": "No",
            "tech_support": "No",
            "streaming_tv": "Yes",
            "streaming_movies": "No",
            "contract": "Month-to-month",
            "paperless_billing": "Yes",
            "payment_method": "Electronic check",
            "monthly_charges": 89.5,
            "save_prediction": True,
        }
        r1 = self.client.post("/api/predict", json=high_risk)
        self.assertEqual(r1.status_code, 200)
        p1 = r1.json()
        self.assertGreater(p1["churn_probability"], 0.6)

        low_risk = dict(
            high_risk,
            external_customer_id="TEST-LOW-RISK",
            tenure=65,
            contract="Two year",
            internet_service="DSL",
            online_security="Yes",
            tech_support="Yes",
            payment_method="Bank transfer (automatic)",
            monthly_charges=55.0,
        )
        rb = self.client.post("/api/predict/batch", json={"customers": [high_risk, low_risk]})
        self.assertEqual(rb.status_code, 200)
        bd = rb.json()
        self.assertEqual(bd["count"], 2)
        self.assertGreater(bd["predictions"][0]["churn_probability"], bd["predictions"][1]["churn_probability"])

        # Batch CSV scoring
        tpl = self.client.get("/api/datasets/template").text.encode("utf-8")
        rcsv = self.client.post("/api/predict/batch-csv", files={"file": ("batch.csv", io.BytesIO(tpl), "text/csv")})
        self.assertEqual(rcsv.status_code, 200)
        self.assertEqual(rcsv.json()["count"], 2)
        print("PASS single/batch/csv predictions:", p1["churn_probability"], "vs", bd["predictions"][1]["churn_probability"])

    def test_07_what_if_simulator(self):
        cust = self.client.get("/api/customers?page=1&page_size=5&sort_by=predicted_churn_prob&sort_dir=desc").json()["items"][0]
        res = self.client.post(
            "/api/simulator/predict",
            json={
                "customer_id": cust["id"],
                "modifications": {"contract": "Two year", "tenure": 60, "monthly_charges": 45.0},
            },
        )
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertLess(d["scenario_probability"], d["original_probability"])
        self.assertIn("hypothetical", d["disclaimer"].lower())
        print("PASS simulator delta:", d["original_probability"], "->", d["scenario_probability"])

    def test_08_chat_assistant(self):
        questions = [
            "How many customers are at high risk?",
            "What is the overall actual churn rate?",
            "Which contract type has the highest churn?",
            "Which customers have the highest predicted churn?",
            "What are the most important churn factors?",
            "Which customer segments need attention?",
        ]
        for q in questions:
            res = self.client.post("/api/chat", json={"message": q})
            self.assertEqual(res.status_code, 200)
            self.assertGreater(len(res.json()["answer"]), 20)
        print("PASS chat assistant:", len(questions), "intents verified")

    def test_09_segments_and_models(self):
        segs = self.client.get("/api/segments")
        self.assertEqual(segs.status_code, 200)
        self.assertEqual(len(segs.json()), 4)

        mods = self.client.get("/api/models/metrics")
        self.assertEqual(mods.status_code, 200)
        md = mods.json()
        self.assertIsNotNone(md["active_model"])
        self.assertEqual(len(md["latest_run"]["comparison_metrics"]), 3)
        print("PASS segments (4) + model metrics (3 algorithms compared)")

    def test_10_csv_validation_and_synthetic(self):
        bad = self.client.post("/api/datasets/upload", files={"file": ("bad.txt", b"hello", "text/plain")})
        self.assertEqual(bad.status_code, 400)

        # Synthetic dataset generation (without activating)
        syn = self.client.post(
            "/api/datasets/generate-synthetic",
            json={"n_rows": 300, "name": "Test Synthetic Cohort", "activate": False, "seed": 99},
        )
        self.assertEqual(syn.status_code, 201)
        sd = syn.json()
        self.assertTrue(sd["is_synthetic"])
        self.assertEqual(sd["row_count"], 300)

        # CSV upload validation (without activating)
        tpl = self.client.get("/api/datasets/template").text.encode("utf-8")
        up = self.client.post(
            "/api/datasets/upload",
            files={"file": ("mini.csv", io.BytesIO(tpl), "text/csv")},
            data={"name": "Mini Test Upload", "domain": "saas", "is_synthetic": "true", "activate": "false"},
        )
        self.assertEqual(up.status_code, 201)
        self.assertEqual(up.json()["row_count"], 2)
        print("PASS csv validation + synthetic generation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
