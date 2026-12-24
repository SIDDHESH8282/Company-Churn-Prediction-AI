"""
Automated tests for ChurnGuard AI Multi-Industry AutoML Upgrade:
- Safe DB migration preserving default IBM Telco Demo profile
- Profile creation & strict cross-profile data isolation
- CSV auto-inspection (data types, missing values, target/ID/timestamp detection)
- Blocking supervised training when churn labels are missing
- Universal AutoML training on non-telecom schemas (SaaS & Banking)
- Dynamic prediction, native XGBoost TreeSHAP / fallback disclosure, & industry retention advice
- Genuine timestamp churn trends & executive report export
"""
import io
import sys
import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.main import app  # noqa: E402
from app.services.industry_datasets import generate_industry_synthetic_dataset  # noqa: E402


class TestMultiIndustryAutoML(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()
        cls.created_profile_ids = []

    @classmethod
    def tearDownClass(cls):
        for pid in cls.created_profile_ids:
            cls.client.delete(f"/api/profiles/{pid}")
        cls._cm.__exit__(None, None, None)

    def test_01_default_ibm_profile_preserved(self):
        profiles = self.client.get("/api/profiles").json()
        self.assertGreaterEqual(len(profiles), 1)
        default_p = profiles[0]
        self.assertTrue(default_p["is_default"])
        self.assertEqual(default_p["industry"], "telecom")

        summ = self.client.get("/api/dashboard/summary").json()
        self.assertEqual(summ["kpis"]["total_customers"], 7043)
        self.assertGreater(summ["kpis"]["model_roc_auc"], 0.80)
        # IBM Telco has NO timestamp column -> churn trend MUST be false
        self.assertFalse(summ["has_churn_trend"])
        print("PASS default IBM profile preserved (7043 rows, no fake trend)")

    def test_02_inspect_unlabeled_csv_blocks_automl(self):
        df = pd.DataFrame({
            "user_id": [f"U{i}" for i in range(60)],
            "monthly_spend": [10.0 + i for i in range(60)],
            "visits": [i % 10 for i in range(60)],
        })
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        buf.seek(0)
        res = self.client.post("/api/datasets/inspect", files={"file": ("unlabeled.csv", buf, "text/csv")})
        self.assertEqual(res.status_code, 200)
        d = res.json()
        self.assertFalse(d["ready_for_training"])
        self.assertFalse(d["has_churn_labels"])
        self.assertTrue(any("label" in w.lower() or "target" in w.lower() for w in d["warnings"]))
        print("PASS unlabeled CSV correctly blocked from supervised AutoML")

    def test_03_saas_profile_full_automl_and_isolation(self):
        # Create isolated SaaS profile
        p_res = self.client.post("/api/profiles", json={"name": "Test SaaS Workspace", "industry": "saas"})
        self.assertEqual(p_res.status_code, 201)
        saas_pid = p_res.json()["id"]
        self.created_profile_ids.append(saas_pid)
        hdr = {"X-Profile-Id": str(saas_pid)}

        # Initially empty — must NOT see default IBM Telco customers!
        empty_cust = self.client.get("/api/customers", headers=hdr).json()
        self.assertEqual(empty_cust["total"], 0)

        # Generate clearly labeled synthetic SaaS dataset + auto-train AutoML
        gen = self.client.post(
            "/api/datasets/generate-synthetic",
            headers=hdr,
            json={"industry": "saas", "n_rows": 400, "name": "SaaS Synthetic Test", "activate": True, "auto_train": True, "seed": 123},
        )
        self.assertEqual(gen.status_code, 201)
        gd = gen.json()
        self.assertTrue(gd["is_synthetic"])
        self.assertEqual(gd["row_count"], 400)
        self.assertTrue(gd["has_timestamps"])

        # Verify genuine timestamp churn trend is populated
        summ = self.client.get("/api/dashboard/summary", headers=hdr).json()
        self.assertTrue(summ["has_churn_trend"])
        self.assertGreaterEqual(len(summ["charts"]["churn_trend"]), 2)
        self.assertGreater(summ["kpis"]["model_roc_auc"], 0.65)
        self.assertEqual(summ["kpis"]["total_customers"], 400)

        # Verify dynamic schema returned on active model
        metrics = self.client.get("/api/models/metrics", headers=hdr).json()
        schema_names = [f["name"] for f in metrics["active_model"]["input_schema"]]
        self.assertIn("mrr", schema_names)
        self.assertIn("nps_score", schema_names)

        # Verify cross-profile customer isolation (cannot read SaaS customer using default profile!)
        saas_cust = self.client.get("/api/customers?page=1&page_size=5", headers=hdr).json()["items"][0]
        cross_read = self.client.get(f"/api/customers/{saas_cust['id']}")  # default profile
        self.assertEqual(cross_read.status_code, 404)

        # Verify SaaS dynamic prediction works
        pred = self.client.post(
            "/api/predict",
            headers=hdr,
            json={
                "external_customer_id": "SAAS-PROSPECT",
                "features": {
                    "tenure_months": 2,
                    "mrr": 149,
                    "seats_used": 2,
                    "login_frequency_weekly": 0.5,
                    "feature_adoption_pct": 12,
                    "nps_score": 2,
                    "support_tickets_90d": 6,
                    "plan_tier": "Starter",
                    "billing_cycle": "Monthly",
                    "onboarding_completed": "No",
                },
            },
        )
        self.assertEqual(pred.status_code, 200)
        self.assertGreater(pred.json()["churn_probability"], 0.5)

        # Verify industry-specific retention advice
        adv = self.client.post(f"/api/customers/{saas_cust['id']}/retention-advice", headers=hdr, json={"force_refresh": True})
        self.assertEqual(adv.status_code, 200)
        self.assertEqual(adv.json()["industry"], "saas")
        self.assertIn("Saas", adv.json()["risk_summary"])

        # Verify downloadable reports
        rj = self.client.get("/api/reports/export?format=json", headers=hdr)
        self.assertEqual(rj.status_code, 200)
        rc = self.client.get("/api/reports/export?format=csv", headers=hdr)
        self.assertEqual(rc.status_code, 200)
        self.assertIn("section,metric,value", rc.text)
        print("PASS SaaS profile AutoML + dynamic predict + genuine trend + strict isolation + reports")

    def test_04_banking_csv_inspect_and_train(self):
        p_res = self.client.post("/api/profiles", json={"name": "Test Bank Workspace", "industry": "banking"})
        self.assertEqual(p_res.status_code, 201)
        bank_pid = p_res.json()["id"]
        self.created_profile_ids.append(bank_pid)
        hdr = {"X-Profile-Id": str(bank_pid)}

        df = generate_industry_synthetic_dataset("banking", n_rows=320, seed=55)
        buf = io.BytesIO()
        df.to_csv(buf, index=False)
        csv_bytes = buf.getvalue()

        # Inspect banking CSV (target is 'exited', not 'Churn'!)
        ins = self.client.post("/api/datasets/inspect", files={"file": ("bank.csv", io.BytesIO(csv_bytes), "text/csv")})
        self.assertEqual(ins.status_code, 200)
        id_res = ins.json()
        self.assertEqual(id_res["detected_target_column"], "exited")
        self.assertTrue(id_res["ready_for_training"])

        # Upload & Auto-Train
        up = self.client.post(
            "/api/datasets/upload",
            headers=hdr,
            files={"file": ("bank.csv", io.BytesIO(csv_bytes), "text/csv")},
            data={
                "name": "Banking Test Upload",
                "domain": "banking",
                "is_synthetic": "true",
                "activate": "true",
                "auto_train": "true",
                "target_column": "exited",
                "id_column": "customer_id",
            },
        )
        self.assertEqual(up.status_code, 201)
        m = self.client.get("/api/models/metrics", headers=hdr).json()
        self.assertIsNotNone(m["active_model"])
        self.assertEqual(len(m["latest_run"]["comparison_metrics"]), 3)
        print("PASS Banking CSV auto-detect ('exited') + upload + AutoML (3 models)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
