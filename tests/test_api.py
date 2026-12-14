import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from src.api.routes import create_app

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"


class TestFastAPIRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TemporaryDirectory()
        base = Path(self.tmp_dir.name)
        self.app = create_app(
            storage_path=base / "customers.json",
            kb_dir=KB_DIR,
            report_path=base / "report.csv",
            api_key="",
            verify_email_dns=False,
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_health_and_rag_endpoints(self) -> None:
        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "ok")
        self.assertGreater(body["indexed_chunks"], 0)

        search = self.client.get("/rag/search", params={"q": "remboursement sous combien de jours"})
        self.assertEqual(search.status_code, 200)
        self.assertGreater(len(search.json()["passages"]), 0)

        reindex = self.client.post("/rag/reindex")
        self.assertEqual(reindex.status_code, 200)
        self.assertGreater(reindex.json()["indexed_chunks"], 0)

    def test_customer_lifecycle_process_hitl_and_analytics(self) -> None:
        invalid_email = self.client.post(
            "/customers",
            json={"name": "Ali", "email": "bad-email", "message": "Test"},
        )
        self.assertEqual(invalid_email.status_code, 400)

        blocked_domain = self.client.post(
            "/customers",
            json={"name": "Ali", "email": "ali@example.com", "message": "Test"},
        )
        self.assertEqual(blocked_domain.status_code, 400)

        c1 = self.client.post(
            "/customers",
            json={
                "name": "Youssef",
                "email": "youssef@gmail.com",
                "message": "Mon colis est arrivé endommagé et cassé.",
            },
        )
        self.assertEqual(c1.status_code, 201)
        c2 = self.client.post(
            "/customers",
            json={
                "name": "Ahmed",
                "email": "ahmed@outlook.com",
                "message": "Où en est la livraison de mon colis ?",
            },
        )
        self.assertEqual(c2.status_code, 201)

        processed = self.client.post("/customers/process")
        self.assertEqual(processed.status_code, 200)
        analyses = processed.json()
        self.assertEqual(len(analyses), 2)
        self.assertTrue(analyses[0]["requires_escalation"])
        self.assertFalse(analyses[1]["requires_escalation"])
        self.assertGreater(len(analyses[1]["rag_sources"]), 0)

        pending_only = self.client.get("/customers", params={"status": "pending"})
        self.assertEqual(pending_only.status_code, 200)
        self.assertEqual(len(pending_only.json()), 1)
        self.assertEqual(pending_only.json()[0]["id"], 1)

        missing = self.client.get("/customers/999")
        self.assertEqual(missing.status_code, 404)

        resolved = self.client.patch("/customers/1/resolve")
        self.assertEqual(resolved.status_code, 200)
        self.assertEqual(resolved.json()["status"], "resolved")

        kpis = self.client.get("/analytics/kpis")
        self.assertEqual(kpis.status_code, 200)
        self.assertEqual(kpis.json()["total_clients"], 2)
        self.assertEqual(kpis.json()["resolved_clients"], 2)
        self.assertEqual(kpis.json()["resolution_rate_pct"], 100.0)

        export = self.client.get("/analytics/export")
        self.assertEqual(export.status_code, 200)
        self.assertIn("text/csv", export.headers["content-type"])
        self.assertIn("Youssef", export.text)

        deleted = self.client.delete("/customers/2")
        self.assertEqual(deleted.status_code, 200)
        self.assertTrue(deleted.json()["deleted"])
        self.assertEqual(self.client.get("/customers/2").status_code, 404)
        self.assertEqual(self.client.delete("/customers/999").status_code, 404)


if __name__ == "__main__":
    unittest.main()
