import io
import json
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.agent import AnalysisResult, CustomerIntelligenceAgent
from src.api.routes import create_app
from src.customer_manager import CustomerManager
from src.models import Customer
from src.rag.retriever import KnowledgeBaseRetriever
from src.tools import AgentToolRegistry
from src.webhook import WebhookNotifier

ROOT_DIR = Path(__file__).resolve().parent.parent
KB_DIR = ROOT_DIR / "data" / "knowledge_base"
N8N_WORKFLOW_PATH = ROOT_DIR / "workflows" / "n8n_helpflow_escalation.json"


class _FakeResponse:
    def __init__(self, payload: dict[str, object], status_code: int = 200) -> None:
        self._stream = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.status = status_code

    def read(self) -> bytes:
        return self._stream.read()

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestToolsAndWebhooks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TemporaryDirectory()
        self.base = Path(self.tmp_dir.name)
        self.manager = CustomerManager(storage_path=self.base / "customers.json")
        self.manager.add_client("Youssef", "youssef@gmail.com", "Produit cassé à l'arrivée.")
        self.retriever = KnowledgeBaseRetriever(kb_dir=KB_DIR)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_tool_registry_executes_tools_and_handles_errors(self) -> None:
        registry = AgentToolRegistry(retriever=self.retriever, manager=self.manager)

        found = registry.execute("get_customer_ticket", {"customer_id": 1})
        self.assertTrue(found.payload["found"])
        self.assertEqual(found.payload["customer"]["name"], "Youssef")

        listed = registry.execute("list_tickets_by_status", {"status": "pending"})
        self.assertEqual(listed.payload["count"], 1)

        kb = registry.execute("search_knowledge_base", {"query": "produit cassé", "top_k": 2})
        self.assertGreater(kb.payload["count"], 0)
        self.assertIn("refund_policy.md", kb.sources)

        esc = registry.execute("escalate_ticket_hitl", {"customer_id": 1, "reason": "Dommage matériel"})
        self.assertTrue(esc.payload["escalated"])

        unknown = registry.execute("drop_database", {})
        self.assertIn("error", unknown.payload)

    def test_agent_multi_step_tool_calling_loop(self) -> None:
        agent = CustomerIntelligenceAgent(
            api_key="fake-key",
            retriever=self.retriever,
            enable_tools=True,
        )
        agent.tool_registry.manager = self.manager
        customer = self.manager.search_client(1)
        assert customer is not None

        responses = iter([
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "search_knowledge_base",
                                        "arguments": json.dumps({"query": "produit cassé"}),
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "escalate_ticket_hitl",
                                        "arguments": json.dumps({"customer_id": 1, "reason": "Article cassé"}),
                                    },
                                },
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({
                                "category": "produit_endommage",
                                "sentiment": "negatif",
                                "urgency": "haute",
                                "suggested_reply": "Merci d'envoyer une photo et votre numéro de commande.",
                            }),
                        }
                    }
                ]
            },
        ])

        with patch("src.agent.urllib.request.urlopen", side_effect=lambda *a, **kw: _FakeResponse(next(responses))):
            result = agent.analyze_customer(customer)

        self.assertEqual(result.tool_calls_used, ["search_knowledge_base", "escalate_ticket_hitl"])
        self.assertTrue(result.requires_escalation)
        self.assertTrue(result.suggested_reply.startswith("[ESCALADE PRIORITAIRE]"))
        self.assertIn("refund_policy.md", result.rag_sources)

    def test_webhook_notifier_behavior_and_resilience(self) -> None:
        customer = Customer(1, "Youssef", "youssef@gmail.com", "Article cassé")
        analysis = AnalysisResult(
            customer_id=1,
            category="produit_endommage",
            sentiment="negatif",
            urgency="haute",
            requires_escalation=True,
            suggested_reply="[ESCALADE PRIORITAIRE] En attente conseiller.",
            engine_used="heuristic:lexical-rules",
        )

        disabled = WebhookNotifier(webhook_url="")
        res_skip = disabled.notify_escalation(customer, analysis)
        self.assertFalse(res_skip.sent)

        active = WebhookNotifier(webhook_url="http://localhost:5678/webhook/test")
        with patch("src.webhook.urllib.request.urlopen", return_value=_FakeResponse({"ok": True}, 200)):
            res_ok = active.notify_escalation(customer, analysis)
        self.assertTrue(res_ok.sent)
        self.assertEqual(res_ok.status_code, 200)

        with patch("src.webhook.urllib.request.urlopen", side_effect=urllib.error.URLError("down")):
            res_err = active.notify_escalation(customer, analysis)
        self.assertFalse(res_err.sent)
        self.assertIn("Échec", res_err.detail)

    def test_n8n_ingest_endpoint_and_workflow_json(self) -> None:
        workflow_data = json.loads(N8N_WORKFLOW_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(workflow_data["nodes"]), 5)
        self.assertIn("Escalade HITL Requise ?", workflow_data["connections"])

        app = create_app(
            storage_path=self.base / "api_customers.json",
            kb_dir=KB_DIR,
            report_path=self.base / "report.csv",
            api_key="",
            webhook_url="http://n8n:5678/webhook/helpflow-escalation",
            verify_email_dns=False,
        )
        client = TestClient(app)

        with patch("src.webhook.urllib.request.urlopen", return_value=_FakeResponse({"ok": True}, 200)):
            esc_resp = client.post(
                "/webhooks/n8n/ticket",
                json={
                    "name": "Karim",
                    "email": "karim@gmail.com",
                    "message": "Urgent : double prélèvement constaté sur ma carte.",
                },
            )
        self.assertEqual(esc_resp.status_code, 201)
        esc_data = esc_resp.json()
        self.assertTrue(esc_data["analysis"]["requires_escalation"])
        self.assertTrue(esc_data["escalation_notified"])
        self.assertEqual(esc_data["customer"]["status"], "pending")

        auto_resp = client.post(
            "/webhooks/n8n/ticket",
            json={
                "name": "Sara",
                "email": "sara@outlook.com",
                "message": "Je souhaite suivre la livraison de mon colis.",
            },
        )
        self.assertEqual(auto_resp.status_code, 201)
        auto_data = auto_resp.json()
        self.assertFalse(auto_data["analysis"]["requires_escalation"])
        self.assertFalse(auto_data["escalation_notified"])
        self.assertEqual(auto_data["customer"]["status"], "resolved")


if __name__ == "__main__":
    unittest.main()
