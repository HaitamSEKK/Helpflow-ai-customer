import io
import json
import unittest
import urllib.error
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.agent import CustomerIntelligenceAgent
from src.customer_manager import CustomerManager


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._stream = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._stream.read()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestCustomerIntelligenceAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = TemporaryDirectory()
        self.storage_path = Path(self.tmp_dir.name) / "test_customers.json"
        self.manager = CustomerManager(storage_path=self.storage_path)
        self.agent = CustomerIntelligenceAgent(api_key="")  # Force le moteur déterministe

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_high_urgency_triggers_hitl_escalation(self) -> None:
        self.manager.add_client("Youssef", "youssef@example.com", "Produit arrivé endommagé.")
        results = self.agent.process_pending_tickets(self.manager)

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].requires_escalation)
        self.assertEqual(results[0].urgency, "haute")
        self.assertIn("[ESCALADE PRIORITAIRE]", results[0].suggested_reply)
        self.assertEqual(self.manager.filter_clients("pending")[0].id, 1)

    def test_standard_ticket_auto_resolves_and_persists(self) -> None:
        self.manager.add_client("Nadia", "nadia@example.com", "Problème de facturation.")
        results = self.agent.process_pending_tickets(self.manager)

        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].requires_escalation)
        self.assertEqual(results[0].category, "facturation")

        reloaded = CustomerManager(storage_path=self.storage_path)
        self.assertEqual(reloaded.get_customer_statistics()["resolved_clients"], 1)

    def test_weighted_scoring_prioritizes_stronger_category_signal(self) -> None:
        self.manager.add_client(
            "Karim",
            "karim@example.com",
            "Il y a un double prélèvement sur mon paiement malgré le suivi.",
        )
        results = self.agent.process_pending_tickets(self.manager)

        self.assertEqual(results[0].category, "facturation")
        self.assertTrue(results[0].requires_escalation)

    def test_llm_network_error_falls_back_to_rules(self) -> None:
        llm_agent = CustomerIntelligenceAgent(api_key="fake-key")
        self.manager.add_client("Sara", "sara@example.com", "Je veux annuler et demander un remboursement.")

        with patch("src.agent.urllib.request.urlopen", side_effect=urllib.error.URLError("timeout")):
            results = llm_agent.process_pending_tickets(self.manager)

        self.assertEqual(results[0].engine_used, "heuristic:lexical-rules")
        self.assertEqual(results[0].category, "remboursement")

    def test_invalid_llm_urgency_triggers_safe_fallback(self) -> None:
        llm_agent = CustomerIntelligenceAgent(api_key="fake-key")
        self.manager.add_client("Youssef", "youssef@example.com", "Mon colis est cassé et urgent.")

        invalid_payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "category": "produit_endommage",
                            "sentiment": "negatif",
                            "urgency": "high",  # valeur hors schéma attendu
                            "suggested_reply": "Nous vérifions votre dossier.",
                        })
                    }
                }
            ]
        }

        with patch("src.agent.urllib.request.urlopen", return_value=_FakeHTTPResponse(invalid_payload)):
            results = llm_agent.process_pending_tickets(self.manager)

        self.assertEqual(results[0].engine_used, "heuristic:lexical-rules")
        self.assertTrue(results[0].requires_escalation)
        self.assertEqual(self.manager.filter_clients("pending")[0].id, 1)

    def test_valid_llm_high_urgency_adds_escalation_prefix(self) -> None:
        llm_agent = CustomerIntelligenceAgent(api_key="fake-key")
        self.manager.add_client("Youssef", "youssef@example.com", "Produit cassé.")

        valid_payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({
                            "category": "produit_endommage",
                            "sentiment": "negatif",
                            "urgency": "Haute",
                            "suggested_reply": "Votre demande est transmise à un conseiller.",
                        })
                    }
                }
            ]
        }

        with patch("src.agent.urllib.request.urlopen", return_value=_FakeHTTPResponse(valid_payload)):
            results = llm_agent.process_pending_tickets(self.manager)

        self.assertEqual(results[0].engine_used, f"llm:{llm_agent.model}")
        self.assertTrue(results[0].requires_escalation)
        self.assertTrue(results[0].suggested_reply.startswith("[ESCALADE PRIORITAIRE]"))


if __name__ == "__main__":
    unittest.main()