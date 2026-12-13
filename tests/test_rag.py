import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agent import CustomerIntelligenceAgent
from src.models import Customer
from src.rag.document_loader import chunk_markdown_text, load_and_chunk_knowledge_base
from src.rag.embeddings import LocalSemanticEmbedder, cosine_similarity
from src.rag.retriever import KnowledgeBaseRetriever

KB_DIR = Path(__file__).resolve().parent.parent / "data" / "knowledge_base"


class _FakeLLMResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._stream = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._stream.read()

    def __enter__(self) -> "_FakeLLMResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestRAGPipeline(unittest.TestCase):
    def test_markdown_chunking_preserves_sections_and_overlap(self) -> None:
        text = "# Titre\n\n## Livraison\n" + ("mot " * 140)
        chunks = chunk_markdown_text("test.md", text, chunk_size=200, chunk_overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.source == "test.md" for c in chunks))
        self.assertTrue(all(c.section == "Livraison" for c in chunks))

    def test_local_embedder_is_deterministic_and_semantically_coherent(self) -> None:
        embedder = LocalSemanticEmbedder()
        v1 = embedder.embed_text("Retard de livraison sur mon colis")
        v2 = embedder.embed_text("Retard de livraison sur mon colis")
        v_close = embedder.embed_text("Mon colis est en retard d'expedition")
        v_far = embedder.embed_text("recette gateau chocolat four")

        self.assertAlmostEqual(cosine_similarity(v1, v2), 1.0, places=5)
        self.assertGreater(cosine_similarity(v1, v_close), cosine_similarity(v1, v_far))

    def test_retriever_finds_relevant_policies_and_abstains_when_out_of_scope(self) -> None:
        chunks = load_and_chunk_knowledge_base(KB_DIR)
        self.assertGreater(len(chunks), 0)

        retriever = KnowledgeBaseRetriever(kb_dir=KB_DIR)
        delivery_hits = retriever.retrieve("J'ai commandé il y a 10 jours et mon colis n'est pas livré")
        self.assertGreater(len(delivery_hits), 0)
        self.assertEqual(delivery_hits[0].source, "delivery_policy.md")

        refund_hits = retriever.retrieve("Je souhaite un remboursement pour mon article retourné")
        self.assertGreater(len(refund_hits), 0)
        self.assertEqual(refund_hits[0].source, "refund_policy.md")

        unrelated_hits = retriever.retrieve("Quelle est la météo prévue à Tokyo demain ?")
        self.assertEqual(unrelated_hits, [])

    def test_agent_injects_rag_context_into_llm_prompt(self) -> None:
        retriever = KnowledgeBaseRetriever(kb_dir=KB_DIR)
        agent = CustomerIntelligenceAgent(api_key="fake-key", retriever=retriever)
        customer = Customer(1, "Ahmed", "ahmed@example.com", "Mon colis a plus de 5 jours de retard.")

        captured_prompts: list[str] = []

        def fake_urlopen(req, timeout=15):  # type: ignore[no-untyped-def]
            body = json.loads(req.data.decode("utf-8"))
            captured_prompts.append(body["messages"][1]["content"])
            return _FakeLLMResponse(
                {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "category": "livraison",
                                        "sentiment": "negatif",
                                        "urgency": "moyenne",
                                        "suggested_reply": "Nous ouvrons une enquête transporteur selon notre politique.",
                                    }
                                )
                            }
                        }
                    ]
                }
            )

        with patch("src.agent.urllib.request.urlopen", side_effect=fake_urlopen):
            result = agent.analyze_customer(customer)

        self.assertIn("<knowledge_base>", captured_prompts[0])
        self.assertIn("delivery_policy.md", result.rag_sources)


if __name__ == "__main__":
    unittest.main()
