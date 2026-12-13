from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from src.customer_manager import CustomerManager
from src.rag.retriever import KnowledgeBaseRetriever

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_customer_ticket",
            "description": "Récupère les détails vérifiés d'un client et de son ticket par son identifiant.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "integer",
                        "description": "Identifiant numérique unique du client.",
                    }
                },
                "required": ["customer_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_tickets_by_status",
            "description": "Liste les tickets clients filtrés par statut ('pending' ou 'resolved').",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["pending", "resolved"],
                        "description": "Statut des tickets à lister.",
                    }
                },
                "required": ["status"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Recherche dans la base documentaire interne (FAQ, politique de livraison, "
                "politique de remboursement) les règles applicables."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question ou mots-clés décrivant le problème client.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Nombre maximal de passages à retourner (1 à 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_ticket_hitl",
            "description": (
                "Signale un ticket critique pour revue humaine obligatoire (Human-in-the-Loop) "
                "et le maintient en statut 'pending'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {"type": "integer"},
                    "reason": {
                        "type": "string",
                        "description": "Motif factuel de l'escalade humaine.",
                    },
                },
                "required": ["customer_id", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_ticket_analysis",
            "description": (
                "Soumet l'analyse finale structurée du ticket client une fois les vérifications terminées."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "livraison",
                            "remboursement",
                            "produit_endommage",
                            "facturation",
                            "demande_generale",
                        ],
                    },
                    "sentiment": {
                        "type": "string",
                        "enum": ["positif", "neutre", "negatif"],
                    },
                    "urgency": {
                        "type": "string",
                        "enum": ["basse", "moyenne", "haute"],
                    },
                    "suggested_reply": {
                        "type": "string",
                        "description": "Réponse professionnelle, factuelle et non hallucinée en français.",
                    },
                },
                "required": ["category", "sentiment", "urgency", "suggested_reply"],
            },
        },
    },
]


@dataclass(frozen=True)
class ToolExecutionOutput:
    """Résultat sérialisable d'un appel d'outil exécuté par l'agent."""

    tool_name: str
    payload: dict[str, Any]
    sources: tuple[str, ...] = ()

    def to_json(self) -> str:
        """Retourne le résultat formaté en JSON pour le LLM."""
        return json.dumps(self.payload, ensure_ascii=False)


class AgentToolRegistry:
    """Registre d'outils Python exposés au LLM pour le Tool Calling contrôlé."""

    def __init__(
        self,
        retriever: KnowledgeBaseRetriever | None = None,
        manager: CustomerManager | None = None,
    ) -> None:
        self.retriever = retriever
        self.manager = manager
        self._handlers: dict[str, Callable[[dict[str, Any]], ToolExecutionOutput]] = {
            "get_customer_ticket": self._tool_get_customer_ticket,
            "list_tickets_by_status": self._tool_list_tickets_by_status,
            "search_knowledge_base": self._tool_search_knowledge_base,
            "escalate_ticket_hitl": self._tool_escalate_ticket_hitl,
        }

    def execute(self, tool_name: str, arguments: dict[str, Any]) -> ToolExecutionOutput:
        """Exécute un outil enregistré par son nom avec ses arguments validés."""
        handler = self._handlers.get(tool_name)
        if handler is None:
            return ToolExecutionOutput(
                tool_name=tool_name,
                payload={"error": f"Outil inconnu : {tool_name}"},
            )
        try:
            return handler(arguments)
        except (TypeError, ValueError, KeyError) as exc:
            return ToolExecutionOutput(
                tool_name=tool_name,
                payload={"error": f"Arguments invalides pour {tool_name} : {exc}"},
            )

    def _tool_get_customer_ticket(self, arguments: dict[str, Any]) -> ToolExecutionOutput:
        customer_id = int(arguments["customer_id"])
        if self.manager is None:
            return ToolExecutionOutput(
                tool_name="get_customer_ticket",
                payload={"found": False, "reason": "Gestionnaire clients non connecté."},
            )
        client = self.manager.search_client(customer_id)
        if client is None:
            return ToolExecutionOutput(
                tool_name="get_customer_ticket",
                payload={"found": False, "customer_id": customer_id},
            )
        return ToolExecutionOutput(
            tool_name="get_customer_ticket",
            payload={"found": True, "customer": client.to_dict()},
        )

    def _tool_list_tickets_by_status(self, arguments: dict[str, Any]) -> ToolExecutionOutput:
        status = str(arguments["status"]).strip().lower()
        if status not in {"pending", "resolved"}:
            raise ValueError(f"Statut invalide : {status}")
        if self.manager is None:
            return ToolExecutionOutput(
                tool_name="list_tickets_by_status",
                payload={"tickets": [], "count": 0},
            )
        tickets = [c.to_dict() for c in self.manager.filter_clients(status)]
        return ToolExecutionOutput(
            tool_name="list_tickets_by_status",
            payload={"status": status, "count": len(tickets), "tickets": tickets},
        )

    def _tool_search_knowledge_base(self, arguments: dict[str, Any]) -> ToolExecutionOutput:
        query = str(arguments["query"]).strip()
        top_k = max(1, min(5, int(arguments.get("top_k", 3))))
        if self.retriever is None:
            return ToolExecutionOutput(
                tool_name="search_knowledge_base",
                payload={"passages": [], "note": "RAG désactivé."},
            )
        passages = self.retriever.retrieve(query, top_k=top_k)
        sources = tuple(dict.fromkeys(p.source for p in passages))
        return ToolExecutionOutput(
            tool_name="search_knowledge_base",
            payload={
                "query": query,
                "count": len(passages),
                "passages": [
                    {
                        "source": p.source,
                        "section": p.section,
                        "score": p.score,
                        "content": p.content,
                    }
                    for p in passages
                ],
            },
            sources=sources,
        )

    def _tool_escalate_ticket_hitl(self, arguments: dict[str, Any]) -> ToolExecutionOutput:
        customer_id = int(arguments["customer_id"])
        reason = str(arguments["reason"]).strip()
        return ToolExecutionOutput(
            tool_name="escalate_ticket_hitl",
            payload={
                "escalated": True,
                "customer_id": customer_id,
                "status": "pending",
                "reason": reason,
            },
        )
