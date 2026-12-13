from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from src.agent import AnalysisResult, _load_dotenv
from src.models import Customer


@dataclass(frozen=True)
class WebhookDeliveryResult:
    """Compte-rendu d'envoi d'une notification webhook vers n8n."""

    sent: bool
    status_code: int | None
    detail: str


class WebhookNotifier:
    """Diffuse les événements d'escalade HITL vers un webhook n8n configuré."""

    def __init__(
        self,
        webhook_url: str | None = None,
        timeout: float = 5.0,
    ) -> None:
        if webhook_url is None:
            _load_dotenv()
            self.webhook_url = (os.getenv("N8N_WEBHOOK_URL") or "").strip()
        else:
            self.webhook_url = webhook_url.strip()
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        """Indique si une URL de webhook n8n est configurée."""
        return bool(self.webhook_url)

    @staticmethod
    def build_escalation_payload(
        customer: Customer,
        analysis: AnalysisResult,
    ) -> dict[str, Any]:
        """Construit la charge JSON normalisée pour n8n."""
        return {
            "event": "hitl.escalation",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "customer": customer.to_dict(),
            "analysis": {
                "customer_id": analysis.customer_id,
                "category": analysis.category,
                "sentiment": analysis.sentiment,
                "urgency": analysis.urgency,
                "requires_escalation": analysis.requires_escalation,
                "suggested_reply": analysis.suggested_reply,
                "engine_used": analysis.engine_used,
                "rag_sources": list(analysis.rag_sources),
                "tool_calls_used": list(analysis.tool_calls_used),
            },
        }

    def notify_escalation(
        self,
        customer: Customer,
        analysis: AnalysisResult,
    ) -> WebhookDeliveryResult:
        """Envoie un POST JSON vers n8n sans jamais bloquer le serveur en cas d'indisponibilité."""
        if not self.is_configured:
            return WebhookDeliveryResult(
                sent=False,
                status_code=None,
                detail="N8N_WEBHOOK_URL non configurée (notification ignorée).",
            )

        payload = json.dumps(
            self.build_escalation_payload(customer, analysis),
            ensure_ascii=False,
        ).encode("utf-8")

        req = urllib.request.Request(
            self.webhook_url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "Helpflow-ai-customer/1.0",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                code = getattr(resp, "status", 200)
                return WebhookDeliveryResult(
                    sent=True,
                    status_code=int(code),
                    detail="Notification n8n envoyée.",
                )
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            return WebhookDeliveryResult(
                sent=False,
                status_code=None,
                detail=f"Échec notification webhook : {exc}",
            )
