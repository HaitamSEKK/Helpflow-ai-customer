from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """État de santé de l'API et du moteur RAG."""

    status: str
    rag_backend: str
    indexed_chunks: int
    n8n_webhook_configured: bool = False


class CustomerCreate(BaseModel):
    """Schéma d'entrée pour créer un ticket client."""

    name: str = Field(..., min_length=1, description="Nom complet du client")
    email: str = Field(..., min_length=3, description="Adresse email valide du client")
    message: str = Field(..., min_length=1, description="Description de la demande")


class CustomerResponse(BaseModel):
    """Schéma de sortie représentant un ticket client."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    message: str
    status: Literal["pending", "resolved"]


class AnalysisResultResponse(BaseModel):
    """Schéma de sortie de l'analyse produite par l'agent IA + RAG + Tool Calling."""

    model_config = ConfigDict(from_attributes=True)

    customer_id: int
    category: str
    sentiment: str
    urgency: str
    requires_escalation: bool
    suggested_reply: str
    engine_used: str
    rag_sources: list[str] = Field(default_factory=list)
    tool_calls_used: list[str] = Field(default_factory=list)


class WebhookIngestResponse(BaseModel):
    """Réponse renvoyée au workflow n8n après création et analyse immédiate d'un ticket."""

    customer: CustomerResponse
    analysis: AnalysisResultResponse
    escalation_notified: bool
    webhook_detail: str


class KPIResponse(BaseModel):
    """Indicateurs clés calculés par AnalyticsReporter."""

    total_clients: int
    resolved_clients: int
    pending_clients: int
    resolution_rate_pct: float
    escalated_tickets: int


class RAGPassageResponse(BaseModel):
    """Passage documentaire retourné par le moteur RAG."""

    model_config = ConfigDict(from_attributes=True)

    chunk_id: str
    source: str
    section: str
    content: str
    score: float


class RAGSearchResponse(BaseModel):
    """Réponse complète d'une recherche sémantique dans la base documentaire."""

    query: str
    backend: str
    indexed_chunks: int
    passages: list[RAGPassageResponse]


class RAGReindexResponse(BaseModel):
    """Résultat d'une ré-indexation de la base documentaire Markdown."""

    backend: str
    indexed_chunks: int
