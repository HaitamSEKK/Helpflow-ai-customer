from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.responses import FileResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import AnalysisResult, CustomerIntelligenceAgent
from src.analytics import AnalyticsReporter
from src.api.schemas import (
    AnalysisResultResponse,
    CustomerCreate,
    CustomerResponse,
    HealthResponse,
    KPIResponse,
    RAGPassageResponse,
    RAGReindexResponse,
    RAGSearchResponse,
    WebhookIngestResponse,
)
from src.customer_manager import CustomerManager
from src.rag.retriever import KnowledgeBaseRetriever
from src.webhook import WebhookNotifier

DEFAULT_DATA_FILE = PROJECT_ROOT / "data" / "customers.json"
DEFAULT_KB_DIR = PROJECT_ROOT / "data" / "knowledge_base"
DEFAULT_REPORT_FILE = PROJECT_ROOT / "data" / "report.csv"


def create_app(
    storage_path: str | Path = DEFAULT_DATA_FILE,
    kb_dir: str | Path = DEFAULT_KB_DIR,
    report_path: str | Path = DEFAULT_REPORT_FILE,
    api_key: str | None = None,
    webhook_url: str | None = None,
    verify_email_dns: bool = True,
) -> FastAPI:
    """Construit et configure l'application FastAPI avec ses dépendances injectables."""
    application = FastAPI(
        title="HelpFlow AI Customer API",
        description="API REST de gestion de tickets clients avec agent IA hybride, RAG, Tool Calling et contrôle HITL.",
        version="1.1.0",
    )

    retriever = KnowledgeBaseRetriever(kb_dir=kb_dir)
    manager = CustomerManager(storage_path=storage_path)
    agent = CustomerIntelligenceAgent(api_key=api_key, retriever=retriever, use_rag=True)
    agent.tool_registry.manager = manager
    reporter = AnalyticsReporter(manager)
    notifier = WebhookNotifier(webhook_url=webhook_url)
    report_target = Path(report_path)

    application.state.retriever = retriever
    application.state.manager = manager
    application.state.agent = agent
    application.state.reporter = reporter
    application.state.notifier = notifier
    application.state.analyses_by_id: dict[int, AnalysisResult] = {}

    @application.get("/health", response_model=HealthResponse, tags=["Système"])
    def health_check() -> HealthResponse:
        return HealthResponse(
            status="ok",
            rag_backend=retriever.backend,
            indexed_chunks=retriever.chunk_count,
            n8n_webhook_configured=notifier.is_configured,
        )

    @application.get("/customers", response_model=list[CustomerResponse], tags=["Tickets"])
    def list_customers(
        ticket_status: Literal["pending", "resolved"] | None = Query(
            default=None,
            alias="status",
            description="Filtrer par statut (pending ou resolved)",
        ),
    ) -> list[CustomerResponse]:
        manager.reload()
        if ticket_status is not None:
            clients = manager.filter_clients(ticket_status)
        else:
            clients = manager.clients
        return [CustomerResponse.model_validate(c) for c in clients]

    @application.get("/customers/{client_id}", response_model=CustomerResponse, tags=["Tickets"])
    def get_customer(client_id: int) -> CustomerResponse:
        manager.reload()
        client = manager.search_client(client_id)
        if client is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Client #{client_id} introuvable.",
            )
        return CustomerResponse.model_validate(client)

    @application.delete("/customers/{client_id}", tags=["Tickets"])
    def delete_customer(client_id: int) -> dict[str, int | bool]:
        manager.reload()
        deleted = manager.delete_client(client_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Client #{client_id} introuvable.",
            )
        application.state.analyses_by_id.pop(client_id, None)
        return {"deleted": True, "customer_id": client_id}

    @application.post(
        "/customers",
        response_model=CustomerResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Tickets"],
    )
    def create_customer(payload: CustomerCreate) -> CustomerResponse:
        try:
            client = manager.add_client(
                name=payload.name,
                email=payload.email,
                message=payload.message,
                verify_dns=verify_email_dns,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc
        return CustomerResponse.model_validate(client)

    @application.post(
        "/customers/process",
        response_model=list[AnalysisResultResponse],
        tags=["Agent IA & HITL"],
    )
    def process_pending_customers() -> list[AnalysisResultResponse]:
        results = agent.process_pending_tickets(manager)
        for item in results:
            application.state.analyses_by_id[item.customer_id] = item
            if item.requires_escalation:
                client = manager.search_client(item.customer_id)
                if client is not None:
                    notifier.notify_escalation(client, item)
        return [AnalysisResultResponse.model_validate(item) for item in results]

    @application.post(
        "/webhooks/n8n/ticket",
        response_model=WebhookIngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Webhooks & n8n"],
    )
    def ingest_ticket_from_n8n(payload: CustomerCreate) -> WebhookIngestResponse:
        try:
            client = manager.add_client(
                name=payload.name,
                email=payload.email,
                message=payload.message,
                verify_dns=verify_email_dns,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        agent.tool_registry.manager = manager
        analysis = agent.analyze_customer(client)
        application.state.analyses_by_id[client.id] = analysis

        escalation_notified = False
        webhook_detail = "Résolution automatique sans escalade."
        if analysis.requires_escalation:
            delivery = notifier.notify_escalation(client, analysis)
            escalation_notified = delivery.sent
            webhook_detail = delivery.detail
        else:
            manager.update_status(client.id, "resolved")

        refreshed = manager.search_client(client.id) or client
        return WebhookIngestResponse(
            customer=CustomerResponse.model_validate(refreshed),
            analysis=AnalysisResultResponse.model_validate(analysis),
            escalation_notified=escalation_notified,
            webhook_detail=webhook_detail,
        )

    @application.patch(
        "/customers/{client_id}/resolve",
        response_model=CustomerResponse,
        tags=["Agent IA & HITL"],
    )
    def resolve_customer(client_id: int) -> CustomerResponse:
        updated = manager.update_status(client_id, "resolved")
        if not updated:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Client #{client_id} introuvable.",
            )
        client = manager.search_client(client_id)
        return CustomerResponse.model_validate(client)

    @application.get("/analytics/kpis", response_model=KPIResponse, tags=["Analytique"])
    def get_kpis() -> KPIResponse:
        manager.reload()
        analyses = list(application.state.analyses_by_id.values())
        return KPIResponse(**reporter.compute_kpis(analyses))

    @application.get("/analytics/export", tags=["Analytique"])
    def export_analytics_csv() -> FileResponse:
        analyses = list(application.state.analyses_by_id.values())
        exported = reporter.export_csv(report_target, analyses)
        return FileResponse(
            path=exported,
            media_type="text/csv",
            filename="report.csv",
        )

    @application.get("/rag/search", response_model=RAGSearchResponse, tags=["RAG"])
    def search_knowledge_base(
        q: str = Query(..., min_length=1, description="Requête utilisateur"),
        top_k: int = Query(default=3, ge=1, le=10),
    ) -> RAGSearchResponse:
        passages = retriever.retrieve(q, top_k=top_k)
        return RAGSearchResponse(
            query=q,
            backend=retriever.backend,
            indexed_chunks=retriever.chunk_count,
            passages=[RAGPassageResponse.model_validate(p) for p in passages],
        )

    @application.post("/rag/reindex", response_model=RAGReindexResponse, tags=["RAG"])
    def reindex_knowledge_base() -> RAGReindexResponse:
        count = retriever.index_knowledge_base()
        return RAGReindexResponse(backend=retriever.backend, indexed_chunks=count)

    return application


app = create_app()
