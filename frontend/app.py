from __future__ import annotations

import html
import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API_URL = os.getenv("HELPFLOW_API_URL", "http://127.0.0.1:8000")

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #F8FAFC;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
        color: #F8FAFC;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] input {
        background-color: #1E293B !important;
        color: #F8FAFC !important;
        border: 1px solid #334155 !important;
    }
    section[data-testid="stSidebar"] button {
        background-color: #334155 !important;
        color: #F8FAFC !important;
        border: 1px solid #475569 !important;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F172A 0%, #1E1B4B 55%, #3730A3 100%);
        border-radius: 18px;
        padding: 1.75rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px -10px rgba(30, 27, 75, 0.45);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0 0 1rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .tech-pill {
        background: rgba(255, 255, 255, 0.13);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: #E0E7FF;
        padding: 0.22rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 0.2rem;
    }
    .ticket-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .ticket-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }
    .badge {
        display: inline-block;
        padding: 0.18rem 0.65rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
    }
    .badge-pending { background: #FEF3C7; color: #92400E; }
    .badge-resolved { background: #D1FAE5; color: #065F46; }
    .badge-high { background: #FFE4E6; color: #9F1239; }
    .badge-medium { background: #FEF3C7; color: #92400E; }
    .badge-low { background: #E0E7FF; color: #3730A3; }
    .badge-neutral { background: #F1F5F9; color: #334155; }
    .rag-card {
        background: #FFFFFF;
        border-left: 4px solid #4F46E5;
        border-top: 1px solid #E2E8F0;
        border-right: 1px solid #E2E8F0;
        border-bottom: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .sidebar-box {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        margin: 0.75rem 0;
        font-size: 0.85rem;
    }
</style>
"""


def _request(method: str, base_url: str, endpoint: str, **kwargs: Any) -> httpx.Response:
    """Exécute une requête HTTP vers le backend FastAPI avec gestion d'erreur uniforme."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    response = httpx.request(method, url, timeout=20.0, **kwargs)
    response.raise_for_status()
    return response


def _safe_json(method: str, base_url: str, endpoint: str, **kwargs: Any) -> Any:
    """Appelle l'API FastAPI et retourne la réponse JSON ou None en cas d'erreur."""
    try:
        return _request(method, base_url, endpoint, **kwargs).json()
    except httpx.ConnectError:
        st.error(
            f"Impossible de joindre l'API FastAPI sur {base_url}. "
            "Lancez d'abord : `uvicorn src.api.routes:app --reload`"
        )
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        try:
            detail = exc.response.json().get("detail", detail)
        except ValueError:
            pass
        st.error(f"Erreur API ({exc.response.status_code}) : {detail}")
    except httpx.HTTPError as exc:
        st.error(f"Erreur réseau : {exc}")
    return None


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">HelpFlow AI Customer</div>
            <p class="hero-sub">
                Plateforme intelligente de support client : agent hybride (Groq LLM + fallback déterministe),
                ancrage documentaire RAG, Tool Calling contrôlé, escalade HITL et automatisation n8n.
            </p>
            <div class="pill-row">
                <span class="tech-pill">FastAPI + Pydantic</span>
                <span class="tech-pill">RAG Zéro Hallucination</span>
                <span class="tech-pill">Tool Calling Agent</span>
                <span class="tech-pill">Human-in-the-Loop</span>
                <span class="tech-pill">Webhook n8n</span>
                <span class="tech-pill">Docker Ready</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_kpi_strip(kpis: dict[str, Any]) -> None:
    cols = st.columns(4)
    cards = [
        ("Total Tickets", str(kpis["total_clients"])),
        ("Résolus", str(kpis["resolved_clients"])),
        ("En attente (HITL)", str(kpis["pending_clients"])),
        ("Taux de résolution", f"{kpis['resolution_rate_pct']}%"),
    ]
    for col, (label, value) in zip(cols, cards):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{html.escape(label)}</div>
                    <div class="kpi-value">{html.escape(value)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _render_ticket_card(ticket: dict[str, Any]) -> None:
    status = ticket["status"]
    badge_cls = "badge-resolved" if status == "resolved" else "badge-pending"
    badge_label = "RESOLU" if status == "resolved" else "EN ATTENTE"
    st.markdown(
        f"""
        <div class="ticket-card">
            <div class="ticket-header">
                <strong>#{ticket['id']} · {html.escape(ticket['name'])} <span style="color:#64748B;font-weight:400;">({html.escape(ticket['email'])})</span></strong>
                <span class="badge {badge_cls}">{badge_label}</span>
            </div>
            <div style="color:#334155;font-size:0.94rem;">{html.escape(ticket['message'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _urgency_badge(urgency: str) -> str:
    cls_map = {"haute": "badge-high", "moyenne": "badge-medium", "basse": "badge-low"}
    return f'<span class="badge {cls_map.get(urgency, "badge-neutral")}">Urgence : {html.escape(urgency.upper())}</span>'


def main() -> None:
    st.set_page_config(
        page_title="HelpFlow AI Customer",
        page_icon="🤖",
        layout="wide",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    if "last_analyses" not in st.session_state:
        st.session_state["last_analyses"] = []

    with st.sidebar:
        st.markdown("### HelpFlow Control Center")
        api_url = st.text_input("Backend FastAPI URL", value=DEFAULT_API_URL)
        health = _safe_json("GET", api_url, "/health")
        if health:
            n8n_state = "Configuré" if health.get("n8n_webhook_configured") else "Optionnel (non défini)"
            st.markdown(
                f"""
                <div class="sidebar-box">
                    <div><strong>Statut API :</strong> 🟢 En ligne</div>
                    <div><strong>Moteur RAG :</strong> {html.escape(str(health['rag_backend']))}</div>
                    <div><strong>Chunks indexés :</strong> {health['indexed_chunks']}</div>
                    <div><strong>Webhook n8n :</strong> {html.escape(n8n_state)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if st.button("Ré-indexer la base documentaire", use_container_width=True):
            res = _safe_json("POST", api_url, "/rag/reindex")
            if res:
                st.success(f"Base ré-indexée : {res['indexed_chunks']} chunks ({res['backend']}).")

        st.markdown("---")
        st.caption("Docker : `docker compose up --build`\nAPI Docs : `/docs` · n8n : `:5678`")

    _render_hero()

    kpis = _safe_json("GET", api_url, "/analytics/kpis") if health else None
    if kpis:
        _render_kpi_strip(kpis)
        st.write("")

    tab_client, tab_agent, tab_rag, tab_analytics = st.tabs(
        [
            "Portail Client",
            "Console Support & HITL",
            "Base Documentaire (RAG)",
            "Analytics & Workflow n8n",
        ]
    )

    with tab_client:
        left_col, right_col = st.columns([1.15, 1])
        with left_col:
            st.subheader("Soumettre une demande client")
            with st.form("create_ticket_form", clear_on_submit=True):
                name = st.text_input("Nom complet", placeholder="Ex : Sara Bennani")
                email = st.text_input("Adresse email", placeholder="sara@gmail.com")
                message = st.text_area(
                    "Description du problème",
                    height=130,
                    placeholder="Ex : Mon colis a 8 jours de retard ou est arrivé endommagé...",
                )
                submitted = st.form_submit_button("Envoyer la demande", type="primary", use_container_width=True)

            if submitted:
                created = _safe_json(
                    "POST",
                    api_url,
                    "/customers",
                    json={"name": name, "email": email, "message": message},
                )
                if created:
                    st.success(
                        f"Ticket #{created['id']} enregistré pour {created['name']} "
                        f"(statut : {created['status']})."
                    )
                    st.session_state["client_preview_query"] = message

        with right_col:
            st.subheader("Assistant Politiques (RAG)")
            preview_q = st.text_input(
                "Vérifier une règle avant ou après envoi",
                value=st.session_state.get("client_preview_query", ""),
                placeholder="Ex : Délai de livraison ou retour produit endommagé",
            )
            if preview_q:
                rag_preview = _safe_json(
                    "GET",
                    api_url,
                    "/rag/search",
                    params={"q": preview_q, "top_k": 2},
                )
                if rag_preview:
                    if not rag_preview["passages"]:
                        st.info("Aucune règle documentaire trouvée — un conseiller humain prendra le relais.")
                    for passage in rag_preview["passages"]:
                        st.markdown(
                            f"""
                            <div class="rag-card">
                                <div style="font-size:0.8rem;color:#4F46E5;font-weight:700;">
                                    {html.escape(passage['source'])} · {html.escape(passage['section'])} (score : {passage['score']})
                                </div>
                                <div style="font-size:0.88rem;color:#334155;margin-top:0.35rem;white-space:pre-line;">
                                    {html.escape(passage['content'])}
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

    with tab_agent:
        col_filter, col_btn = st.columns([1, 1.3])
        with col_filter:
            status_filter = st.selectbox(
                "Filtrer les tickets",
                options=["all", "pending", "resolved"],
                index=0,
            )
        with col_btn:
            st.write("")
            if st.button("Lancer l'agent IA (RAG + Tool Calling)", type="primary", use_container_width=True):
                analyses = _safe_json("POST", api_url, "/customers/process")
                if analyses is not None:
                    st.session_state["last_analyses"] = analyses
                    st.success(f"{len(analyses)} ticket(s) traité(s) par l'agent.")
                    st.rerun()

        params = {} if status_filter == "all" else {"status": status_filter}
        customers = _safe_json("GET", api_url, "/customers", params=params)
        if customers is not None:
            if customers:
                for ticket in customers:
                    t_col, del_col = st.columns([5.2, 1])
                    with t_col:
                        _render_ticket_card(ticket)
                    with del_col:
                        st.write("")
                        if st.button("Supprimer", key=f"delete_{ticket['id']}", use_container_width=True):
                            deleted = _safe_json("DELETE", api_url, f"/customers/{ticket['id']}")
                            if deleted:
                                st.session_state["last_analyses"] = [
                                    a for a in st.session_state["last_analyses"]
                                    if a["customer_id"] != ticket["id"]
                                ]
                                st.success(f"Ticket #{ticket['id']} supprimé.")
                                st.rerun()
            else:
                st.info("Aucun ticket correspondant à ce filtre.")

        if st.session_state["last_analyses"]:
            st.markdown("### Analyses & Décisions de l'Agent")
            for item in st.session_state["last_analyses"]:
                sources = ", ".join(item["rag_sources"]) if item["rag_sources"] else "aucune"
                tools = ", ".join(item.get("tool_calls_used") or []) or "aucun"
                with st.expander(
                    f"Ticket #{item['customer_id']} · {item['category']} · Escalade HITL : {item['requires_escalation']}",
                    expanded=item["requires_escalation"],
                ):
                    st.markdown(
                        f"{_urgency_badge(item['urgency'])} "
                        f'<span class="badge badge-neutral">Sentiment : {html.escape(item["sentiment"])}</span> '
                        f'<span class="badge badge-neutral">Moteur : {html.escape(item["engine_used"])}</span>',
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Sources RAG : `{sources}` · Outils exécutés : `{tools}`")
                    st.info(item["suggested_reply"])

        st.markdown("### Validation Humaine (HITL)")
        pending_tickets = _safe_json("GET", api_url, "/customers", params={"status": "pending"}) or []
        if not pending_tickets:
            st.success("Tous les tickets ont été traités — aucune escalade en attente.")
        else:
            for ticket in pending_tickets:
                c1, c2 = st.columns([4, 1.2])
                with c1:
                    st.warning(f"**#{ticket['id']} · {ticket['name']}** ({ticket['email']}) — {ticket['message']}")
                with c2:
                    if st.button("Approuver & Clôturer", key=f"resolve_{ticket['id']}", use_container_width=True):
                        resolved = _safe_json("PATCH", api_url, f"/customers/{ticket['id']}/resolve")
                        if resolved:
                            st.success(f"Ticket #{ticket['id']} clôturé.")
                            st.rerun()

    with tab_rag:
        st.subheader("Explorateur de recherche sémantique (RAG)")
        q_col, k_col = st.columns([3, 1])
        with q_col:
            rag_query = st.text_input(
                "Requête utilisateur",
                placeholder="Ex : Que faire si mon colis est bloqué ou endommagé ?",
            )
        with k_col:
            top_k = st.slider("Top-K passages", min_value=1, max_value=5, value=3)

        if rag_query:
            rag_res = _safe_json("GET", api_url, "/rag/search", params={"q": rag_query, "top_k": top_k})
            if rag_res:
                st.caption(f"Backend : `{rag_res['backend']}` · Chunks indexés : `{rag_res['indexed_chunks']}`")
                if not rag_res["passages"]:
                    st.warning("Aucun passage au-dessus du seuil — l'agent s'abstient (Zéro Hallucination).")
                for passage in rag_res["passages"]:
                    st.markdown(f"**{passage['source']} — {passage['section']}** (similarité : `{passage['score']}`)")
                    st.progress(min(1.0, max(0.0, float(passage["score"]))))
                    st.code(passage["content"], language="markdown")

    with tab_analytics:
        st.subheader("Analytique & Automatisation n8n")
        if kpis:
            col_chart, col_export = st.columns([2, 1])
            with col_chart:
                chart_df = pd.DataFrame(
                    {
                        "Statut": ["Résolus", "En attente HITL"],
                        "Tickets": [kpis["resolved_clients"], kpis["pending_clients"]],
                    }
                ).set_index("Statut")
                st.bar_chart(chart_df, color="#4F46E5")
            with col_export:
                st.metric("Escalades critiques détectées", kpis["escalated_tickets"])
                try:
                    csv_resp = _request("GET", api_url, "/analytics/export")
                    st.download_button(
                        label="Télécharger le rapport CSV",
                        data=csv_resp.content,
                        file_name="report.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except httpx.HTTPError:
                    st.warning("Export CSV indisponible.")

        st.markdown("---")
        st.subheader("Simulateur de Webhook Entrant n8n (`POST /webhooks/n8n/ticket`)")
        st.caption(
            "Simulez la réception d'un événement depuis le workflow "
            "`workflows/n8n_helpflow_escalation.json` pour tester le routage automatique HITL vs Auto-résolution."
        )
        with st.form("n8n_sim_form"):
            sc1, sc2 = st.columns(2)
            with sc1:
                sim_name = st.text_input("Nom client (n8n)", value="Karim")
            with sc2:
                sim_email = st.text_input("Email client (n8n)", value="karim@gmail.com")
            sim_msg = st.text_input(
                "Message entrant",
                value="Urgent : double prélèvement détecté sur ma commande !",
            )
            sim_submit = st.form_submit_button("Déclencher le webhook n8n", use_container_width=True)

        if sim_submit:
            wh_res = _safe_json(
                "POST",
                api_url,
                "/webhooks/n8n/ticket",
                json={"name": sim_name, "email": sim_email, "message": sim_msg},
            )
            if wh_res:
                st.json(wh_res)


if __name__ == "__main__":
    main()
