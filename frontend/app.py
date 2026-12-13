from __future__ import annotations

import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

DEFAULT_API_URL = os.getenv("HELPFLOW_API_URL", "http://127.0.0.1:8000")


def _request(
    method: str,
    base_url: str,
    endpoint: str,
    **kwargs: Any,
) -> httpx.Response:
    """Exécute une requête HTTP vers le backend FastAPI avec gestion d'erreur uniforme."""
    url = f"{base_url.rstrip('/')}{endpoint}"
    response = httpx.request(method, url, timeout=20.0, **kwargs)
    response.raise_for_status()
    return response


def _safe_json(
    method: str,
    base_url: str,
    endpoint: str,
    **kwargs: Any,
) -> Any:
    """Appelle l'API FastAPI et retourne la réponse JSON ou None en cas d'erreur."""
    try:
        return _request(method, base_url, endpoint, **kwargs).json()
    except httpx.ConnectError:
        st.error(
            f"Impossible de joindre l'API FastAPI sur {base_url}. "
            "Lancez d'abord : uvicorn src.api.routes:app --reload"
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


def main() -> None:
    st.set_page_config(
        page_title="HelpFlow AI Customer",
        page_icon="🤖",
        layout="wide",
    )

    if "last_analyses" not in st.session_state:
        st.session_state["last_analyses"] = []

    st.title("HelpFlow AI Customer — Plateforme Support & RAG")
    st.caption(
        "Interface Streamlit découplée communiquant en HTTP/JSON avec FastAPI, "
        "l'agent IA hybride (Groq + fallback), le moteur RAG et le contrôle HITL."
    )

    with st.sidebar:
        st.header("Configuration API")
        api_url = st.text_input("URL Backend FastAPI", value=DEFAULT_API_URL)
        health = _safe_json("GET", api_url, "/health")
        if health:
            st.success(f"API en ligne — RAG : `{health['rag_backend']}` ({health['indexed_chunks']} chunks)")
        if st.button("Ré-indexer la base documentaire"):
            res = _safe_json("POST", api_url, "/rag/reindex")
            if res:
                st.info(f"Indexation terminée : {res['indexed_chunks']} chunks ({res['backend']}).")

    tab_client, tab_agent, tab_rag, tab_analytics = st.tabs(
        [
            "Portail Client",
            "Console Support & HITL",
            "Base Documentaire (RAG)",
            "Analytics & Export",
        ]
    )

    with tab_client:
        st.subheader("Soumettre une nouvelle demande client")
        with st.form("create_ticket_form", clear_on_submit=True):
            name = st.text_input("Nom complet")
            email = st.text_input("Email")
            message = st.text_area("Message / Description du problème", height=120)
            submitted = st.form_submit_button("Envoyer le ticket")

        if submitted:
            created = _safe_json(
                "POST",
                api_url,
                "/customers",
                json={"name": name, "email": email, "message": message},
            )
            if created:
                st.success(
                    f"Ticket #{created['id']} créé pour {created['name']} "
                    f"(statut : {created['status']})."
                )
                rag_preview = _safe_json(
                    "GET",
                    api_url,
                    "/rag/search",
                    params={"q": message, "top_k": 2},
                )
                if rag_preview and rag_preview["passages"]:
                    st.markdown("**Politiques pertinentes détectées :**")
                    for passage in rag_preview["passages"]:
                        st.info(
                            f"**{passage['source']} — {passage['section']}** "
                            f"(score : {passage['score']})\n\n{passage['content']}"
                        )

    with tab_agent:
        st.subheader("File de tickets & Agent IA Hybride")
        col_filter, col_action = st.columns([1, 1])
        with col_filter:
            status_filter = st.selectbox(
                "Filtrer par statut",
                options=["all", "pending", "resolved"],
                index=0,
            )
        with col_action:
            st.write("")
            if st.button("Lancer l'agent IA + RAG sur les tickets 'pending'", type="primary"):
                analyses = _safe_json("POST", api_url, "/customers/process")
                if analyses is not None:
                    st.session_state["last_analyses"] = analyses
                    st.success(f"{len(analyses)} ticket(s) analysé(s).")

        params = {} if status_filter == "all" else {"status": status_filter}
        customers = _safe_json("GET", api_url, "/customers", params=params)
        if customers is not None:
            if customers:
                st.dataframe(pd.DataFrame(customers), use_container_width=True, hide_index=True)
            else:
                st.info("Aucun ticket correspondant à ce filtre.")

        if st.session_state["last_analyses"]:
            st.markdown("### Dernières analyses de l'agent")
            for item in st.session_state["last_analyses"]:
                sources = ", ".join(item["rag_sources"]) if item["rag_sources"] else "aucune"
                header = (
                    f"Ticket #{item['customer_id']} | {item['category']} | "
                    f"Urgence : {item['urgency']} | Escalade HITL : {item['requires_escalation']}"
                )
                with st.expander(header, expanded=item["requires_escalation"]):
                    st.write(f"**Moteur :** `{item['engine_used']}` | **Sources RAG :** `{sources}`")
                    st.write(item["suggested_reply"])

        st.markdown("### Validation humaine (HITL)")
        pending_tickets = _safe_json("GET", api_url, "/customers", params={"status": "pending"}) or []
        if not pending_tickets:
            st.info("Aucun ticket en attente de validation humaine.")
        else:
            for ticket in pending_tickets:
                c1, c2 = st.columns([4, 1])
                with c1:
                    st.write(f"**#{ticket['id']} — {ticket['name']}** ({ticket['email']}) : {ticket['message']}")
                with c2:
                    if st.button("Approuver & Clôturer", key=f"resolve_{ticket['id']}"):
                        resolved = _safe_json("PATCH", api_url, f"/customers/{ticket['id']}/resolve")
                        if resolved:
                            st.success(f"Ticket #{ticket['id']} passé en 'resolved'.")
                            st.rerun()

    with tab_rag:
        st.subheader("Inspecteur de recherche sémantique (RAG)")
        rag_query = st.text_input(
            "Tester une requête dans la base documentaire",
            placeholder="Ex : Quel est le délai de livraison ou de remboursement ?",
        )
        top_k = st.slider("Nombre de passages (top-k)", min_value=1, max_value=5, value=3)
        if rag_query:
            rag_res = _safe_json(
                "GET",
                api_url,
                "/rag/search",
                params={"q": rag_query, "top_k": top_k},
            )
            if rag_res:
                st.caption(
                    f"Backend : `{rag_res['backend']}` | "
                    f"Chunks indexés : {rag_res['indexed_chunks']}"
                )
                if not rag_res["passages"]:
                    st.warning("Aucun passage pertinent au-dessus du seuil — l'agent s'abstiendra (Zéro Hallucination).")
                for passage in rag_res["passages"]:
                    st.markdown(
                        f"**{passage['source']} — {passage['section']}** "
                        f"(similarité : `{passage['score']}`)"
                    )
                    st.code(passage["content"], language="markdown")

    with tab_analytics:
        st.subheader("Indicateurs Clés (KPIs) & Export")
        kpis = _safe_json("GET", api_url, "/analytics/kpis")
        if kpis:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Total tickets", kpis["total_clients"])
            m2.metric("Résolus", kpis["resolved_clients"])
            m3.metric("En attente", kpis["pending_clients"])
            m4.metric("Taux résolution", f"{kpis['resolution_rate_pct']}%")
            m5.metric("Escalades HITL", kpis["escalated_tickets"])

            chart_df = pd.DataFrame(
                {"Statut": ["Résolus", "En attente"], "Tickets": [kpis["resolved_clients"], kpis["pending_clients"]]}
            ).set_index("Statut")
            st.bar_chart(chart_df)

            try:
                csv_resp = _request("GET", api_url, "/analytics/export")
                st.download_button(
                    label="Télécharger le rapport CSV (Excel UTF-8)",
                    data=csv_resp.content,
                    file_name="report.csv",
                    mime="text/csv",
                )
            except httpx.HTTPError:
                st.warning("Export CSV temporairement indisponible.")


if __name__ == "__main__":
    main()
