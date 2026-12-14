<div align="center">

# HelpFlow AI Customer

**Plateforme intelligente de support client — FastAPI · RAG · Tool Calling · HITL · n8n · Docker · Streamlit**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-SaaS%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![n8n](https://img.shields.io/badge/n8n-Webhooks-EA4B71?style=for-the-badge&logo=n8n&logoColor=white)](https://n8n.io/)
[![Tests](https://img.shields.io/badge/Tests-21%20Passing-22C55E?style=for-the-badge)](#qualité--tests-automatisés)

</div>

---

**HelpFlow AI Customer** est une plateforme modulaire de gestion, de routage et d'analyse intelligente de tickets clients conçue selon les standards d'ingénierie IA en production.

Plutôt que d'exposer un simple prompt LLM sans contrôle, le projet combine **ancrage documentaire RAG (Zéro Hallucination)**, **boucle d'agent Tool Calling**, **repli NLP déterministe hors-ligne**, **validation humaine (*Human-in-the-Loop*)**, **automatisation par webhooks n8n** et **conteneurisation Docker Compose**.

---

## Table des matières

- [Principes d'ingénierie](#principes-dingénierie)
- [Architecture globale](#architecture-globale)
- [Fonctionnalités clés](#fonctionnalités-clés)
- [Endpoints API REST](#endpoints-api-rest)
- [Démarrage rapide](#démarrage-rapide)
  - [Option 1 — Lancement complet avec Docker Compose (recommandé)](#option-1--lancement-complet-avec-docker-compose-recommandé)
  - [Option 2 — Exécution locale (Python / `.venv`)](#option-2--exécution-locale-python--venv)
- [Intégration n8n (2 workflows prêts à importer)](#intégration-n8n-2-workflows-prêts-à-importer)
- [Structure du dépôt](#structure-du-dépôt)
- [Qualité & Tests automatisés](#qualité--tests-automatisés)
- [Évolution du projet (Roadmap)](#évolution-du-projet-roadmap)
- [Auteur](#auteur)

---

## Principes d'ingénierie

| Enjeu de production | Solution implémentée dans HelpFlow |
| :--- | :--- |
| **Hallucinations LLM** | Pipeline **RAG** sur base Markdown interne (`faq.md`, `delivery_policy.md`, `refund_policy.md`) avec seuil de pertinence et abstention hors sujet. |
| **Panne / Quota API LLM** | **Agent hybride** (*Strategy Pattern*) : bascule transparente de **Groq LLM** vers un moteur NLP déterministe local (normalisation NFD + scoring lexical pondéré). |
| **Actions critiques non contrôlées** | Garde-fou **Human-in-the-Loop (HITL)** : tout ticket d'urgence `haute` reste en statut `pending` jusqu'à approbation humaine explicite. |
| **Corruption de données** | Persistance JSON **atomique** (`tempfile` + `os.fsync` + `os.replace`) et rechargement synchronisé. |
| **Qualité des entrées** | Validation Pydantic + contrôle métier `Customer` (regex stricte, blocage des domaines fictifs/jetables et **vérification DNS** réelle). |
| **Découplage & portabilité** | Frontend **Streamlit** 100 % découplé (HTTP/JSON vers **FastAPI**) + orchestration **Docker Compose** (API + UI + n8n). |

---

## Architecture globale

```text
  [Portail Client / Console Streamlit (:8501)]      [Workflow Entrant n8n (:5678)]
                        │   HTTP / JSON                     │  POST /webhooks/n8n/ticket
                        └───────────────┬───────────────────┘
                                        ▼
                       ┌────────────────────────────────┐      Écriture atomique      ┌─────────────────────┐
                       │       FastAPI REST API         │ ◄─────────────────────────► │ data/customers.json │
                       │  Pydantic · CRUD · DNS Check   │        (os.replace)         └─────────────────────┘
                       └────────────────────────────────┘
                                        │
                                        ▼  Tickets 'pending' + Base Markdown (data/knowledge_base/*.md)
              ┌──────────────────────────────────────────────────────────────────┐
              │       CustomerIntelligenceAgent (RAG + Tool Calling + HITL)      │
              │                                                                  │
              │  1. RAG Retriever : Chunking Markdown + Embeddings + Top-K       │
              │  2. LLM Primaire  : Groq (openai/gpt-oss-20b, temperature=0)     │
              │     └─ Outils : get_customer_ticket, search_knowledge_base,      │
              │                 escalate_ticket_hitl, submit_ticket_analysis     │
              │  3. Repli Local   : NLP Symbolique (NFD + Scoring pondéré)       │
              └──────────────────────────────────────────────────────────────────┘
                                        │
                 ┌──────────────────────┴────────────────────────┐
                 ▼                                               ▼
      Urgence basse / moyenne                         Urgence haute (HITL)
   Résolution auto ('resolved')                Escalade prioritaire ('pending')
                                                       │                │
                                                       ▼                ▼
                                          [Webhook Sortant n8n]   [Validation Humaine]
                                       (/webhook/helpflow-escalation)  (Streamlit / CLI)
                                                                        │
                                                                        ▼
                                                             [AnalyticsReporter -> CSV]
```

---

## Fonctionnalités clés

### 1. Agent IA Hybride & Tool Calling (`src/agent.py`, `src/tools.py`)
* **Boucle d'agent multi-étapes (`max_tool_steps = 4`)** sur l'API Groq (`openai/gpt-oss-20b`, `temperature=0`) avec 5 outils Python déclarés dans `TOOLS_SCHEMA` :
  * `get_customer_ticket` & `list_tickets_by_status` (consultation vérifiée du gestionnaire clients),
  * `search_knowledge_base` (interrogation directe du moteur RAG),
  * `escalate_ticket_hitl` (escalade sécurisée vers un opérateur humain),
  * `submit_ticket_analysis` (retour structuré validé).
* **Validation stricte des sorties LLM :** contrôle des valeurs `category`, `sentiment`, `urgency` et protection anti-injection par balises XML (`<customer_message>`).
* **Repli déterministe (*Graceful Fallback*) :** en cas d'absence de clé API, d'erreur réseau ou de sortie LLM hors schéma, bascule immédiate sur le moteur lexical pondéré local.

### 2. Pipeline RAG Zéro Hallucination (`src/rag/`)
* **Base documentaire Markdown :** [faq.md](data/knowledge_base/faq.md), [delivery_policy.md](data/knowledge_base/delivery_policy.md), [refund_policy.md](data/knowledge_base/refund_policy.md).
* **Découpage par section (`document_loader.py`) :** préservation des titres Markdown et découpage avec chevauchement (*overlap*) sur frontières de mots.
* **Embeddings locaux déterministes (`embeddings.py`) :** normalisation Unicode NFD, filtrage des *stopwords* français, normalisation morphologique légère, pondération TF sous-linéaire et projection vectorielle (2048 dimensions).
* **Recherche vectorielle (`retriever.py`) :** compatible **ChromaDB** (si installé) avec bascule automatique sur un store `memory-cosine` ultra-léger, et seuil de similarité `min_score` garantissant l'abstention sur les requêtes hors sujet.

### 3. Validation Email stricte & Persistance atomique (`src/models.py`, `src/storage.py`)
* Vérification du format par regex, blocage des domaines fictifs ou jetables (`example.com`, `test.com`, `fake.com`, `mailinator.com`, `yopmail.com`…) et **vérification DNS** (`socket.getaddrinfo`) lors de la création de tickets.
* Persistance JSON atomique via fichier temporaire + `os.fsync` + `os.replace`, évitant toute corruption de `data/customers.json`.

### 4. Plateforme Web SaaS Streamlit (`frontend/app.py`)
Interface moderne multi-onglets communiquant exclusivement en HTTP/JSON avec FastAPI :
1. **Portail Client :** création de ticket avec aperçu instantané des politiques RAG pertinentes.
2. **Console Support & HITL :** cartes tickets filtrables, suppression en un clic, exécution de l'agent IA avec affichage des **sources RAG** et des **outils exécutés**, et file d'approbation humaine.
3. **Base Documentaire (RAG) :** explorateur sémantique avec barres de similarité et ré-indexation depuis la barre latérale.
4. **Analytics & Workflow n8n :** KPIs temps réel, graphique de répartition, export CSV compatible Excel (`utf-8-sig`, `;`) et simulateur de webhook n8n.

---

## Endpoints API REST

Documentation interactive **Swagger UI** disponible sur `http://localhost:8000/docs`.

| Méthode | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | État de l'API, backend RAG, chunks indexés et statut webhook n8n |
| `GET` | `/customers` | Liste les tickets (filtre optionnel `?status=pending\|resolved`) |
| `GET` | `/customers/{client_id}` | Détails d'un ticket par ID (`404` si introuvable) |
| `POST` | `/customers` | Crée un ticket avec validation Pydantic, domaine autorisé et DNS (`201`) |
| `DELETE` | `/customers/{client_id}` | Supprime un ticket et synchronise le stockage atomique |
| `POST` | `/customers/process` | Lance l'agent IA (RAG + Tool Calling) sur les tickets `pending` + alertes n8n |
| `PATCH` | `/customers/{client_id}/resolve` | Validation humaine (HITL) et passage en statut `resolved` |
| `POST` | `/webhooks/n8n/ticket` | Point d'entrée n8n : création + analyse immédiate + routage HITL |
| `GET` | `/analytics/kpis` | Indicateurs clés (total, résolus, en attente, taux %, escalades) |
| `GET` | `/analytics/export` | Génère et télécharge le rapport CSV (`report.csv`) |
| `GET` | `/rag/search` | Recherche sémantique (`?q=...&top_k=3`) dans la base Markdown |
| `POST` | `/rag/reindex` | Ré-indexe à chaud les fichiers de `data/knowledge_base/` |

---

## Démarrage rapide

### Prérequis
* **Docker Desktop** *(pour le mode 1 commande)* **ou** **Python 3.11+**.
* Une clé API **Groq** *(optionnelle : sans clé, le moteur heuristique local prend automatiquement le relais)*.

### Configuration `.env`
```bash
git clone https://github.com/HaitamSEKK/helpflow-ai-customer.git
cd helpflow-ai-customer
```
Copiez `.env.example` vers `.env` à la racine :
```env
GROQ_API_KEY=votre_cle_api_groq
N8N_WEBHOOK_URL=http://n8n:5678/webhook/helpflow-escalation
HELPFLOW_API_URL=http://127.0.0.1:8000
```

---

### Option 1 — Lancement complet avec Docker Compose (recommandé)

Démarre simultanément **FastAPI**, **Streamlit** et **n8n** sur un réseau Docker partagé :

```bash
docker compose up --build
```

| Service | URL locale |
| :--- | :--- |
| **Plateforme Streamlit** | http://localhost:8501 |
| **API FastAPI & Swagger** | http://localhost:8000/docs |
| **Éditeur n8n** | http://localhost:5678 |

Pour arrêter proprement tous les conteneurs :
```bash
docker compose down
```

---

### Option 2 — Exécution locale (Python / `.venv`)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

* **Terminal 1 — Backend FastAPI :**
  ```powershell
  uvicorn src.api.routes:app --reload
  ```
* **Terminal 2 — Frontend Streamlit :**
  ```powershell
  streamlit run frontend/app.py
  ```
* **Mode CLI interactif (terminal) :**
  ```powershell
  python -m src.cli
  ```
* **Mode démonstration isolée (écrit dans `data/demo_customers.json`) :**
  ```powershell
  python -m src.main
  ```

---

## Intégration n8n (2 workflows prêts à importer)

Deux workflows complémentaires sont fournis dans `workflows/` (*dans n8n : `...` → **Import from File**, puis cliquer sur **Publish / Active***) :

1. **`workflows/n8n_helpflow_escalation.json` — Workflow Entrant (`n8n → FastAPI`)**
   * Écoute sur `POST /webhook/helpflow-ticket`, appelle `POST http://api:8000/webhooks/n8n/ticket`, puis route via un nœud `IF` entre la réponse **Escalade HITL (`202`)** et la réponse **Auto-Résolue RAG (`200`)**.
2. **`workflows/n8n_hitl_alert_receiver.json` — Récepteur d'Alertes Sortant (`FastAPI → n8n`)**
   * Écoute sur `POST /webhook/helpflow-escalation` les notifications émises par `WebhookNotifier` lors d'une escalade critique et génère un résumé `alert_summary` prêt à être branché sur Slack, Discord ou Email.

---

## Structure du dépôt

```text
helpflow-ai-customer/
├── .streamlit/
│   └── config.toml                    # Thème SaaS de l'interface Streamlit
├── data/
│   ├── customers.json                 # Base persistante (sauvegarde atomique)
│   └── knowledge_base/                # Sources Markdown du moteur RAG
│       ├── faq.md
│       ├── delivery_policy.md
│       └── refund_policy.md
├── frontend/
│   └── app.py                         # Application web Streamlit (client HTTP)
├── src/
│   ├── __init__.py
│   ├── models.py                      # Entité Customer, validation stricte & DNS
│   ├── storage.py                     # Persistance JSON atomique (os.replace)
│   ├── customer_manager.py            # CRUD, reload disque, filtrage & stats
│   ├── tools.py                       # Registre d'outils Python (Tool Calling)
│   ├── webhook.py                     # Diffuseur d'alertes HITL vers n8n
│   ├── agent.py                       # Agent hybride (Groq + Tools + RAG + Fallback)
│   ├── analytics.py                   # Calcul des KPIs & export CSV Excel
│   ├── cli.py                         # Console interactive en ligne de commande
│   ├── main.py                        # Pipeline de démonstration isolé
│   ├── api/
│   │   ├── schemas.py                 # Modèles Pydantic v2 (entrée / sortie)
│   │   └── routes.py                  # Endpoints REST FastAPI & webhooks n8n
│   └── rag/
│       ├── document_loader.py         # Chargement & chunking Markdown par section
│       ├── embeddings.py              # Embeddings sémantiques déterministes
│       └── retriever.py               # Recherche vectorielle (ChromaDB / cosine)
├── tests/
│   ├── test_agent.py                  # Agent hybride, fallback LLM & escalade HITL
│   ├── test_analytics.py              # Calcul KPIs & export CSV UTF-8 BOM
│   ├── test_api.py                    # Intégration FastAPI (CRUD, process, RAG, CSV)
│   ├── test_models_and_storage.py     # Validation Customer, DNS & écriture atomique
│   ├── test_rag.py                    # Chunking, embeddings, RAG & abstention
│   └── test_tools_and_webhooks.py     # Boucle Tool Calling, webhooks & JSON n8n
├── workflows/
│   ├── n8n_helpflow_escalation.json   # Workflow entrant (Webhook -> FastAPI -> IF)
│   └── n8n_hitl_alert_receiver.json   # Récepteur d'alertes HITL sortantes
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Qualité & Tests automatisés

La suite couvre **21 tests unitaires et d'intégration** (sans dépendance réseau grâce aux mocks `unittest.mock` et `FastAPI TestClient`) :

```bash
python -m unittest discover -s tests -v
```

* **`test_models_and_storage.py`** : invariants `Customer`, blocage domaines fictifs, vérification DNS mockée, cas limites JSON et sauvegarde atomique sans fichier `.tmp` résiduel.
* **`test_agent.py`** : scoring pondéré, escalade HITL, rejet d'une urgence LLM hors schéma, fallback sur `URLError`.
* **`test_rag.py`** : chunking Markdown, déterminisme des embeddings, rappel sur `delivery_policy.md` / `refund_policy.md`, abstention hors sujet et injection `<knowledge_base>`.
* **`test_tools_and_webhooks.py`** : registre d'outils, boucle Tool Calling multi-étapes, résilience webhook et intégrité du workflow n8n.
* **`test_api.py` & `test_analytics.py`** : cycle complet HTTP (`POST` → `process` → `PATCH /resolve` → `DELETE` → KPIs → CSV).

---

## Évolution du projet (Roadmap)

- [x] **Modules 1 & 2 :** Socle Python modulaire et refactorisation POO (`Customer`, `CustomerManager`).
- [x] **Module 3 :** Persistance JSON atomique (`storage.py`) et validation stricte des données.
- [x] **Module 4 :** API REST **FastAPI + Pydantic**, tests d'intégration `TestClient` et validation DNS.
- [x] **Module 5 :** Agent IA hybride (Groq LLM + Fallback NLP), console CLI et analytics CSV.
- [x] **Module 6 :** Base documentaire Markdown et pipeline **RAG Zéro Hallucination**.
- [x] **Module 7 :** Boucle d'agent **Tool Calling** contrôlée (`tools.py`) et garde-fou HITL.
- [x] **Module 8 :** Interface web **Streamlit**, automatisation **webhooks & n8n** et conteneurisation **Docker Compose**.

---

## Auteur

**Haitam Sekkouri** — Élève-ingénieur à l'École Centrale Casablanca  
[GitHub](https://github.com/HaitamSEKK) · [LinkedIn](https://www.linkedin.com/in/haitam-sekkouri)
