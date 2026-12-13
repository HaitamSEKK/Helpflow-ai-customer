# HelpFlow AI Customer — Support Client & Analytique Décisionnelle

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![Stack](https://img.shields.io/badge/Stack-FastAPI%20%2B%20RAG%20%2B%20Tool%20Calling%20%2B%20Streamlit-brightgreen)
![Ops](https://img.shields.io/badge/Ops-Docker%20%2B%20n8n%20Webhooks-blue)
![Architecture](https://img.shields.io/badge/Architecture-Modular%20OOP%20%2B%20HITL-orange)
![Tests](https://img.shields.io/badge/Unit%20Tests-Passing-success)

Système modulaire de gestion, de routage et d'analyse intelligente de tickets clients développé en **Python orienté objet**, combinant **API REST FastAPI**, **moteur RAG** sur base documentaire Markdown, **boucle d'agent Tool Calling**, **automatisation webhook n8n**, **conteneurisation Docker Compose** et **interface web Streamlit**.

Conçu pour allier la puissance d'un **LLM cloud (Groq API)** à la fiabilité d'un **moteur NLP symbolique déterministe** et d'un **ancrage documentaire RAG**, le système automatise le traitement des demandes courantes tout en maintenant un **contrôle humain dans la boucle (*Human-in-the-Loop*)** sur les incidents critiques.

---

## Table des matières

- [HelpFlow AI Customer — Support Client & Analytique Décisionnelle](#helpflow-ai-customer--support-client--analytique-décisionnelle)
  - [Table des matières](#table-des-matières)
  - [Architecture \& Flux de données](#architecture--flux-de-données)
  - [Structure du dépôt](#structure-du-dépôt)
  - [Fonctionnalités clés](#fonctionnalités-clés)
    - [1. Agent IA Hybride (*Strategy Pattern \& Graceful Fallback*)](#1-agent-ia-hybride-strategy-pattern--graceful-fallback)
    - [2. Garde-fou *Human-in-the-Loop* (HITL)](#2-garde-fou-human-in-the-loop-hitl)
    - [3. Persistance \& Analytique décisionnelle](#3-persistance--analytique-décisionnelle)
  - [Installation \& Configuration](#installation--configuration)
  - [Utilisation](#utilisation)
    - [Mode Console Interactive (CLI)](#mode-console-interactive-cli)
    - [Mode Pipeline Automatisé](#mode-pipeline-automatisé)
  - [Tests unitaires](#tests-unitaires)
  - [Évolution du projet (Roadmap)](#évolution-du-projet-roadmap)
  - [Auteur](#auteur)

---

## Architecture & Flux de données

```text
  [Streamlit Web UI / CLI]
             │  HTTP / JSON
             ▼
  ┌─────────────────────┐      Persistance atomique      ┌────────────────────┐
  │  FastAPI REST API   │ ◄────────────────────────────► │ data/customers.json│
  │  (CustomerManager)  │                                └────────────────────┘
  └─────────────────────┘
             │
             ▼  Tickets 'pending' + Base Markdown (data/knowledge_base/*.md)
  ┌──────────────────────────────────────────────────────────┐
  │         CustomerIntelligenceAgent + RAG Retriever        │
  │                                                          │
  │   0. RAG : Découpage Markdown + Embeddings + Top-K       │
  │   1. Moteur Primaire : Groq LLM (openai/gpt-oss-20b)     │
  │      └─ Sortie JSON validée (temperature=0) + Sources    │
  │   2. Repli Déterministe : NLP Symbolique (NFD + Pondéré) │
  └──────────────────────────────────────────────────────────┘
             │
             ├──► Urgence basse / moyenne ──► Résolution automatique ('resolved')
             │
             └──► Urgence haute (HITL) ─────► Escalade prioritaire ('pending')
                                                   │
                                                   ▼
                                         [Validation Humaine CLI]
                                                   │
                                                   ▼
                                         [AnalyticsReporter -> CSV]
```

---

## Structure du dépôt

```text
helpflow-ai-customer/
├── .vscode/
│   └── settings.json           # Configuration Pylance (extraPaths -> src)
├── .streamlit/
│   └── config.toml             # Thème visuel SaaS de la plateforme Streamlit
├── data/
│   ├── customers.json          # Base de données persistante (sauvegarde atomique)
│   └── knowledge_base/         # Base documentaire Markdown pour le RAG
│       ├── faq.md
│       ├── delivery_policy.md
│       └── refund_policy.md
├── frontend/
│   └── app.py                  # Interface web Streamlit multi-onglets (client HTTP)
├── src/
│   ├── __init__.py             # Marqueur de package Python
│   ├── models.py               # Entité Customer et validation des invariants métier
│   ├── storage.py              # Couche d'accès et sérialisation JSON atomique (os.replace)
│   ├── customer_manager.py     # Opérations CRUD, filtrage par statut et métriques
│   ├── tools.py                # Registre d'outils Python exposés au LLM (Tool Calling)
│   ├── webhook.py              # Diffuseur d'alertes HITL vers webhook n8n
│   ├── agent.py                # Agent IA hybride (Groq LLM + Tools + RAG + Fallback + HITL)
│   ├── analytics.py            # Calcul des KPIs et export analytique CSV (UTF-8 BOM)
│   ├── cli.py                  # Console interactive avec persistance JSON intégrée
│   ├── main.py                 # Démonstration isolée du pipeline (data/demo_customers.json)
│   ├── api/
│   │   ├── schemas.py          # Contrats d'entrée/sortie Pydantic
│   │   └── routes.py           # Endpoints REST FastAPI, webhooks n8n et Swagger (/docs)
│   └── rag/
│       ├── document_loader.py  # Chargement et chunking Markdown par section
│       ├── embeddings.py       # Embeddings sémantiques locaux déterministes
│       └── retriever.py        # Recherche vectorielle (ChromaDB ou cosine en mémoire)
├── tests/
│   ├── test_agent.py           # Tests unitaires de l'agent hybride, validation LLM et HITL
│   ├── test_analytics.py       # Tests unitaires des KPIs et de l'export CSV
│   ├── test_api.py             # Tests d'intégration des endpoints FastAPI (TestClient)
│   ├── test_models_and_storage.py # Tests validation Customer, persistance atomique et CRUD
│   ├── test_rag.py             # Tests chunking Markdown, embeddings, RAG et zéro hallucination
│   └── test_tools_and_webhooks.py # Tests Tool Calling multi-étapes, webhooks et workflow n8n
├── workflows/
│   └── n8n_helpflow_escalation.json # Workflow n8n importable (Webhook -> FastAPI -> IF HITL)
├── .dockerignore
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## Fonctionnalités clés

### 1. Agent IA Hybride (*Strategy Pattern & Graceful Fallback*)
- **Moteur primaire LLM (Groq API — `openai/gpt-oss-20b`)** :
  - Classification sémantique en sortie JSON structurée (`temperature=0`) parmi 5 catégories : `livraison`, `remboursement`, `produit_endommage`, `facturation`, `demande_generale`.
  - Analyse de sentiment (`positif`, `neutre`, `negatif`), évaluation du niveau d'urgence (`basse`, `moyenne`, `haute`) et génération d'une réponse client contextualisée en français.
  - Protection anti-injection de prompt via isolation des messages clients entre balises XML (`<customer_message>`).
- **Repli déterministe (*Fallback* hors-ligne)** :
  - Moteur NLP symbolique basé sur la normalisation Unicode NFD (suppression des diacritiques) et un scoring lexical pondéré.
  - Bascule automatique et transparente en cas d'absence de clé API, d'erreur réseau (`urllib.error.URLError`) ou de quota dépassé.

### 2. Garde-fou *Human-in-the-Loop* (HITL)
- Tout ticket détecté avec une urgence **`haute`** (ex. produit endommagé, fraude, double prélèvement) déclenche automatiquement le préfixe `[ESCALADE PRIORITAIRE]`.
- Le ticket est maintenu en statut **`pending`** jusqu'à sa revue et sa clôture explicite par un opérateur humain depuis la console interactive.

### 3. Persistance & Analytique décisionnelle
- **Cœur métier sobre** : Appels LLM via `urllib.request`, persistance JSON atomique (`os.replace`), export CSV via `csv.DictWriter`, exposés via **FastAPI + Pydantic** et pilotables depuis **Streamlit**.
- **Tableau de bord KPI & Export CSV** : Calcul en temps réel du taux de résolution automatique, suivi du volume d'escalades critiques et export au format CSV compatible Excel (`delimiter=";"`, encodage `utf-8-sig`).

---

## Installation & Configuration

1. **Cloner le dépôt** :
   ```bash
   git clone https://github.com/HaitamSEKK/helpflow-ai-customer.git
   cd helpflow-ai-customer
   ```

2. **Créer l'environnement virtuel et installer les dépendances** :
   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configurer la clé API Groq** *(optionnel — sans clé, l'agent bascule automatiquement sur le moteur heuristique local)* :
   Copier `.env.example` vers `.env` à la racine du projet :
   ```env
   GROQ_API_KEY=votre_cle_api_groq
   ```

---

## Utilisation

### 0. Lancement complet en 1 commande avec Docker Compose (API + Streamlit + n8n)
```bash
docker compose up --build
```
* **Streamlit UI :** `http://localhost:8501`
* **API FastAPI & Swagger :** `http://localhost:8000/docs`
* **n8n Automation :** `http://localhost:5678` *(importer `workflows/n8n_helpflow_escalation.json`)*

### 1. API REST FastAPI (en local sans Docker)
```bash
uvicorn src.api.routes:app --reload
```
Documentation interactive Swagger disponible sur `http://127.0.0.1:8000/docs`.

### 2. Interface Web Streamlit (dans un second terminal)
```bash
streamlit run frontend/app.py
```

### 3. Mode Console Interactive (CLI)
```bash
python -m src.cli
```
*(Également exécutable via `python src/cli.py` ; les données sont persistées automatiquement dans `data/customers.json`.)*

Le menu interactif propose 5 actions :
1. **Lister les tickets** (`all` / `pending` / `resolved`).
2. **Créer un nouveau ticket client** avec validation des données (`Customer`).
3. **Lancer l'agent IA** sur la file d'attente `pending`.
4. **Valider manuellement un ticket escaladé (HITL)** et le clôturer en `resolved`.
5. **Afficher les KPIs & exporter le rapport CSV** (`data/report.csv`).

### Mode Pipeline Automatisé (démo isolée)
```bash
python -m src.main
```

---

## Tests unitaires

L'ensemble de la logique métier (classification, bascule *fallback*, escalade HITL, persistance JSON, calcul des KPIs et export CSV) est couvert par la suite `unittest` :

```bash
python -m unittest discover -s tests -v
```

---

## Évolution du projet (Roadmap)

- **Module 1** : Prototypage procédural et contrôles unitaires initiaux.
- **Module 2** : Refactorisation en architecture orientée objet (`Customer`, `CustomerManager`).
- **Module 3** : Couche de persistance JSON atomique (`storage.py`) et sauvegarde automatique.
- **Module 4** : Agent IA hybride (Groq LLM + Fallback NLP), garde-fou HITL, API REST **FastAPI + Pydantic** (`src/api/`) et tests.
- **Module 5** : Console interactive CLI (`cli.py`), reporting KPI & export CSV (`analytics.py`, `test_analytics.py`).
- **Module 6** : Base documentaire Markdown (`data/knowledge_base/*.md`) et pipeline **RAG** (`src/rag/`, `test_rag.py`).
- **Module 7** : Boucle d'agent **Tool Calling** (`tools.py`), outils contrôlés et garde-fou HITL (`test_tools_and_webhooks.py`).
- **Module 8** : Interface web **Streamlit** (`frontend/app.py`), automatisation **webhooks & n8n** (`webhook.py`, `workflows/n8n_helpflow_escalation.json`) et conteneurisation **Docker Compose** (`Dockerfile`, `docker-compose.yml`).

---

## Auteur

**Haitam Sekkouri** — Élève-ingénieur à l'École Centrale Casablanca
[GitHub](https://github.com/HaitamSEKK) · [LinkedIn](https://www.linkedin.com/in/haitam-sekkouri)
