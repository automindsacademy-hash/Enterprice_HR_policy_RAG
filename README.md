# SharePoint Enterprise RAG Platform

Guardrailed Retrieval-Augmented Generation (RAG) platform built with **FastAPI**, **Uvicorn**, **LangChain**, **PostgreSQL + pgvector**, **NVIDIA NeMo Guardrails**, **Streamlit**, and full **Observability** (OpenTelemetry, Langfuse, Prometheus, Grafana, Loki).

---

## Prerequisites

- **Python 3.11+** and **[uv](https://docs.astral.sh/uv/)** (`uv 0.13.0+`)
- **Docker Desktop** (for PostgreSQL `pgvector`, Loki, Prometheus, and Grafana)
- Configured `.env` file in the project root (`OPENAI_API_KEY`, `PG_DATABASE_CONNECTION_STRING`, `MS_TENANT_ID`, `MS_CLIENT_ID`, `MS_CLIENT_SECRET`, `SHAREPOINT_SITE_URL`, and optional `LANGFUSE_*` keys)

Install dependencies (if not already synced):
```powershell
cd c:\Users\belsa\Downloads\RAG\RAG
uv sync
```

Set `PYTHONPATH` in your PowerShell session so both `src/rag` and root `guardrail` packages resolve:
```powershell
$env:PYTHONPATH = "src;."
```

---

## Step 1 — Start Docker Infrastructure

Make sure Docker Desktop is running, then start PostgreSQL (`pgvector`), Loki, Prometheus, and Grafana:

```powershell
docker compose up -d
```

Verify all 4 containers are running:
```powershell
docker compose ps
```

| Service | Container | Port |
|---|---|---|
| PostgreSQL + pgvector | `rag_postgres_vectordb` | `5432` |
| Grafana Loki | `rag_loki` | `3100` |
| Prometheus | `rag_prometheus` | `9090` |
| Grafana | `rag_grafana` | `3000` |

---

## Step 2 — Initialize Database Schema

Run Alembic migrations to create `raw_documents`, `knowledge_objects`, and `knowledge_chunks`:

```powershell
uv run alembic upgrade head
```

*(Optional)* Verify the tables in PostgreSQL:
```powershell
docker exec rag_postgres_vectordb psql -U postgres -d rag_db -c "\dt"
```

---

## Step 3 — Run SharePoint Ingestion (CLI)

### One-shot ingestion
```powershell
$env:PYTHONPATH = "src;."
uv run python main.py ingest --role admin
```

With JSON summary output:
```powershell
uv run python main.py ingest --role admin --json
```

### Daily scheduled ingestion daemon (optional)
```powershell
uv run python main.py ingest-schedule --interval-hours 24 --run-on-startup
```

---

## Step 4 — Start the Application (`uv` & `uvicorn`)

### Option A — Start Everything Together (FastAPI Backend + Streamlit UI)
Starts RAG Query API (`:8001`), Ingestion API (`:8002`), and Streamlit UI (`:8501`):
```powershell
$env:PYTHONPATH = "src;."
uv run python main.py serve
```

### Option B — Start Entire FastAPI Backend Only (No UI)
Starts both RAG Query API (`:8001`) and Ingestion API (`:8002`):
```powershell
$env:PYTHONPATH = "src;."
uv run python main.py serve --no-ui
```

### Option C — Start Each Service Individually with `uv run uvicorn`

**Terminal 1 — RAG Query FastAPI (`:8001`):**
```powershell
cd c:\Users\belsa\Downloads\RAG\RAG
$env:PYTHONPATH = "src;."
$env:START_PROMETHEUS_SERVER = "true"
uv run uvicorn rag.api.rag_api:app --app-dir src --host 127.0.0.1 --port 8001 --reload
```

**Terminal 2 — SharePoint Ingestion FastAPI (`:8002`):**
```powershell
cd c:\Users\belsa\Downloads\RAG\RAG
$env:PYTHONPATH = "src;."
$env:START_PROMETHEUS_SERVER = "false"
uv run uvicorn rag.api.ingestion_api:app --app-dir src --host 127.0.0.1 --port 8002 --reload
```

**Terminal 3 — Streamlit UI (`:8501`, optional):**
```powershell
cd c:\Users\belsa\Downloads\RAG\RAG
$env:PYTHONPATH = "src;."
uv run streamlit run app.py --server.port 8501 --server.headless true
```

> **Notes:**
> - Use `--host 127.0.0.1` for local Windows development so the URL printed in your terminal (`http://127.0.0.1:8001`) is directly clickable in your browser (`0.0.0.0` is a bind-all address and cannot be opened in a Windows browser—if you use `0.0.0.0` in Docker/production, browse via `http://localhost:8001`).
> - Remove `--reload` when running in production. Keep `START_PROMETHEUS_SERVER=true` on only **one** process (RAG API) to avoid port `8000` conflicts.

---

## Step 5 — Verify Endpoints, Swagger Docs & Postman

### Browser URLs
- **RAG Query API Swagger UI:** http://localhost:8001/docs
- **Ingestion API Swagger UI:** http://localhost:8002/docs
- **Streamlit UI:** http://localhost:8501

### PowerShell Health Checks
```powershell
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8002/health
```

### Testing in Postman
1. **Quick Import:** In Postman click **Import** and paste `http://localhost:8001/openapi.json` or `http://localhost:8002/openapi.json`.
2. **RAG Query (`POST http://localhost:8001/query`):**
   - Header: `Content-Type: application/json`
   - Body (`raw` → `JSON`):
   ```json
   {
     "question": "What is the Leave and Absence policy in India?",
     "top_k": 4,
     "user": {
       "user_id": "emp-001",
       "username": "employee.user",
       "email": "employee@company.com",
       "role": "employee",
       "department": "general",
       "clearance_level": "internal",
       "groups": ["all-employees"],
       "is_authenticated": true,
       "mfa_verified": true
     }
   }
   ```
3. **Trigger Ingestion (`POST http://localhost:8002/ingest/run`):**
   - Header: `Content-Type: application/json`
   - Body (`raw` → `JSON`):
   ```json
   {
     "library_name": null,
     "background": true,
     "user": {
       "user_id": "adm-001",
       "username": "admin.user",
       "email": "admin@company.com",
       "role": "admin",
       "department": "security",
       "clearance_level": "restricted",
       "groups": ["admins", "all-employees"],
       "is_authenticated": true,
       "mfa_verified": true
     }
   }
   ```
4. **Check Ingestion Status:** `GET http://localhost:8002/ingest/status`

---

## Step 6 — Run Tests & Evaluation

### Guardrail Unit Tests (19 tests)
```powershell
$env:PYTHONPATH = "src;."
uv run python guardrail/tests/test_guardrails.py
```

### 3-Phase RAG Evaluation (Ingestion, Retrieval, Generation)
Exports a 3-tab Excel report to `src/evaluation/evaluation_results.xlsx`:
```powershell
$env:PYTHONPATH = "src;."
uv run python src/evaluation/evaluation.py
```

---

## Step 7 — Observability Dashboards

| Tool | URL | Notes |
|---|---|---|
| **Grafana** | http://localhost:3000 | Login: `admin` / `admin` |
| **Prometheus UI** | http://localhost:9090 | Scrapes `host.docker.internal:8000` |
| **Raw Metrics** | http://localhost:8000/metrics | Exposed by RAG API process |
| **Loki Logs** | http://localhost:3000 (Explore → Loki) | Structured logs & guardrail audits |
| **Langfuse** | https://jp.cloud.langfuse.com | LLM traces & token usage |

---

## Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'rag'` or `'guardrail'` | Run `$env:PYTHONPATH = "src;."` in your terminal |
| `psycopg.OperationalError` / DB connection refused | Ensure Docker Desktop is running and run `docker compose up -d` |
| Port `8000` already in use | Only one process should have `START_PROMETHEUS_SERVER=true` |
| HTTP `403 Forbidden` on `/ingest/run` | Only `admin`, `hr`, and `engineering` roles are authorized to ingest |
