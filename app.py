from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

from rag.container import Container
from rag.env import load_environment

load_environment()

RAG_API_URL = os.getenv("RAG_API_URL", "http://localhost:8001").rstrip("/")
INGESTION_API_URL = os.getenv("INGESTION_API_URL", "http://localhost:8002").rstrip("/")

# Initialize Observability Stack & Guardrail Manager (for dashboard & status display)
start_prom = os.getenv("START_PROMETHEUS_SERVER", "false").lower() == "true"
observability = Container.get_observability_manager(start_prometheus_server=start_prom)
guardrails = Container.get_guardrail_manager()


def _check_api_health(base_url: str) -> tuple[bool, dict[str, Any]]:
    try:
        resp = httpx.get(f"{base_url}/health", timeout=2.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, {"detail": f"HTTP {resp.status_code}"}
    except Exception as exc:
        return False, {"detail": str(exc)}

st.set_page_config(
    page_title="SharePoint RAG Search",
    page_icon="📚",
    layout="wide",
)

st.title("📚 SharePoint Knowledge Base — RAG Search")
st.caption(
    "Clean Architecture + Dependency Injection + LangChain (Retrieval, Augmentation & Generation) + PostgreSQL pgvector"
)

# Sidebar for controls (Top-K & One-Click SharePoint Sync)
with st.sidebar:
    st.header("🛡️ Guardrails & Access Control")
    selected_role = st.selectbox(
        "Active User Role (RBAC / DLAC)",
        options=["employee", "admin", "hr", "engineering", "finance", "guest", "unauthenticated"],
        index=0,
    )
    clearance_by_role = {
        "admin": ("restricted", "security", True),
        "hr": ("confidential", "hr", True),
        "engineering": ("confidential", "engineering", True),
        "finance": ("confidential", "finance", True),
        "employee": ("internal", "general", True),
        "guest": ("public", "general", True),
        "unauthenticated": ("public", "general", False),
    }
    clearance, dept, is_auth = clearance_by_role[selected_role]
    active_user_payload = {
        "user_id": f"ui-{selected_role}",
        "username": f"{selected_role}.user",
        "email": f"{selected_role}@company.com",
        "role": "guest" if selected_role == "unauthenticated" else selected_role,
        "department": dept,
        "clearance_level": clearance,
        "groups": ["all-employees"] if is_auth else [],
        "is_authenticated": is_auth,
        "mfa_verified": is_auth,
    }
    st.caption(
        f"**NeMo Guardrails:** `{'Active' if guardrails.nemo_enabled else 'Local Pipeline'}`  \n"
        f"**Clearance:** `{clearance}` | **Dept:** `{dept}`"
    )

    st.divider()
    st.header("⚙️ RAG Controls")
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=10, value=4)

    st.divider()
    st.subheader("🔌 FastAPI Services")
    rag_ok, _ = _check_api_health(RAG_API_URL)
    ing_ok, ing_health = _check_api_health(INGESTION_API_URL)
    st.caption(
        f"**RAG API:** `{'🟢 Online' if rag_ok else '🔴 Offline'}` (`{RAG_API_URL}`)  \n"
        f"**Ingestion API:** `{'🟢 Online' if ing_ok else '🔴 Offline'}` (`{INGESTION_API_URL}`)"
    )

    st.divider()
    st.subheader("📊 Observability Status")
    st.caption(
        f"**Service:** `{observability.config.service_name}`  \n"
        f"**OpenTelemetry:** `{'Enabled' if observability.config.otel_enabled else 'Disabled'}`  \n"
        f"**Langfuse LLM:** `{'Active' if observability.langfuse.is_enabled else 'Standby (set keys)'}`  \n"
        f"**Prometheus Metrics:** `http://localhost:{observability.config.prometheus_port}/metrics`  \n"
        f"**Grafana Loki:** `{'Connected' if observability.config.loki_enabled else 'Console Only'}`"
    )

    st.divider()
    st.subheader("🔄 SharePoint Ingestion")
    if ing_ok and ing_health.get("next_scheduled_run_at"):
        st.caption(f"**Next Daily Sync:** `{ing_health['next_scheduled_run_at']}`")
    if st.button("Run SharePoint Ingestion Pipeline", use_container_width=True):
        with st.spinner("Calling SharePoint Ingestion API..."):
            try:
                resp = httpx.post(
                    f"{INGESTION_API_URL}/ingest/run",
                    json={"user": active_user_payload, "background": False},
                    timeout=300.0,
                )
                if resp.status_code == 403:
                    detail = resp.json().get("detail", "Forbidden")
                    st.error(f"🛡️ {detail}")
                elif resp.status_code >= 400:
                    detail = resp.json().get("detail", resp.text)
                    st.error(f"Ingestion failed ({resp.status_code}): {detail}")
                else:
                    data = resp.json()
                    if data.get("status") == "already_running":
                        st.warning(data.get("message", "Ingestion is already running."))
                    else:
                        st.success(
                            f"Ingested {data.get('raw_objects_count', 0)} files, "
                            f"{data.get('knowledge_objects_count', 0)} KnowledgeObjects, "
                            f"and {data.get('knowledge_chunks_count', 0)} vector chunks!"
                        )
            except httpx.ConnectError:
                st.error(
                    f"Cannot reach SharePoint Ingestion API at `{INGESTION_API_URL}`. "
                    "Start it with `python main.py` or `python main.py ingest-api`."
                )
            except Exception as exc:
                st.error(f"Ingestion failed: {exc}")

# Main Tabs: RAG Search & Prometheus System Dashboard
tab_search, tab_dashboard = st.tabs(["🔍 RAG Knowledge Search", "📈 Prometheus System Dashboard"])

with tab_search:
    query = st.text_input(
        "Ask a question about your SharePoint documents:",
        placeholder="e.g., What are the key policies or project details mentioned in the documents?",
    )

    if st.button("🔍 Search & Generate Answer", type="primary") or query:
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            with st.spinner("Calling RAG Query API (Retrieval -> Augmentation -> Generation)..."):
                try:
                    resp = httpx.post(
                        f"{RAG_API_URL}/query",
                        json={
                            "question": query.strip(),
                            "top_k": top_k,
                            "user": active_user_payload,
                        },
                        timeout=120.0,
                    )
                    if resp.status_code == 403:
                        detail = resp.json().get("detail", "Blocked by Guardrail")
                        st.error(f"🛡️ {detail}")
                    elif resp.status_code >= 400:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"RAG API Error ({resp.status_code}): {detail}")
                    else:
                        result = resp.json()

                        # 1. Generated Answer (G)
                        st.subheader("💡 Generated Answer")
                        st.markdown(result["answer"])

                        # 1b. Query Telemetry (Tokens, Latency & Throughput)
                        if "metrics" in result and result["metrics"]:
                            m = result["metrics"]
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric(
                                "🪙 Total Tokens",
                                f"{m['total_tokens']}",
                                f"Prompt: {m['prompt_tokens']} | Completion: {m['completion_tokens']}",
                            )
                            c2.metric(
                                "⏱️ End-to-End Latency",
                                f"{m['total_latency_sec']} s",
                                f"Retrieval: {m['retrieval_latency_sec']} s",
                            )
                            c3.metric(
                                "🤖 LLM Generation Latency",
                                f"{m['generation_latency_sec']} s",
                            )
                            c4.metric(
                                "⚡ Token Throughput",
                                f"{m['tokens_per_sec']} tok/s",
                            )

                        # 2. Retrieved Chunks (R)
                        retrieved_docs = result.get("retrieved_docs", [])
                        st.subheader(f"📄 Retrieved Chunks ({len(retrieved_docs)})")
                        for idx, doc in enumerate(retrieved_docs, start=1):
                            metadata = doc.get("metadata", {})
                            file_name = metadata.get("file_name", "Unknown File")
                            chunk_index = metadata.get("chunk_index", 0)
                            web_url = metadata.get("web_url", "")
                            with st.expander(f"Source #{idx}: {file_name} (Chunk #{chunk_index})"):
                                if web_url:
                                    st.markdown(f"**SharePoint Link:** [{file_name}]({web_url})")
                                st.write(doc.get("page_content", ""))
                                st.json(metadata, expanded=False)

                        # 3. Augmented Prompt (A)
                        with st.expander("🛠️ View Augmented Prompt Sent to LLM"):
                            st.code(result.get("augmented_prompt", ""), language="markdown")

                        # 4. Guardrails Execution Report
                        if "guardrails" in result and result["guardrails"]:
                            with st.expander("🛡️ Guardrails Security & Audit Report"):
                                st.json(result["guardrails"])

                except httpx.ConnectError:
                    st.error(
                        f"Cannot reach RAG Query API at `{RAG_API_URL}`. "
                        "Start it with `python main.py` or `python main.py rag-api`."
                    )
                except Exception as exc:
                    st.error(f"RAG Query Error: {exc}")

with tab_dashboard:
    st.subheader("📈 Prometheus Infrastructure & System Metrics Dashboard")
    st.caption(
        f"Live metrics exported at `http://localhost:{observability.config.prometheus_port}/metrics` "
        "and provisioned in Grafana (`deploy/observability/rag-dashboard.json`)."
    )
    if st.button("🔄 Refresh Metrics"):
        pass

    snapshot = observability.metrics.collect_system_metrics()
    if snapshot:
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            total_cpu_time = snapshot["cpu_user_seconds"] + snapshot["cpu_system_seconds"]
            st.metric(
                label="⏱️ CPU Time (User + System)",
                value=f"{total_cpu_time:,.1f} s",
                delta=f"Process: {snapshot['process_cpu_seconds']:.2f} s ({snapshot['cpu_percent']:.1f}%)",
            )
        with col2:
            avail_gb = snapshot["memory_available_bytes"] / (1024**3)
            total_gb = snapshot["memory_total_bytes"] / (1024**3)
            st.metric(
                label="🧠 Available Memory",
                value=f"{avail_gb:.2f} GB",
                delta=f"of {total_gb:.2f} GB Total ({100 - snapshot['memory_percent']:.1f}% free)",
            )
        with col3:
            free_gb = snapshot["disk_free_bytes"] / (1024**3)
            total_disk_gb = snapshot["disk_total_bytes"] / (1024**3)
            st.metric(
                label="💾 Disk Capacity (Free / Total)",
                value=f"{free_gb:.1f} GB / {total_disk_gb:.1f} GB",
                delta=f"Used: {snapshot['disk_percent']:.1f}%",
            )
        with col4:
            recv_mb = snapshot["network_receive_bytes_total"] / (1024**2)
            sent_mb = snapshot["network_transmit_bytes_total"] / (1024**2)
            st.metric(
                label="🌐 Network Traffic Received",
                value=f"{recv_mb:,.2f} MB",
                delta=f"Transmitted: {sent_mb:,.2f} MB",
            )

        with st.expander("🔍 PromQL Queries Used in Prometheus / Grafana Dashboard", expanded=True):
            st.code(
                "# --- A. LLM Token Count, Latency & Throughput ---\n"
                "# 1. Token Count (Prompt, Completion, Total)\n"
                "rag_llm_tokens_total\n"
                "sum by (token_type) (rag_llm_tokens_total)\n\n"
                "# 2. Latency (Retrieval, Augmentation, Generation, End-to-End in seconds)\n"
                "rate(rag_stage_duration_seconds_sum[5m]) / rate(rag_stage_duration_seconds_count[5m])\n"
                "histogram_quantile(0.95, sum(rate(rag_stage_duration_seconds_bucket[5m])) by (le, stage))\n\n"
                "# 3. Throughput (Queries/sec & Tokens/sec)\n"
                "rate(rag_queries_total[5m])\n"
                "rag_llm_tokens_per_second\n"
                "rate(rag_llm_tokens_total{token_type=\"total\"}[5m])\n\n"
                "# --- B. System Infrastructure (CPU, Memory, Disk, Network) ---\n"
                "system_cpu_time_seconds_total{mode=~\"user|system\"}\n"
                "system_memory_available_bytes\n"
                "system_disk_capacity_free_bytes\n"
                "rate(system_network_receive_bytes_total[1m])",
                language="promql",
            )
