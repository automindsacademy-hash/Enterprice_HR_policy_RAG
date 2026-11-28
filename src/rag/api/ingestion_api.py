from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from guardrail.models import GuardrailViolationError, UserContext
from rag.api.schemas import (
    IngestionRunRequest,
    IngestionRunResponse,
    IngestionStatusResponse,
)
from rag.application.ingestion.runner import DailyIngestionScheduler, SharePointIngestionRunner
from rag.container import Container
from rag.env import load_environment

load_environment()
logger = logging.getLogger(__name__)

_runner = SharePointIngestionRunner()
_scheduler_enabled = os.getenv("INGESTION_SCHEDULER_ENABLED", "true").lower() == "true"
_scheduler = DailyIngestionScheduler(runner=_runner)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    start_prom = os.getenv("START_PROMETHEUS_SERVER", "false").lower() == "true"
    Container.get_observability_manager(start_prometheus_server=start_prom)
    if _scheduler_enabled:
        _scheduler.start()
    logger.info("SharePoint Ingestion FastAPI started (scheduler_enabled=%s).", _scheduler_enabled)
    try:
        yield
    finally:
        if _scheduler_enabled:
            _scheduler.stop()
        logger.info("SharePoint Ingestion FastAPI shut down.")


app = FastAPI(
    title="SharePoint Ingestion API",
    description="FastAPI service for triggering and scheduling the 3-stage SharePoint ingestion pipeline.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "service": "sharepoint-ingestion-api",
        "is_running": _runner.is_running,
        "scheduler_enabled": _scheduler_enabled,
        "scheduler_alive": _scheduler.is_alive,
        "next_scheduled_run_at": _scheduler.next_scheduled_run_at,
    }


@app.get("/ingest/status", response_model=IngestionStatusResponse)
def ingestion_status() -> IngestionStatusResponse:
    last_run = IngestionRunResponse(**_runner.last_run) if _runner.last_run else None
    return IngestionStatusResponse(
        is_running=_runner.is_running,
        scheduler_enabled=_scheduler_enabled,
        schedule_interval_hours=_scheduler.interval_hours,
        next_scheduled_run_at=_scheduler.next_scheduled_run_at,
        last_run=last_run,
    )


def _run_background_ingestion(library_name: str | None, user: UserContext) -> None:
    try:
        _runner.run_once(library_name=library_name, user=user)
    except GuardrailViolationError as exc:
        logger.warning("Background ingestion blocked by guardrail: %s", exc)
    except Exception as exc:
        logger.exception("Background ingestion failed: %s", exc)


@app.post("/ingest/run", response_model=IngestionRunResponse)
def run_ingestion(
    request: IngestionRunRequest | None = None,
    background_tasks: BackgroundTasks = None,  # type: ignore[assignment]
) -> IngestionRunResponse:
    req = request or IngestionRunRequest()
    acting_user = req.user.to_user_context() if req.user else UserContext.admin_user()

    if _runner.is_running:
        return IngestionRunResponse(
            status="already_running",
            started_at=datetime.now(timezone.utc).isoformat(),
            message="SharePoint ingestion is already in progress.",
        )

    if req.background and background_tasks is not None:
        background_tasks.add_task(_run_background_ingestion, req.library_name, acting_user)
        return IngestionRunResponse(
            status="accepted",
            started_at=datetime.now(timezone.utc).isoformat(),
            message="SharePoint ingestion scheduled in the background.",
        )

    try:
        result = _runner.run_once(
            library_name=req.library_name,
            user=acting_user,
        )
    except GuardrailViolationError as exc:
        raise HTTPException(status_code=403, detail=f"Ingestion blocked by guardrail: {exc}") from exc

    if result["status"] == "failed":
        raise HTTPException(status_code=500, detail=result["message"])

    return IngestionRunResponse(**result)
