from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from guardrail.models import GuardrailViolationError, UserContext
from rag.container import Container

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SharePointIngestionRunner:
    """Thread-safe runner for the 3-stage SharePoint ingestion pipeline.

    Ensures that manual CLI runs, API requests, and the daily background scheduler
    never execute overlapping ingestion runs concurrently.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._is_running: bool = False
        self._last_run: dict[str, Any] | None = None

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def last_run(self) -> dict[str, Any] | None:
        return self._last_run

    def run_once(
        self,
        library_name: str | None = None,
        user: UserContext | None = None,
    ) -> dict[str, Any]:
        """Execute one full ingestion cycle if not already running."""
        if not self._lock.acquire(blocking=False):
            return {
                "status": "already_running",
                "started_at": _utc_now_iso(),
                "finished_at": None,
                "raw_objects_count": 0,
                "knowledge_objects_count": 0,
                "knowledge_chunks_count": 0,
                "files": [],
                "message": "SharePoint ingestion is already running.",
            }

        started_at = _utc_now_iso()
        self._is_running = True
        try:
            pipeline = Container.get_sharepoint_ingestion_pipeline(library_name=library_name)
            raw_objects, knowledge_objects, knowledge_chunks = pipeline.run(user=user)

            files_summary = [
                {
                    "file_name": raw_obj.file_name,
                    "size_bytes": raw_obj.size_bytes,
                    "cleaned_chars": len(know_obj.cleaned_text),
                    "chunks_count": len(know_obj.chunks),
                }
                for raw_obj, know_obj in zip(raw_objects, knowledge_objects)
            ]

            result: dict[str, Any] = {
                "status": "completed",
                "started_at": started_at,
                "finished_at": _utc_now_iso(),
                "raw_objects_count": len(raw_objects),
                "knowledge_objects_count": len(knowledge_objects),
                "knowledge_chunks_count": len(knowledge_chunks),
                "files": files_summary,
                "message": (
                    f"Ingested {len(raw_objects)} file(s), {len(knowledge_objects)} KnowledgeObject(s), "
                    f"and {len(knowledge_chunks)} chunk(s)."
                ),
            }
            self._last_run = result
            logger.info(
                "Ingestion Summary -> RawDataObjects: %d | KnowledgeObjects: %d | KnowledgeChunks: %d",
                len(raw_objects),
                len(knowledge_objects),
                len(knowledge_chunks),
            )
            return result
        except GuardrailViolationError:
            self._last_run = {
                "status": "blocked",
                "started_at": started_at,
                "finished_at": _utc_now_iso(),
                "raw_objects_count": 0,
                "knowledge_objects_count": 0,
                "knowledge_chunks_count": 0,
                "files": [],
                "message": "Ingestion blocked by guardrail policy.",
            }
            raise
        except Exception as exc:
            logger.exception("SharePoint ingestion run failed: %s", exc)
            result = {
                "status": "failed",
                "started_at": started_at,
                "finished_at": _utc_now_iso(),
                "raw_objects_count": 0,
                "knowledge_objects_count": 0,
                "knowledge_chunks_count": 0,
                "files": [],
                "message": f"Ingestion failed: {exc}",
            }
            self._last_run = result
            return result
        finally:
            self._is_running = False
            self._lock.release()


class DailyIngestionScheduler:
    """Background daemon scheduler that runs SharePoint ingestion daily without interruption."""

    def __init__(
        self,
        runner: SharePointIngestionRunner,
        interval_hours: float | None = None,
        run_on_startup: bool | None = None,
        library_name: str | None = None,
    ) -> None:
        self.runner = runner
        self.interval_hours = (
            interval_hours
            if interval_hours is not None
            else float(os.getenv("INGESTION_INTERVAL_HOURS", "24"))
        )
        self.run_on_startup = (
            run_on_startup
            if run_on_startup is not None
            else os.getenv("INGESTION_RUN_ON_STARTUP", "false").lower() == "true"
        )
        self.library_name = library_name or os.getenv("INGESTION_LIBRARY_NAME") or None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._next_run_at: datetime | None = None

    @property
    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def next_scheduled_run_at(self) -> str | None:
        return self._next_run_at.isoformat() if self._next_run_at else None

    def start(self) -> None:
        if self.is_alive:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="daily-sharepoint-ingestion",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Daily SharePoint ingestion scheduler started (interval=%.2fh, run_on_startup=%s).",
            self.interval_hours,
            self.run_on_startup,
        )

    def stop(self, timeout: float = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._next_run_at = None
        logger.info("Daily SharePoint ingestion scheduler stopped.")

    def _execute_safe(self) -> None:
        try:
            logger.info("Scheduled daily SharePoint ingestion starting...")
            result = self.runner.run_once(
                library_name=self.library_name,
                user=UserContext.admin_user(),
            )
            logger.info("Scheduled ingestion finished with status='%s': %s", result["status"], result["message"])
        except Exception as exc:
            # Never let a single failed run kill the daily scheduler loop
            logger.exception("Scheduled daily SharePoint ingestion encountered an error: %s", exc)

    def _loop(self) -> None:
        interval_seconds = max(self.interval_hours * 3600.0, 1.0)
        if self.run_on_startup and not self._stop_event.is_set():
            self._execute_safe()

        while not self._stop_event.is_set():
            self._next_run_at = datetime.now(timezone.utc) + timedelta(seconds=interval_seconds)
            if self._stop_event.wait(timeout=interval_seconds):
                break
            self._execute_safe()
