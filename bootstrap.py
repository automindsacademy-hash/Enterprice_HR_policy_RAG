from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from rag.env import load_environment

load_environment()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("bootstrap")


def _terminate_processes(procs: list[tuple[str, subprocess.Popen[bytes]]]) -> None:
    for name, proc in procs:
        if proc.poll() is None:
            logger.info("Stopping %s (pid=%d)...", name, proc.pid)
            proc.terminate()
    deadline = time.time() + 5.0
    for name, proc in procs:
        if proc.poll() is None:
            remaining = max(0.1, deadline - time.time())
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                logger.warning("Force killing %s (pid=%d)...", name, proc.pid)
                proc.kill()


def start_all(
    *,
    host: str = "127.0.0.1",
    rag_port: int | None = None,
    ingestion_port: int | None = None,
    streamlit_port: int | None = None,
    enable_rag_api: bool = True,
    enable_ingestion_api: bool = True,
    enable_ui: bool = True,
) -> int:
    """Launch RAG FastAPI, SharePoint Ingestion FastAPI (with daily scheduler), and Streamlit UI in parallel."""
    root_dir = Path(__file__).resolve().parent
    resolved_rag_port = rag_port or int(os.getenv("RAG_API_PORT", "8001"))
    resolved_ing_port = ingestion_port or int(os.getenv("INGESTION_API_PORT", "8002"))
    resolved_ui_port = streamlit_port or int(os.getenv("STREAMLIT_PORT", "8501"))

    base_env = os.environ.copy()
    python_exe = sys.executable
    procs: list[tuple[str, subprocess.Popen[bytes]]] = []

    if enable_rag_api:
        rag_env = {**base_env, "START_PROMETHEUS_SERVER": "true"}
        rag_cmd = [
            python_exe,
            "-m",
            "uvicorn",
            "rag.api.rag_api:app",
            "--host",
            host,
            "--port",
            str(resolved_rag_port),
        ]
        logger.info("Starting RAG Query FastAPI on http://%s:%d ...", host, resolved_rag_port)
        procs.append(("rag-api", subprocess.Popen(rag_cmd, cwd=root_dir, env=rag_env)))

    if enable_ingestion_api:
        ing_env = {
            **base_env,
            "START_PROMETHEUS_SERVER": "false",
            "INGESTION_SCHEDULER_ENABLED": base_env.get("INGESTION_SCHEDULER_ENABLED", "true"),
        }
        ing_cmd = [
            python_exe,
            "-m",
            "uvicorn",
            "rag.api.ingestion_api:app",
            "--host",
            host,
            "--port",
            str(resolved_ing_port),
        ]
        logger.info(
            "Starting SharePoint Ingestion FastAPI (+ Daily Scheduler) on http://%s:%d ...",
            host,
            resolved_ing_port,
        )
        procs.append(("ingestion-api", subprocess.Popen(ing_cmd, cwd=root_dir, env=ing_env)))

    if enable_ui:
        ui_host = "127.0.0.1" if host == "0.0.0.0" else host
        ui_env = {
            **base_env,
            "START_PROMETHEUS_SERVER": "false",
            "RAG_API_URL": base_env.get("RAG_API_URL", f"http://{ui_host}:{resolved_rag_port}"),
            "INGESTION_API_URL": base_env.get("INGESTION_API_URL", f"http://{ui_host}:{resolved_ing_port}"),
        }
        ui_cmd = [
            python_exe,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(resolved_ui_port),
            "--server.headless",
            "true",
        ]
        logger.info("Starting Streamlit UI on http://localhost:%d ...", resolved_ui_port)
        procs.append(("streamlit-ui", subprocess.Popen(ui_cmd, cwd=root_dir, env=ui_env)))

    if not procs:
        logger.warning("No services selected to start.")
        return 0

    stop_requested = False

    def _handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    logger.info("All services launched. Press Ctrl+C to stop.")
    try:
        while not stop_requested:
            for name, proc in procs:
                ret = proc.poll()
                if ret is not None:
                    logger.error("Service '%s' exited unexpectedly with code %d.", name, ret)
                    return ret if ret != 0 else 1
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        _terminate_processes(procs)
        logger.info("All services stopped.")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bootstrap",
        description="Start RAG FastAPI, SharePoint Ingestion FastAPI (+ Daily Scheduler), and Streamlit UI.",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--rag-port", type=int, default=None)
    parser.add_argument("--ingestion-port", type=int, default=None)
    parser.add_argument("--ui-port", type=int, default=None)
    parser.add_argument("--no-rag-api", action="store_true")
    parser.add_argument("--no-ingestion-api", action="store_true")
    parser.add_argument("--no-ui", action="store_true")
    args = parser.parse_args()

    sys.exit(
        start_all(
            host=args.host,
            rag_port=args.rag_port,
            ingestion_port=args.ingestion_port,
            streamlit_port=args.ui_port,
            enable_rag_api=not args.no_rag_api,
            enable_ingestion_api=not args.no_ingestion_api,
            enable_ui=not args.no_ui,
        )
    )


if __name__ == "__main__":
    main()
