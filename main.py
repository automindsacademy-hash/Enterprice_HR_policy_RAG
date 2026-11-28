from __future__ import annotations

import argparse
import os
import subprocess
import sys

import uvicorn

from bootstrap import start_all
from rag.cli.ingest_cli import run_cli as run_ingest_cli
from rag.env import load_environment

load_environment()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Unified entrypoint for the SharePoint RAG platform.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # 1. serve (default): run RAG API + Ingestion API (with daily scheduler) + Streamlit UI
    serve_p = subparsers.add_parser(
        "serve",
        help="Start RAG FastAPI, SharePoint Ingestion FastAPI (daily scheduler), and Streamlit UI in parallel.",
    )
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--rag-port", type=int, default=None)
    serve_p.add_argument("--ingestion-port", type=int, default=None)
    serve_p.add_argument("--ui-port", type=int, default=None)
    serve_p.add_argument("--no-rag-api", action="store_true")
    serve_p.add_argument("--no-ingestion-api", action="store_true")
    serve_p.add_argument("--no-ui", action="store_true")

    # 2. ingest: one-off SharePoint ingestion CLI
    ingest_p = subparsers.add_parser(
        "ingest",
        help="Run the SharePoint ingestion pipeline once via CLI.",
    )
    ingest_p.add_argument("--library", default=None, help="Optional SharePoint library name.")
    ingest_p.add_argument(
        "--role",
        default="admin",
        choices=["admin", "hr", "engineering", "finance", "employee", "guest"],
    )
    ingest_p.add_argument("--json", action="store_true", help="Output summary as JSON.")

    # 3. ingest-schedule: standalone daily ingestion scheduler daemon
    sched_p = subparsers.add_parser(
        "ingest-schedule",
        help="Run the SharePoint ingestion daily scheduler daemon via CLI.",
    )
    sched_p.add_argument("--library", default=None, help="Optional SharePoint library name.")
    sched_p.add_argument("--interval-hours", type=float, default=24.0)
    sched_p.add_argument("--run-on-startup", action="store_true")

    # 4. rag-api: standalone RAG Query FastAPI
    rag_p = subparsers.add_parser("rag-api", help="Run only the RAG Query FastAPI server.")
    rag_p.add_argument("--host", default="127.0.0.1")
    rag_p.add_argument("--port", type=int, default=int(os.getenv("RAG_API_PORT", "8001")))

    # 5. ingest-api: standalone SharePoint Ingestion FastAPI (+ daily scheduler)
    ing_api_p = subparsers.add_parser(
        "ingest-api",
        help="Run only the SharePoint Ingestion FastAPI server (with daily scheduler).",
    )
    ing_api_p.add_argument("--host", default="127.0.0.1")
    ing_api_p.add_argument("--port", type=int, default=int(os.getenv("INGESTION_API_PORT", "8002")))

    # 6. ui: standalone Streamlit UI
    ui_p = subparsers.add_parser("ui", help="Run only the Streamlit UI.")
    ui_p.add_argument("--port", type=int, default=int(os.getenv("STREAMLIT_PORT", "8501")))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    command = args.command or "serve"

    if command == "serve":
        return start_all(
            host=getattr(args, "host", "127.0.0.1"),
            rag_port=getattr(args, "rag_port", None),
            ingestion_port=getattr(args, "ingestion_port", None),
            streamlit_port=getattr(args, "ui_port", None),
            enable_rag_api=not getattr(args, "no_rag_api", False),
            enable_ingestion_api=not getattr(args, "no_ingestion_api", False),
            enable_ui=not getattr(args, "no_ui", False),
        )

    if command == "ingest":
        cli_args: list[str] = ["--role", args.role]
        if args.library:
            cli_args.extend(["--library", args.library])
        if args.json:
            cli_args.append("--json")
        return run_ingest_cli(cli_args)

    if command == "ingest-schedule":
        cli_args = ["--schedule", "--interval-hours", str(args.interval_hours)]
        if args.library:
            cli_args.extend(["--library", args.library])
        if args.run_on_startup:
            cli_args.append("--run-on-startup")
        return run_ingest_cli(cli_args)

    if command == "rag-api":
        uvicorn.run("rag.api.rag_api:app", host=args.host, port=args.port)
        return 0

    if command == "ingest-api":
        uvicorn.run("rag.api.ingestion_api:app", host=args.host, port=args.port)
        return 0

    if command == "ui":
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(args.port),
            "--server.headless",
            "true",
        ]
        return subprocess.call(cmd)

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
