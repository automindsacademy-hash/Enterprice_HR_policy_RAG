from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time

from guardrail.models import GuardrailViolationError, UserContext
from rag.application.ingestion.runner import DailyIngestionScheduler, SharePointIngestionRunner
from rag.container import Container
from rag.env import load_environment

load_environment()
logger = logging.getLogger(__name__)


def _user_for_role(role: str) -> UserContext:
    role_lower = role.lower().strip()
    if role_lower == "admin":
        return UserContext.admin_user()
    clearance_map = {
        "hr": ("confidential", "hr"),
        "engineering": ("confidential", "engineering"),
        "finance": ("confidential", "finance"),
        "employee": ("internal", "general"),
        "guest": ("public", "general"),
    }
    clearance, dept = clearance_map.get(role_lower, ("internal", "general"))
    return UserContext(
        user_id=f"cli-{role_lower}",
        username=f"{role_lower}.cli",
        email=f"{role_lower}@company.com",
        role=role_lower,
        department=dept,
        clearance_level=clearance,
        groups=["all-employees"],
        is_authenticated=True,
        mfa_verified=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-ingest",
        description="Run the 3-stage SharePoint ingestion pipeline from the CLI.",
    )
    parser.add_argument(
        "--library",
        default=None,
        help="Optional SharePoint document library name to ingest.",
    )
    parser.add_argument(
        "--role",
        default="admin",
        choices=["admin", "hr", "engineering", "finance", "employee", "guest"],
        help="User role used for guardrail authorization (default: admin).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the ingestion summary as JSON.",
    )
    parser.add_argument(
        "--schedule",
        action="store_true",
        help="Run continuously as a daily background scheduler instead of a one-off run.",
    )
    parser.add_argument(
        "--interval-hours",
        type=float,
        default=24.0,
        help="Interval in hours between scheduled runs when --schedule is set (default: 24).",
    )
    parser.add_argument(
        "--run-on-startup",
        action="store_true",
        help="When --schedule is set, trigger an immediate run before waiting for the next interval.",
    )
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    Container.get_observability_manager(start_prometheus_server=False)
    runner = SharePointIngestionRunner()

    if args.schedule:
        scheduler = DailyIngestionScheduler(
            runner=runner,
            interval_hours=args.interval_hours,
            run_on_startup=args.run_on_startup,
            library_name=args.library,
        )
        stop_requested = False

        def _handle_sig(_signum: int, _frame: object) -> None:
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGINT, _handle_sig)
        signal.signal(signal.SIGTERM, _handle_sig)

        scheduler.start()
        logger.info(
            "CLI SharePoint ingestion scheduler running (interval=%.2fh). Press Ctrl+C to stop.",
            args.interval_hours,
        )
        try:
            while not stop_requested:
                time.sleep(1.0)
        finally:
            scheduler.stop()
        return 0

    user = _user_for_role(args.role)
    try:
        result = runner.run_once(library_name=args.library, user=user)
    except GuardrailViolationError as exc:
        if args.json:
            print(json.dumps({"status": "blocked", "message": str(exc)}, indent=2))
        else:
            logger.error("Ingestion blocked by guardrail: %s", exc)
        return 1

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        logger.info("%s", result["message"])
        for f in result.get("files", []):
            logger.info(
                "  - %s | Raw Bytes: %d | Cleaned Chars: %d | Chunks: %d",
                f["file_name"],
                f["size_bytes"],
                f["cleaned_chars"],
                f["chunks_count"],
            )

    return 0 if result["status"] in {"completed", "already_running"} else 1


def main() -> None:
    sys.exit(run_cli())


if __name__ == "__main__":
    main()
