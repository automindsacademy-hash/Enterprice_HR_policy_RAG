from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def load_environment() -> None:
    """Load environment variables from `.env.<APP_ENV>` (defaulting to `.env.local`), falling back to `.env`."""
    env_name = os.getenv("APP_ENV", "local").strip().lower()
    project_root = Path(__file__).resolve().parents[2]
    env_file = project_root / f".env.{env_name}"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file)
    else:
        load_dotenv()
