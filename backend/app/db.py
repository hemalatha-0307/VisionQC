"""SQLite storage via SQLModel."""
from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

from sqlmodel import Session, SQLModel, create_engine

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "visionqc.db"
DB_PATH = Path(os.environ.get("VISIONQC_DB_PATH", _DEFAULT_DB_PATH))
_engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})


def init_db() -> None:
    import app.models_db  # noqa: F401  (register table models before create_all)

    SQLModel.metadata.create_all(_engine)


def get_session() -> Generator[Session, None, None]:
    with Session(_engine) as session:
        yield session
