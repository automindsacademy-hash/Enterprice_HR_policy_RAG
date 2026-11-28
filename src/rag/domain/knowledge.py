from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


@dataclass(slots=True)
class RawDataObject:
    """Stage 1 Domain Model: Holds the untouched raw file binary & source metadata
    to be stored first in the PostgreSQL raw_documents table.
    """

    id: str = field(default_factory=lambda: str(uuid4()))
    source_id: str = ""  # e.g., SharePoint DriveItem ID
    source_type: str = "sharepoint"
    file_name: str = ""
    extension: str = ""
    mime_type: str = ""
    web_url: str = ""
    site_id: str = ""
    drive_id: str = ""
    size_bytes: int = 0
    raw_bytes: bytes = field(default=b"", repr=False)
    metadata: dict[str, Any] = field(default_factory=dict)
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class KnowledgeChunk:
    """Stage 3 Domain Model: A single chunk produced by LangChain text splitters,
    ready for LangChain vector embedding & retrieval.
    """

    chunk_id: str = field(default_factory=lambda: str(uuid4()))
    knowledge_id: str = ""
    chunk_index: int = 0
    content: str = ""
    embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class KnowledgeObject:
    """Stage 2 Domain Model: Holds parsed & cleaned text extracted from a RawDataObject,
    along with its LangChain-generated KnowledgeChunks.
    """

    id: str = field(default_factory=lambda: str(uuid4()))
    raw_data_id: str = ""        # Foreign key to RawDataObject.id
    source_id: str = ""          # SharePoint DriveItem ID
    source_type: str = "sharepoint"
    file_name: str = ""
    extension: str = ""
    mime_type: str = ""
    web_url: str = ""
    site_id: str = ""
    drive_id: str = ""
    size_bytes: int | None = None
    raw_text: str = ""
    cleaned_text: str = ""
    chunks: list[KnowledgeChunk] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
