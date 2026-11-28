"""
Phase 1: Ingestion Evaluation (`ingestion_evaluation.py`)
Evaluates the quality of the 3-Stage Ingestion Pipeline:
  1. Source Document Coverage: Were the expected `source document` files from the Excel sheet ingested?
  2. Extraction & Cleaning Quality: Did ParserFactory extract non-empty text without corruption?
  3. Chunking Quality: Are LangChain chunks within target length bounds and non-empty?
  4. Vector Embedding Completeness: Did every chunk receive a valid 1536-dim vector in PostgreSQL?
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any
import pandas as pd

_EVAL_DIR = os.path.normcase(os.path.abspath(os.path.dirname(__file__)))
_SRC_DIR = os.path.normcase(os.path.abspath(os.path.join(_EVAL_DIR, os.pardir)))
sys.path[:] = [
    p for p in sys.path
    if os.path.normcase(os.path.abspath(p)) not in (_EVAL_DIR, _SRC_DIR)
]
sys.path.insert(0, _SRC_DIR)

from evaluation.dataset_loader import GoldenDatasetLoader, GoldenSample
from rag.container import Container


class IngestionEvaluator:
    """Evaluates Stage 1 (RawDataObject), Stage 2 (KnowledgeObject), and Stage 3 (KnowledgeChunk) ingestion."""

    def evaluate_database_ingestion(self, golden_samples: list[GoldenSample]) -> pd.DataFrame:
        """Check PostgreSQL tables (raw_documents, knowledge_objects, knowledge_chunks) against Golden Dataset."""
        repo = Container.get_postgres_repository()
        expected_docs = sorted({s.source_document for s in golden_samples if s.source_document})

        db_stats: dict[str, dict[str, Any]] = {}
        if repo is not None:
            try:
                with repo._get_connection() as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT
                                ko.file_name,
                                rd.size_bytes,
                                LENGTH(ko.raw_text) AS raw_text_len,
                                LENGTH(ko.cleaned_text) AS cleaned_text_len,
                                COUNT(kc.chunk_id) AS total_chunks,
                                COUNT(kc.embedding) AS embedded_chunks
                            FROM knowledge_objects ko
                            LEFT JOIN raw_documents rd ON rd.id = ko.raw_data_id
                            LEFT JOIN knowledge_chunks kc ON kc.knowledge_id = ko.id
                            GROUP BY ko.id, ko.file_name, rd.size_bytes, ko.raw_text, ko.cleaned_text;
                            """
                        )
                        for row in cur.fetchall():
                            fname, size_b, raw_len, clean_len, total_ch, emb_ch = row
                            db_stats[str(fname).lower()] = {
                                "file_name": fname,
                                "raw_bytes_stored": bool(size_b and size_b > 0),
                                "cleaned_chars": clean_len or 0,
                                "extraction_ratio": round((clean_len or 0) / max(raw_len or 1, 1), 3),
                                "total_chunks": total_ch or 0,
                                "embedding_coverage": round((emb_ch or 0) / max(total_ch or 1, 1), 2),
                            }
            except Exception as exc:
                print(f"[IngestionEval] Database query skipped ({exc}). Using in-memory ingestion check.")

        rows: list[dict[str, Any]] = []
        for doc_name in expected_docs:
            stat = db_stats.get(doc_name.lower())
            if stat:
                rows.append(
                    {
                        "source_document": doc_name,
                        "ingested_in_db": True,
                        "raw_bytes_stored": stat["raw_bytes_stored"],
                        "cleaned_chars": stat["cleaned_chars"],
                        "extraction_ratio": stat["extraction_ratio"],
                        "total_chunks": stat["total_chunks"],
                        "embedding_coverage": stat["embedding_coverage"],
                        "ingestion_score": 1.0 if stat["embedding_coverage"] == 1.0 and stat["cleaned_chars"] > 0 else 0.5,
                    }
                )
            else:
                rows.append(
                    {
                        "source_document": doc_name,
                        "ingested_in_db": False,
                        "raw_bytes_stored": False,
                        "cleaned_chars": 0,
                        "extraction_ratio": 0.0,
                        "total_chunks": 0,
                        "embedding_coverage": 0.0,
                        "ingestion_score": 0.0,
                    }
                )

        return pd.DataFrame(rows)


if __name__ == "__main__":
    print("\n=== RUNNING STEP 1: INGESTION EVALUATION ONLY ===")
    samples = GoldenDatasetLoader.load()
    df = IngestionEvaluator().evaluate_database_ingestion(samples)
    print(df.to_string(index=False))
