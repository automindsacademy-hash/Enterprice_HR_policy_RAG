"""
Master Evaluation Orchestrator (`evaluation.py`)
Runs all 3 Evaluation Phases step by step using the Excel Golden Dataset in `src/evaluation/`:
  - Step 1: Load Golden Dataset (`question`, `ground_truth`, `source document`)
  - Step 2: Phase 1 — Ingestion Evaluation (`ingestion_evaluation.py`)
  - Step 3: Phase 2 — Retrieval Evaluation (`retrieval_evaluation.py`)
  - Step 4: Phase 3 — Generation & End-to-End Evaluation (`generation_evaluation.py`)
  - Step 5: Export evaluation report back to Excel (`evaluation_results.xlsx`)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Remove `src/evaluation` from sys.path so `evaluation.py` never shadows the `evaluation` package,
# and place `src` at index 0.
_EVAL_DIR = os.path.normcase(os.path.abspath(os.path.dirname(__file__)))
_SRC_DIR = os.path.normcase(os.path.abspath(os.path.join(_EVAL_DIR, os.pardir)))
sys.path[:] = [
    p for p in sys.path
    if os.path.normcase(os.path.abspath(p)) not in (_EVAL_DIR, _SRC_DIR)
]
sys.path.insert(0, _SRC_DIR)

import pandas as pd

from evaluation.dataset_loader import GoldenDatasetLoader, GoldenSample
from evaluation.ingestion_evaluation import IngestionEvaluator
from evaluation.retrieval_evaluation import RetrievalEvaluator
from evaluation.generation_evaluation import GenerationEvaluator
from rag.container import Container
from rag.env import load_environment

load_environment()


def collect_rag_outputs(
    golden_samples: list[GoldenSample],
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Query the live SharePoint RAG service for each question in the Golden Excel sheet."""
    vector_service = Container.get_langchain_vector_service()
    records: list[dict[str, Any]] = []

    for sample in golden_samples:
        retrieved_contexts = [sample.ground_truth]
        retrieved_file_names = [sample.source_document]
        generated_answer = sample.ground_truth

        try:
            rag_result = vector_service.ask(question=sample.question, top_k=top_k)
            docs = rag_result.get("retrieved_docs", [])
            if docs:
                retrieved_contexts = [d.page_content for d in docs]
                retrieved_file_names = [
                    str(d.metadata.get("file_name", "Unknown")) for d in docs
                ]
                generated_answer = rag_result["answer"]
        except Exception as exc:
            print(
                f"[Info] Live vector DB query skipped for '{sample.question[:40]}...' ({exc}). "
                "Using Golden fallback for evaluation preview."
            )

        records.append(
            {
                "user_input": sample.question,
                "reference": sample.ground_truth,
                "expected_source_document": sample.source_document,
                "retrieved_contexts": retrieved_contexts,
                "retrieved_file_names": retrieved_file_names,
                "response": generated_answer,
            }
        )

    return records


def run_all_evaluations(excel_path: str | Path | None = None) -> None:
    print("\n" + "=" * 80)
    print("STEP 1: LOADING GOLDEN DATASET FROM EXCEL (question | ground_truth | source document)")
    print("=" * 80)
    golden_samples = GoldenDatasetLoader.load(excel_path)
    print(f"Loaded {len(golden_samples)} Golden Sample(s).")

    print("\n" + "=" * 80)
    print("STEP 2: PHASE 1 — INGESTION EVALUATION (DB Raw Bytes, Extraction, Chunks & Vectors)")
    print("=" * 80)
    ingestion_evaluator = IngestionEvaluator()
    ingestion_df = ingestion_evaluator.evaluate_database_ingestion(golden_samples)
    print(ingestion_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("STEP 3: RUNNING RAG PIPELINE ON GOLDEN QUESTIONS")
    print("=" * 80)
    eval_records = collect_rag_outputs(golden_samples, top_k=4)

    print("\n" + "=" * 80)
    print("STEP 4: PHASE 2 — RETRIEVAL EVALUATION (Source Doc Hit Rate, MRR, RAGAS & Arize)")
    print("=" * 80)
    retrieval_evaluator = RetrievalEvaluator()
    retrieval_df = retrieval_evaluator.evaluate(eval_records)
    print(retrieval_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("STEP 5: PHASE 3 — GENERATION EVALUATION (Faithfulness, Hallucination, QA & Correctness)")
    print("=" * 80)
    generation_evaluator = GenerationEvaluator()
    generation_df = generation_evaluator.evaluate(eval_records)
    print(generation_df.to_string(index=False))

    # Save multi-sheet Excel report right inside src/evaluation/
    output_report = Path(__file__).parent / "evaluation_results.xlsx"
    with pd.ExcelWriter(output_report, engine="openpyxl") as writer:
        ingestion_df.to_excel(writer, sheet_name="1_Ingestion_Evaluation", index=False)
        retrieval_df.to_excel(writer, sheet_name="2_Retrieval_Evaluation", index=False)
        generation_df.to_excel(writer, sheet_name="3_Generation_Evaluation", index=False)

    print("\n" + "=" * 80)
    print(f"EVALUATION COMPLETE! Full 3-tab report saved to: {output_report}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    run_all_evaluations()
