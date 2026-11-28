"""
Phase 2: Retrieval Evaluation (`retrieval_evaluation.py`)
Evaluates how well the PGVector Retriever finds the right chunks and source document:
  1. Source Document Hit Rate (@K) & MRR (Mean Reciprocal Rank):
     - Compares the Excel `source document` column against the retrieved docs' `metadata['file_name']`!
  2. RAGAS Retrieval Metrics:
     - Context Precision (`LLMContextPrecisionWithReference`)
     - Context Recall (`LLMContextRecall`)
     - Context Entity Recall (`ContextEntityRecall`)
  3. Arize Phoenix Retrieval Metric:
     - Document Relevance (`RelevanceEvaluator`)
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

from rag.container import Container


class RetrievalEvaluator:
    """Evaluates retrieval quality using Source Document Hit Rate, RAGAS, and Arize Phoenix."""

    @staticmethod
    def compute_source_hit_and_mrr(
        expected_source_doc: str,
        retrieved_file_names: list[str],
    ) -> tuple[float, float]:
        """Compare Excel 'source document' column against retrieved chunk file names."""
        expected = expected_source_doc.strip().lower()
        if not expected:
            return 0.0, 0.0

        for rank, fname in enumerate(retrieved_file_names, start=1):
            if expected in str(fname).strip().lower():
                return 1.0, round(1.0 / rank, 4)
        return 0.0, 0.0

    def evaluate(self, eval_records: list[dict[str, Any]]) -> pd.DataFrame:
        """Run Source Document Hit/MRR + RAGAS Retrieval Metrics + Arize Relevance Evaluator."""
        # 1. Source Document Hit Rate & MRR (using the 3rd Excel column: 'source document')
        base_rows: list[dict[str, Any]] = []
        for r in eval_records:
            hit, mrr = self.compute_source_hit_and_mrr(
                r["expected_source_document"],
                r["retrieved_file_names"],
            )
            base_rows.append(
                {
                    "question": r["user_input"],
                    "expected_source_document": r["expected_source_document"],
                    "retrieved_sources": ", ".join(r["retrieved_file_names"]),
                    "source_doc_hit_rate": hit,
                    "source_doc_mrr": mrr,
                }
            )
        result_df = pd.DataFrame(base_rows)
        if not eval_records:
            return result_df

        # 2. RAGAS Retrieval Metrics (Context Precision, Context Recall, Context Entity Recall)
        try:
            from evaluation import ensure_ragas_compat

            ensure_ragas_compat()
            from ragas import EvaluationDataset, SingleTurnSample, evaluate
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import (
                ContextEntityRecall,
                LLMContextPrecisionWithReference,
                LLMContextRecall,
            )

            lc_llm = Container.get_langchain_llm()
            if lc_llm is not None:
                evaluator_llm = LangchainLLMWrapper(lc_llm)
                samples = [
                    SingleTurnSample(
                        user_input=r["user_input"],
                        retrieved_contexts=r["retrieved_contexts"],
                        response=r["response"],
                        reference=r["reference"],
                    )
                    for r in eval_records
                ]
                dataset = EvaluationDataset(samples=samples)
                ragas_res = evaluate(
                    dataset=dataset,
                    metrics=[
                        LLMContextPrecisionWithReference(llm=evaluator_llm),
                        LLMContextRecall(llm=evaluator_llm),
                        ContextEntityRecall(llm=evaluator_llm),
                    ],
                ).to_pandas()

                for col in [
                    "llm_context_precision_with_reference",
                    "context_recall",
                    "context_entity_recall",
                ]:
                    if col in ragas_res.columns:
                        result_df[col] = ragas_res[col].values
        except Exception as exc:
            print(f"[RetrievalEval] RAGAS retrieval step warning: {exc}")

        # 3. Arize Phoenix Retrieval Relevance Evaluator
        try:
            from phoenix.evals import OpenAIModel, RelevanceEvaluator, run_evals

            if os.getenv("OPENAI_API_KEY"):
                arize_model = OpenAIModel(
                    model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                    api_key=os.getenv("OPENAI_API_KEY"),
                )
                arize_df = pd.DataFrame(
                    [
                        {
                            "input": r["user_input"],
                            "reference": "\n\n".join(r["retrieved_contexts"]),
                        }
                        for r in eval_records
                    ]
                )
                (rel_df,) = run_evals(
                    dataframe=arize_df,
                    evaluators=[RelevanceEvaluator(arize_model)],
                    provide_explanation=True,
                )
                result_df["arize_retrieval_label"] = rel_df["label"].values
                result_df["arize_retrieval_score"] = rel_df["score"].values
        except Exception as exc:
            print(f"[RetrievalEval] Arize retrieval step warning: {exc}")

        return result_df


if __name__ == "__main__":
    from evaluation.dataset_loader import GoldenDatasetLoader
    from evaluation.evaluation import collect_rag_outputs

    print("\n=== RUNNING STEP 2: RETRIEVAL EVALUATION ONLY ===")
    samples = GoldenDatasetLoader.load()
    records = collect_rag_outputs(samples, top_k=4)
    df = RetrievalEvaluator().evaluate(records)
    print(df.to_string(index=False))
