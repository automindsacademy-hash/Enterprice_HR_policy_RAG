"""
Phase 3: Generation & End-to-End Evaluation (`generation_evaluation.py`)
Evaluates the LLM's generated answer against both the retrieved context and the Excel `ground_truth`:
  1. RAGAS Generation Metrics:
     - Faithfulness (Hallucination check against retrieved context)
     - Response Relevancy (Does the answer address the question?)
     - Semantic Similarity (Embedding similarity vs Excel `ground_truth`)
     - Answer Correctness (Factual + semantic match vs Excel `ground_truth`)
  2. Arize Phoenix Generation Metrics:
     - HallucinationEvaluator (`factual` vs `hallucinated`)
     - QAEvaluator (`correct` vs `incorrect` against `ground_truth`)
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


class GenerationEvaluator:
    """Evaluates LLM generation quality using RAGAS and Arize Phoenix."""

    def evaluate(self, eval_records: list[dict[str, Any]]) -> pd.DataFrame:
        result_df = pd.DataFrame(
            [
                {
                    "question": r["user_input"],
                    "generated_answer": r["response"],
                    "ground_truth": r["reference"],
                }
                for r in eval_records
            ]
        )
        if not eval_records:
            return result_df

        # 1. RAGAS Generation & End-to-End Metrics
        try:
            from evaluation import ensure_ragas_compat

            ensure_ragas_compat()
            from ragas import EvaluationDataset, SingleTurnSample, evaluate
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from ragas.llms import LangchainLLMWrapper
            from ragas.metrics import (
                AnswerCorrectness,
                Faithfulness,
                ResponseRelevancy,
                SemanticSimilarity,
            )

            lc_llm = Container.get_langchain_llm()
            lc_embeddings = Container.get_langchain_embeddings()

            if lc_llm is not None:
                evaluator_llm = LangchainLLMWrapper(lc_llm)
                evaluator_embeddings = LangchainEmbeddingsWrapper(lc_embeddings)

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
                        Faithfulness(llm=evaluator_llm),
                        ResponseRelevancy(
                            llm=evaluator_llm, embeddings=evaluator_embeddings
                        ),
                        SemanticSimilarity(embeddings=evaluator_embeddings),
                        AnswerCorrectness(
                            llm=evaluator_llm, embeddings=evaluator_embeddings
                        ),
                    ],
                ).to_pandas()

                for col in [
                    "faithfulness",
                    "answer_relevancy",
                    "semantic_similarity",
                    "answer_correctness",
                ]:
                    if col in ragas_res.columns:
                        result_df[col] = ragas_res[col].values
        except Exception as exc:
            print(f"[GenerationEval] RAGAS generation step warning: {exc}")

        # 2. Arize Phoenix Hallucination & QA Correctness Evaluators
        try:
            from phoenix.evals import (
                HallucinationEvaluator,
                OpenAIModel,
                QAEvaluator,
                run_evals,
            )

            if os.getenv("OPENAI_API_KEY"):
                arize_model = OpenAIModel(
                    model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
                    api_key=os.getenv("OPENAI_API_KEY"),
                )

                # Hallucination check compares Output against Retrieved Context
                hallucination_input_df = pd.DataFrame(
                    [
                        {
                            "input": r["user_input"],
                            "output": r["response"],
                            "reference": "\n\n".join(r["retrieved_contexts"]),
                        }
                        for r in eval_records
                    ]
                )
                # QA check compares Output against Excel Ground Truth
                qa_input_df = pd.DataFrame(
                    [
                        {
                            "input": r["user_input"],
                            "output": r["response"],
                            "reference": r["reference"],
                        }
                        for r in eval_records
                    ]
                )

                (hallucination_df,) = run_evals(
                    dataframe=hallucination_input_df,
                    evaluators=[HallucinationEvaluator(arize_model)],
                    provide_explanation=True,
                )
                (qa_df,) = run_evals(
                    dataframe=qa_input_df,
                    evaluators=[QAEvaluator(arize_model)],
                    provide_explanation=True,
                )

                result_df["arize_hallucination_label"] = hallucination_df["label"].values
                result_df["arize_hallucination_score"] = hallucination_df["score"].values
                result_df["arize_qa_label"] = qa_df["label"].values
                result_df["arize_qa_score"] = qa_df["score"].values
        except Exception as exc:
            print(f"[GenerationEval] Arize generation step warning: {exc}")

        return result_df


if __name__ == "__main__":
    from evaluation.dataset_loader import GoldenDatasetLoader
    from evaluation.evaluation import collect_rag_outputs

    print("\n=== RUNNING STEP 3: GENERATION EVALUATION ONLY ===")
    samples = GoldenDatasetLoader.load()
    records = collect_rag_outputs(samples, top_k=4)
    df = GenerationEvaluator().evaluate(records)
    print(df.to_string(index=False))
