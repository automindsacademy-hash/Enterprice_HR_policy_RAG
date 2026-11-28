"""
Golden Dataset Loader:
Reads the Excel file inside `src/evaluation/` containing the 3 columns:
  1. question
  2. ground_truth
  3. source document
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pandas as pd


@dataclass(slots=True)
class GoldenSample:
    """Single row from the Golden Evaluation Excel file."""

    question: str
    ground_truth: str
    source_document: str


class GoldenDatasetLoader:
    """Loads the 3-column Golden Dataset Excel sheet (with fallback sample rows if sheet is empty)."""

    DEFAULT_EXCEL_PATH = Path(__file__).parent / "New Microsoft Excel Worksheet.xlsx"

    @classmethod
    def load(cls, excel_path: Path | str | None = None) -> list[GoldenSample]:
        target_path = Path(excel_path) if excel_path else cls.DEFAULT_EXCEL_PATH

        samples: list[GoldenSample] = []
        if target_path.exists():
            df = pd.read_excel(target_path)
            # Normalize column names (strip spaces & lowercase)
            col_map = {str(c).strip().lower(): c for c in df.columns}

            q_col = col_map.get("question")
            gt_col = col_map.get("ground_truth") or col_map.get("ground truth")
            src_col = col_map.get("source document") or col_map.get("source_document")

            if q_col and gt_col and src_col:
                for _, row in df.dropna(subset=[q_col]).iterrows():
                    q_val = str(row.get(q_col, "")).strip()
                    gt_val = str(row.get(gt_col, "")).strip()
                    src_val = str(row.get(src_col, "")).strip()
                    if q_val:
                        samples.append(
                            GoldenSample(
                                question=q_val,
                                ground_truth=gt_val,
                                source_document=src_val,
                            )
                        )

        if not samples:
            print("no sample provided")

        return samples
