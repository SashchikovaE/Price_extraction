from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from .preprocess import DialogueDatasetLoader, DialogueRecord
from .extractor import BasePriceExtractor


@dataclass(frozen=True)
class ErrorCase:
    """Один случай расхождения предсказания и эталона на валидации."""

    chat_id: str
    vertical: str
    error_type: str  # false_positive | false_negative | wrong_span | none_mismatch
    target: str
    prediction: str
    buyer_texts: List[str]


class ErrorAnalyzer:
    """Собирает и выводит примеры ошибок экстрактора по вертикалям."""

    def __init__(self, loader: DialogueDatasetLoader | None = None) -> None:
        self.loader = loader or DialogueDatasetLoader(encoding="utf-8")

    @staticmethod
    def _classify_error(gold: str, pred: str) -> Optional[str]:
        has_gold = gold != "NONE"
        has_pred = pred != "NONE"

        if not has_gold and not has_pred:
            return None
        if not has_gold and has_pred:
            return "false_positive"  # Эталон NONE, но вернули цену
        if has_gold and not has_pred:
            return "false_negative"  # Цена есть, но вернули NONE
        if gold != pred:
            return "wrong_span"      # Цена есть с обеих сторон, но текст не совпал
        return None

    def collect_errors(
        self,
        records: List[DialogueRecord],
        predictions: List[str],
        vertical: Optional[str] = None,
    ) -> List[ErrorCase]:
        cases: List[ErrorCase] = []
        for rec, raw_pred in zip(records, predictions):
            if vertical and rec.vertical != vertical:
                continue

            gold = rec.target.strip() if (rec.target and rec.target.strip()) else "NONE"
            pred = raw_pred.strip() if (raw_pred and raw_pred.strip()) else "NONE"

            err_type = self._classify_error(gold, pred)
            if err_type is not None:
                cases.append(
                    ErrorCase(
                        chat_id=rec.chat_id,
                        vertical=rec.vertical,
                        error_type=err_type,
                        target=gold,
                        prediction=pred,
                        buyer_texts=rec.buyer_texts,
                    )
                )
        return cases

    def summarize_and_print(
        self,
        extractor: BasePriceExtractor,
        val_path: str | Path = Path("data") / "val.csv",
        vertical: Optional[str] = None,
        limit_per_vertical: int = 10,
    ) -> Dict[str, List[ErrorCase]]:
        val_records = self.loader.load(val_path, has_target=True)
        preds = extractor.predict(val_records)
        errors = self.collect_errors(val_records, preds, vertical=vertical)

        grouped: Dict[str, List[ErrorCase]] = {}
        for case in errors:
            grouped.setdefault(case.vertical, []).append(case)

        for vert, items in grouped.items():
            by_type: Dict[str, int] = {}
            for item in items:
                by_type[item.error_type] = by_type.get(item.error_type, 0) + 1

            print(f"\n=== {vert} | всего ошибок: {len(items)} | по типам: {by_type} ===")
            for case in items[:limit_per_vertical]:
                buyer_preview = " | ".join(case.buyer_texts[:3])
                if len(buyer_preview) > 180:
                    buyer_preview = buyer_preview[:177] + "..."
                print(
                    f"  [{case.error_type}] chat_id={case.chat_id} | "
                    f"gold={case.target!r} | pred={case.prediction!r} | "
                    f"buyer: {buyer_preview}"
                )

        return grouped