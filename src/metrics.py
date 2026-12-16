from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple


@dataclass(frozen=True)
class VerticalF1Score:
    """Статистика точного совпадения цены по одной вертикали."""

    vertical: str
    predicted_count: int  # P
    target_count: int     # T
    correct_count: int    # C
    f1: float


@dataclass(frozen=True)
class EvaluationReport:
    """Итоговый отчёт по макро-F1 и детализация по вертикалям."""

    macro_f1: float
    by_vertical: Dict[str, VerticalF1Score]


class CompetitionMetricEvaluator:
    """Вычисляет метрику по правилам проверки Stepik: макро-F1 по вертикалям."""

    DEFAULT_VERTICALS: Tuple[str, ...] = ("Goods", "Transport", "Realty", "Services")

    def __init__(self, verticals: Sequence[str] | None = None) -> None:
        self.verticals: Tuple[str, ...] = (
            tuple(verticals) if verticals is not None else self.DEFAULT_VERTICALS
        )

    @staticmethod
    def _normalize_target(value: str | None) -> str:
        if value is None:
            return "NONE"
        stripped = value.strip()
        return stripped if stripped else "NONE"

    def evaluate(
        self,
        verticals: Iterable[str],
        targets: Iterable[str | None],
        predictions: Iterable[str | None],
    ) -> EvaluationReport:
        counters: Dict[str, List[int]] = {v: [0, 0, 0] for v in self.verticals}

        for vert, gold_raw, pred_raw in zip(verticals, targets, predictions):
            if vert not in counters:
                counters[vert] = [0, 0, 0]

            gold = self._normalize_target(gold_raw)
            pred = self._normalize_target(pred_raw)

            has_gold = gold != "NONE"
            has_pred = pred != "NONE"

            if has_pred:
                counters[vert][0] += 1  # P
            if has_gold:
                counters[vert][1] += 1  # T
            if has_gold and has_pred and pred == gold:
                counters[vert][2] += 1  # C

        by_vertical: Dict[str, VerticalF1Score] = {}
        f1_values: List[float] = []

        for vert, (p_cnt, t_cnt, c_cnt) in counters.items():
            denom = p_cnt + t_cnt
            f1 = (2.0 * c_cnt / denom) if denom > 0 else 0.0
            by_vertical[vert] = VerticalF1Score(
                vertical=vert,
                predicted_count=p_cnt,
                target_count=t_cnt,
                correct_count=c_cnt,
                f1=f1,
            )
            f1_values.append(f1)

        macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0
        return EvaluationReport(macro_f1=macro_f1, by_vertical=by_vertical)