from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Dict, List, Sequence

from .preprocess import DialogueRecord
from .postprocess import PriceSpanPostProcessor


class BasePriceExtractor(ABC):
    """Абстрактный интерфейс экстрактора цены из диалога."""

    def __init__(self, postprocessor: PriceSpanPostProcessor | None = None) -> None:
        self.postprocessor = postprocessor or PriceSpanPostProcessor()

    def fit(self, records: Sequence[DialogueRecord]) -> "BasePriceExtractor":
        """Обучение или настройка параметров экстрактора на размеченных данных."""
        return self

    @abstractmethod
    def predict_one(self, record: DialogueRecord) -> str:
        """Возвращает предсказанный фрагмент цены или NONE для одного диалога."""

    def predict(self, records: Sequence[DialogueRecord]) -> List[str]:
        return [self.predict_one(record) for record in records]


class BaselineSpanExtractor(BasePriceExtractor):
    """
    Базовый экстрактор-кандидат для проверки всего пайплайна с нуля.

    Ищет ценовые выражения только в репликах покупателя (side == False),
    игнорирует явные маркеры доставки/скидки/доплаты и выбирает максимум.
    """

    EXCLUDE_CONTEXT_RE = re.compile(
        r"(доставк\w*|сдэк|авито\s*доставк\w*|скидк\w*|доплат\w*|обмен\w*)",
        flags=re.IGNORECASE,
    )

    PRICE_PATTERN_RE = re.compile(
        r"(?<!\w)"
        r"(?:\d+(?:[.,]\d+)?(?:\s*(?:к|k|тыс\.?|тысяч\w*|млн|лям\w*|руб\.?|₽|р\.?))?"
        r"(?:\s*(?:-|–|—|до)\s*\d+(?:[.,]\d+)?(?:\s*(?:к|k|тыс\.?|тысяч\w*|млн|лям\w*|руб\.?|₽|р\.?))?)?)"
        r"(?!\w)",
        flags=re.IGNORECASE,
    )

    def __init__(
        self,
        postprocessor: PriceSpanPostProcessor | None = None,
        vertical_min_value: Dict[str, float] | None = None,
    ) -> None:
        super().__init__(postprocessor=postprocessor)
        self.vertical_min_value: Dict[str, float] = vertical_min_value or {}

    def fit(self, records: Sequence[DialogueRecord]) -> "BaselineSpanExtractor":
        """Настраивает по вертикалям мягкий порог отсечения явного шума по train/val."""
        values_by_vertical: Dict[str, List[float]] = {}
        for rec in records:
            if rec.target and rec.target.strip() and rec.target.strip() != "NONE":
                est = self.postprocessor.estimate_numeric_value(rec.target.strip())
                if est > 0:
                    values_by_vertical.setdefault(rec.vertical, []).append(est)

        for vert, vals in values_by_vertical.items():
            vals_sorted = sorted(vals)
            idx = max(0, int(0.01 * len(vals_sorted)) - 1)
            self.vertical_min_value[vert] = vals_sorted[idx] * 0.25
        return self

    def _extract_candidates_from_text(self, text: str) -> List[str]:
        candidates: List[str] = []
        for match in self.PRICE_PATTERN_RE.finditer(text):
            start, end = match.span()
            window_left = max(0, start - 25)
            window_right = min(len(text), end + 25)
            local_context = text[window_left:window_right]

            if self.EXCLUDE_CONTEXT_RE.search(local_context):
                continue

            span = text[start:end]
            tail_after = text[end : min(len(text), end + 12)].lower()
            has_unit = bool(
                re.search(r"(к|k|тыс|тысяч|млн|лям|руб|₽|\br\b)", span.lower() + " " + tail_after)
            )
            if not has_unit and re.search(r"\b(шт|штук\w*|год\w*|лет|мес\w*|дня|дней|м2|кв)\b", tail_after):
                continue

            candidates.append(span)
        return candidates

    def predict_one(self, record: DialogueRecord) -> str:
        buyer_texts = record.buyer_texts
        if not buyer_texts:
            return "NONE"

        all_candidates: List[str] = []
        for text in buyer_texts:
            all_candidates.extend(self._extract_candidates_from_text(text))

        selected = self.postprocessor.select_highest_price(all_candidates, buyer_texts)
        if selected == "NONE":
            return "NONE"

        min_allowed = self.vertical_min_value.get(record.vertical, 0.0)
        if min_allowed > 0 and self.postprocessor.estimate_numeric_value(selected) < min_allowed:
            return "NONE"

        return selected