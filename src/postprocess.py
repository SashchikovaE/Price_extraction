from __future__ import annotations

import re
from typing import Iterable, List, Optional


class PriceSpanPostProcessor:
    """Приводит извлечённый фрагмент к формату ТЗ и проверяет его наличие в репликах покупателя."""

    # Служебные слова с краёв и завершающий знак вопроса (без трогания регистра и внутренних символов)
    LEADING_STOPWORDS_RE = re.compile(
        r"^(?:за|до|максимум|от|по|где-то|около|примерно|ну|вообще)\s+",
        flags=re.IGNORECASE,
    )
    TRAILING_PUNCT_RE = re.compile(r"[?!…]+$")

    # Числовая часть внутри фрагмента для грубой оценки величины при выборе максимума
    NUMBER_TOKEN_RE = re.compile(r"(\d+(?:[.,]\d+)?)")

    def clean_span(self, raw_span: Optional[str]) -> str:
        if not raw_span:
            return "NONE"

        candidate = raw_span.strip()
        if not candidate or candidate.upper() == "NONE":
            return "NONE"

        # Убираем завершающий знак вопроса/восклицания и лишние краевые пробелы
        candidate = self.TRAILING_PUNCT_RE.sub("", candidate).strip()

        # Срезаем ведущие предлоги/слова вроде «за », «до », «максимум »
        while True:
            updated = self.LEADING_STOPWORDS_RE.sub("", candidate).strip()
            if updated == candidate or not updated:
                break
            candidate = updated

        candidate = candidate.strip()
        return candidate if candidate else "NONE"

    def ground_in_buyer_messages(self, candidate: str, buyer_texts: Iterable[str]) -> str:
        """Гарантирует точное вхождение возвращённого фрагмента в реплику покупателя."""
        cleaned = self.clean_span(candidate)
        if cleaned == "NONE":
            return "NONE"

        for text in buyer_texts:
            if cleaned in text:
                return cleaned
            # Если после очистки отпал ведущий/замыкающий символ, попробуем найти точный кусок в тексте
            for match in re.finditer(re.escape(cleaned), text):
                return text[match.start() : match.end()]

        return "NONE"

    def estimate_numeric_value(self, span: str) -> float:
        """Приблизительная числовая оценка суммы для сравнения предложений покупателя."""
        if span == "NONE":
            return -1.0

        lower = span.lower()
        nums: List[float] = []
        for token in self.NUMBER_TOKEN_RE.findall(lower):
            try:
                nums.append(float(token.replace(",", ".")))
            except ValueError:
                continue

        if not nums:
            # Словесные числительные / разговорные обозначения
            if any(word in lower for word in ("лям", "лимон", "млн")):
                return 1_000_000.0
            if "сотен" in lower or "сотня" in lower:
                return 600.0
            return 0.0

        base = max(nums)  # Для диапазона берём верхнюю границу
        multiplier = 1.0
        if any(word in lower for word in ("лям", "лимон", "млн", "миллион")):
            multiplier = 1_000_000.0
        elif re.search(r"(?<![а-яёa-z])(к|k|тыс|тысяч|тысячи|тысяча)(?![а-яёa-z])", lower):
            multiplier = 1_000.0

        return base * multiplier

    def select_highest_price(self, candidates: Iterable[str], buyer_texts: Iterable[str]) -> str:
        """Выбирает максимальную цену среди допустимых предложений покупателя."""
        buyer_list = list(buyer_texts)
        valid_spans: List[str] = []

        for raw in candidates:
            grounded = self.ground_in_buyer_messages(raw, buyer_list)
            if grounded != "NONE":
                valid_spans.append(grounded)

        if not valid_spans:
            return "NONE"

        return max(valid_spans, key=self.estimate_numeric_value)