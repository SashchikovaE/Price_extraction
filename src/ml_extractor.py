from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from catboost import CatBoostClassifier

from .extractor import BasePriceExtractor
from .postprocess import PriceSpanPostProcessor
from .preprocess import DialogueRecord


@dataclass(frozen=True)
class CandidateSpan:
    """Кандидат на спан цены покупателя внутри конкретного сообщения."""

    span: str
    msg_idx: int
    total_buyer_msgs: int
    char_start: int
    char_end: int
    left_context: str
    right_context: str
    numeric_value: float
    has_currency_or_scale: bool
    is_range_right_part: bool
    cand_idx_in_chat: int
    total_cands_in_chat: int


class PriceCandidateGenerator:
    """Генерирует осмысленные ценовые спаны из реплик покупателя и режет явный шум."""

    # Числа с пробелами/точками/запятыми как разделителями разрядов или дробей + возможный суффикс
    CANDIDATE_RE = re.compile(
        r"(?<![A-Za-zА-Яа-яЁё0-9_])"
        r"(?:"
        r"\d{1,3}(?:[ \u00a0.]\d{3})+(?:,\d+)?"
        r"|\d+(?:[.,]\d+)?"
        r")"
        r"(?:\s*(?:"
        r"млн\.?|мил\.?|мл\.?|лям\w*|лимон\w*"
        r"|тыс\.?(?:\s*р\.?|\s*руб\w*)?|тысяч\w*(?:\s+руб\w*)?"
        r"|т\.?\s*р\.?|т\b"
        r"|к\b|k\b"
        r"|руб\w*|₽|р\b"
        r"))?",
        flags=re.IGNORECASE,
    )

    DATE_AROUND_RE = re.compile(r"\d{1,2}[./]\d{1,2}(?:[./]\d{2,4})?")

    NON_PRICE_UNIT_AFTER_RE = re.compile(
        r"^\s*(?:"
        r"шт\w*|штук\w*|чел\w*|человек\w*|го\w*|лет|мес\w*|дн\w*|дня|дней|нед\w*|час\w*|мин\w*"
        r"|кг|г\b|гр\b|мг|л\b|мл|мм|см|м\b|км|м2|кв\w*|га|сот\w*"
        r"|тб|гб|мб|вт|квт|лс\b|л\.?\s*с\.?"
        r"|фото\w*|камер\w*|эт\w*|комн\w*|подъезд\w*|сери\w*|модел\w*"
        r")",
        flags=re.IGNORECASE,
    )

    NON_PRICE_WORD_BEFORE_RE = re.compile(
        r"(?:фото\s*№?|№|айфон|iphone|redmi|xiaomi|samsung|галакси|фиат|fiat|мазда|mazda|bmw|бмв| ауди|audi|ип\b|ст\.\s*)\s*$",
        flags=re.IGNORECASE,
    )

    SCALE_OR_CURRENCY_RE = re.compile(
        r"(млн|мил|мл|лям|лимон|тыс|тысяч|т\.?\s*р|руб|₽|\br\b|\bк\b|\bk\b)",
        flags=re.IGNORECASE,
    )

    NEGOTIATION_LEFT_RE = re.compile(
        r"(за|готов\w*|забер\w*|возьм\w*|куп\w*|предлож\w*|отда\w*|рассмотр\w*|подвин\w*|край|потолок|бюджет|лимит|налич\w*)",
        flags=re.IGNORECASE,
    )
    QUESTION_PRICE_LEFT_RE = re.compile(
        r"(сколько\s+сто\w*|какая\s+цен\w*|почем\w*|прайс|стоимост\w*|расценк\w*)",
        flags=re.IGNORECASE,
    )
    REJECT_PRICE_RE = re.compile(
        r"(не\s+готов\w*|дорого\w*|много\w*|не\s+потян\w*|не\s+осилю|скидк\w*|доставк\w*|сдэк|комисс\w*|депозит\w*)",
        flags=re.IGNORECASE,
    )

    def parse_numeric_value(self, span: str) -> float:
        """Аккуратно оценивает числовое значение спана с учётом тысяч/миллионов и разделителей."""
        s = span.strip().lower()
        mult = 1.0
        if re.search(r"(млн|мил|лям|лимон)", s):
            mult = 1_000_000.0
        elif re.search(r"(тыс|тысяч|т\.?\s*р|\bt\b|\bк\b|\bk\b)", s):
            mult = 1_000.0

        # Убираем текстовые суффиксы, оставляя числа и разделители
        num_part = re.sub(r"[а-яёa-z₽.\s]+$", "", s)
        num_part = num_part.replace("\u00a0", " ").strip()

        # Формат вида 5.800.000 или 1.200 (точки как разделители тысяч)
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", num_part):
            val = float(num_part.replace(".", ""))
        # Формат вида 2 000 000 или 97 000 (пробелы как разделители тысяч)
        elif re.fullmatch(r"\d{1,3}(?: \d{3})+(?:,\d+)?", num_part):
            val = float(num_part.replace(" ", "").replace(",", "."))
        else:
            cleaned = num_part.replace(" ", "").replace(",", ".")
            try:
                val = float(cleaned)
            except ValueError:
                val = 0.0

        # Если написано "1.2" или "5.8" с "млн" — умножаем на scale
        return val * mult

    def generate_for_record(self, record: DialogueRecord) -> List[CandidateSpan]:
        buyer_msgs = [(idx, msg.text) for idx, msg in enumerate(record.messages) if msg.is_buyer and msg.text.strip()]
        if not buyer_msgs:
            return []

        total_buyer_msgs = len(buyer_msgs)
        raw_items: List[Tuple[str, int, int, int, str, str, bool]] = []

        for b_pos, (_, text) in enumerate(buyer_msgs):
            for match in self.CANDIDATE_RE.finditer(text):
                start, end = match.span()
                span = text[start:end].strip()
                if not span:
                    continue

                left_ctx = text[max(0, start - 35) : start]
                right_ctx = text[end : min(len(text), end + 25)]

                # Пропускаем части дат вроде 08.08.26
                around_slice = text[max(0, start - 6) : min(len(text), end + 6)]
                if self.DATE_AROUND_RE.search(around_slice) and not self.SCALE_OR_CURRENCY_RE.search(span):
                    continue

                # Отсекаем явные единицы измерения / штуки / возраст / объём без валюты внутри спана
                has_scale = bool(self.SCALE_OR_CURRENCY_RE.search(span))
                if not has_scale and self.NON_PRICE_UNIT_AFTER_RE.match(right_ctx):
                    continue
                if not has_scale and self.NON_PRICE_WORD_BEFORE_RE.search(left_ctx):
                    continue

                # Проверяем, является ли кандидат правой частью диапазона вида "5,8-6" или "1.150-1.200"
                is_range_right = False
                if start >= 1 and text[start - 1] in ("-", "–", "—"):
                    left_before_dash = text[max(0, start - 15) : start - 1].strip()
                    if re.search(r"\d+(?:[.,]\d+)?$", left_before_dash):
                        is_range_right = True

                raw_items.append((span, b_pos, start, end, left_ctx, right_ctx, is_range_right))

        total_cands = len(raw_items)
        candidates: List[CandidateSpan] = []
        for idx, (span, b_pos, start, end, left_ctx, right_ctx, is_range_right) in enumerate(raw_items):
            candidates.append(
                CandidateSpan(
                    span=span,
                    msg_idx=b_pos,
                    total_buyer_msgs=total_buyer_msgs,
                    char_start=start,
                    char_end=end,
                    left_context=left_ctx,
                    right_context=right_ctx,
                    numeric_value=self.parse_numeric_value(span),
                    has_currency_or_scale=bool(self.SCALE_OR_CURRENCY_RE.search(span)),
                    is_range_right_part=is_range_right,
                    cand_idx_in_chat=idx,
                    total_cands_in_chat=total_cands,
                )
            )

        return candidates


class CatBoostPriceExtractor(BasePriceExtractor):
    """
    Двухступенчатый экстрактор:
    1. Генерирует спаны-кандидаты из реплик покупателя.
    2. Оценивает вероятность каждого кандидата с помощью CatBoostClassifier
       и выбирает лучший спан с учётом порога по вертикали.
    """

    def __init__(
        self,
        postprocessor: PriceSpanPostProcessor | None = None,
        candidate_generator: PriceCandidateGenerator | None = None,
        iterations: int = 500,
        learning_rate: float = 0.06,
        depth: int = 6,
        random_seed: int = 42,
    ) -> None:
        super().__init__(postprocessor=postprocessor)
        self.generator = candidate_generator or PriceCandidateGenerator()
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.random_seed = random_seed

        self.model: Optional[CatBoostClassifier] = None
        self.vertical_thresholds: Dict[str, float] = {}
        self.feature_names: List[str] = []

    def _build_features_for_record(self, record: DialogueRecord, cands: List[CandidateSpan]) -> List[Dict[str, object]]:
        max_num = max((c.numeric_value for c in cands), default=0.0)
        rows: List[Dict[str, object]] = []

        for c in cands:
            left_l = c.left_context.lower()
            right_l = c.right_context.lower()
            ctx_l = f"{left_l} {right_l}"

            rel_msg_pos = (c.msg_idx + 1) / max(1, c.total_buyer_msgs)
            is_last_msg = int(c.msg_idx == c.total_buyer_msgs - 1)
            is_last_cand = int(c.cand_idx_in_chat == c.total_cands_in_chat - 1)
            is_max_num = int(max_num > 0 and abs(c.numeric_value - max_num) < 1e-6)

            rows.append(
                {
                    "vertical": record.vertical,
                    "span_text": c.span,
                    "span_len": len(c.span),
                    "digits_count": sum(ch.isdigit() for ch in c.span),
                    "has_space_in_span": int(" " in c.span.strip()),
                    "has_dot_in_span": int("." in c.span),
                    "has_comma_in_span": int("," in c.span),
                    "numeric_value": float(c.numeric_value),
                    "log_numeric_value": float(np.log1p(max(0.0, c.numeric_value))),
                    "has_currency_or_scale": int(c.has_currency_or_scale),
                    "is_range_right_part": int(c.is_range_right_part),
                    "rel_msg_pos": float(rel_msg_pos),
                    "is_last_msg": is_last_msg,
                    "is_last_cand": is_last_cand,
                    "is_max_num": is_max_num,
                    "total_cands_in_chat": c.total_cands_in_chat,
                    "has_neg_prep_left": int(bool(self.generator.NEGOTIATION_LEFT_RE.search(left_l))),
                    "has_q_price_left": int(bool(self.generator.QUESTION_PRICE_LEFT_RE.search(ctx_l))),
                    "has_reject_ctx": int(bool(self.generator.REJECT_PRICE_RE.search(ctx_l))),
                    "has_question_mark": int("?" in right_l or "?" in c.span),
                    "left_context_tail": left_l[-20:],
                    "right_context_head": right_l[:20],
                }
            )
        return rows

    @staticmethod
    def _rows_to_matrix(rows: List[Dict[str, object]], feature_names: List[str]) -> Tuple[np.ndarray, List[int]]:
        cat_cols = ["vertical", "span_text", "left_context_tail", "right_context_head"]
        cat_indices = [feature_names.index(col) for col in cat_cols if col in feature_names]
        matrix = [[row[col] for col in feature_names] for row in rows]
        return np.array(matrix, dtype=object), cat_indices

    def fit(self, records: Sequence[DialogueRecord]) -> "CatBoostPriceExtractor":
        train_rows: List[Dict[str, object]] = []
        labels: List[int] = []

        for rec in records:
            gold = rec.target.strip() if (rec.target and rec.target.strip()) else "NONE"
            cands = self.generator.generate_for_record(rec)
            if not cands:
                continue
            feats = self._build_features_for_record(rec, cands)
            for c, f in zip(cands, feats):
                # Точное совпадение спана с эталоном (либо после лёгкой очистки края)
                cleaned = self.postprocessor.clean_span(c.span)
                is_pos = int(gold != "NONE" and (c.span == gold or cleaned == gold))
                train_rows.append(f)
                labels.append(is_pos)

        if not train_rows:
            raise ValueError("Не удалось сгенерировать ни одного кандидата на обучающей выборке.")

        self.feature_names = list(train_rows[0].keys())
        X_train, cat_indices = self._rows_to_matrix(train_rows, self.feature_names)
        y_train = np.array(labels, dtype=int)

        pos_cnt = int(y_train.sum())
        neg_cnt = int(len(y_train) - pos_cnt)
        scale_pos_weight = (neg_cnt / max(1, pos_cnt)) if pos_cnt > 0 else 1.0

        self.model = CatBoostClassifier(
            iterations=self.iterations,
            learning_rate=self.learning_rate,
            depth=self.depth,
            random_seed=self.random_seed,
            scale_pos_weight=scale_pos_weight,
            verbose=0,
        )
        self.model.fit(X_train, y_train, cat_features=cat_indices)

        # Базовый порог по умолчанию (уточняется на валидации через tune_thresholds)
        self.vertical_thresholds = {}
        return self

    def _predict_probs_for_records(self, records: Sequence[DialogueRecord]) -> List[List[Tuple[CandidateSpan, float]]]:
        if self.model is None:
            raise RuntimeError("Модель CatBoost ещё не обучена. Сначала вызовите fit().")

        per_record_cands: List[List[CandidateSpan]] = []
        all_rows: List[Dict[str, object]] = []
        index_map: List[Tuple[int, int]] = []

        for r_idx, rec in enumerate(records):
            cands = self.generator.generate_for_record(rec)
            per_record_cands.append(cands)
            if cands:
                feats = self._build_features_for_record(rec, cands)
                for c_idx, f in enumerate(feats):
                    all_rows.append(f)
                    index_map.append((r_idx, c_idx))

        probs_by_record: List[List[Tuple[CandidateSpan, float]]] = [[] for _ in records]
        if not all_rows:
            return probs_by_record

        X, cat_indices = self._rows_to_matrix(all_rows, self.feature_names)
        proba = self.model.predict_proba(X)[:, 1]

        for (r_idx, c_idx), p in zip(index_map, proba):
            probs_by_record[r_idx].append((per_record_cands[r_idx][c_idx], float(p)))

        return probs_by_record

    def tune_thresholds(self, val_records: Sequence[DialogueRecord]) -> Dict[str, float]:
        """Подбирает порог вероятности отдельно для каждой вертикали по метрике F1."""
        probs_by_rec = self._predict_probs_for_records(val_records)
        grid = np.linspace(0.20, 0.90, 71)
        verticals = sorted({rec.vertical for rec in val_records})

        best_thresholds: Dict[str, float] = {}
        for vert in verticals:
            best_f1 = -1.0
            best_th = 0.50

            for th in grid:
                p_cnt = 0
                t_cnt = 0
                c_cnt = 0
                for rec, cand_probs in zip(val_records, probs_by_rec):
                    if rec.vertical != vert:
                        continue
                    gold = rec.target.strip() if (rec.target and rec.target.strip()) else "NONE"
                    has_gold = gold != "NONE"
                    if has_gold:
                        t_cnt += 1

                    pred = self._pick_best_span(rec, cand_probs, threshold=float(th))
                    if pred != "NONE":
                        p_cnt += 1
                        if has_gold and pred == gold:
                            c_cnt += 1

                denom = p_cnt + t_cnt
                f1 = (2.0 * c_cnt / denom) if denom > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_th = float(th)

            best_thresholds[vert] = round(best_th, 3)

        self.vertical_thresholds = best_thresholds
        return self.vertical_thresholds

    def _pick_best_span(
        self,
        record: DialogueRecord,
        cand_probs: List[Tuple[CandidateSpan, float]],
        threshold: Optional[float] = None,
    ) -> str:
        th = threshold if threshold is not None else self.vertical_thresholds.get(record.vertical, 0.50)
        buyer_texts = record.buyer_texts
        if not cand_probs or not buyer_texts:
            return "NONE"

        qualified: List[Tuple[str, float, float]] = []
        for cand, prob in cand_probs:
            if prob < th:
                continue
            grounded = self.postprocessor.ground_in_buyer_messages(cand.span, buyer_texts)
            if grounded != "NONE":
                qualified.append((grounded, prob, cand.numeric_value))

        if not qualified:
            return "NONE"

        # Выбираем кандидата с максимальной вероятностью модели; при близких вероятностях — более весомую сумму
        best_span, _, _ = max(
            qualified,
            key=lambda item: (round(item[1], 4), item[2]),
        )
        return best_span

    def predict(self, records: Sequence[DialogueRecord]) -> List[str]:
        probs_by_rec = self._predict_probs_for_records(records)
        return [
            self._pick_best_span(rec, cand_probs)
            for rec, cand_probs in zip(records, probs_by_rec)
        ]

    def predict_one(self, record: DialogueRecord) -> str:
        return self.predict([record])[0]