from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .extractor import BasePriceExtractor
from .ml_extractor import CandidateSpan, CatBoostPriceExtractor
from .postprocess import PriceSpanPostProcessor
from .preprocess import DialogueRecord
from .transformer_extractor import TransformerPriceExtractor

class EnsemblePriceExtractor(BasePriceExtractor):
    """Ансамбль CatBoost + Transformer с усреднением вероятностей."""

    def __init__(
        self,
        catboost: CatBoostPriceExtractor,
        transformer: TransformerPriceExtractor,
        catboost_weight: float = 0.5,
        postprocessor: PriceSpanPostProcessor | None = None,
    ) -> None:
        super().__init__(postprocessor=postprocessor)
        self.catboost = catboost
        self.transformer = transformer
        self.catboost_weight = catboost_weight
        self.vertical_thresholds: Dict[str, float] = {}

    def fit(self, records: Sequence[DialogueRecord]) -> "EnsemblePriceExtractor":
        self.catboost.fit(records)
        self.transformer.fit(records)
        return self

    def _merged_probs(self, records: Sequence[DialogueRecord]) -> List[List[Tuple[CandidateSpan, float]]]:
        cb_probs = self.catboost._predict_probs_for_records(records)
        tf_probs = self.transformer._predict_probs_for_records(records)

        merged: List[List[Tuple[CandidateSpan, float]]] = []
        for cb_list, tf_list in zip(cb_probs, tf_probs):
            tf_map = {(c.span, c.char_start, c.char_end): p for c, p in tf_list}
            row: List[Tuple[CandidateSpan, float]] = []
            for c, p_cb in cb_list:
                p_tf = tf_map.get((c.span, c.char_start, c.char_end), p_cb)
                p = self.catboost_weight * p_cb + (1.0 - self.catboost_weight) * p_tf
                row.append((c, p))
            merged.append(row)
        return merged

    def tune_thresholds(self, val_records: Sequence[DialogueRecord]) -> Dict[str, float]:
        probs_by_rec = self._merged_probs(val_records)
        grid = np.linspace(0.20, 0.90, 71)
        verticals = sorted({rec.vertical for rec in val_records})

        best_thresholds: Dict[str, float] = {}
        for vert in verticals:
            best_f1 = -1.0
            best_th = 0.50
            for th in grid:
                p_cnt = t_cnt = c_cnt = 0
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
        self, record: DialogueRecord, cand_probs: List[Tuple[CandidateSpan, float]],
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

        best_span, _, _ = max(qualified, key=lambda item: (round(item[1], 4), item[2]))
        return best_span

    def predict(self, records: Sequence[DialogueRecord]) -> List[str]:
        probs_by_rec = self._merged_probs(records)
        return [self._pick_best_span(rec, cand_probs) for rec, cand_probs in zip(records, probs_by_rec)]

    def predict_one(self, record: DialogueRecord) -> str:
        return self.predict([record])[0]