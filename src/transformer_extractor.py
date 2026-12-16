from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from .extractor import BasePriceExtractor
from .ml_extractor import CandidateSpan, PriceCandidateGenerator
from .postprocess import PriceSpanPostProcessor
from .preprocess import DialogueRecord


class CandidatePairDataset(Dataset):
    def __init__(self, samples: List[Tuple[str, int]], tokenizer: AutoTokenizer, max_length: int = 128) -> None:
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text, label = self.samples[idx]
        enc = self.tokenizer(
            text, truncation=True, max_length=self.max_length,
            padding="max_length", return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


class TransformerPriceExtractor(BasePriceExtractor):
    """Fine-tuned rubert-tiny2 классификатор кандидатов."""

    MODEL_NAME = "cointegrated/rubert-tiny2"

    def __init__(
        self,
        postprocessor: PriceSpanPostProcessor | None = None,
        candidate_generator: PriceCandidateGenerator | None = None,
        model_name: str = MODEL_NAME,
        max_length: int = 128,
        epochs: int = 5,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        random_seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(postprocessor=postprocessor)
        self.generator = candidate_generator or PriceCandidateGenerator()
        self.model_name = model_name
        self.max_length = max_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_seed = random_seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer: Optional[AutoTokenizer] = None
        self.model: Optional[AutoModelForSequenceClassification] = None
        self.vertical_thresholds: Dict[str, float] = {}

    @staticmethod
    def _build_text(span: str, left_ctx: str, right_ctx: str) -> str:
        return f"{span} || {left_ctx[-40:].strip()} || {right_ctx[:40].strip()}"

    def _build_samples_for_record(self, record: DialogueRecord, cands: List[CandidateSpan]) -> List[Tuple[str, int]]:
        gold = record.target.strip() if (record.target and record.target.strip()) else "NONE"
        samples: List[Tuple[str, int]] = []
        for c in cands:
            text = self._build_text(c.span, c.left_context, c.right_context)
            cleaned = self.postprocessor.clean_span(c.span)
            is_pos = int(gold != "NONE" and (c.span == gold or cleaned == gold))
            samples.append((text, is_pos))
        return samples

    def fit(self, records: Sequence[DialogueRecord]) -> "TransformerPriceExtractor":
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        all_samples: List[Tuple[str, int]] = []
        for rec in records:
            cands = self.generator.generate_for_record(rec)
            if cands:
                all_samples.extend(self._build_samples_for_record(rec, cands))

        if not all_samples:
            raise ValueError("Не удалось сгенерировать ни одного кандидата.")

        pos = sum(label for _, label in all_samples)
        neg = len(all_samples) - pos
        print(f"[Transformer] Кандидатов: {len(all_samples)}, позитивов: {pos}, негативов: {neg}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, num_labels=2
        ).to(self.device)

        dataset = CandidatePairDataset(all_samples, self.tokenizer, self.max_length)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        total_steps = len(loader) * self.epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=max(1, total_steps // 10), num_training_steps=total_steps
        )

        # scale_pos_weight для дисбаланса классов
        scale_pos_weight = neg / max(1, pos)
        class_weights = torch.tensor([1.0, scale_pos_weight], dtype=torch.float, device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)

        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                epoch_loss += loss.item()

            print(f"[Transformer] epoch {epoch + 1}/{self.epochs} loss={epoch_loss / len(loader):.4f}")

        self.vertical_thresholds = {}
        return self

    def _predict_probs_for_records(self, records: Sequence[DialogueRecord]) -> List[List[Tuple[CandidateSpan, float]]]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit().")

        self.model.eval()
        per_record_cands: List[List[CandidateSpan]] = []
        all_texts: List[str] = []
        index_map: List[Tuple[int, int]] = []

        for r_idx, rec in enumerate(records):
            cands = self.generator.generate_for_record(rec)
            per_record_cands.append(cands)
            for c_idx, c in enumerate(cands):
                all_texts.append(self._build_text(c.span, c.left_context, c.right_context))
                index_map.append((r_idx, c_idx))

        probs_by_record: List[List[Tuple[CandidateSpan, float]]] = [[] for _ in records]
        if not all_texts:
            return probs_by_record

        with torch.no_grad():
            for start in range(0, len(all_texts), self.batch_size):
                batch_texts = all_texts[start:start + self.batch_size]
                enc = self.tokenizer(
                    batch_texts, truncation=True, max_length=self.max_length,
                    padding=True, return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()

                for offset, p in enumerate(probs):
                    r_idx, c_idx = index_map[start + offset]
                    probs_by_record[r_idx].append((per_record_cands[r_idx][c_idx], float(p)))

        return probs_by_record

    def tune_thresholds(self, val_records: Sequence[DialogueRecord]) -> Dict[str, float]:
        probs_by_rec = self._predict_probs_for_records(val_records)
        grid = np.linspace(0.20, 0.70, 51)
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
        probs_by_rec = self._predict_probs_for_records(records)
        return [self._pick_best_span(rec, cand_probs) for rec, cand_probs in zip(records, probs_by_rec)]

    def predict_one(self, record: DialogueRecord) -> str:
        return self.predict([record])[0]