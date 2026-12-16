from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional
import pandas as pd

@dataclass(frozen=True)
class Message:
    """Одна реплика внутри диалога."""

    side: bool  # False — покупатель, True — продавец
    text: str

    @property
    def is_buyer(self) -> bool:
        return self.side is False


@dataclass(frozen=True)
class DialogueRecord:
    """Нормализованная запись диалога для обучения, валидации или теста."""

    chat_id: str
    vertical: str
    messages: List[Message]
    target: Optional[str] = None

    @property
    def buyer_texts(self) -> List[str]:
        return [msg.text for msg in self.messages if msg.is_buyer and msg.text]

    def formatted_transcript(self) -> str:
        lines: List[str] = []
        for idx, msg in enumerate(self.messages):
            role = "BUYER" if msg.is_buyer else "SELLER"
            lines.append(f"[{idx}] {role}: {msg.text}")
        return "\n".join(lines)


class DialogueDatasetLoader:
    """Загрузчик CSV-файлов train.csv, val.csv и test.csv."""

    REQUIRED_BASE_COLUMNS = {"chat_id", "vertical", "payload"}

    def __init__(self, encoding: str = "utf-8") -> None:
        self.encoding = encoding

    def load(self, csv_path: str | Path, has_target: bool = False) -> List[DialogueRecord]:
        path = Path(csv_path)
        df = pd.read_csv(path, dtype={"chat_id": str, "vertical": str}, encoding=self.encoding)

        missing = self.REQUIRED_BASE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"В файле {path} отсутствуют колонки: {sorted(missing)}")

        if has_target and "target" not in df.columns:
            raise ValueError(f"В файле {path} ожидалась колонка 'target'")

        records: List[DialogueRecord] = []
        for row in df.itertuples(index=False):
            raw_payload = getattr(row, "payload")
            messages = self._parse_payload(raw_payload, chat_id=str(row.chat_id))
            target_val: Optional[str] = None
            if has_target:
                raw_target = getattr(row, "target")
                if pd.notna(raw_target):
                    target_val = str(raw_target)

            records.append(
                DialogueRecord(
                    chat_id=str(row.chat_id),
                    vertical=str(row.vertical).strip(),
                    messages=messages,
                    target=target_val,
                )
            )
        return records

    @staticmethod
    def _parse_payload(raw_payload: object, chat_id: str) -> List[Message]:
        if not isinstance(raw_payload, str) or not raw_payload.strip():
            return []
        try:
            items = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Некорректный JSON в payload для chat_id={chat_id}") from exc

        if not isinstance(items, Iterable):
            return []

        messages: List[Message] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            side = bool(item.get("side", False))
            text = item.get("text", "")
            if isinstance(text, str):
                messages.append(Message(side=side, text=text))
        return messages