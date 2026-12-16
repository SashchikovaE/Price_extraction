from __future__ import annotations
from pathlib import Path
from typing import Optional
import pandas as pd
from .extractor import BasePriceExtractor, BaselineSpanExtractor
from .metrics import CompetitionMetricEvaluator, EvaluationReport
from .preprocess import DialogueDatasetLoader

class PriceExtractionPipeline:
    """Оркестратор обучения, валидации, анализа ошибок и формирования answer.csv."""

    DEFAULT_DATA_DIR = Path("data")

    def __init__(
        self,
        extractor: BasePriceExtractor | None = None,
        loader: DialogueDatasetLoader | None = None,
        evaluator: CompetitionMetricEvaluator | None = None,
        data_dir: str | Path = DEFAULT_DATA_DIR,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.loader = loader or DialogueDatasetLoader(encoding="utf-8")
        self.extractor = extractor or BaselineSpanExtractor()
        self.evaluator = evaluator or CompetitionMetricEvaluator()

    def fit_and_evaluate(
        self,
        train_path: Optional[str | Path] = None,
        val_path: Optional[str | Path] = None,
    ) -> Optional[EvaluationReport]:
        resolved_train = Path(train_path) if train_path is not None else self.data_dir / "train.csv"
        train_records = self.loader.load(resolved_train, has_target=True)
        self.extractor.fit(train_records)

        if val_path is None:
            default_val = self.data_dir / "val.csv"
            if not default_val.exists():
                return None
            resolved_val = default_val
        else:
            resolved_val = Path(val_path)

        val_records = self.loader.load(resolved_val, has_target=True)
        tune = getattr(self.extractor, "tune_thresholds", None)
        if callable(tune):
            thresholds = tune(val_records)
            print(f"Пороги по вертикалям: {thresholds}")

        val_preds = self.extractor.predict(val_records)
        report = self.evaluator.evaluate(
            verticals=[r.vertical for r in val_records],
            targets=[r.target for r in val_records],
            predictions=val_preds,
        )

        print(f"Macro F1: {report.macro_f1:.5f}")
        for vert, score in report.by_vertical.items():
            print(
                f"  {vert}: F1={score.f1:.5f} "
                f"(P={score.predicted_count}, T={score.target_count}, C={score.correct_count})"
            )
        return report

    def predict_to_csv(
        self,
        test_path: Optional[str | Path] = None,
        output_path: str | Path = "answer.csv",
    ) -> Path:
        resolved_test = Path(test_path) if test_path is not None else self.data_dir / "test.csv"
        test_records = self.loader.load(resolved_test, has_target=False)
        predictions = self.extractor.predict(test_records)

        rows = []
        for rec, pred in zip(test_records, predictions):
            clean_pred = pred if (pred and pred.strip()) else "NONE"
            rows.append({"chat_id": rec.chat_id, "target_price": clean_pred})

        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        out_df = pd.DataFrame(rows, columns=["chat_id", "target_price"])
        out_df.to_csv(out_path, index=False, encoding="utf-8", sep=",")
        return out_path

    def analyze_errors(
        self,
        val_path: Optional[str | Path] = None,
        limit_per_vertical: int = 15,
    ) -> None:
        try:
            from .error_analysis import ErrorAnalyzer
        except ImportError:
            return

        resolved_val = Path(val_path) if val_path is not None else self.data_dir / "val.csv"
        if not resolved_val.exists():
            return

        analyzer = ErrorAnalyzer(loader=self.loader)
        analyzer.summarize_and_print(
            extractor=self.extractor,
            val_path=resolved_val,
            limit_per_vertical=limit_per_vertical,
        )

    def run_default(
        self,
        output_path: str | Path = "answer.csv",
        show_errors: bool = False,
        error_limit: int = 15,
    ) -> Optional[EvaluationReport]:
        report = self.fit_and_evaluate()
        out = self.predict_to_csv(output_path=output_path)
        print(f"\nФайл сохранён: {out}")
        if show_errors:
            self.analyze_errors(limit_per_vertical=error_limit)
        return report