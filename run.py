from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ensemble_extractor import EnsemblePriceExtractor
from src.ml_extractor import CatBoostPriceExtractor
from src.pipeline import PriceExtractionPipeline
from src.transformer_extractor import TransformerPriceExtractor

# "catboost" | "transformer" | "ensemble"
MODEL = "transformer"

DATA_DIR = "data"
OUTPUT_PATH = "answer.csv"
SHOW_ERRORS = False
ERROR_LIMIT = 15

RANDOM_SEED = 42
CB_ITERATIONS = 600
CB_LR = 0.06
CB_DEPTH = 6

TF_EPOCHS = 5
TF_BATCH_SIZE = 32
TF_LR = 2e-5

ENSEMBLE_CB_WEIGHT = 0.5

def build_extractor():
    cb = CatBoostPriceExtractor(
        iterations=CB_ITERATIONS,
        learning_rate=CB_LR,
        depth=CB_DEPTH,
        random_seed=RANDOM_SEED,
    )
    tf = TransformerPriceExtractor(
        epochs=TF_EPOCHS,
        batch_size=TF_BATCH_SIZE,
        learning_rate=TF_LR,
        random_seed=RANDOM_SEED,
    )
    if MODEL == "catboost":
        return cb
    if MODEL == "transformer":
        return tf
    if MODEL == "ensemble":
        return EnsemblePriceExtractor(
            catboost=cb,
            transformer=tf,
            catboost_weight=ENSEMBLE_CB_WEIGHT,
        )
    raise ValueError(f"Неизвестная модель: {MODEL}")

def main() -> None:
    extractor = build_extractor()
    pipeline = PriceExtractionPipeline(extractor=extractor, data_dir=DATA_DIR)
    pipeline.run_default(
        output_path=OUTPUT_PATH,
        show_errors=SHOW_ERRORS,
        error_limit=ERROR_LIMIT,
    )

if __name__ == "__main__":
    main()