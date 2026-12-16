from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
PREPARED_FILE = "data/prepared.csv"
TRAIN_FILE = "data/train.csv"
TEST_FILE = "data/test.csv"
SPLIT_FILE = "data/split_metadata.json"
CATALOG_FILE = "artifacts/catalog.csv"
PREDICTIONS_FILE = "reports/test_predictions.csv"
ACCURACY_FILE = "reports/accuracy.csv"
TRAIN = ROOT / TRAIN_FILE
CATALOG = ROOT / CATALOG_FILE
OUTPUT = ROOT / "artifacts/retrieval"
MODEL_CACHE = ROOT / ".venv/model-cache"
ENCODER_DIR = "encoder"
VECTORS_FILE = "encoder.npy"
TRAINING_FILE = "training.json"
CSV_ENCODING = "utf-8-sig"
CSV_DELIMITER = ";"

# Разбиение по группам
SPLIT_SEED = 42
SPLIT_TRIALS = 256
TEST_PERCENT = 30

# Дообучение RuBERT
BASE = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
TRAIN_SEED = 42
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 3e-5
TEMPERATURE = 0.05
MAX_GRAD_NORM = 1.0
FREEZE_WORD_EMBEDDINGS = True
MAX_CPU_THREADS = 4

# Требования ТЗ
SEAMLESS_BELOW_MM = 530
MAX_RESPONSE_SECONDS = 5
CONFIDENCE_LEVEL = 0.95

WELDED_CODE = "эс"
SEAMLESS_CODE = "бш"
PIPELINE_FAMILY = "НГП"
CASING_FAMILY = "ОБС"
TUBING_FAMILY = "НКТ"

# Исходные данные
BOOKS = ("2022год_НГП.xlsx", "2023год_НГП.xlsx")
SHEETS = ("НГП", "ОБС, НКТ")
COLUMNS = ("Полное наименование МТР", "Замены")
CATEGORIES = (PIPELINE_FAMILY, CASING_FAMILY, TUBING_FAMILY)
