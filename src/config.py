"""Central configuration: seeds, labels, thresholds, paths and routing map."""
from __future__ import annotations

from pathlib import Path

SEED = 42  # fixed random seed used everywhere (SOP-7.7)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATASET_PATH = DATA_DIR / "inquiries_dataset.csv"
UNSEEN_PATH = DATA_DIR / "unseen_test_set.csv"
SPLITS_PATH = DATA_DIR / "splits.csv"
RELABEL_PATH = DATA_DIR / "relabel_audit_sample.csv"

MODEL_PATH = MODELS_DIR / "intent_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EMBEDDINGS_CACHE = MODELS_DIR / "embeddings_cache.npz"
TRAINING_RESULTS_PATH = REPORTS_DIR / "training_results.json"
EVAL_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.json"

INTENTS = ["Study", "Visa", "IELTS", "Documents", "Fees/Payment", "Branch/Other"]
ENTITY_FIELDS = ["ielts_band", "gpa", "country", "budget"]

CONFIDENCE_THRESHOLD = 0.60  # below this -> "needs human review"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)  # train / validation / test

MAX_MESSAGE_CHARS = 1000  # longer input is truncated with a warning
MIN_ALPHA_CHARS = 2  # fewer readable letters -> invalid input

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

ROUTING_MAP = {
    "Study": "Study Admissions Agent",
    "Visa": "Visa Counsellor Agent",
    "IELTS": "IELTS Prep Agent",
    "Documents": "Documentation Agent",
    "Fees/Payment": "Finance / Fee Desk",
    "Branch/Other": "Front Desk / General Support",
}
