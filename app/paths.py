"""File locations and small data loaders shared by the app and the scripts."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODEL_PATH = ROOT / "models" / "classifier.joblib"
REPORTS = ROOT / "reports"

TRAIN_CSV = DATA / "train.csv"
VALIDATION_CSV = DATA / "validation.csv"
OUT_OF_SCOPE_CSV = DATA / "out_of_scope_examples.csv"
STARTER_NOTES = DATA / "starter_notes.json"
SEARCH_QUERIES = DATA / "search_queries.json"

LABELS = ["Study", "Money", "Travel", "Shopping"]


def load_labeled(path: Path):
    """Return (texts, labels) from a CSV with columns text,category."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["text"] for r in rows], [r["category"] for r in rows]


def load_texts(path: Path):
    """Return the text column of a CSV with a single column named text."""
    with open(path, encoding="utf-8", newline="") as f:
        return [r["text"] for r in csv.DictReader(f)]


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
