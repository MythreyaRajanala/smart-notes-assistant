"""Sentence embeddings from a small local model (runs on CPU, no API key).

all-MiniLM-L6-v2 turns a sentence into 384 numbers so that sentences with a
similar meaning end up close together, even when they share no words.
It is used by search (and by the classifier if that model wins in train.py).
"""
import re
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_model():
    """Load the model once per process (first run downloads about 90 MB)."""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed(texts) -> np.ndarray:
    """Return one unit-length vector per text, so a dot product = cosine similarity."""
    return get_model().encode(
        list(texts),
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """scikit-learn step that turns texts into embeddings.

    It has nothing to learn, so fit() does nothing. The model itself is not
    saved inside the pipeline file; it is loaded from the local cache.

    A note with several sentences is split, each sentence is embedded, and
    the vectors are averaged. Without this, a long note ("Pay the rent." x 70)
    is cut off after 256 word pieces and its embedding drifts (see RESULTS.md).
    One-sentence notes, which is every training and validation note, are
    embedded exactly as before.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        pieces = [split_sentences(t) for t in X]
        flat = [s for p in pieces for s in p]
        vectors = embed(flat)
        out, start = [], 0
        for p in pieces:
            v = vectors[start:start + len(p)].mean(axis=0)
            out.append(v / (np.linalg.norm(v) or 1.0))
            start += len(p)
        return np.vstack(out)


def split_sentences(text: str) -> list:
    """Split on . ! ? followed by a space; always return at least one piece."""
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip()) if p.strip()]
    return parts or [text]
