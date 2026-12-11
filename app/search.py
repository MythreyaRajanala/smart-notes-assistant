"""Note search: keyword (BM25), embeddings, and a hybrid of both.

keyword    BM25 over note words. Great for exact words such as "hotel".
embedding  cosine similarity of sentence embeddings. Finds meaning with no
           shared words, e.g. "money transfer" -> "Move ₹2,000 into savings".
hybrid     both ranked lists merged with Reciprocal Rank Fusion (RRF):
           score = sum over lists of 1 / (60 + rank). Used by the app.

"No good match": a note only enters a list if it shares a keyword with the
query (BM25 > 0) or its embedding similarity is at least EMBEDDING_FLOOR.
If no note passes, the search returns nothing.
"""
import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "my", "our", "your", "i", "me", "we", "you", "is", "are", "am", "was",
    "be", "to", "of", "in", "on", "at", "for", "by", "and", "or", "with", "from", "into",
    "this", "that", "it", "do", "does", "did", "what", "when", "where", "which", "who", "how",
    "need", "needs", "have", "has", "any", "about", "before", "after", "next", "there", "s",
}
EMBEDDING_FLOOR = 0.35   # chosen in eval_search.py (see RESULTS.md)
RRF_K = 60               # the standard constant from the original RRF paper
METHODS = ("keyword", "embedding", "hybrid")


def tokenize(text: str) -> list:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


class SearchIndex:
    """Holds the notes plus what each method needs (word counts, embeddings)."""

    def __init__(self, notes: list, embed_fn=None, embedding_cache: dict | None = None):
        self.notes = notes
        self.tokens = [tokenize(n["text"]) for n in notes]
        self.embed_fn = embed_fn
        self._vectors = None
        if embed_fn is not None and notes:
            cache = embedding_cache if embedding_cache is not None else {}
            missing = [n["text"] for n in notes if n["text"] not in cache]
            if missing:
                for text, vec in zip(missing, embed_fn(missing)):
                    cache[text] = vec
            self._vectors = np.vstack([cache[n["text"]] for n in notes])

    # ------------------------------------------------------------- scorers
    def bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q = tokenize(query)
        n_docs = len(self.tokens)
        if not q or not n_docs:
            return np.zeros(n_docs)
        avg_len = sum(map(len, self.tokens)) / n_docs or 1
        df = Counter(w for doc in self.tokens for w in set(doc))
        scores = np.zeros(n_docs)
        for i, doc in enumerate(self.tokens):
            tf = Counter(doc)
            for w in q:
                if tf[w]:
                    idf = math.log(1 + (n_docs - df[w] + 0.5) / (df[w] + 0.5))
                    scores[i] += idf * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(doc) / avg_len))
        return scores

    def cosine(self, query: str) -> np.ndarray:
        if self._vectors is None:
            return np.zeros(len(self.notes))
        return self._vectors @ self.embed_fn([query])[0]

    # -------------------------------------------------------------- search
    def ranked(self, query: str, method: str) -> list:
        """Return [(note_index, score), ...] best first, weak matches removed."""
        if method == "keyword":
            s = self.bm25(query)
            return sorted(((i, float(v)) for i, v in enumerate(s) if v > 0), key=lambda x: -x[1])
        if method == "embedding":
            s = self.cosine(query)
            return sorted(((i, float(v)) for i, v in enumerate(s) if v >= EMBEDDING_FLOOR), key=lambda x: -x[1])
        if method == "hybrid":
            fused = Counter()
            for sub in ("keyword", "embedding"):
                for rank, (i, _) in enumerate(self.ranked(query, sub), start=1):
                    fused[i] += 1 / (RRF_K + rank)
            return sorted(fused.items(), key=lambda x: (-x[1], x[0]))
        raise ValueError(f"Unknown method {method!r}; use one of {METHODS}")

    def search(self, query: str, method: str = "hybrid", k: int = 5) -> list:
        return [{**self.notes[i], "score": round(score, 4)} for i, score in self.ranked(query, method)[:k]]
