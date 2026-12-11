"""Evidence for where and why the model goes wrong.

    python analyze_errors.py

Sections
1. Validation notes that are wrong or low-confidence.
2. Out-of-scope notes the Uncertain flag missed.
3. My own 24 hand-written notes (data/extra_test_notes.csv), never used for
   training or choosing anything: wrong or flagged ones.
4. Long-note experiment: "Pay the rent." repeated n times, with and without
   splitting the note into sentences.

For each note: the most influential words (remove one word at a time and see
how the predicted category's probability changes; works for any model) and
the 3 most similar training notes by embedding cosine.
"""
import json
import re
import sys

import numpy as np

from app.classifier import NoteClassifier
from app.embeddings import embed
from app.paths import (DATA, OUT_OF_SCOPE_CSV, REPORTS, TRAIN_CSV, VALIDATION_CSV,
                       load_labeled, load_texts)

LOW_CONFIDENCE = 0.5


def word_influence(clf, text, category):
    base = clf.predict(text).probabilities[category]
    words = re.findall(r"\S+", text)
    rows = []
    for i, w in enumerate(words):
        without = " ".join(words[:i] + words[i + 1:])
        if without:
            rows.append((w, round(base - clf.predict(without).probabilities[category], 3)))
    return sorted(rows, key=lambda r: -r[1])[:4]


def explain(clf, text, expected, train_texts, train_labels, train_vecs):
    p = clf.predict(text)
    sims = train_vecs @ embed([text])[0]
    return {
        "text": text, "expected": expected, "predicted": p.category, "confidence": p.confidence,
        "uncertain": p.uncertain, "probabilities": p.probabilities,
        "words_pushing_prediction": word_influence(clf, text, p.category),
        "nearest_training_notes": [(round(float(sims[j]), 3), train_labels[j], train_texts[j])
                                   for j in np.argsort(-sims)[:3]],
    }


def show(title, cases):
    print(f"\n=== {title} ({len(cases)})")
    for c in cases:
        print(f"\n{c['text']!r}")
        print(f"  expected {c['expected']}, predicted {c['predicted']} "
              f"(confidence {c['confidence']:.2f}, uncertain={c['uncertain']})")
        print(f"  probabilities {c['probabilities']}")
        print("  words pushing the prediction: " +
              ", ".join(f"{w} {d:+.3f}" for w, d in c["words_pushing_prediction"]))
        for sim, label, text in c["nearest_training_notes"]:
            print(f"    similar {sim:.2f} [{label}] {text}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    clf = NoteClassifier()
    X_train, y_train = load_labeled(TRAIN_CSV)
    train_vecs = embed(X_train)
    ctx = (X_train, y_train, train_vecs)
    print(f"Model: {clf.model_name}, Uncertain threshold {clf.threshold}")
    report = {}

    X_val, y_val = load_labeled(VALIDATION_CSV)
    report["validation"] = [explain(clf, t, y, *ctx) for t, y in zip(X_val, y_val)
                            if (p := clf.predict(t)).category != y or p.confidence < LOW_CONFIDENCE]
    show("Validation: wrong or confidence < 0.5", report["validation"])

    report["out_of_scope_missed"] = [explain(clf, t, "(none)", *ctx) for t in load_texts(OUT_OF_SCOPE_CSV)
                                     if not clf.predict(t).uncertain]
    show("Out-of-scope notes NOT flagged uncertain", report["out_of_scope_missed"])

    X_extra, y_extra = load_labeled(DATA / "extra_test_notes.csv")
    preds = [clf.predict(t) for t in X_extra]
    acc = sum(p.category == y for p, y in zip(preds, y_extra)) / len(y_extra)
    flagged = sum(p.uncertain for p in preds) / len(preds)
    report["extra_notes"] = {"accuracy": round(acc, 4), "flagged": round(flagged, 4),
                             "cases": [explain(clf, t, y, *ctx) for t, y, p in zip(X_extra, y_extra, preds)
                                       if p.category != y or p.uncertain]}
    print(f"\n=== Hand-written extra notes: accuracy {acc:.0%}, flagged uncertain {flagged:.0%}")
    show("Extra notes wrong or flagged", report["extra_notes"]["cases"])

    print("\n=== Long-note experiment: 'Pay the rent.' repeated n times")
    print("  n    whole note embedded at once        split into sentences (what the app does)")
    rows = []
    lr = clf.pipeline.named_steps["clf"]
    for n in (1, 5, 10, 20, 40, 70):
        text = "Pay the rent. " * n
        whole = lr.predict_proba(embed([text]))[0]
        split = clf.predict(text)
        rows.append({"repeats": n, "chars": len(text),
                     "whole": [str(lr.classes_[whole.argmax()]), round(float(whole.max()), 4)],
                     "split": [split.category, split.confidence]})
        print(f"  {n:<4} {rows[-1]['whole'][0]:<9} {rows[-1]['whole'][1]:.2f}"
              f"                   {split.category:<9} {split.confidence:.2f}")
    report["long_note_experiment"] = rows

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "error_analysis.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved reports/error_analysis.json")


if __name__ == "__main__":
    main()
