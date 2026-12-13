"""Train the note classifier, report validation metrics, save the model.

    python train.py

Steps
1. Two baselines: always-the-most-common-label, and hand-written keyword rules.
2. Five candidate models, each tuned with GROUPED 5-fold cross-validation on
   train.csv ONLY. The validation file is never used to fit or choose.
   Grouped = near-duplicate notes ("Confirm the bus seat for Pune / Chennai")
   always land in the same fold, so the score measures new phrasings, not
   memorised templates. Ordinary CV is printed too, to show the difference.
3. The candidate with the best cross-validated macro-F1 (among those that
   give probabilities) becomes the app's model.
4. The Uncertain threshold is chosen from out-of-fold training probabilities
   and the out-of-scope notes, then reported on validation.
5. Everything is printed and written to reports/train_report.json;
   the model is saved to models/classifier.joblib.
"""
import json
import re
import sys
import warnings

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, cross_val_score)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from app.embeddings import MODEL_NAME as EMBEDDING_MODEL
from app.embeddings import SentenceEmbedder
from app.paths import (LABELS, MODEL_PATH, OUT_OF_SCOPE_CSV, REPORTS, TRAIN_CSV,
                       VALIDATION_CSV, load_labeled, load_texts)

SEED = 42
CV = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
PLAIN_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)  # for comparison only
THRESHOLDS = [round(float(t), 2) for t in np.arange(0.30, 0.91, 0.05)]  # plain floats, not numpy
REPORTED_THRESHOLDS = [0.40, 0.50, 0.60, 0.70]
THRESHOLD_OVERRIDE = 0.50  # None = use the data-driven rule below (which picks 0.40)
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------- baselines
KEYWORDS = {  # written from CATEGORY_GUIDE.md, not tuned on validation
    "Study": ["exam", "test", "quiz", "assignment", "homework", "lecture", "study", "revise",
              "course", "coursework", "chapter", "professor", "teacher", "class", "seminar",
              "flashcards", "lab", "tutorial"],
    "Money": ["pay", "bill", "bank", "savings", "salary", "rent", "transfer", "deposit", "credit",
              "budget", "expenses", "insurance", "invest", "loan", "balance", "₹"],
    "Travel": ["flight", "train", "bus", "hotel", "trip", "travel", "itinerary", "station",
               "airport", "luggage", "journey", "boarding", "ticket", "tickets", "holiday"],
    "Shopping": ["buy", "order", "purchase", "return", "store", "cart", "sale", "shop", "price",
                 "delivery", "refund", "exchange"],
}


def keyword_rules(text: str) -> str:
    """Count keyword hits per category; no hits -> 'Study' (the most common label)."""
    words = re.findall(r"[a-z]+|₹", text.lower())
    hits = {label: sum(w in KEYWORDS[label] for w in words) for label in LABELS}
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else "Study"


# ------------------------------------------------------------------ groups
def template_groups(texts, min_overlap=0.5):
    """Give near-duplicate notes the same group id.

    Two notes are linked when their word sets overlap by at least 50%
    (Jaccard similarity); linked notes form one group (union-find).
    """
    words = [set(re.findall(r"[a-z]+", t.lower())) for t in texts]
    parent = list(range(len(texts)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(texts)):
        for j in range(i):
            if len(words[i] & words[j]) / len(words[i] | words[j]) >= min_overlap:
                parent[root(i)] = root(j)
    return [root(i) for i in range(len(texts))]


# --------------------------------------------------------------- candidates
def word_tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)


def candidates():
    """name -> (pipeline, hyper-parameter grid, gives probabilities?)"""
    c_grid = {"clf__C": [1, 10, 100]}
    return {
        "naive_bayes": (Pipeline([("tfidf", word_tfidf()), ("clf", MultinomialNB())]),
                        {"clf__alpha": [0.1, 0.3, 1.0]}, True),
        "linear_svm": (Pipeline([("tfidf", word_tfidf()), ("clf", LinearSVC(random_state=SEED))]),
                       {"clf__C": [0.1, 1, 10]}, False),
        "logreg_words": (Pipeline([("tfidf", word_tfidf()),
                                   ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
                         c_grid, True),
        # The "fix": add character pieces so unseen word forms still match.
        "logreg_words_chars": (Pipeline([
            ("tfidf", FeatureUnion([("words", word_tfidf()),
                                    ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5),
                                                              sublinear_tf=True))])),
            ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]), c_grid, True),
        "logreg_embeddings": (Pipeline([("embed", SentenceEmbedder()),
                                        ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
                              c_grid, True),
    }


def scores(y_true, y_pred):
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4)}


def flag_rate(max_probs, threshold):
    return round(float(np.mean(np.round(max_probs, 4) < threshold)), 4)


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console cannot print ₹ otherwise
    X_train, y_train = load_labeled(TRAIN_CSV)
    groups = template_groups(X_train)
    X_val, y_val = load_labeled(VALIDATION_CSV)
    X_oos = load_texts(OUT_OF_SCOPE_CSV)
    print(f"train={len(X_train)} ({len(set(groups))} template groups)  "
          f"validation={len(X_val)}  out-of-scope={len(X_oos)}")
    report = {"versions": {"scikit-learn": sklearn.__version__, "numpy": np.__version__},
              "seed": SEED, "embedding_model": EMBEDDING_MODEL}

    # 1. Baselines (validation only)
    majority = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    report["baselines"] = {
        "majority_label": scores(y_val, majority.predict(X_val)),
        "keyword_rules": scores(y_val, [keyword_rules(t) for t in X_val]),
    }
    print("\nBaselines on validation")
    for name, s in report["baselines"].items():
        print(f"  {name:<22} accuracy={s['accuracy']:.3f}  macro-F1={s['macro_f1']:.3f}")

    # 2. Candidates: tuned and compared with cross-validation on train only
    print("\nCandidates (grouped 5-fold CV on train.csv picks settings and the winner)")
    fitted, report["candidates"] = {}, {}
    for name, (pipe, grid, has_proba) in candidates().items():
        search = GridSearchCV(pipe, grid, cv=CV, scoring="f1_macro").fit(X_train, y_train, groups=groups)
        plain = cross_val_score(search.best_estimator_, X_train, y_train, cv=PLAIN_CV, scoring="f1_macro").mean()
        val_pred = search.best_estimator_.predict(X_val)
        fitted[name] = search
        report["candidates"][name] = {
            "best_params": search.best_params_,
            "grouped_cv_macro_f1": round(search.best_score_, 4),
            "plain_cv_macro_f1": round(plain, 4),
            "gives_probabilities": has_proba,
            "validation": scores(y_val, val_pred),
        }
        v = report["candidates"][name]["validation"]
        print(f"  {name:<20} grouped-CV macro-F1={search.best_score_:.3f} (plain CV {plain:.3f})  "
              f"validation accuracy={v['accuracy']:.3f} macro-F1={v['macro_f1']:.3f}  "
              f"{search.best_params_}")

    # 3. Winner = best CV score among models with probabilities (needed for Uncertain)
    usable = [n for n in fitted if report["candidates"][n]["gives_probabilities"]]
    winner = max(usable, key=lambda n: fitted[n].best_score_)  # ties -> first (simpler) one
    model = fitted[winner].best_estimator_
    report["chosen_model"] = winner
    print(f"\nChosen model (best grouped-CV macro-F1 with probabilities): {winner}")

    # 4. Uncertain threshold from training data + out-of-scope notes
    oof = cross_val_predict(model, X_train, y_train, cv=CV, groups=groups, method="predict_proba").max(axis=1)
    oos_max = model.predict_proba(X_oos).max(axis=1)
    val_max = model.predict_proba(X_val).max(axis=1)
    sweep = [{"threshold": t,
              "train_oof_flagged": flag_rate(oof, t),
              "out_of_scope_flagged": flag_rate(oos_max, t),
              "validation_flagged": flag_rate(val_max, t)} for t in THRESHOLDS]
    # Rule: most out-of-scope caught minus in-scope training notes wrongly flagged.
    # Validation flags are NOT used to choose; they are only reported.
    best = max(sweep, key=lambda r: (r["out_of_scope_flagged"] - r["train_oof_flagged"], -r["threshold"]))
    report["rule_threshold"] = best["threshold"]
    # The rule picks 0.40. Hand-testing showed out-of-scope and mixed notes slipping through
    # at 0.44-0.50 ("Play a badminton match", "pack luggage bags"), so the shipped
    # threshold is raised to 0.50 (see RESULTS.md, "Notes that fit no category").
    threshold = THRESHOLD_OVERRIDE if THRESHOLD_OVERRIDE is not None else best["threshold"]
    report["threshold"] = threshold
    report["threshold_sweep"] = sweep
    print("\nUncertain threshold sweep (top probability below threshold = uncertain)")
    print("  threshold  train-OOF flagged  out-of-scope flagged  validation flagged")
    for r in sweep:
        mark = "  <- chosen" if r["threshold"] == threshold else ""
        print(f"  {r['threshold']:.2f}       {r['train_oof_flagged']:>6.0%}             "
              f"{r['out_of_scope_flagged']:>6.0%}               {r['validation_flagged']:>6.0%}{mark}")

    # 5. Final validation report for the chosen model
    val_pred = model.predict(X_val)
    report["validation"] = scores(y_val, val_pred)
    report["per_category"] = classification_report(y_val, val_pred, labels=LABELS, output_dict=True)
    report["confusion_matrix"] = {"labels": LABELS,
                                  "rows_true_cols_pred": confusion_matrix(y_val, val_pred, labels=LABELS).tolist()}
    report["validation_mistakes"] = [
        {"text": t, "expected": y, "predicted": p, "confidence": round(float(c), 4)}
        for t, y, p, c in zip(X_val, y_val, val_pred, val_max) if y != p]
    report["out_of_scope_predictions"] = [
        {"text": t, "predicted": p, "confidence": round(float(c), 4), "uncertain": bool(round(c, 4) < threshold)}
        for t, p, c in zip(X_oos, model.predict(X_oos), oos_max)]

    print(f"\nValidation ({winner}): accuracy={report['validation']['accuracy']:.3f}  "
          f"macro-F1={report['validation']['macro_f1']:.3f}")
    print(classification_report(y_val, val_pred, labels=LABELS, digits=3))
    print("Confusion matrix (rows = true, columns = predicted):", LABELS)
    for label, row in zip(LABELS, report["confusion_matrix"]["rows_true_cols_pred"]):
        print(f"  {label:<9}{row}")
    print(f"\nValidation mistakes: {len(report['validation_mistakes'])}")
    for m in report["validation_mistakes"]:
        print(f"  {m['text']!r}: expected {m['expected']}, predicted {m['predicted']} ({m['confidence']:.2f})")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": threshold, "model_name": winner}, MODEL_PATH)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "train_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {MODEL_PATH.relative_to(MODEL_PATH.parent.parent)} and reports/train_report.json")


if __name__ == "__main__":
    main()
