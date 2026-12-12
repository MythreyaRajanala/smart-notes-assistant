"""Stress test: messy, realistic notes the model was never tuned on.

    python stress_test.py

data/stress_test_notes.csv has 50 notes I wrote and labelled BEFORE running
any model: typos, Hinglish, one-word notes, casual phrasing, notes that mix
two categories, misleading keywords, and notes that fit no category
(category "None"). Nothing here is used for training or choosing settings;
the graded numbers in RESULTS.md do not depend on it.
"""
import csv
import json
import sys
from collections import defaultdict

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from app.classifier import NoteClassifier
from app.paths import DATA, LABELS, REPORTS
from train import keyword_rules

KIND_ORDER = ["typo", "hinglish", "short", "casual", "mixed", "misleading", "out_of_scope"]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(DATA / "stress_test_notes.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    clf = NoteClassifier()
    for r in rows:
        p = clf.predict(r["text"])
        r.update(model=p.category, uncertain=p.uncertain, confidence=p.confidence, keyword=keyword_rules(r["text"]))

    inscope = [r for r in rows if r["category"] != "None"]
    oos = [r for r in rows if r["category"] == "None"]
    y = [r["category"] for r in inscope]
    report = {"n_notes": len(rows), "n_in_scope": len(inscope), "n_out_of_scope": len(oos)}

    print(f"{len(rows)} notes: {len(inscope)} in scope, {len(oos)} fit no category\n")
    print("In-scope notes (category is the model's best guess, flagged or not)")
    for name, key in (("keyword baseline", "keyword"), ("trained model", "model")):
        pred = [r[key] for r in inscope]
        s = {"accuracy": round(accuracy_score(y, pred), 4), "macro_f1": round(f1_score(y, pred, average="macro"), 4)}
        report[key] = s
        print(f"  {name:<17} accuracy={s['accuracy']:.3f}  macro-F1={s['macro_f1']:.3f}")

    pred = [r["model"] for r in inscope]
    report["per_category"] = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
    report["confusion_matrix"] = confusion_matrix(y, pred, labels=LABELS).tolist()
    print("\n" + classification_report(y, pred, labels=LABELS, digits=3, zero_division=0))
    print("Confusion matrix (rows = true, columns = predicted):", LABELS)
    for label, row in zip(LABELS, report["confusion_matrix"]):
        print(f"  {label:<9}{row}")

    confident = [r for r in inscope if not r["uncertain"]]
    report["uncertain"] = {
        "in_scope_flagged": round(sum(r["uncertain"] for r in inscope) / len(inscope), 4),
        "in_scope_wrong_flagged": f"{sum(r['uncertain'] for r in inscope if r['model'] != r['category'])}/"
                                  f"{sum(r['model'] != r['category'] for r in inscope)}",
        "accuracy_when_not_flagged": round(sum(r["model"] == r["category"] for r in confident) / max(len(confident), 1), 4),
        "out_of_scope_flagged": round(sum(r["uncertain"] for r in oos) / len(oos), 4),
    }
    u = report["uncertain"]
    print(f"\nUncertain flag (threshold {clf.threshold})")
    print(f"  in-scope notes flagged:            {u['in_scope_flagged']:.0%}")
    print(f"  in-scope mistakes that were flagged: {u['in_scope_wrong_flagged']}")
    print(f"  accuracy on notes NOT flagged:     {u['accuracy_when_not_flagged']:.0%}")
    print(f"  out-of-scope notes flagged:        {u['out_of_scope_flagged']:.0%}")

    by_kind = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    report["by_kind"] = {}
    print("\nBy type of note")
    print("  type          notes  model right  keyword right  flagged uncertain")
    for kind in KIND_ORDER:
        rs = by_kind[kind]
        if kind == "out_of_scope":
            right = kw = "-"
        else:
            scored = [r for r in rs if r["category"] != "None"]
            right = f"{sum(r['model'] == r['category'] for r in scored)}/{len(scored)}"
            kw = f"{sum(r['keyword'] == r['category'] for r in scored)}/{len(scored)}"
        flagged = f"{sum(r['uncertain'] for r in rs)}/{len(rs)}"
        report["by_kind"][kind] = {"notes": len(rs), "model_right": right, "keyword_right": kw, "flagged": flagged}
        print(f"  {kind:<13} {len(rs):>5}  {right:>11}  {kw:>13}  {flagged:>17}")

    print("\nEvery note (X = wrong category, U = flagged uncertain)")
    for r in rows:
        wrong = "X" if r["category"] != "None" and r["model"] != r["category"] else " "
        miss = "!" if r["category"] == "None" and not r["uncertain"] else " "
        print(f"  {wrong}{miss}{'U' if r['uncertain'] else ' '} {r['confidence']:.2f} {r['model']:<9}"
              f"(true {r['category']:<9} {r['kind']:<12}) {r['text']}")
    print("  (! = fits no category but was NOT flagged)")

    report["notes"] = rows
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "stress_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved reports/stress_report.json")


if __name__ == "__main__":
    main()
