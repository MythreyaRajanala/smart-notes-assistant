"""Re-score the validation set through the running /classify endpoint.

    python evaluate_api.py --url http://localhost:8000/classify

This is what the graders do. It checks that the live API gives the same
accuracy, macro-F1 and flag rates that train.py reported.
"""
import argparse
import json
import urllib.request

from sklearn.metrics import accuracy_score, f1_score

from app.paths import OUT_OF_SCOPE_CSV, REPORTS, VALIDATION_CSV, load_labeled, load_texts


def classify(url: str, text: str) -> dict:
    req = urllib.request.Request(url, data=json.dumps({"text": text}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=4) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/classify")
    url = ap.parse_args().url

    X_val, y_val = load_labeled(VALIDATION_CSV)
    val = [classify(url, t) for t in X_val]
    oos = [classify(url, t) for t in load_texts(OUT_OF_SCOPE_CSV)]
    pred = [r["category"] for r in val]
    live = {"accuracy": round(accuracy_score(y_val, pred), 4),
            "macro_f1": round(f1_score(y_val, pred, average="macro"), 4),
            "validation_flagged": round(sum(r["uncertain"] for r in val) / len(val), 4),
            "out_of_scope_flagged": round(sum(r["uncertain"] for r in oos) / len(oos), 4)}

    saved = json.loads((REPORTS / "train_report.json").read_text(encoding="utf-8"))
    chosen = next(r for r in saved["threshold_sweep"] if r["threshold"] == saved["threshold"])
    expected = {**saved["validation"], "validation_flagged": chosen["validation_flagged"],
                "out_of_scope_flagged": chosen["out_of_scope_flagged"]}

    ok = True
    print(f"{'metric':<22}{'live API':>10}{'train.py':>10}")
    for k, v in live.items():
        match = abs(v - expected[k]) < 1e-9
        ok &= match
        print(f"{k:<22}{v:>10.4f}{expected[k]:>10.4f}  {'OK' if match else 'MISMATCH'}")
    print("\nAll numbers match." if ok else "\nSome numbers differ: re-run train.py and restart the server.")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
