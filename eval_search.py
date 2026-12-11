"""Measure search quality on data/search_queries.json over the 12 starter notes.

    python eval_search.py

Hit rate@3 = share of queries where at least one expected note is in the top 3.
Queries with "expected": [] are off-topic: the right answer is no results.
"""
import json
import sys

from app import search
from app.embeddings import embed
from app.paths import REPORTS, SEARCH_QUERIES, STARTER_NOTES, load_json
from app.search import METHODS, SearchIndex, tokenize


def shares_no_words(query: str, notes_by_id: dict, expected: list) -> bool:
    q = set(tokenize(query))
    return all(not (q & set(tokenize(notes_by_id[i]["text"]))) for i in expected)


def evaluate(index: SearchIndex, queries: list, method: str) -> dict:
    answerable = [q for q in queries if q["expected"]]
    offtopic = [q for q in queries if not q["expected"]]
    rows = []
    for q in answerable:
        top3 = [r["id"] for r in index.search(q["query"], method, k=3)]
        rows.append({"query": q["query"], "expected": q["expected"], "top3": top3,
                     "hit": any(e in top3 for e in q["expected"]), "no_shared_words": q["no_shared_words"]})
    hard = [r for r in rows if r["no_shared_words"]]
    empty_ok = [not index.search(q["query"], method, k=3) for q in offtopic]
    return {
        "hit_rate_at_3": round(sum(r["hit"] for r in rows) / len(rows), 4),
        "hit_rate_at_3_no_shared_words": round(sum(r["hit"] for r in hard) / len(hard), 4),
        "offtopic_returned_nothing": f"{sum(empty_ok)}/{len(offtopic)}",
        "queries": rows,
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")  # print ₹ on the Windows console
    notes = [{"id": n["id"], "text": n["text"]} for n in load_json(STARTER_NOTES)]
    by_id = {n["id"]: n for n in notes}
    queries = load_json(SEARCH_QUERIES)
    for q in queries:
        q["no_shared_words"] = bool(q["expected"]) and shares_no_words(q["query"], by_id, q["expected"])
    answerable = [q for q in queries if q["expected"]]
    n_hard = sum(q["no_shared_words"] for q in answerable)
    print(f"{len(answerable)} answerable queries ({n_hard} share no words with their target), "
          f"{len(queries) - len(answerable)} off-topic queries, {len(notes)} notes\n")

    index = SearchIndex(notes, embed_fn=embed)

    # How the embedding floor was chosen: lower floors find more, higher floors
    # return nothing for off-topic queries more often.
    print("Embedding floor sweep (hybrid search)")
    print("  floor  hit@3  hit@3 no-shared-words  off-topic returned nothing")
    sweep = []
    chosen_floor = search.EMBEDDING_FLOOR
    for floor in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        search.EMBEDDING_FLOOR = floor
        r = evaluate(index, queries, "hybrid")
        sweep.append({"floor": floor, **{k: v for k, v in r.items() if k != "queries"}})
        mark = "  <- used" if floor == chosen_floor else ""
        print(f"  {floor:.2f}   {r['hit_rate_at_3']:.2f}   {r['hit_rate_at_3_no_shared_words']:.2f}"
              f"                   {r['offtopic_returned_nothing']}{mark}")
    search.EMBEDDING_FLOOR = chosen_floor

    print(f"\nHit rate@3 by method (embedding floor {chosen_floor})")
    print("  method      hit@3  hit@3 no-shared-words  off-topic returned nothing")
    results = {}
    for method in METHODS:
        r = evaluate(index, queries, method)
        results[method] = r
        print(f"  {method:<10}  {r['hit_rate_at_3']:.2f}   {r['hit_rate_at_3_no_shared_words']:.2f}"
              f"                   {r['offtopic_returned_nothing']}")

    print("\nPer-query top 3 (hybrid)")
    for r in results["hybrid"]["queries"]:
        flag = "hit " if r["hit"] else "MISS"
        hard = " [no shared words]" if r["no_shared_words"] else ""
        print(f"  {flag} {r['query']!r} expected {r['expected']} got {r['top3']}{hard}")
    for method in ("keyword", "embedding"):
        misses = [r["query"] for r in results[method]["queries"] if not r["hit"]]
        print(f"\n{method} misses: {misses}")

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "search_report.json").write_text(
        json.dumps({"embedding_floor": chosen_floor, "floor_sweep": sweep, "methods": results},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved reports/search_report.json")


if __name__ == "__main__":
    main()
