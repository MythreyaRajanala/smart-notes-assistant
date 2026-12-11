# AI_WORKFLOW

> DRAFT: Mythreya, please rewrite this in your own words before submitting. The facts below are what actually happened during the build.

1. **Tools:** Claude (Claude Code desktop app) for planning, a market scan of notes apps, and writing the code. Python 3.12, scikit-learn, sentence-transformers, FastAPI and pytest. Everything was run and checked locally on Windows 11.

2. **One delegated task:** the prompt, as written:

   > "i need you build the project entirely and i would as you build it create a thread for explainaing each thread for me."

   Before this, I asked Claude to read the assessment pack, summarise what was required, and write a plan based on the market scan. I approved the plan's choices (hybrid search with a local embedding model, a second algorithm to compare against) and set my own deadline of Sunday afternoon. I kept the overall design. I changed the plan when the results showed a reason to, for example switching to grouped cross-validation and to the embedding classifier (below).

3. **Problems caught, and how each fix was checked:**
   - **Cross-validation was lying.** The first run of `train.py` gave every TF-IDF model about 0.97 macro-F1 in cross-validation, but 0.64 to 0.88 on validation. Listing the training notes showed about 40 templates repeated with the city or day swapped, so ordinary CV was testing on near-copies of training notes. **Fix:** group near-duplicates (50%+ word overlap) and use `StratifiedGroupKFold`. **Check:** grouped CV scores dropped to 0.55 to 0.69 for TF-IDF and now rank the models in the same order as validation (table in RESULTS.md).
   - **A numpy value broke the API.** Every `/notes` and `/classify` test failed with `TypeError: 'numpy.bool' object is not iterable`. The threshold came from `np.arange`, so `confidence < threshold` produced a numpy boolean that FastAPI cannot turn into JSON. **Fix:** cast to plain `float` and `bool`. **Check:** `pytest` went from 17 failed to 18 passed.
   - **Long notes were misclassified.** The pack's checker sends "Pay the rent." repeated 70 times. It came back as Study (0.36) instead of Money. **Check:** a repeat-count experiment showed confidence falling as the note grew (1 repeat: Money 0.57; 70 repeats: Study 0.36), because the embedding model truncates long input. **Fix:** embed each sentence and average. **Check:** 70 repeats now gives Money 0.57, and validation scores are unchanged.
   - **Environment problems:** Windows Smart App Control blocked the DLLs of scikit-learn 1.10 and regex 2026.12. I pinned versions that load (scikit-learn 1.7.2, regex 2026.1.15). The pack's `test_api.py` crashed printing `₹` on the Windows console, so the README runs it with `python -X utf8`. Requests to `localhost` took 2 seconds each (Windows tries IPv6 first), but 7 to 30 ms on `127.0.0.1`, so the README uses `127.0.0.1`.

Approximate time spent: (fill in)
