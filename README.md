# Smart Notes Assistant

A small local app that saves short notes, sorts each one into **Study, Money, Travel or Shopping** with a model trained on the provided data, marks notes that fit no category as **Uncertain**, and lets you search notes by keyword or by meaning.

Everything runs on a laptop CPU. No paid service, API key or GPU is needed.

- **Classifier:** logistic regression trained on sentence embeddings from the local `all-MiniLM-L6-v2` model. Chosen from five candidates by grouped cross-validation on `train.csv`. It scores 100% on validation (details and caveats in [RESULTS.md](RESULTS.md)).
- **Uncertain:** the model's top probability is below 0.40.
- **Search:** keyword search (BM25) and embedding search, merged with Reciprocal Rank Fusion. Results below a minimum score are dropped, so off-topic queries return "No good matches".
- **App:** one FastAPI server provides both `POST /classify` and a plain web page. Notes are saved in `storage/notes.json`.

## 1. Install

You need **Python 3.12** (tested on 3.12.10, Windows 11). Python 3.13 and 3.14 are not supported: the pinned versions of PyTorch and scikit-learn have no wheels for them. If your default `python` is a different version, create the environment with 3.12 explicitly.

Windows (PowerShell or cmd). There's no need to activate the environment, because every command calls its Python directly:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

In the commands below, `python` means `.venv\Scripts\python` on Windows or `.venv/bin/python` on macOS/Linux. If you prefer, activate the environment and type `python` as usual.

`requirements.txt` installs the CPU-only build of PyTorch (about 200 MB). On first use, the embedding model (about 90 MB) is downloaded from Hugging Face and cached, so the first run needs internet.

## 2. Train (optional: a trained model is already in `models/`)

```bash
python train.py
```

This prints the baselines, the five candidate models, the Uncertain-threshold table and the validation metrics. It saves `models/classifier.joblib` and `reports/train_report.json`. It takes about 15 seconds.

## 3. Start the app and the `/classify` API

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- Web page: <http://127.0.0.1:8000>
- API: `POST http://127.0.0.1:8000/classify`
- Interactive API docs: <http://127.0.0.1:8000/docs>
- If port 8000 is already in use ("error while attempting to bind"), start it with another port such as `--port 8010`, and use that port in the addresses above.

Startup takes about 10 seconds while the models load. After that, a classify request takes about 10 ms.

> On Windows, use `127.0.0.1` rather than `localhost`. Windows tries IPv6 first for `localhost`, which adds about 2 seconds to every request.

```bash
curl -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" -d "{\"text\":\"Pay my electricity bill tomorrow.\"}"
# {"category":"Money","uncertain":false,"confidence":0.7...}
```

Empty, whitespace-only, missing, non-string or malformed input returns HTTP 422 with an `error` message. Notes up to 2,000 characters are accepted.

## 4. Load the 12 sample notes (N001 to N012)

Either click **Load sample notes** on the page, or run:

```bash
python -m app.load_starter
```

Loading twice adds nothing, because IDs already present are skipped. Notes you add get IDs `U0001`, `U0002` and so on, so they never reuse `N001` to `N012`.

## 5. Use the page

- **Save note:** type a note and press Save. The note appears as a card with its ID, a coloured category badge and a "% sure" bar. If the model is unsure, the card gets a dashed amber edge and an **Uncertain** badge. Saving an empty note shows an error message.
- **Filter:** All, Study, Money, Travel, Shopping or Uncertain. Uncertain notes also appear under their best-guess category, still with the badge.
- **Search:** try `hotel`, `what do I need to buy?` or `money transfer`. Results are ranked best first, with ID, text and score. An unrelated query such as `doctor appointment` shows "No good matches."
- **Restart:** stop the server (Ctrl+C) and start it again. Notes, IDs, categories and badges are read back from `storage/notes.json`.

## 6. Tests and evaluations

```bash
python -m pytest                              # 18 tests: /classify, invalid input, persistence, starter IDs, filter, search
python eval_search.py                         # search hit rate@3: keyword vs embeddings vs hybrid
python analyze_errors.py                      # mistakes, with the words and training notes behind them
python stress_test.py                         # 50 messy notes (typos, Hinglish, mixed): where the model breaks
python -X utf8 examples/test_api.py --url http://127.0.0.1:8000/classify   # the pack's format checker (server running)
python evaluate_api.py --url http://127.0.0.1:8000/classify                # validation re-scored through the live API
```

`-X utf8` is only needed on Windows, where the console cannot print `₹` otherwise. Our own scripts handle this themselves.

## How it fits together

```text
app/main.py          FastAPI routes + serves app/static/index.html
app/classifier.py    loads models/classifier.joblib; predict() -> category, uncertain, confidence
app/embeddings.py    the local MiniLM model; SentenceEmbedder step used inside the classifier
app/search.py        BM25, embedding cosine, Reciprocal Rank Fusion, minimum-score rule
app/store.py         notes.json read/write, U0001-style IDs, starter loading without duplicates
app/load_starter.py  command-line starter loader
train.py             baselines, 5 candidates, grouped CV, threshold choice, saves the model
eval_search.py       hit rate@3 on data/search_queries.json
analyze_errors.py    word influence + nearest training notes for mistakes
evaluate_api.py      checks the live API reproduces train.py's numbers
data/                pack data + search_queries.json + extra_test_notes.csv (my own 24 test notes)
reports/             JSON and text output of the scripts
tests/test_app.py    pytest suite (uses a temporary notes file)
```

| Route | Purpose |
| --- | --- |
| `POST /classify` | `{"text": ...}` → `{"category", "uncertain", "confidence"}` |
| `POST /notes` | classify and save a note |
| `GET /notes?category=Travel` | list notes, optionally filtered (`Uncertain` lists flagged notes) |
| `GET /search?q=...` | hybrid search; empty results plus "No good matches." when nothing passes |
| `POST /notes/load-starter` | load N001 to N012 once |

## Key decisions

- **Embeddings + logistic regression, not TF-IDF.** TF-IDF models only know training words. The validation notes use new words ("railway", "coursework"), and the TF-IDF models scored 0.64 to 0.88. Logistic regression gives probabilities, which the Uncertain threshold needs.
- **Grouped cross-validation.** The training data repeats sentence templates. Ordinary CV leaked templates between folds and scored every model about 0.97. Grouped CV keeps each template in one fold and matches validation much better.
- **One server instead of Streamlit.** This avoids running a second process for `/classify`.
- **A JSON file for storage.** It's readable and enough for one user. Writes are atomic: the file is written to a temp copy, then swapped in.

## Limitations

- The data is small and synthetic, so the 100% validation score is not a real-world guarantee. See [RESULTS.md](RESULTS.md) for the mistakes it still makes. For example, "Charge the power bank tonight" is labelled Money and not flagged.
- The Uncertain threshold and the search floor were tuned on small sets (12 notes and 22 queries).
- The first run needs internet to download the embedding model.
- The app is single-user, with no login, editing or deleting of notes (not required by the brief).
- English only.

See [RESULTS.md](RESULTS.md) for all metrics and [AI_WORKFLOW.md](AI_WORKFLOW.md) for how AI tools were used.
