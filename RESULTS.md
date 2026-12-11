# RESULTS

Every number here is printed by the scripts in this repository. To reproduce them:

```
python train.py           # classifier, baselines, Uncertain threshold  -> reports/train_report.json
python analyze_errors.py  # mistakes and evidence                        -> reports/error_analysis.json
python eval_search.py     # search hit rate@3                            -> reports/search_report.json
python evaluate_api.py --url http://127.0.0.1:8000/classify   # same numbers through the live API
```

## Dataset and training

- Training rows: 156 (they fall into 51 groups of near-duplicate notes, see below)
- Validation rows: 50
- Command that reproduces these numbers: `python train.py`
- Baseline methods: (1) always predict the most common training label (Study); (2) hand-written keyword rules taken from `CATEGORY_GUIDE.md` (for example exam, bill, flight, buy), with no hits meaning Study.
- Trained model: **logistic regression on sentence embeddings**. Each note becomes 384 numbers from the local `sentence-transformers/all-MiniLM-L6-v2` model, and a scikit-learn `LogisticRegression` (C = 1) learns the four categories from those numbers. Multi-sentence notes are split into sentences and their vectors averaged (see "What I tried to fix").
- Versions: Python 3.12, scikit-learn 1.7.2, numpy 2.5.5, sentence-transformers 6.3.0, torch 2.15.0 (CPU). Seed 42 for all cross-validation splits and models.

### How the model was chosen

I compared five learning algorithms, all tuned and compared **only on train.csv**:

| Candidate | Grouped 5-fold CV macro-F1 (train) | Plain 5-fold CV macro-F1 (train) | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF words + Naive Bayes | 0.684 | 0.980 | 0.720 | 0.731 |
| TF-IDF words + linear SVM | 0.612 | 0.967 | 0.680 | 0.711 |
| TF-IDF words + logistic regression | 0.550 | 0.967 | 0.640 | 0.666 |
| TF-IDF words and character pieces + logistic regression | 0.687 | 0.967 | 0.880 | 0.883 |
| **Sentence embeddings + logistic regression (chosen)** | **1.000** | **1.000** | **1.000** | **1.000** |

The winner is the best **grouped** CV score among models that give probabilities (the SVM gives none, so it could not drive the Uncertain flag). Validation scores are shown for a fair comparison only; they were not used to choose.

**Why grouped CV.** `train.csv` is built from about 40 sentence templates with the day, city or subject swapped ("Confirm the bus seat for Pune", "... for Chennai"). Ordinary CV puts copies of the same template in both the training and test folds, so every TF-IDF model scored about 0.97 and looked equally good. The validation file uses *different* templates, and those models scored 0.64 to 0.88 on it. I grouped notes whose word sets overlap by 50% or more (`template_groups()` in `train.py`, 51 groups) and kept each group inside one fold. Grouped CV then ranked the models in the same order as validation, which is what a model-selection score should do.

## Metrics (validation dataset only)

| Approach | Accuracy | Macro-F1 |
| --- | ---: | ---: |
| Baseline: most common label | 0.300 | 0.115 |
| Baseline: keyword rules | 0.940 | 0.945 |
| Trained model (embeddings + logistic regression) | **1.000** | **1.000** |

Per category: precision, recall and F1 are 1.000 for all four (Study 15, Money 11, Travel 13, Shopping 11 notes). The confusion matrix is diagonal.

**What improved:** a TF-IDF model only knows words it saw in training. "study", "coursework" and "railway" never appear in train.csv, so they carry no weight, and the decision falls to filler words. For example, "I need to study mathematics for next week" was predicted Travel because "to" (+1.69) and "for" (+0.83) are strong Travel words in the training templates ("Plan the route **to** Mumbai", "Pack my luggage **for** the Delhi trip"). Embeddings know that "railway station" is close to "train" and "coursework" is close to "assignment" without seeing those words, so they removed every validation error.

**A 100% score needs a caveat.** It says the validation notes are easy for this model, not that the model is perfect. To check, I wrote 24 notes of my own in different styles (`data/extra_test_notes.csv`, never used for training or for choosing anything): the model got 24/24 right and flagged 2 of them as uncertain (`python analyze_errors.py`). It still makes the mistakes below.

## Error analysis (at least 3 distinct mistakes)

The chosen model makes no validation errors, so as the brief allows, these are its mistakes and hardest cases on other notes. Evidence comes from `python analyze_errors.py`: "word influence" is how much the predicted category's probability drops when that one word is removed, and "similar" lists the nearest training notes by embedding cosine.

| Note | Expected | Predicted | Reason (evidence below) |
| --- | --- | --- | --- |
| Charge the power bank tonight. | none (out of scope) | Money, 0.60, **not** flagged | The word "bank" |
| "Pay the rent. " repeated 70 times (980 characters, from the pack's API checker) | Money | Study, 0.36 (before the fix) | Long text is cut off by the embedding model |
| Renew my passport before the trip. / Email the TA about the late submission. | Travel / Study | correct, but flagged Uncertain (0.32 / 0.34) | No similar training notes; "Renew" is a Money word in training |
| Find out the return window for the water bottle. (validation) | Shopping | Shopping, 0.41, just above the 0.40 threshold | A "return window" is never described in training |

**Evidence, mistake 1 (power bank).** Probabilities: Money 0.60, Shopping 0.15, Travel 0.14, Study 0.11. Removing "bank" lowers Money by 0.184, far more than any other word ("Charge" 0.037). The nearest training notes are all "Pay the electricity bill by ..." (cosine 0.60 to 0.61): "charge", "power" and "bank" sit close to electricity bills and banking. The model has never seen a note that fits no category, so anything near a Money word looks like Money with fair confidence. This is the one out-of-scope note the Uncertain flag misses.

**Evidence, mistake 2 (long note).** A small experiment, same model, embedding the whole note at once:

| Repeats of "Pay the rent." | 1 | 5 | 10 | 20 | 40 | 70 |
| --- | --- | --- | --- | --- | --- | --- |
| Whole note embedded at once | Money 0.57 | Money 0.65 | Money 0.60 | Money 0.51 | Money 0.43 | **Study 0.36** |
| Split into sentences (the app) | Money 0.57 | Money 0.57 | Money 0.57 | Money 0.57 | Money 0.57 | Money 0.57 |

Confidence falls as the note grows and the label flips at 70 repeats. MiniLM reads at most 256 word pieces and averages them, so a long repetitive text no longer looks like any short training note.

**Evidence, mistake 3 (correct but flagged).** For "Renew my passport before the trip" the probabilities are nearly flat: Travel 0.32, Money 0.29, Shopping 0.28. Only one training note mentions a passport. "Renew" appears in training only as "renew the insurance policy payment" (Money). For "Email the TA about the late submission" the three nearest training notes are all Shopping delivery notes at cosine 0.35 to 0.36: nothing in training talks about emailing a teacher. Flagging these is acceptable behaviour: the model is honestly unsure.

## Search evaluation

- Query file and command: `data/search_queries.json`, `python eval_search.py`
- 22 queries: 19 with expected notes, of which **11 share no words** with their target (checked by the script after removing common words), plus 3 off-topic queries ("doctor appointment", "call grandma", "feed the cat") whose correct answer is no results.

| Search approach | Hit rate@3 (19 queries) | Hit rate@3, no shared words (11) | Off-topic queries returning nothing |
| --- | ---: | ---: | ---: |
| Keyword baseline (BM25) | 0.42 | 0.00 | 3/3 |
| Embeddings (MiniLM cosine) | 0.84 | 0.82 | 3/3 |
| **Hybrid: both merged with Reciprocal Rank Fusion (used in the app)** | **0.89** | **0.82** | 3/3 |

- **Approach used in the app, and why:** hybrid. Keyword search is exact and cannot find meaning ("money transfer" shares no word with "Move ₹2,000 into the savings account"). Embeddings find meaning but missed "what do I need to buy?", because a question about buying sits far from "Buy rice, eggs...". Combining them gets both. RRF merges by rank, not raw score, so it needs no weight tuning. This is the same design that Evernote and Elastic describe for their search.
- **No good match:** a note is shown only if it shares a keyword with the query or has embedding similarity of at least 0.35. That floor was chosen with this table from `eval_search.py`:

| Floor | 0.20 | 0.25 | 0.30 | **0.35** | 0.40 | 0.50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid hit rate@3 | 1.00 | 1.00 | 0.89 | **0.89** | 0.63 | 0.53 |
| Off-topic queries returning nothing | 0/3 | 2/3 | 3/3 | **3/3** | 3/3 | 3/3 |

  0.30 and 0.35 score the same; I took 0.35 for more margin against off-topic results. The floor was tuned on this same small query set, so these numbers are optimistic.
- **Queries that still fail:** "gadget accessories" (expected the laptop stand N004 or headphones N008) and "cash" (expected the savings transfer N006) return nothing. Their best embedding similarity is only 0.26 and 0.27, below the floor: one-word or abstract queries give MiniLM little to work with. Lowering the floor to 0.25 would find them, but would also return notes for "doctor appointment". This is the trade-off a reranker (as in Evernote's pipeline) would address.

## Notes that fit no category

- **How `uncertain` is decided:** the model's highest probability across the four categories. If it is below **0.40**, the note is uncertain. The API still returns the best guess as `category`.
- **How 0.40 was chosen:** without validation labels. For each threshold, I measured (a) the share of training notes flagged, using out-of-fold probabilities from grouped CV (in-scope notes the model had not trained on), and (b) the share of the 12 out-of-scope notes flagged. I picked the threshold with the largest gap (b − a). Validation flags are only reported.
- **Did I train on `out_of_scope_examples.csv`?** No. All 12 are kept for measurement. They were used to choose the threshold, so the out-of-scope rate below is somewhat optimistic; the 24 extra hand-written in-scope notes give a second check (8% flagged at 0.40).

| Setting | Out-of-scope notes flagged (12) | Validation notes flagged (50) | Training notes flagged (out-of-fold) |
| --- | ---: | ---: | ---: |
| 0.35 | 58% | 0% | 1% |
| **Chosen: 0.40** | **92% (11 of 12)** | **0%** | **3%** |
| 0.50 | 92% | 2% | 20% |
| 0.60 | 92% | 8% | 45% |
| 0.70 | 100% | 40% | 65% |

- **Why this trade-off:** at 0.40 the flag catches 11 of 12 out-of-scope notes and flags no validation notes. Raising it to catch the last one ("Charge the power bank tonight", confidence 0.60) needs 0.65 or more, which would flag 20% to 40% of normal notes and make the badge meaningless.

## What I tried to fix, and whether it worked

1. **Model features (fix for the TF-IDF mistakes).** The first model, TF-IDF words with logistic regression, misread notes with unseen words (evidence above). I tried two fixes, both chosen by grouped CV on train.csv:
   - adding character pieces of 2 to 5 letters, so "coursework" partly matches "course": grouped CV 0.550 → 0.687, validation macro-F1 0.666 → 0.883. **Helped**, but "I must reach the railway station by 10 AM" was still predicted Study;
   - sentence embeddings instead of word counts: grouped CV 1.000, validation 1.000. **Helped most**, and became the model.
2. **Long notes (fix for mistake 2).** Reasoning: the embedding model truncates long input, and every training note is a single sentence. So I split a note into sentences, embed each, and average the vectors (`SentenceEmbedder` in `app/embeddings.py`). It changes nothing for one-sentence notes: grouped CV and validation are identical. "Pay the rent." × 70 went from **Study 0.36 to Money 0.57**. **It worked** for repeated or multi-sentence notes. A single very long sentence would still be truncated.

## What I would improve next

- Collect real notes that fit no category and train a fifth "Other" class (keeping some aside for testing), instead of relying only on a probability threshold. That should fix the "power bank" kind of mistake.
- Add a small reranker for search, as Evernote does, so the floor can be lower without letting off-topic results through.
- Recognise dates ("Friday", "by the 28th") so notes can be sorted by when they are due.

## Limitations

- The data is small and synthetic. Validation has 50 notes built from about 20 templates of 1 to 4 notes each, so one wrong template can move accuracy by up to 8 points. The 100% score shows the model handles these templates; it does not prove real-world reliability.
- The threshold and the search floor were tuned on the same small sets they are reported on (12 out-of-scope notes, 22 queries), so those numbers are optimistic.
- The classifier and search depend on the 90 MB MiniLM model, which is downloaded once on first run. Without internet on first run, the app cannot start.
- English only. The embedding model is weak on Hindi or mixed-language notes.
