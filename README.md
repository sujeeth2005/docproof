# DocProof

Ask questions about a set of documents. Every sentence in the answer cites its
source. If the documents don't hold the answer, it says so.

The demo set is 189 pages of the Kubernetes documentation. You can also drop
in your own PDF, Markdown or text files.

## How it works

```
question
   |-- BM25 (exact words) ------\
   |-- vectors (meaning) --------+--> rank fusion --> rerank --> top 5 passages
                                                                     |
                 1. Do the passages cover the question's key words? --no--> "not in the documents"
                                                                     | yes
                 2. Model writes a short answer with citations, or says NOT_FOUND
                                                                     |
                 3. Each sentence is checked against the passages it cites
                    (source exists, every number matches, most words match)
                    Sentences that fail are removed. Nothing left --> refuse
```

Without a model key it still runs, and returns direct quotes instead.

## Results

72 questions: 48 that the documents answer and 24 that they don't. Half were
used to choose settings (dev). These numbers are from the other half (test),
with settings frozen before the test was run.

### Whole system

Run on 30 December 2026 with `gemini-3.5-flash-lite`, all 36 questions, scored
automatically:

| | Result |
|---|---|
| Questions the documents don't answer: refused | **12 of 12** |
| Questions the documents answer: right | 17 of 24 (71%) |
| ... wrongly refused | 6 of 24 |
| ... marked wrong | 1 of 24 |

When it gave an answer, 17 of 18 were right. Its usual failure is refusing too
often, not making things up. "Right" means the expected text is in the answer
or in a passage it cites.

**Changed since that run.** Three of the six wrong refusals came from the first
check being too strict. With a model connected it is now looser (0.3 instead of
0.5), chosen on practice questions. It no longer blocks any answerable question
in either test half, and more off-topic questions reach the model, which has to
refuse them itself. The scores above are from before this change.

### Search only

No model involved.

| Search | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| BM25 only | 58% | 67% | 75% | 0.64 |
| Vectors only (LSA) | 46% | 67% | 75% | 0.57 |
| Both, fused | 46% | 62% | 79% | 0.57 |
| Fused + rerank (used) | 50% | 62% | **83%** | 0.60 |

Hit@5 means a passage holding the answer was in the top 5. BM25 alone is better
at putting it first. The full pipeline finds it more often within the five
passages the model reads, which matters more here.

The first refusal check alone answers 88% of the questions it should and
refuses 58% of those it should. It misses questions that use Kubernetes words
about something the docs don't cover, such as "How do I configure Cilium
cluster mesh?". Steps 2 and 3 are there to catch these, and in the run above
they caught all five that got through.

The same test with neural vectors (`EMBEDDER=bge`, bge-small-en-v1.5), run by
GitHub Actions:

| Search | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|
| Vectors only | 50% | 71% | 79% | 0.62 |
| Both, fused | 50% | 83% | **92%** | 0.66 |
| Fused + rerank | 42% | 71% | 88% | 0.59 |

Neural vectors find more, at about 17 ms per question instead of 4. The
reranker was tuned with LSA vectors and makes these results worse, so it needs
tuning again, on the dev half, before neural vectors become the default.

```
python -m eval.run                  # search only
python -m eval.run --llm            # whole system, needs a model key
python -m eval.run --embedder bge   # the same test with neural vectors
```

### A second, harder set

I later added 36 questions in everyday wording ("Is there a way to run
something once a day at midnight?"), split the same way. On the 12 answerable
ones in its hidden half (`--split test2`), search found the passage in the top
5 only 58% of the time. Search is weaker when the question shares few words
with the documents, and that is the next thing to improve.

### Limits

- The test set is small (36 questions in the test half, so one answerable question is about 4 points) and I wrote it myself.
- The proof check catches wrong numbers, missing sources and invented facts. It does not catch a sentence that reuses the right words with the wrong meaning.
- Tables and scanned pages in PDFs are not handled well. Scanned PDFs are rejected with a message.
- English only.

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt
uvicorn docproof.api:app
```

Open http://localhost:8000. To connect a model, copy
`.env.example` to `.env` and fill in the first three lines. `.env` is ignored
by Git. Any service with an
OpenAI-style chat endpoint works. `python scripts/check_models.py` shows which
models your key can use right now.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

There is a `Dockerfile` for deployment. The app used about 300 MB of memory
with the demo set.

## Design choices

- **LSA vectors by default.** They are learned from the documents, need no download and fit a 512 MB server. `EMBEDDER=bge` switches to neural vectors.
- **Headings are part of what gets searched.** "It is limited to 1 MiB" can't be found without the heading "Secrets > Size limit".
- **Unknown words count most.** If a question's key word never appears in the documents, that is the strongest sign the answer isn't there.
- **Documents are treated as untrusted.** The model is told to ignore instructions inside them, and the proof check applies whatever it writes.
- **Uploads stay in memory** behind a random id and are removed after an hour. If a model is connected, matching passages are sent to it.

## Licence

Code: MIT. Demo documents: The Kubernetes Authors, CC BY 4.0, see
[data/ATTRIBUTION.md](data/ATTRIBUTION.md). Not affiliated with Kubernetes.
