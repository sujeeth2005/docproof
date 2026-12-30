# DocProof

Ask questions about a set of documents. Every sentence in the answer cites its
source. If the documents don't hold the answer, it says so.

The demo set is 189 pages of the Kubernetes documentation. You can also drop
in your own PDF, Markdown or text files.

## How it works

```
question
   |-- BM25 (exact words) ------\
   |-- vectors (meaning) --------+--> rank fusion --> rerank --> top 8 passages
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

108 questions: 72 that the documents answer and 36 that they don't, written in
two rounds. Half were practice questions, used to choose every setting. The
scores below are from the other half.

Run on 30 December 2026 with neural search and `gemini-3.5-flash-lite`:

| 54 hidden questions | Result |
|---|---|
| Not in the documents: refused | **18 of 18** |
| In the documents: right | **29 of 36 (81%)** |
| In the documents: wrongly refused | 7 of 36 |
| Wrong answers | **0** |

Its failure is refusing too often, not making things up. "Right" is marked
automatically: the expected text is in the answer or in a passage it cites.

After this run I fixed one bug: true sentences were dropped when the model wrote
its citation another way, such as `[1, 2]`, or left it out. Such a sentence is
now kept only if one passage backs it under a stricter rule. The scores above
do not include this fix.

### What changed along the way

| Version | Right | Wrong | Wrongly refused | Off-topic refused |
|---|---|---|---|---|
| First version, LSA vectors | 24 of 36 | 1 | 11 | 18 of 18 |
| Neural vectors, 8 passages, looser first check | 29 of 36 | 0 | 7 | 18 of 18 |

The first row adds up two runs. The first check was loosened between them.

### Finding the right passage

How often a passage holding the answer was in the top 5, on the 36 practice
questions used to make the choice:

| Search | Top 5 |
|---|---|
| Fused + rerank, LSA vectors | 28 of 36 |
| Fused + rerank, neural vectors | 32 of 36 |
| Same, but top 8 (what the model reads) | 33 of 36 |

```
python -m eval.run --split hidden         # search only, no key needed
python -m eval.run --split hidden --llm   # whole system
python scripts/tune.py --embedder bge     # compare settings on practice questions
```

### Limits

- The test is small, and the questions were written with AI help while building this, not collected from real users. The hidden half was run on earlier versions too, though settings were only ever chosen on the practice half.
- The proof check catches wrong numbers, missing sources and invented facts. It does not catch a sentence that reuses the right words with the wrong meaning.
- Tables and scanned pages in PDFs are not handled well. Scanned PDFs are rejected with a message.
- English only.

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt
uvicorn docproof.api:app
```

For neural search, also run `pip install fastembed`. It downloads a 67 MB model
the first time. Without it, the app uses LSA vectors.

Open http://localhost:8000. To connect a model, copy
`.env.example` to `.env` and fill in the first three lines. `.env` is ignored
by Git. Any service with an
OpenAI-style chat endpoint works. `python scripts/check_models.py` shows which
models your key can use right now.

Tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

### Put it online

- **Vercel:** import this repository and add one setting, `LLM_API_KEY`. It starts from `app.py`.
- **Any Docker host:** use the `Dockerfile`. `render.yaml` sets it up on Render's free plan.

A public copy uses LSA search, so it finds fewer answers than the scores above,
and it takes smaller files.

## Design choices

- **Two kinds of vectors.** Neural vectors (bge-small) find more. LSA vectors are learned from the documents, need no download and fit a small server. `EMBEDDER` in `.env` picks one.
- **Headings are part of what gets searched.** "It is limited to 1 MiB" can't be found without the heading "Secrets > Size limit".
- **Unknown words count most.** If a question's key word never appears in the documents, that is the strongest sign the answer isn't there.
- **Documents are treated as untrusted.** The model is told to ignore instructions inside them, and the proof check applies whatever it writes.
- **Uploads stay in memory** behind a random id and are removed after an hour. If a model is connected, matching passages are sent to it.

## Licence

Code: MIT. Demo documents: The Kubernetes Authors, CC BY 4.0, see
[data/ATTRIBUTION.md](data/ATTRIBUTION.md). Not affiliated with Kubernetes.
