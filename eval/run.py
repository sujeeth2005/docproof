"""Measure retrieval and refusal. No API key needed.

    python -m eval.run                    # the 36 held-out test questions
    python -m eval.run --split dev        # the 36 used for tuning (dev2/test2: a second set)
    python -m eval.run --embedder bge     # neural vectors (downloads a model)
    python -m eval.run --llm              # whole system, using the model in LLM_*
    python -m eval.run --llm --ids n03,n13   # only these questions, e.g. ones that were skipped
    python -m eval.run --json eval/results.json --min-hit5 0.8
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

from docproof import llm
from docproof.answer import MIN_EVIDENCE_MODEL, PASSAGES, PASSAGES_MODEL, answer, evidence, has_evidence
from docproof.ingest import load_folder
from docproof.search import Index, make_embedder

ROOT = Path(__file__).resolve().parent.parent
MODES = ("bm25", "dense", "hybrid", "rerank")


def load(split: str) -> list[dict]:
    rows = [json.loads(x) for x in (ROOT / "eval/questions.jsonl").read_text(encoding="utf-8").splitlines()]
    wanted = {"hidden": ("test", "test2"), "practice": ("dev", "dev2")}.get(split, (split,))
    return rows if split == "all" else [r for r in rows if r["split"] in wanted]


def rank_of_answer(row: dict, hits) -> int | None:
    """Position of the first chunk from a right page that holds the answer text."""
    for n, h in enumerate(hits, 1):
        if any(d in h.chunk.doc for d in row["docs"]) and re.search(row["answer"], h.chunk.text, re.I | re.S):
            return n
    return None


def evaluate(index: Index, rows: list[dict], verbose: bool = False) -> dict:
    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    out = {"answerable": len(yes), "unanswerable": len(no), "embedder": index.embedder.name, "modes": {}}
    for mode in MODES:
        ranks = [rank_of_answer(r, index.search(r["question"], 8, mode)) for r in yes]
        out["modes"][mode] = {
            "hit1": sum(x == 1 for x in ranks) / len(yes),
            "hit3": sum(bool(x) and x <= 3 for x in ranks) / len(yes),
            "hit5": sum(bool(x) and x <= 5 for x in ranks) / len(yes),
            "hit8": sum(bool(x) for x in ranks) / len(yes),
            "mrr": sum(1 / x for x in ranks if x) / len(yes),
        }
        if verbose and mode == "rerank":
            for r, x in zip(yes, ranks):
                if x is None or x > 3:
                    print(f"  rank {x}: {r['question']}")
    t = time.perf_counter()
    for r in rows:
        index.search(r["question"])
    out["ms_per_search"] = round(1000 * (time.perf_counter() - t) / len(rows), 1)
    out["first_check"] = {}
    for name, model in (("quotes", False), ("model", True)):
        passed = {r["id"]: has_evidence(index.search(r["question"], PASSAGES_MODEL if model else PASSAGES), model)
                  for r in rows}
        out["first_check"][name] = {"let_through": sum(passed[r["id"]] for r in yes) / len(yes),
                                    "refused": sum(not passed[r["id"]] for r in no) / len(no)}
    if verbose:
        for r in rows:
            ev, ok = evidence(index.search(r["question"])), has_evidence(index.search(r["question"]))
            if ok != r["answerable"]:
                print(f"  {'wrong refusal' if r['answerable'] else 'should refuse'} ({ev:.2f}): {r['question']}")
    return out


def evaluate_model(index: Index, rows: list[dict], model, pause: float = 0) -> dict:
    """End to end. 'right' means the answer, or a source it cites, holds the
    expected text. It is an automatic check, so read the printed failures."""
    n = {"right": 0, "wrong": 0, "wrongly_refused": 0, "rightly_refused": 0, "should_have_refused": 0,
         "sentences_removed": 0, "not_scored": 0}
    for i, r in enumerate(rows, 1):
        print(f"[{i}/{len(rows)}] {r.get('id', '')} {r['question']}", flush=True)
        try:
            a = answer(index, r["question"], model)
        except llm.ModelError as e:
            n["not_scored"] += 1
            print(f"      skipped: {e}", flush=True)
            if n["not_scored"] >= 3 and n["not_scored"] == i:
                print("Stopping: the first three calls all failed.")
                break
            continue
        n["sentences_removed"] += len(a.removed)
        if not r["answerable"]:
            key = "should_have_refused" if a.found else "rightly_refused"
        elif not a.found:
            key = "wrongly_refused"
        else:
            proof = a.text + "\n" + "\n".join(s["text"] for s in a.sources)
            key = "right" if re.search(r["answer"], proof, re.I | re.S) else "wrong"
        n[key] += 1
        if key in ("wrong", "wrongly_refused", "should_have_refused"):
            print(f"      {key}: {a.text[:200]}", flush=True)
        if a.mode != "refused" or a.evidence >= MIN_EVIDENCE_MODEL:  # the model was called
            time.sleep(pause)
    return n


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("test", "dev", "test2", "dev2", "hidden", "practice", "all"), default="test")
    p.add_argument("--embedder", choices=("lsa", "bge"))
    p.add_argument("--llm", action="store_true", help="score the whole system with a model")
    p.add_argument("--ids", help="with --llm: comma separated question ids")
    p.add_argument("--pause", type=float, default=6, help="seconds between model calls (free plans limit speed)")
    p.add_argument("--json")
    p.add_argument("--min-hit5", type=float, default=0)
    p.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args()
    llm.load_env_file()
    chunks = load_folder(ROOT / "data/corpus")
    index = Index(chunks, make_embedder(a.embedder), cache=True)
    if a.llm:
        model = llm.from_env()
        if not model:
            p.error("--llm needs LLM_API_KEY, LLM_BASE_URL and LLM_MODEL")
        model.waits = (10, 20, 40, 60)  # a test can afford to wait out a busy service
        rows = load("all" if a.ids else a.split)
        if a.ids:
            wanted = set(a.ids.split(","))
            rows = [r for r in rows if r["id"] in wanted]
            if len(rows) != len(wanted):
                p.error("unknown id: " + ", ".join(sorted(wanted - {r["id"] for r in rows})))
        print(f"Model: {model.model}, search: {index.embedder.name}, {len(rows)} questions")
        print(json.dumps(evaluate_model(index, rows, model, a.pause), indent=2))
        return 0
    res = evaluate(index, load(a.split), a.verbose)
    res |= {"split": a.split, "chunks": len(chunks)}
    print(f"{a.split}: {res['answerable']} answerable + {res['unanswerable']} unanswerable, "
          f"{len(chunks)} chunks, embedder {res['embedder']}\n")
    print("| Search | Hit@1 | Hit@3 | Hit@5 | Hit@8 | MRR |\n|---|---|---|---|---|---|")
    for m, s in res["modes"].items():
        print(f"| {m} | {s['hit1']:.0%} | {s['hit3']:.0%} | {s['hit5']:.0%} | {s['hit8']:.0%} | {s['mrr']:.2f} |")
    print("\nFirst check alone (a model, if connected, makes the final decision)")
    for name, f in res["first_check"].items():
        print(f"  {name}: lets through {f['let_through']:.0%} of answerable, "
              f"refuses {f['refused']:.0%} of unanswerable")
    print(f"Search time: {res['ms_per_search']} ms per question")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return int(res["modes"]["rerank"]["hit5"] < a.min_hit5)


if __name__ == "__main__":
    sys.exit(main())
