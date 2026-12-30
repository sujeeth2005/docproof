"""Compare settings on the practice questions only (dev and dev2).

    python scripts/tune.py --embedder bge
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from docproof.ingest import load_folder  # noqa: E402
from docproof.search import Index, make_embedder  # noqa: E402
from eval.run import load, rank_of_answer  # noqa: E402

KS = (5, 6, 8, 10)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedder", choices=("lsa", "bge"), default="lsa")
    a = p.parse_args()
    rows = [r for r in load("all") if r["split"] in ("dev", "dev2")]
    yes, no = [r for r in rows if r["answerable"]], [r for r in rows if not r["answerable"]]
    index = Index(load_folder(ROOT / "data/corpus"), make_embedder(a.embedder), cache=True)
    print(f"{a.embedder}: {len(yes)} answerable, {len(no)} unanswerable practice questions\n")
    print("Reranker weight | first | " + " | ".join(f"top {k}" for k in KS) + " | MRR")
    for w in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8):
        index.COVER = w
        ranks = [rank_of_answer(r, index.search(r["question"], max(KS))) for r in yes]
        hit = [sum(bool(x) and x <= k for x in ranks) for k in (1, *KS)]
        print(f"{w:15.1f} | {hit[0]:5} | " + " | ".join(f"{h:{len(f'top {k}')}}" for h, k in zip(hit[1:], KS))
              + f" | {sum(1 / x for x in ranks if x) / len(yes):.2f}")
    index.COVER = Index.COVER
    print("\nFirst check: answerable let through / unanswerable refused")
    for n in (3, 5, 8):
        def ev(r):
            return max((h.coverage for h in index.search(r["question"], 8)[:n]), default=0)
        ys, ns = [ev(r) for r in yes], [ev(r) for r in no]
        print(f"  best of top {n}: " + "  ".join(
            f"{t}: {sum(e >= t for e in ys)}/{sum(e < t for e in ns)}" for t in (0.15, 0.2, 0.25, 0.3, 0.35)))


if __name__ == "__main__":
    main()
