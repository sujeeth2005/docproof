"""Rebuild data/corpus from a checkout of github.com/kubernetes/website.

    python scripts/fetch_corpus.py path/to/website

Pages are cleaned (front matter, HTML comments and Hugo shortcodes removed).
Source: The Kubernetes Authors, CC BY 4.0. See data/ATTRIBUTION.md.
"""
import re
import shutil
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "corpus"


def clean(raw: str, fallback: str, examples: Path) -> str:
    title = fallback
    m = re.match(r"---\s*\n(.*?)\n---\s*\n", raw, re.S)
    if m:
        t = re.search(r"^title:\s*(.+)$", m.group(1), re.M)
        title = t.group(1).strip().strip("\"'") if t else title
        raw = raw[m.end():]
    raw = re.sub(r"<!--.*?-->", "", raw, flags=re.S)
    def sample(k):
        f = examples / k.group(1)
        return f"\n```yaml\n{f.read_text(encoding='utf-8').strip()}\n```\n" if f.is_file() else ""

    raw = re.sub(r'\{\{[<%]\s*code_sample[^>%]*?file="([^"]+)"[^>%]*[>%]\}\}', sample, raw)
    raw = re.sub(r'\{\{[<%]\s*glossary_tooltip[^>%]*?text="([^"]+)"[^>%]*[>%]\}\}', r"\1", raw)
    raw = re.sub(r'\{\{[<%]\s*glossary_tooltip[^>%]*?term_id="([^"]+)"[^>%]*[>%]\}\}',
                 lambda k: k.group(1).replace("-", " "), raw)
    raw = re.sub(r'\{\{[<%]\s*heading\s+"([^"]+)"\s*[>%]\}\}',
                 lambda k: {"whatsnext": "What's next"}.get(k.group(1), k.group(1)), raw)
    raw = re.sub(r"\{\{[<%].*?[>%]\}\}", "", raw, flags=re.S)
    raw = re.sub(r"^(#+ .*?)\s*\{#[^}]*\}\s*$", r"\1", raw, flags=re.M)
    raw = re.sub(r"</?a\b[^>]*>", "", raw)
    raw = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw).strip()
    return f"# {title}\n\n{raw}\n"


def main(src: str) -> None:
    root = Path(src) / "content/en/docs/concepts"
    shutil.rmtree(OUT, ignore_errors=True)
    n = 0
    for f in sorted(root.rglob("*.md")):
        text = clean(f.read_text(encoding="utf-8"), f.stem, Path(src) / "content/en/examples")
        if len(text.split()) < 60:
            continue
        dest = OUT / f.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8", newline="\n")
        n += 1
    print(f"{n} pages written to {OUT}")


if __name__ == "__main__":
    main(sys.argv[1])
