"""Tokenising and sentence splitting shared by search, gating and checking."""
import re

STOP = set("""a an and are as at be been but by can could did do does for from had has have how i if in into is it
its may me might my no not of on one or our should so some such than that the their them then there these they this
those to too up us was we were what when where which while who whom why will with would you your about after all also
any because before between both each else ever give happen happens just let long many more most much must need often
only other out over same tell under use used using very want way work works""".split())

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d+(?:\.\d+)*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def stem(w: str) -> str:
    """Light suffix stripping. Enough to join 'evicted' with 'evict'."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    for suf in ("ations", "ation", "ings", "ing", "edly", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4 and not w.endswith("ss"):
            w = w[: -len(suf)]
            if len(w) > 4 and w[-1] == w[-2] and w[-1] not in "ls":
                w = w[:-1]
            break
    return w[:-1] if len(w) > 4 and w.endswith("e") else w


def tokens(text: str) -> list[str]:
    out = []
    for w in _WORD.findall(text):
        parts = _CAMEL.findall(w) if not w.islower() else [w]
        forms = [w.lower()] + ([p.lower() for p in parts] if len(parts) > 1 else [])
        out += [stem(f) for f in forms if f not in STOP and (len(f) > 1 or f.isdigit())]
    return out


def sentences(text: str) -> list[str]:
    """Prose sentences only: code blocks, tables and headings are skipped."""
    text = re.sub(r"```.*?(```|$)", "\n\n", text, flags=re.S)
    text = re.sub(r"^(#|\||    ).*$", "", text, flags=re.M)
    out = []
    for block in re.split(r"\n\s*\n|\n(?=\s*(?:[-*]|\d+\.)\s)", text):
        block = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", block.strip())
        block = re.sub(r"\s+", " ", block).replace("**", "")
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z`\"(])", block) if len(s.split()) >= 4]
    return out
