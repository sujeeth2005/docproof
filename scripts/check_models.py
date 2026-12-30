"""Find out which models your key can use right now.

    python scripts/check_models.py          # models with "flash" in the name
    python scripts/check_models.py pro      # another word to look for

Needs LLM_API_KEY and LLM_BASE_URL (in .env or the environment). Sends one tiny question to each model.
"""
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from docproof.llm import load_env_file  # noqa: E402

SKIP = ("image", "tts", "audio", "live", "embedding", "veo", "robotics", "computer")


def main() -> int:
    load_env_file()
    word = sys.argv[1] if len(sys.argv) > 1 else "flash"
    key, base = os.getenv("LLM_API_KEY", ""), os.getenv("LLM_BASE_URL", "").rstrip("/")
    if not key or not base:
        print("Set LLM_API_KEY and LLM_BASE_URL first, for example in .env.")
        return 1
    http = httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=40)
    try:
        r = http.get(base + "/models")
        r.raise_for_status()
        names = sorted({m["id"].split("/")[-1] for m in r.json()["data"]}, reverse=True)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        print(f"Could not list models ({type(e).__name__} {getattr(getattr(e, 'response', None), 'status_code', '')})")
        return 1
    names = [n for n in names if word in n and not any(s in n for s in SKIP)][:12]
    print(f"Trying {len(names)} models...")
    works = []
    for n in names:
        start = time.perf_counter()
        try:
            r = http.post(base + "/chat/completions", json={
                "model": n, "messages": [{"role": "user", "content": "Reply with the word ready."}]})
            state = "WORKS" if r.is_success else {429: "limit reached", 503: "busy", 404: "not available"}.get(
                r.status_code, f"error {r.status_code}")
        except httpx.HTTPError as e:
            state = "too slow" if isinstance(e, httpx.TimeoutException) else "no connection"
        if state == "WORKS":
            works.append(n)
        print(f"  {n:<40} {state:<14} {time.perf_counter() - start:.1f}s", flush=True)
    print(f"\nWorking now: {', '.join(works) or 'none, try again later'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
