"""Optional model. Works with any service that speaks the OpenAI chat format."""
import os
import time
from pathlib import Path

import httpx


ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
BUSY = {429, 500, 502, 503, 504}  # worth trying again


class ModelError(RuntimeError):
    pass


def _reason(r: httpx.Response, key: str) -> str:
    """The provider's own explanation, shortened, with the key removed."""
    try:
        body = r.json()
        body = body[0] if isinstance(body, list) else body
        text = str(body["error"]["message"])
    except (ValueError, KeyError, IndexError, TypeError):
        return ""
    return " ".join(text.replace(key, "***").split())[:300]


class ChatModel:
    def __init__(self, base_url: str, key: str, model: str, client: httpx.Client | None = None,
                 waits: tuple[float, ...] = (1, 3)):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key, self.model, self.waits = key, model, waits
        self.http = client or httpx.Client(timeout=45)

    def __call__(self, system: str, user: str) -> str:
        body = {"model": self.model, "messages": [{"role": "system", "content": system},
                                                  {"role": "user", "content": user}]}
        for wait in (*self.waits, None):
            try:
                r = self.http.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json=body)
            except httpx.HTTPError as e:
                # Never include the request in an error: it carries the key.
                error, retry = f"model call failed ({type(e).__name__})", True
            else:
                if r.is_success:
                    return self._text(r)
                error, retry = f"model call failed {r.status_code}: {_reason(r, self.key)}", r.status_code in BUSY
            if wait is None or not retry:
                break
            time.sleep(wait)
        raise ModelError(error)

    @staticmethod
    def _text(r: httpx.Response) -> str:
        try:
            text = r.json()["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError):
            raise ModelError("model reply was not in the expected format") from None
        if not text:
            raise ModelError("model returned no text")
        return text


def load_env_file() -> None:
    """Read settings from .env. Real environment variables win."""
    if not ENV_FILE.is_file():
        return
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        name, eq, value = line.partition("=")
        name, value = name.strip(), value.strip().strip("\"'")
        if eq and value and not name.startswith("#"):
            os.environ.setdefault(name, value)


def from_env() -> ChatModel | None:
    key, base, model = (os.getenv(k, "").strip() for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"))
    if not any((key, base, model)):
        return None
    if not all((key, base, model)):
        raise RuntimeError("Set all three of LLM_API_KEY, LLM_BASE_URL and LLM_MODEL, or none of them.")
    return ChatModel(base, key, model)
