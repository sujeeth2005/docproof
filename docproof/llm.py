"""Optional model. Works with any service that speaks the OpenAI chat format."""
import os

import httpx


class ModelError(RuntimeError):
    pass


class ChatModel:
    def __init__(self, base_url: str, key: str, model: str, client: httpx.Client | None = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key, self.model = key, model
        self.http = client or httpx.Client(timeout=45)

    def __call__(self, system: str, user: str) -> str:
        try:
            r = self.http.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, json={
                "model": self.model, "messages": [{"role": "system", "content": system},
                                                  {"role": "user", "content": user}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as e:
            # Never include the request: it carries the key.
            code = getattr(getattr(e, "response", None), "status_code", "")
            raise ModelError(f"model call failed {code} ({type(e).__name__})".replace("  ", " ")) from None
        if not text:
            raise ModelError("model returned no text")
        return text


def from_env() -> ChatModel | None:
    key, base, model = (os.getenv(k, "").strip() for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"))
    if not any((key, base, model)):
        return None
    if not all((key, base, model)):
        raise RuntimeError("Set all three of LLM_API_KEY, LLM_BASE_URL and LLM_MODEL, or none of them.")
    return ChatModel(base, key, model)
