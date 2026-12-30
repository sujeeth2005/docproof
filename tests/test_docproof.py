import io
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from docproof import api, llm
from docproof.answer import answer, split_sentences, supported
from docproof.ingest import IngestError, from_bytes, from_markdown
from docproof.search import Hit, Index, LsaEmbedder
from docproof.text import sentences, tokens

HANDBOOK = """# Leave policy

## Annual leave
Every employee gets 18 days of annual leave each year. Unused days expire on 31 March.

## Sick leave
Sick leave is limited to 12 days. A doctor's note is needed after 3 days in a row.

## Travel claims
Send travel receipts to the finance team within 30 days of the trip. Late receipts are rejected.
"""


def handbook():
    chunks = [c for part in HANDBOOK.split("\n## ")[1:] for c in from_markdown("leave.md", "# Leave policy\n\n## " + part)]
    return Index(chunks, LsaEmbedder())


def pdf(pages, **kw):
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf, **kw)
    for p in pages:
        for i, line in enumerate(p.split("\n")):
            c.drawString(60, 780 - 16 * i, line)
        c.showPage()
    c.save()
    return buf.getvalue()


def test_tokens_join_word_forms_and_split_camel_case():
    assert tokens("evicted")[0] == tokens("evict")[0]
    assert "limit" in tokens("LimitRange") and "limitrang" in tokens("LimitRange")


def test_sentences_skip_code():
    assert sentences("The first rule applies here.\n```\nrm -rf everything you own now\n```") == ["The first rule applies here."]


def test_headings_become_the_source_location():
    long = "word " * 80
    chunks = from_markdown("a.md", f"# Title\n\n{long}\n\n## One\n{long}\n\n### Two\n{long}\n\n## Three\n{long}")
    assert [c.where for c in chunks] == ["Introduction", "One", "One > Two", "Three"]
    assert {c.title for c in chunks} == {"Title"}


def test_hash_inside_code_is_not_a_heading():
    chunks = from_markdown("a.md", "# T\n\nRun these commands in order please:\n```\n# not a heading\nls\n```")
    assert len(chunks) == 1 and "# not a heading" in chunks[0].text


def test_pdf_chunks_know_their_page():
    chunks = from_bytes("r.pdf", pdf(["The warranty lasts for 24 months.", "Returns need the original receipt."]))
    assert [c.where for c in chunks] == ["page 1", "page 2"]


@pytest.mark.parametrize("name,data", [("x.exe", b"MZ"), ("x.pdf", b"not a pdf"), ("x.txt", b""), ("x.txt", b"\xff\xfe\x00")])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(IngestError):
        from_bytes(name, data)


def test_scanned_and_locked_pdfs_are_explained():
    with pytest.raises(IngestError, match="scanned"):
        from_bytes("s.pdf", pdf([""]))
    with pytest.raises(IngestError, match="password"):
        from_bytes("s.pdf", pdf(["secret text on this page here"], encrypt="pw"))


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "rerank"])
def test_every_search_mode_finds_the_right_section(mode):
    assert "Sick" in handbook().search("When is a doctor's note needed?", 3, mode)[0].chunk.where


def test_search_survives_odd_input():
    ix = handbook()
    for q in ("", "???", "the of and", "zzzz qqqq", "🙂"):
        assert isinstance(ix.search(q), list)
        assert not answer(ix, q).found


def test_quotes_come_from_the_document():
    a = answer(handbook(), "How many days of annual leave does an employee get?")
    assert a.found and a.mode == "quotes" and "18 days" in a.text and "[1]" in a.text


def test_refuses_what_the_documents_do_not_cover():
    a = answer(handbook(), "What is the salary of the chief executive?")
    assert not a.found and a.mode == "refused" and not a.sources


def hits():
    return handbook().search("How many days of annual leave does an employee get?")


@pytest.mark.parametrize("sentence,ok", [
    ("Every employee gets 18 days of annual leave [1].", True),
    ("Every employee gets 25 days of annual leave [1].", False),          # wrong number
    ("Every employee gets 18 days of annual leave.", False),              # no source
    ("Every employee gets 18 days of annual leave [9].", False),          # source does not exist
    ("The office serves free breakfast on Mondays [1].", False),          # made up
])
def test_proof_check(sentence, ok):
    assert supported(sentence, hits()) is ok


def test_citation_after_the_full_stop_stays_with_its_sentence():
    assert split_sentences("Leave is 18 days. [1] Notes are needed [2].") == ["Leave is 18 days [1].", "Notes are needed [2]."]


def test_unproved_sentences_are_removed():
    a = answer(handbook(), "How many days of annual leave does an employee get?",
               lambda s, u: "Every employee gets 18 days of annual leave [1]. They also get a car worth 900000 rupees [1].")
    assert a.found and "car" not in a.text and len(a.removed) == 1


def test_model_can_refuse_and_a_fully_invented_answer_is_refused():
    q = "How many days of annual leave does an employee get?"
    assert not answer(handbook(), q, lambda s, u: "NOT_FOUND").found
    a = answer(handbook(), q, lambda s, u: "It is 99 days [1].")
    assert not a.found and a.removed


def test_index_ranks_are_stable():
    q = "travel receipts deadline"
    assert [h.chunk.where for h in handbook().search(q)] == [h.chunk.where for h in handbook().search(q)]
    assert isinstance(handbook().search(q)[0], Hit)


# --- model client ---------------------------------------------------------
def model(handler):
    return llm.ChatModel("https://m.test/v1/", "sk-secret", "m1", httpx.Client(transport=httpx.MockTransport(handler)), waits=(0, 0))


def test_model_request_shape():
    def h(req):
        assert str(req.url) == "https://m.test/v1/chat/completions"
        assert req.headers["authorization"] == "Bearer sk-secret"
        assert json.loads(req.content)["model"] == "m1"
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
    assert model(h)("s", "u") == "hi"


@pytest.mark.parametrize("resp", [httpx.Response(429), httpx.Response(200, json={}), httpx.Response(200, text="<html>"),
                                  httpx.Response(200, json={"choices": [{"message": {"content": None}}]})])
def test_model_errors_never_leak_the_key(resp):
    with pytest.raises(llm.ModelError) as e:
        model(lambda r: resp)("s", "u")
    assert "sk-secret" not in str(e.value)


def test_busy_model_is_tried_again_but_a_bad_key_is_not():
    calls = []

    def busy(req):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    assert model(busy)("s", "u") == "ok" and len(calls) == 3
    calls.clear()

    def bad(req):
        calls.append(1)
        return httpx.Response(400, json=[{"error": {"message": "API key sk-secret not valid"}}])
    with pytest.raises(llm.ModelError, match="not valid") as e:
        model(bad)("s", "u")
    assert len(calls) == 1 and "sk-secret" not in str(e.value)


def test_env_file_fills_gaps_but_does_not_override(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# note\nLLM_API_KEY=from-file\nLLM_MODEL='file-model'\nLLM_BASE_URL=\n")
    monkeypatch.setattr(llm, "ENV_FILE", f)
    monkeypatch.setattr(llm.os, "environ", env := {"LLM_MODEL": "from-shell"})
    llm.load_env_file()
    assert env == {"LLM_API_KEY": "from-file", "LLM_MODEL": "from-shell"}


def test_half_configured_model_is_an_error(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "x")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    with pytest.raises(RuntimeError):
        llm.from_env()


# --- API --------------------------------------------------------------------
@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBEDDER", "lsa")
    monkeypatch.setattr(llm, "ENV_FILE", tmp_path / "none")  # never use a real key in tests
    for k in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "leave.md").write_text(HANDBOOK)
    (tmp_path / "wifi.md").write_text("# Wifi\n\nThe guest wifi network is called Lotus and resets every Friday night.")
    monkeypatch.setenv("CORPUS", str(tmp_path))
    with TestClient(api.app) as c:
        yield c


def test_page_and_health(client):
    assert "DocProof" in client.get("/").text
    assert client.get("/api/health").json()["pages"] == 2


def test_ask_and_validation(client):
    d = client.post("/api/ask", json={"question": "What is the guest wifi network called?"}).json()
    assert d["found"] and "Lotus" in d["text"] and d["sources"][0]["doc"] == "wifi.md"
    assert client.post("/api/ask", json={"question": "x" * 500}).status_code == 422
    assert client.post("/api/ask", json={"question": "hello there", "collection": "nope"}).status_code == 404


def test_upload_then_ask_stays_separate(client):
    f = {"files": ("terms.pdf", pdf(["The warranty lasts for 24 months.", "Refunds are paid within 9 days."]), "application/pdf")}
    cid = client.post("/api/upload", files=f).json()["collection"]
    d = client.post("/api/ask", json={"question": "How long does the warranty last?", "collection": cid}).json()
    assert "24 months" in d["text"] and d["sources"][0]["where"] == "page 1"
    assert not client.post("/api/ask", json={"question": "How long does the warranty last?"}).json()["found"]


def test_upload_limits(client, monkeypatch):
    assert client.post("/api/upload", files={"files": ("a.exe", b"x")}).status_code == 400
    assert client.post("/api/upload", files=[("files", (f"{i}.txt", b"some words are in here")) for i in range(4)]).status_code == 400
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert client.post("/api/upload", files={"files": ("a.txt", b"x" * 50)}).status_code == 413


def test_model_failure_and_limit_fall_back_to_quotes(client):
    q = {"question": "What is the guest wifi network called?"}

    def broken(s, u):
        raise llm.ModelError("down")
    client.app.state.model = broken
    d = client.post("/api/ask", json=q).json()
    assert d["mode"] == "quotes" and "unavailable" in d["notice"]
    client.app.state.limiter = api.Limiter(0, 0)
    assert "limit" in client.post("/api/ask", json=q).json()["notice"]


def test_end_to_end_scoring_counts_each_outcome():
    from eval.run import evaluate_model
    rows = [{"question": "How many days of annual leave does an employee get?", "answerable": True, "answer": "18 days"},
            {"question": "When is a doctor's note needed for sick leave?", "answerable": True, "answer": "3 days"},
            {"question": "What is the salary of the chief executive?", "answerable": False}]
    n = evaluate_model(handbook(), rows, lambda s, u: "Every employee gets 18 days of annual leave [1]."
                       if "annual leave does" in u else "NOT_FOUND")
    assert (n["right"], n["wrongly_refused"], n["rightly_refused"]) == (1, 1, 1)


def test_scoring_survives_failed_calls():
    from eval.run import evaluate_model
    q = "How many days of annual leave does an employee get?"
    replies = iter(["Every employee gets 18 days of annual leave [1].", None])

    def flaky(s, u):
        r = next(replies)
        if r is None:
            raise llm.ModelError("busy")
        return r
    n = evaluate_model(handbook(), [{"question": q, "answerable": True, "answer": "18 days"}] * 2, flaky)
    assert (n["right"], n["not_scored"]) == (1, 1)


def test_first_check_is_looser_when_a_model_makes_the_final_call(monkeypatch):
    from docproof import answer as mod
    monkeypatch.setattr(mod, "evidence", lambda hits, model=False: 0.4)
    q = "How many days of annual leave does an employee get?"
    assert not answer(handbook(), q).found
    assert answer(handbook(), q, lambda s, u: "Every employee gets 18 days of annual leave [1].").found
    assert not answer(handbook(), q, lambda s, u: "NOT_FOUND").found


@pytest.fixture
def fake_neural(tmp_path, monkeypatch):
    """Stands in for fastembed, so tests need no download."""
    import sys
    import types

    import numpy as np

    from docproof import search
    calls = []

    class TextEmbedding:
        def __init__(self, name): pass

        def embed(self, texts):
            calls.append(len(texts))
            return (np.array([len(t), t.count("e") + 1, 1.0]) for t in texts)

        query_embed = lambda self, t: self.embed([t])  # noqa: E731
    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=TextEmbedding))
    monkeypatch.setattr(search, "CACHE", tmp_path / "cache")
    return calls


def test_neural_vectors_are_cached_only_when_asked(fake_neural, tmp_path):
    from docproof.search import BgeEmbedder
    chunks, e = handbook().chunks, BgeEmbedder()
    Index(chunks, e)
    assert not (tmp_path / "cache").exists()            # uploads leave nothing on disk
    Index(chunks, e, cache=True)
    fake_neural.clear()
    ix = Index(chunks, e, cache=True)
    assert not fake_neural and ix.search("sick leave note")
    for f in (tmp_path / "cache").glob("*.npy"):
        f.write_bytes(b"broken")
    assert Index(chunks, e, cache=True).search("sick leave note") and fake_neural


def test_auto_falls_back_when_the_neural_model_cannot_load(monkeypatch):
    from docproof import search

    def boom():
        raise OSError("offline")
    monkeypatch.setattr(search.importlib.util, "find_spec", lambda n: True)
    monkeypatch.setattr(search, "BgeEmbedder", boom)
    assert search.make_embedder("auto").name == "lsa"
    with pytest.raises(OSError):
        search.make_embedder("bge")


@pytest.mark.parametrize("reply,expected", [
    ("Every employee gets 18 days of annual leave [1, 2].", True),
    ("Every employee gets 18 days of annual leave [source 1].", True),
    ("Every employee gets 18 days of annual leave.", True),         # citation is added
    ("Every employee gets 18 days of annual leave [3].", True),     # citation is corrected
    ("Every employee gets 25 days of annual leave.", False),
    ("Every employee gets 25 days of annual leave [1, 2].", False),
    ("Every employee gets 18 days of leave and a free company car.", False),
    ("The office serves free breakfast on Mondays.", False),
    ("Yes.", False),
])
def test_citation_style_is_forgiven_but_facts_are_not(reply, expected):
    a = answer(handbook(), "How many days of annual leave does an employee get?", lambda s, u: reply)
    assert a.found is expected
    if expected:
        assert "18 days" in a.sources[0]["text"] and "[" in a.text


def test_lists_keep_their_lines():
    a = answer(handbook(), "How many days of annual leave does an employee get?",
               lambda s, u: "- Annual leave is 18 days [1]\n- Unused days expire on 31 March [1]")
    assert a.text.count("\n") == 1


def test_a_saved_index_answers_the_same(tmp_path):
    ix = handbook()
    ix.save(tmp_path / "i.pkl")
    again, q = Index.load(tmp_path / "i.pkl"), "When is a doctor's note needed?"
    assert [(h.chunk.where, round(h.score, 6)) for h in again.search(q)] == [(h.chunk.where, round(h.score, 6)) for h in ix.search(q)]


def test_vercel_entry_point_needs_only_the_key():
    import subprocess
    import sys
    code = ("import os; os.environ.pop('LLM_BASE_URL', 0); os.environ.pop('LLM_MODEL', 0); os.environ['LLM_API_KEY'] = 'k';"
            "import app; from docproof import llm, api; print(llm.from_env().model, api.MAX_MB, app.app.title)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=api.ROOT)
    assert out.stdout.split() == ["gemini-3.5-flash-lite", "4", "DocProof"], out.stderr
