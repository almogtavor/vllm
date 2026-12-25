# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import asyncio
import tempfile
import time
from types import SimpleNamespace

from vllm.entrypoints.openai.chat_completion import spans

BS, PAD = 16, 0


def test_layout_aligns_every_span():
    full = list(range(1, 101))
    ids, bounds = spans.layout(full, [(10, 30), (30, 45), (60, 61)], BS, PAD)
    assert [t for t in ids if t != PAD] == full
    assert all(s % BS == 0 and e % BS == 0 for s, e in bounds)
    assert ids[bounds[0][0] : bounds[0][1]] == spans.pad_tokens(full[10:30], PAD, BS)
    assert bounds[0][1] == bounds[1][0]  # adjacent spans, no chunk between them


def test_documents_takes_listed_json_fields():
    conv = [
        {"role": "user", "content": "q"},
        {"role": "tool", "content": '{"hits": [{"text": "a\\nb", "id": "x"}]}'},
    ]
    assert list(spans.documents(conv, set())) == [(1, conv[1]["content"])]
    assert list(spans.documents(conv, {"text"})) == [(1, "a\\nb")]


class _Tokenizer:
    async def encode(self, text, **kwargs):
        return [1000 + ord(c) for c in text]


def _chat_spans(monkeypatch, tmp_path, mode):
    monkeypatch.setenv("VLLM_V1_SPANS_CHAT", mode)
    monkeypatch.setenv("VLLM_V1_SPANS_PAD_TOKEN", str(PAD))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    cache = SimpleNamespace(block_size=BS)
    client = SimpleNamespace(vllm_config=SimpleNamespace(cache_config=cache))
    renderer = SimpleNamespace(get_async_tokenizer=lambda: _Tokenizer())
    return spans.ChatSpans(client, renderer)


def _request(user: str, doc: str):
    conv = [{"role": "user", "content": user}, {"role": "tool", "content": doc}]
    enc = lambda s: [1000 + ord(c) for c in s]  # noqa: E731
    ids = [1] + enc(user) + [2] + enc(doc) + [3, 4]
    return conv, {"type": "token", "prompt_token_ids": ids}


def test_recurring_marks_a_document_on_its_second_history(monkeypatch, tmp_path):
    cs = _chat_spans(monkeypatch, tmp_path, "recurring")
    doc = "the same retrieved document, long enough to fill blocks"

    conv, first = _request("agent one", doc)
    assert asyncio.run(cs.mark(conv, first, 10_000)) is None

    conv, second = _request("agent two asks", doc)
    raw = list(second["prompt_token_ids"])
    extra, bounds = asyncio.run(cs.mark(conv, second, 10_000))
    ids = second["prompt_token_ids"]
    (s, e) = bounds[0]
    assert extra == {"span_starts": [s], "cross_span_starts": [e]}
    assert s % BS == 0 and e % BS == 0
    inner = [1000 + ord(c) for c in doc][2:-2]
    assert ids[s:e] == spans.pad_tokens(inner, PAD, BS)
    assert [t for t in ids if t != PAD] == raw

    # the first session keeps its layout on its later steps
    conv, again = _request("agent one", doc)
    assert asyncio.run(cs.mark(conv, again, 10_000)) is None


def test_tool_outputs_marks_on_first_sight_and_skips_long_prompts(
    monkeypatch, tmp_path
):
    cs = _chat_spans(monkeypatch, tmp_path, "tool_outputs")
    conv, inp = _request("agent one", "a document that is a span at once")
    assert asyncio.run(cs.mark(conv, dict(inp), len(inp["prompt_token_ids"]))) is None
    assert asyncio.run(cs.mark(conv, inp, 10_000)) is not None


def test_sights_sync_between_processes_through_the_file(tmp_path):
    told = []
    a = spans.Sights(str(tmp_path / "s.log"), lambda d, h: told.append((d, h)))
    b = spans.Sights(str(tmp_path / "s.log"))
    assert a.recurring("h1", "doc") is False
    for _ in range(100):
        if b._seen:
            break
        time.sleep(0.05)
    assert b.recurring("h2", "doc") is True
    assert len(told) == 1


def test_a_peer_that_boots_later_still_gets_the_message(monkeypatch, tmp_path):
    import http.server
    import socket
    import threading

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("VLLM_V1_SPANS_PEERS", f"http://127.0.0.1:{port}")
    cs = _chat_spans(monkeypatch, tmp_path, "recurring")
    cs._tell("/v1/spans/seen", {"doc": "d", "history": "h"}, 5)  # refused

    got = []

    class Peer(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            got.append(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", port), Peer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for _ in range(100):
        if got:
            break
        time.sleep(0.05)
    server.shutdown()
    assert got == [b'{"doc": "d", "history": "h"}']
