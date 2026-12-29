# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPANS: the API server marks tool documents of a chat request as spans.

The rendered prompt is re-laid so every span starts and ends on a KV block
boundary, the span positions go to the engine in the sampling params, and each
new span's warmed KV blocks are copied to the other engines of the deployment:
the other data-parallel ranks of this server and the servers listed in
VLLM_V1_SPANS_PEERS. No separate proxy is needed.
"""

import asyncio
import hashlib
import json
import os
import queue
import tempfile
import threading
import time
import urllib.request
from collections import OrderedDict
from http import HTTPStatus

from fastapi import APIRouter, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from vllm import envs
from vllm.logger import init_logger
from vllm.sampling_params import SamplingParams

logger = init_logger(__name__)

MODES = ("tool_outputs", "recurring", "foreign")


def pad_tokens(tokens: list[int], pad: int, bs: int) -> list[int]:
    """Pad to a block multiple; the pad goes before the last token."""
    if not tokens or len(tokens) % bs == 0:
        return tokens
    return tokens[:-1] + [pad] * (bs - len(tokens) % bs) + tokens[-1:]


def find(hay: list[int], needle: list[int], lo: int, hi: int) -> int:
    first, n, i = needle[0], len(needle), lo
    while True:
        try:
            i = hay.index(first, i, hi - n + 1)
        except ValueError:
            return -1
        if hay[i : i + n] == needle:
            return i
        i += 1


def json_values(obj, fields):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in fields and isinstance(v, str):
                yield v
            else:
                yield from json_values(v, fields)
    elif isinstance(obj, list):
        for v in obj:
            yield from json_values(v, fields)


def _text(content) -> str:
    if isinstance(content, list):
        return "".join(p.get("text") or "" for p in content if isinstance(p, dict))
    return content or ""


def history_digests(conversation) -> dict[int, str]:
    """Digest of the messages before each tool message."""
    h, out = hashlib.sha1(), {}
    for m, x in enumerate(conversation):
        if x.get("role") == "tool":
            out[m] = h.hexdigest()
        # generated ids are left out: the same history must give the same digest
        calls = [c.get("function") for c in x.get("tool_calls") or ()]
        h.update(
            json.dumps(
                [x.get("role"), _text(x.get("content")), calls], default=str
            ).encode()
        )
    return out


def documents(conversation, fields: set[str]):
    """(message index, text) of every tool document: the whole tool output, or
    with fields each listed JSON string value as it is written inside the JSON."""
    for m, x in enumerate(conversation):
        if x.get("role") != "tool":
            continue
        text = _text(x.get("content"))
        if not fields:
            yield m, text
            continue
        try:
            obj = json.loads(text)
        except ValueError:
            continue
        for v in json_values(obj, fields):
            yield m, json.dumps(v)[1:-1]


def layout(full: list[int], ranges: list[tuple[int, int]], bs: int, pad: int):
    """Pad every chunk before the tail to a block multiple. Returns the token
    ids and the (start, end) of each span in them."""
    out: list[int] = []
    spans, cur = [], 0
    for s, e in ranges:
        out += pad_tokens(full[cur:s], pad, bs)
        start = len(out)
        out += pad_tokens(full[s:e], pad, bs)
        spans.append((start, len(out)))
        cur = e
    return out + full[cur:], spans


class Sights:
    """Which histories each document arrived after. A document is a span once it
    arrives after a second history: another agent, or another position.

    A request only reads the local dicts. A background thread syncs them with
    the other API server processes of this server through one append-only file
    and reports first sights to the peers.
    Ceiling: the dicts and the file grow for the process lifetime; an LRU is the
    upgrade path.
    """

    def __init__(self, path: str, tell=None):
        self._decided: dict[tuple[str, str], bool] = {}
        self._seen: dict[str, set[str]] = {}
        self._tell, self._path = tell, path
        self._q: queue.Queue = queue.Queue()
        open(path, "a").close()
        threading.Thread(target=self._sync_forever, daemon=True).start()

    def _sync_forever(self):
        with open(self._path, "a") as out, open(self._path) as inp:
            while True:
                try:
                    try:
                        e = self._q.get(timeout=0.1)
                        tell = e.pop("tell", False)
                        out.write(json.dumps(e) + "\n")
                        out.flush()
                        if tell and self._tell:
                            self._tell(e["doc"], e["history"])
                    except queue.Empty:
                        pass
                    while True:
                        pos, line = inp.tell(), inp.readline()
                        if not line.endswith("\n"):
                            inp.seek(pos)  # nothing new, or a line being written
                            break
                        e = json.loads(line)
                        self._seen.setdefault(e["doc"], set()).add(e["history"])
                        if "span" in e:
                            key = (e["history"], e["doc"])
                            self._decided.setdefault(key, e["span"])
                except Exception as e:
                    logger.warning("SPANS: sight sync failed, retrying: %s", e)
                    time.sleep(1)

    def recurring(self, history: str, text: str) -> bool:
        key = (history, hashlib.sha1(text.encode()).hexdigest())
        if key in self._decided:
            return self._decided[key]
        # decided once per (history, document): a session keeps its token layout
        seen = self._seen.setdefault(key[1], set())
        span = self._decided[key] = any(h != history for h in seen)
        first = history not in seen
        seen.add(history)
        self._q.put({"doc": key[1], "history": history, "span": span, "tell": first})
        return span

    def peer_seen(self, doc: str, history: str) -> None:
        self._seen.setdefault(doc, set()).add(history)
        self._q.put({"doc": doc, "history": history})


class ChatSpans:
    def __init__(self, engine_client, renderer):
        mode = envs.VLLM_V1_SPANS_CHAT
        if mode not in MODES:
            raise ValueError(f"VLLM_V1_SPANS_CHAT must be one of {MODES}, got {mode!r}")
        self.pad = envs.VLLM_V1_SPANS_PAD_TOKEN
        if self.pad < 0:
            raise ValueError("VLLM_V1_SPANS_CHAT needs VLLM_V1_SPANS_PAD_TOKEN")
        self.engine_client, self.renderer = engine_client, renderer
        self.bs = engine_client.vllm_config.cache_config.block_size
        self.fields = {f for f in envs.VLLM_V1_SPANS_CHAT_FIELDS.split(",") if f}
        self.min_tokens = envs.VLLM_V1_SPANS_CHAT_MIN_TOKENS
        self.peers = [
            u.rstrip("/") for u in envs.VLLM_V1_SPANS_PEERS.split(",") if u.strip()
        ]
        self.sights = None
        if mode == "recurring":
            # the API server processes of one server share a parent
            path = f"vllm_span_sights_{os.getppid()}.log"
            self.sights = Sights(
                os.path.join(tempfile.gettempdir(), path),
                lambda doc, history: self._tell(
                    "/v1/spans/seen", {"doc": doc, "history": history}, 5
                ),
            )
        # foreign: tool_outputs, and a new span is first read inside other conversations
        self.reads = max(1, envs.VLLM_V1_SPANS_DELTA_ANCHORS) if mode == "foreign" else 0
        self._convs: OrderedDict[str, tuple[list[int], list]] = OrderedDict()
        # one entry per distinct span, never dropped; upgrade to an LRU if it grows
        self._read: dict[bytes, asyncio.Future] = {}
        self._share_kv = envs.VLLM_V1_SPANS_SHARE_KV
        self._shared: set[str] = set()
        self._tasks: set[asyncio.Task] = set()
        self._tok: OrderedDict[str, list[int]] = OrderedDict()

    async def _inner(self, text: str) -> list[int]:
        """The document's tokens without two edge tokens on each side, which
        BPE may merge with its surroundings: the same span tokens anywhere."""
        key = hashlib.sha1(text.encode()).hexdigest()
        ids = self._tok.get(key)
        if ids is None:
            tok = self.renderer.get_async_tokenizer()
            ids = list(await tok.encode(text, add_special_tokens=False))[2:-2]
            self._tok[key] = ids
            if len(self._tok) > 4096:
                self._tok.popitem(last=False)
        return ids

    async def mark(self, conversation, engine_input, max_model_len: int):
        """Re-lay the prompt of engine_input around its spans. Returns the
        sampling extra args and the span bounds, or None when nothing is a span."""
        if engine_input.get("type") != "token":
            return None
        full = list(engine_input["prompt_token_ids"])
        digests = history_digests(conversation) if self.sights else {}
        ranges, cur, seen = [], 0, set()
        for m, doc in documents(conversation, self.fields):
            inner = await self._inner(doc)
            if len(inner) <= self.min_tokens:
                continue
            i = find(full, inner, cur, len(full))
            if i < 0:
                continue
            cur = i + len(inner)
            if self.sights and not self.sights.recurring(digests[m], doc):
                continue  # first sight of this document: it stays in context
            if doc in seen or cur == len(full):
                continue  # an earlier copy in this prompt is exact in-context KV
            seen.add(doc)
            ranges.append((i, cur))
        ids, spans = layout(full, ranges, self.bs, self.pad)
        if not ranges or len(ids) >= max_model_len:
            ids, spans = full, []
        if self.reads:
            await self._foreign(conversation, engine_input, ids, spans, max_model_len)
        if not spans:
            return None
        engine_input["prompt_token_ids"] = ids
        starts = [s for s, _ in spans]
        extra = {
            "span_starts": starts,
            "cross_span_starts": [e for _, e in spans if e not in starts],
        }
        if envs.VLLM_V1_SPANS_QCFUSE_QUERY_TOKEN_IDS:
            # the engine holds the scoring sentence; it reads at each span end
            extra["qcfuse_query_starts"] = [e for _, e in spans]
            extra["spanfuse_query_stripped"] = True
        return extra, spans

    async def _foreign(self, conversation, engine_input, ids, spans, max_len):
        """Read each new span of this prompt inside other conversations first,
        so the reader's own read reuses a copy that a foreign context encoded."""
        head = [_text(x.get("content")) for x in conversation[:2]]
        me = hashlib.sha1(json.dumps(head).encode()).hexdigest()
        for s, e in spans:
            key = hashlib.sha1(str(ids[s:e]).encode()).digest()
            if key not in self._read:
                self._read[key] = asyncio.ensure_future(
                    self._read_in(me, engine_input, ids[s:e], max_len)
                )
            await self._read[key]
        self._convs[me] = (ids, spans)
        self._convs.move_to_end(me)
        if len(self._convs) > 64:
            self._convs.popitem(last=False)

    async def _read_in(self, me: str, engine_input, block: list[int], max_len: int):
        done = 0
        # newest first: its KV is the likeliest to be cached still
        for conv in [c for c in reversed(self._convs) if c != me]:
            if done == self.reads:
                break
            f_ids, f_spans = self._convs[conv]
            n = len(f_ids) // self.bs * self.bs
            ids = f_ids[:n] + block + (f_ids[n:] or [self.pad])
            if len(ids) >= max_len:
                continue
            starts = [s for s, _ in f_spans] + [n]
            ends = [e for _, e in f_spans] + [n + len(block)]
            extra = {
                "span_starts": starts,
                "cross_span_starts": [e for e in ends if e not in starts],
            }
            rid = f"span-foreign-{hashlib.sha1(str(ids).encode()).hexdigest()[:16]}"
            async for _ in self.engine_client.generate(
                {**engine_input, "prompt_token_ids": ids},
                SamplingParams(max_tokens=1, extra_args=extra),
                rid,
            ):
                pass
            done += 1
        logger.info(
            "SPANS foreign read: %d span tokens in %d of %d other conversations",
            len(block), done, self.reads,
        )

    # ------------------------------------------------------------ KV sharing

    def _engines(self) -> list:
        core = getattr(self.engine_client, "engine_core", None)
        return list(getattr(core, "core_engines", None) or [None])

    async def _rpc(self, engine, method: str, *args) -> dict:
        method = "span_share_" + method
        if engine is None:
            out = await self.engine_client.collective_rpc(method, args=args)
        else:
            # one engine, where collective_rpc of a data-parallel client asks all
            out = await self.engine_client.engine_core._call_utility_async(
                "collective_rpc", method, None, args, {}, engine=engine
            )
        return out[0]

    def _tell(self, path: str, body: dict, timeout: float) -> None:
        headers = {"Content-Type": "application/json"}
        if envs.VLLM_API_KEY:
            headers["Authorization"] = f"Bearer {envs.VLLM_API_KEY}"
        for u in self.peers:
            try:
                req = urllib.request.Request(
                    u + path, json.dumps(body).encode(), headers
                )
                urllib.request.urlopen(req, timeout=timeout).close()
            except Exception as e:
                logger.warning("SPANS: peer %s%s failed: %s", u, path, e)

    def share(self, ids: list[int], spans: list[tuple[int, int]]) -> None:
        """Copy every span not shared yet to the other engines, off the request."""
        engines = self._engines()
        if not self._share_kv or (len(engines) < 2 and not self.peers):
            return
        for s, e in spans:
            tokens = ids[s:e]
            key = hashlib.sha1(str(tokens).encode()).hexdigest()
            if key not in self._shared:
                self._shared.add(key)
                task = asyncio.create_task(self._share(key, tokens, engines))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)

    async def _share(self, key: str, tokens: list[int], engines: list) -> None:
        try:
            # the engine that serves the request warms the span alone first
            for _ in range(600):
                for origin in engines:
                    out = await self._rpc(origin, "export", key, tokens)
                    if out["state"] != "cold":
                        break
                if out["state"] != "cold":
                    break
                await asyncio.sleep(1)
            if out["state"] != "ready":
                logger.warning("SPANS: span %s not shared: %s", key, out["state"])
                self._shared.discard(key)
                return
            body = {"key": key, "tokens": tokens, "hosts": out["hosts"]}
            await asyncio.gather(
                *(self._import(e, body) for e in engines if e is not origin),
                asyncio.to_thread(self._tell, "/v1/spans/copy", body, 300),
            )
        except Exception as e:
            logger.warning("SPANS: span %s share failed: %r", key, e)
            self._shared.discard(key)

    async def _import(self, engine, body: dict) -> dict:
        t0 = time.time()
        out = await self._rpc(
            engine, "import_begin", body["key"], body["tokens"], body["hosts"]
        )
        while out["state"] in ("started", "pending"):
            await asyncio.sleep(0.05)
            out = await self._rpc(engine, "import_commit", body["key"])
        logger.info(
            "SPANS: span %s copy %s: %d tokens, %.3f s",
            body["key"],
            out["state"],
            len(body["tokens"]),
            time.time() - t0,
        )
        return out

    async def peer_copy(self, body: dict) -> list[dict]:
        """A peer warmed this span: pull its blocks into every local engine."""
        if body["key"] in self._shared:
            return [{"state": "have"}]
        self._shared.add(body["key"])
        return await asyncio.gather(*(self._import(e, body) for e in self._engines()))


# ------------------------------------------------------------------ peer routes


class SeenBody(BaseModel):
    doc: str = Field(pattern=r"^[0-9a-f]{40}$")
    history: str = Field(pattern=r"^[0-9a-f]{40}$")


class CopyBody(BaseModel):
    key: str = Field(pattern=r"^[0-9a-f]{40}$")
    tokens: list[int]
    hosts: list[str] = Field(min_length=1)


router = APIRouter()


def _spans(request: Request) -> ChatSpans:
    chat = getattr(request.app.state, "openai_serving_chat", None)
    if chat is None or chat.spans is None:
        raise HTTPException(HTTPStatus.NOT_FOUND.value, "chat spans are off")
    return chat.spans


@router.post("/v1/spans/seen")
async def spans_seen(body: SeenBody, raw_request: Request):
    spans = _spans(raw_request)
    if spans.sights is not None:
        spans.sights.peer_seen(body.doc, body.history)
    return {}


@router.post("/v1/spans/copy")
async def spans_copy(body: CopyBody, raw_request: Request):
    return await _spans(raw_request).peer_copy(body.model_dump())


def attach_router(app: FastAPI):
    app.include_router(router)
