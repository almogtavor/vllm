# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPANS: copy the warmed KV blocks of a span from one engine to another.

The origin engine snapshots the span-local blocks on every TP worker and serves
them over HTTP; each TP worker of the importing engine pulls its own shard into
blocks the scheduler reserved, and the scheduler then caches them under the
span's plain block hashes and pins them. No token is recomputed.

Under hybrid KV a span holds one block per group for every block of tokens;
the copy carries them all, ordered by token block and then by group.

Ceiling: an unauthenticated in-cluster port per TP worker, at most KEEP exported
spans held in host memory per worker.
"""

import io
import socket
import threading
import time
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from vllm.logger import init_logger
from vllm.utils.hashing import get_hash_fn_by_name
from vllm.v1.core.kv_cache_utils import hash_block_tokens

logger = init_logger(__name__)

KEEP = 64

# ---------------------------------------------------------------- TP worker side

_exports: "OrderedDict[str, list[torch.Tensor]]" = OrderedDict()
_imports: dict[str, str] = {}  # key -> "pending" | "done" | "failed: ..."
_server: ThreadingHTTPServer | None = None


def _rank(worker) -> int:
    return getattr(worker, "worker", worker).rank


def _layers(worker):
    """(tensor, block axis) of every distinct KV tensor of this worker."""
    runner = getattr(worker, "worker", worker).model_runner
    n = runner.cache_config.num_gpu_blocks
    seen, out = set(), []
    for t in runner.kv_caches:
        if not isinstance(t, torch.Tensor) or t.data_ptr() in seen:
            continue
        seen.add(t.data_ptr())
        out.append((t, 0 if t.shape[0] == n else 1))
    return out


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        key, _, idx = self.path.lstrip("/").partition("?")
        parts = _exports.get(key)
        if parts is None:
            self.send_error(404)
            return
        rows = torch.tensor([int(i) for i in idx.split(",")])
        buf = io.BytesIO()
        torch.save([p.index_select(0, rows) for p in parts], buf)
        self.send_response(200)
        self.send_header("Content-Length", str(buf.tell()))
        self.end_headers()
        self.wfile.write(buf.getbuffer())

    def log_message(self, *a):
        pass


def worker_export(worker, key: str, block_ids: list[int]) -> str:
    """Snapshot the span's blocks to host memory and serve them; returns host:port."""
    global _server
    if _server is None:
        # an ephemeral port: several engines may share one host
        _server = ThreadingHTTPServer(("0.0.0.0", 0), _Handler)
        threading.Thread(target=_server.serve_forever, daemon=True).start()
    if key not in _exports:
        _exports[key] = [
            t.index_select(ax, torch.tensor(block_ids, device=t.device))
            .movedim(ax, 0)
            .cpu()
            for t, ax in _layers(worker)
        ]
        while len(_exports) > KEEP:
            _exports.popitem(last=False)
    return f"{socket.gethostbyname(socket.gethostname())}:{_server.server_port}"


def _fetch(worker, key, hosts, rows, block_ids):
    try:
        t0 = time.time()
        url = f"http://{hosts[_rank(worker)]}/{key}?{','.join(map(str, rows))}"
        with urllib.request.urlopen(url, timeout=120) as r:
            raw = r.read()
        parts = torch.load(io.BytesIO(raw), weights_only=True)
        layers = _layers(worker)
        assert len(parts) == len(layers), (len(parts), len(layers))
        for (t, ax), p in zip(layers, parts):
            # the blocks are reserved and in no request's block table yet
            t.index_copy_(
                ax,
                torch.tensor(block_ids, device=t.device),
                p.to(t.device, t.dtype).movedim(0, ax),
            )
        if layers and layers[0][0].is_cuda:
            # this thread's current device is cuda:0, not the worker's GPU
            torch.cuda.synchronize(layers[0][0].device)
        _imports[key] = "done"
        logger.info(
            "SPANS: span %s shard pulled, %d blocks, %d bytes, %.3f s",
            key,
            len(rows),
            len(raw),
            time.time() - t0,
        )
    except Exception as e:
        _imports[key] = f"failed: {e!r}"


def worker_import(
    worker, key: str, hosts: list[str], rows: list[int], block_ids: list[int]
) -> None:
    """Pull this worker's shard in a thread, so decoding goes on meanwhile."""
    _imports[key] = "pending"
    threading.Thread(
        target=_fetch, args=(worker, key, hosts, rows, block_ids), daemon=True
    ).start()


def worker_import_state(worker, key: str) -> str:
    return _imports.get(key, "failed: unknown key")


# ---------------------------------------------------------------- scheduler side

# key -> (reserved blocks, their (hash, group id))
_pending: dict[str, tuple[list, list]] = {}


def span_hashes(core, tokens: list[int]) -> list:
    """Plain block hashes of a span, chained from the span start as the request
    block hasher chains them."""
    bs = core.scheduler.block_size
    fn = get_hash_fn_by_name(core.vllm_config.cache_config.prefix_caching_hash_algo)
    out, prev = [], None
    for i in range(0, len(tokens) // bs * bs, bs):
        prev = hash_block_tokens(
            fn, prev, tokens[i : i + bs], None, is_span_start=i == 0
        )
        out.append(prev)
    return out


def _pool(core):
    manager = core.scheduler.kv_cache_manager
    return manager.block_pool, len(manager.coordinator.single_type_managers)


def export(core, key: str, tokens: list[int]) -> dict:
    """Origin: snapshot the span's warmed blocks on every TP worker."""
    pool, groups = _pool(core)
    per_hash = [
        pool.get_cached_block(h, list(range(groups)))
        for h in span_hashes(core, tokens)
    ]
    if not per_hash or None in per_hash:
        return {"state": "cold"}
    ids = [b.block_id for blocks in per_hash for b in blocks]
    hosts = core.model_executor.collective_rpc(worker_export, args=(key, ids))
    return {"state": "ready", "hosts": hosts, "blocks": len(ids)}


def import_begin(core, key: str, tokens: list[int], hosts: list[str]) -> dict:
    """Importer: reserve blocks for the span's missing blocks and start the pull."""
    if key in _pending:
        return {"state": "started"}
    pool, groups = _pool(core)
    slots = [(h, g) for h in span_hashes(core, tokens) for g in range(groups)]
    rows = [
        i for i, (h, g) in enumerate(slots) if pool.get_cached_block(h, [g]) is None
    ]
    if not rows:
        return {"state": "have"}
    # never unpin a span to make room for another one
    if pool.get_num_free_blocks() < len(rows):
        return {"state": "full"}
    blocks = pool.get_new_blocks(len(rows))
    _pending[key] = (blocks, [slots[i] for i in rows])
    core.model_executor.collective_rpc(
        worker_import, args=(key, hosts, rows, [b.block_id for b in blocks])
    )
    return {"state": "started", "blocks": len(rows)}


def import_commit(core, key: str) -> dict:
    """Importer: once every TP worker holds its shard, cache and pin the blocks."""
    if key not in _pending:
        return {"state": "failed: unknown key"}
    states = core.model_executor.collective_rpc(worker_import_state, args=(key,))
    if "pending" in states:
        return {"state": "pending"}
    blocks, slots = _pending.pop(key)
    pool, _ = _pool(core)
    bad = [s for s in states if s != "done"]
    pinned = 0
    if not bad:
        for blk, (h, g) in zip(blocks, slots, strict=True):
            pool.cache_blocks_under_hashes([blk], [h], g)
        pinned = pool.pin_blocks(blocks)
    pool.free_blocks(blocks)  # the pin holds its own reference
    if bad:
        logger.warning("SPANS: span %s import failed: %s", key, bad[0])
        return {"state": bad[0]}
    logger.info(
        "SPANS: span %s imported, %d blocks copied, %d pinned",
        key,
        len(blocks),
        pinned,
    )
    return {"state": "done", "blocks": len(blocks), "pinned": pinned}
