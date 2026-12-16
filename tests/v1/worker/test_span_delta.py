# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpanDelta: the correction math (pure, no engine)."""

import torch

from vllm.v1.worker.span_delta import FIT_LAYER, SpanDeltaStore, blend, parse


def _kv(layers=4):
    torch.manual_seed(0)
    return [torch.randn(3, 2, 16, 2, 8) for _ in range(layers)]


def test_fixed_alpha():
    base, anchor = _kv(), _kv()
    anchor = [a + 1 for a in anchor]
    assert all(torch.equal(h, b) for h, b in zip(blend(base, anchor, "0")[0], base))
    for h, a in zip(blend(base, anchor, "1")[0], anchor):
        assert torch.allclose(h, a, atol=1e-5)


def test_fit_recovers_scale_per_k_and_v():
    base = _kv()
    delta = [torch.randn_like(b) for b in base]
    anchor = [b + d for b, d in zip(base, delta)]
    scale = torch.tensor([0.3, 0.8]).view(1, 2, 1, 1, 1)  # K and V move differently
    target = [b + scale * d for b, d in zip(base, delta)]
    for mode in ("global", "token", "oracle"):
        hat, left = blend(base, anchor, mode, target)
        assert torch.equal(hat[FIT_LAYER], target[FIT_LAYER]) or mode == "oracle"
        assert max(max(x) for x in left) < 1e-3, mode
    # the anchor's KV as is leaves the unscaled part of the move
    assert blend(base, anchor, "1", target)[1][-1][0] > 1.0


def test_store_patches_only_its_blocks():
    cache = [torch.randn(8, 2, 16, 2, 8) for _ in range(3)]
    before = [c.clone() for c in cache]
    store = SpanDeltaStore()
    src, dst = torch.tensor([5, 6]), torch.tensor([1, 2])
    store.snap("a", cache, src)
    store.patch(cache, dst, "a", "1", None)
    for c, b in zip(cache, before):
        assert torch.allclose(c[dst], b[src], atol=1e-5)
        keep = [0, 3, 4, 5, 6, 7]
        assert torch.equal(c[keep], b[keep])


def test_parse():
    assert parse("anc:16:48:global:tgt") == ("anc", 16, 48, ["global", "tgt"])
