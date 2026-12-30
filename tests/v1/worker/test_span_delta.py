# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpanDelta: the correction math (pure, no engine)."""

import torch

from vllm.v1.worker.span_delta import (
    FIT_LAYER,
    DeltaModel,
    SpanDeltaStore,
    blend,
    parse,
    rep_weights,
)


def _kv(layers=4):
    torch.manual_seed(0)
    return [torch.randn(3, 2, 16, 2, 8) for _ in range(layers)]


def test_fixed_alpha():
    base, anchor = _kv(), _kv()
    anchor = [a + 1 for a in anchor]
    assert all(torch.equal(h, b) for h, b in zip(blend(base, [anchor], "0")[0], base))
    for h, a in zip(blend(base, [anchor], "1")[0], anchor):
        assert torch.allclose(h, a, atol=1e-5)


def test_fit_recovers_scale_per_k_and_v():
    base = _kv()
    delta = [torch.randn_like(b) for b in base]
    anchor = [b + d for b, d in zip(base, delta)]
    scale = torch.tensor([0.3, 0.8]).view(1, 2, 1, 1, 1)  # K and V move differently
    target = [b + scale * d for b, d in zip(base, delta)]
    for mode in ("global", "token", "oracle"):
        hat, left = blend(base, [anchor], mode, target)
        assert torch.equal(hat[FIT_LAYER], target[FIT_LAYER]) or mode == "oracle"
        assert max(max(x) for x in left) < 1e-3, mode
    # the anchor's KV as is leaves the unscaled part of the move
    assert blend(base, [anchor], "1", target)[1][-1][0] > 1.0


def test_lsq_recovers_a_mix_of_two_anchors():
    base = _kv()
    d1, d2 = ([torch.randn_like(b) for b in base] for _ in range(2))
    a1 = [b + d for b, d in zip(base, d1)]
    a2 = [b + d for b, d in zip(base, d2)]
    target = [b + 0.7 * x - 0.2 * y for b, x, y in zip(base, d1, d2)]
    left = blend(base, [a1, a2], "lsq", target)[1]
    assert max(max(x) for x in left) < 1e-2
    hat = blend(base, [a1, a2], "weights", weights=[0.5, 0.5])[0]
    assert torch.allclose(hat[2], base[2] + 0.5 * d1[2] + 0.5 * d2[2], atol=1e-5)


def test_rep_weights():
    t = torch.tensor([1.0, 0.0])
    reps = [torch.tensor([1.0, 0.1]), torch.tensor([0.0, 1.0])]
    assert rep_weights(t, reps, "mean") == [0.5, 0.5]
    assert rep_weights(t, reps, "near") == [1.0, 0.0]
    w = rep_weights(t, reps, "knn")
    assert w[0] > 0.9 and abs(sum(w) - 1) < 1e-6


def test_global4_takes_the_worst_blocks_from_the_target():
    base = [torch.randn(6, 2, 16, 2, 8) for _ in range(4)]
    delta = [torch.randn_like(b) for b in base]
    anchor = [b + d for b, d in zip(base, delta)]
    target = [b + d for b, d in zip(base, delta)]
    for t in target:
        t[4] += 5  # one block the anchor does not explain
    hat = blend(base, [anchor], "global4", target)[0]
    assert torch.equal(hat[3][4], target[3][4]) and torch.equal(hat[3][0], target[3][0])


def test_learned_recovers_a_linear_map():
    torch.manual_seed(1)
    mix = torch.randn(8, 8) * 0.3
    def pair():
        base = [torch.randn(3, 2, 16, 2, 8) for _ in range(4)]
        delta = [torch.randn_like(b) for b in base]
        anchor = [b + d for b, d in zip(base, delta)]
        target = [b + d @ mix for b, d in zip(base, delta)]
        return base, anchor, target
    model = DeltaModel()
    for _ in range(4):
        model.add(*pair())
    base, anchor, target = pair()
    left = blend(base, [anchor], "learned", target, model=model)[1]
    assert max(max(x) for x in left[FIT_LAYER + 1 :]) < 0.1
    assert blend(base, [anchor], "1", target)[1][-1][0] > 0.5


def test_learned_with_mixed_head_layouts():
    torch.manual_seed(2)
    shapes = [(3, 2, 16, 2, 8), (3, 2, 16, 4, 4), (3, 2, 16, 2, 8), (3, 2, 16, 4, 4)]
    base, anchor, target = ([torch.randn(s) for s in shapes] for _ in range(3))
    model = DeltaModel()
    model.add(base, anchor, target)
    hat = blend(base, [anchor], "learned", target, model=model)[0]
    assert [h.shape for h in hat] == [torch.Size(s) for s in shapes]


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
    assert parse("a,b:0:32:knn:tgt") == ("a,b", 0, 32, ["knn", "tgt"])
    assert parse("anc:16:48:global:tgt") == ("anc", 16, 48, ["global", "tgt"])
