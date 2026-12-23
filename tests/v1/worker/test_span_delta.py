# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpanDelta: the correction math (pure, no engine)."""

import torch

from vllm.v1.worker.span_delta import (
    FIT_LAYER,
    SpanDeltaStore,
    blend,
    parse,
    rep_weights,
    serve,
)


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


def test_knn_serve_blends_toward_the_nearest_prefix():
    torch.manual_seed(0)
    kv = [torch.randn(12, 2, 16, 2, 8) for _ in range(4)]
    # blocks 0-1 / 2-3: two copies' prefixes; 4 / 5: their span copies; 6: dst
    reps: dict = {}
    serve(kv, [("rep", 1, [0, 1]), ("rep", 2, [2, 3])], reps)
    kv[2][7:9] = kv[2][0:2]  # the reader's prefix equals the first copy's
    serve(kv, [("blend", [6], [[4], [5]], [1, 2], [7, 8])], reps)
    w = rep_weights(reps[1], [reps[1], reps[2]])
    assert w[0] > 0.8 and abs(sum(w) - 1) < 1e-6
    for layer in kv:
        assert torch.allclose(layer[6], w[0] * layer[4] + w[1] * layer[5], atol=1e-5)
    # a copy encoded without context has no representation and carries no delta
    serve(kv, [("blend", [6], [[4], [5]], [1, -1], [7, 8])], reps)
    assert torch.allclose(kv[0][6], kv[0][4], atol=1e-5)
    serve(kv, [("blend", [6], [[4], [5], [9]], [1, 2, -1], [7, 8])], reps)
    assert torch.allclose(kv[0][6], w[0] * kv[0][4] + w[1] * kv[0][5], atol=1e-5)
    # no representation at all: the plain mean
    serve(kv, [("blend", [6], [[4], [5]], [-1, -2], [7, 8])], reps)
    assert torch.allclose(kv[0][6], (kv[0][4] + kv[0][5]) / 2, atol=1e-5)


def test_knn_serve_reads_prefix_from_given_layers():
    torch.manual_seed(0)
    kv = [torch.randn(12, 2, 16, 2, 8) for _ in range(4)]
    kv[2][[0, 1, 2, 3, 7, 8]] = 0  # a sliding-window layer holds no prefix blocks
    kv[1][7:9] = kv[1][0:2]
    reps: dict = {}
    serve(kv, [("rep", 1, [0, 1]), ("rep", 2, [2, 3])], reps, [kv[1]])
    serve(kv, [("blend", [6], [[4], [5]], [1, 2], [7, 8])], reps, [kv[1]])
    assert not torch.allclose(kv[0][6], (kv[0][4] + kv[0][5]) / 2, atol=1e-3)


def test_knn_blend_is_closer_than_static_and_the_plain_mean():
    torch.manual_seed(0)
    kv = [torch.randn(12, 2, 16, 2, 8) for _ in range(4)]
    base = [layer[9].clone() for layer in kv]
    d1 = [torch.randn_like(b) for b in base]
    d2 = [torch.randn_like(b) for b in base]
    for layer, b, x, y in zip(kv, base, d1, d2):
        layer[4], layer[5] = b + x, b + y
    reps: dict = {}
    serve(kv, [("rep", 1, [0, 1]), ("rep", 2, [2, 3])], reps)
    # the reader's context is mostly the second copy's
    kv[2][7:9] = 0.2 * kv[2][0:2] + 0.8 * kv[2][2:4]
    serve(kv, [("blend", [6], [[4], [5]], [1, 2], [7, 8])], reps)
    for layer, b, x, y in zip(kv, base, d1, d2):
        truth = b + 0.2 * x + 0.8 * y
        knn = (layer[6] - truth).norm()
        mean = ((layer[4] + layer[5]) / 2 - truth).norm()
        static = (layer[4] - truth).norm()
        assert knn < mean < static


def test_knn_weights_agree_across_tp_head_shards():
    torch.manual_seed(0)
    target, reps = torch.randn(32), [torch.randn(32) for _ in range(3)]
    shards = [(target[i:j], [r[i:j] for r in reps]) for i, j in ((0, 16), (16, 32))]
    alone = [rep_weights(t, r) for t, r in shards]
    assert max(abs(a - b) for a, b in zip(*alone)) > 1e-3
    parts: list = []
    for t, r in shards:
        rep_weights(t, r, lambda s: parts.append(s) or s)
    total = parts[0] + parts[1]
    whole = rep_weights(target, reps)
    for t, r in shards:
        w = rep_weights(t, r, lambda s: total)
        assert max(abs(a - b) for a, b in zip(w, whole)) < 1e-6
