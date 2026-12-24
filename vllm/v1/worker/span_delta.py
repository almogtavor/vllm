# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SpanDelta: correct a span's context-free KV with the move an earlier reader saw.

An anchor reader encoded the span in its own context, so anchor - base is one
measured context effect. A later reader gets base + alpha * (anchor - base).
Span keys are cached at span-relative RoPE positions, so the three share one
coordinate system and the sum needs no rotation.
"""

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

FIT_LAYER = 1  # first layer whose KV depends on the context
KNN_TAU = 0.5  # softmax temperature, relative to the mean distance
MAX_REPS = 8192
ALPHA_MAX = 2.0


def rep_weights(
    target: torch.Tensor, reps: list[torch.Tensor], reduce=None
) -> list[float]:
    """Softmax weights by cosine closeness of the reader's prefix to each copy's.
    reduce sums the products over TP head shards, so every worker agrees."""
    r = torch.stack(reps)
    s = torch.stack([r @ target, (r * r).sum(1), (target @ target).expand(len(r))])
    if reduce is not None:
        s = reduce(s)
    dist = 1 - s[0] / (s[1] * s[2]).sqrt().clamp_min(1e-8)
    return torch.softmax(-dist / (KNN_TAU * dist.mean() + 1e-12), 0).tolist()


def serve(
    kv_caches, ops: list[tuple], reps: dict, rep_layers=None, reduce=None
) -> None:
    """SPANDELTA-KNN serving. ("rep", id, prefix blocks) stores a copy's prefix
    representation; ("blend", dst, copies, rep ids, prefix blocks) writes the
    weighted mean of a span's in-context copies into dst. Copies sit at
    span-relative positions, so they are averaged without rotation."""
    if not ops:
        return
    # prefix block ids come from a full-attention group, so read them there
    rep_layers = rep_layers or kv_caches
    mid = rep_layers[len(rep_layers) // 2]
    blocks_first = mid.dim() == 5 and mid.shape[1] == 2

    def rep(ids):
        # mean V of the prefix blocks, middle layer
        if not ids or not blocks_first:
            return None
        return mid[ids][:, 1].float().mean((0, 1)).flatten()

    for op in ops:
        if op[0] == "rep":
            reps[op[1]] = rep(op[2])
            if len(reps) > MAX_REPS:
                del reps[next(iter(reps))]
            continue
        _, dst, copies, ids, pre = op
        target, known = rep(pre), [reps.get(i) for i in ids]
        have = [j for j, r in enumerate(known) if r is not None]
        knn = target is not None and len(have) >= 2
        # a copy without a prefix was encoded without context: it carries no delta
        w = [0.0] * len(copies) if have else [1 / len(copies)] * len(copies)
        wk = rep_weights(target, [known[j] for j in have], reduce) if knn else None
        for n, j in enumerate(have):
            w[j] = wk[n] if knn else 1 / len(have)
        seen = set()
        for layer in kv_caches:
            if id(layer) in seen:
                continue
            seen.add(id(layer))
            acc = sum(wj * layer[c].float() for wj, c in zip(w, copies))
            layer[dst] = acc.to(layer.dtype)
        logger.info(
            "SpanDelta: %d blocks blended, weights %s%s",
            len(dst),
            [round(x, 3) for x in w],
            ""
            if knn and len(have) == len(copies)
            else f" (no prefix representation: reader {target is None},"
            f" copies {[i for i, r in zip(ids, known) if r is None]},"
            f" of them stored empty {[i for i in ids if i in reps and reps[i] is None]})",
        )


def fit_alpha(
    d_target: torch.Tensor, d_anchor: torch.Tensor, per_token: bool
) -> torch.Tensor:
    """Least-squares scale of d_anchor onto d_target, separately for K and V.

    Both are (blocks, 2, block_size, heads, dim); dim 1 holds K and V."""
    dims = (3, 4) if per_token else (0, 2, 3, 4)
    num = (d_target * d_anchor).sum(dims, keepdim=True)
    den = (d_anchor * d_anchor).sum(dims, keepdim=True)
    return (num / (den + 1e-6)).clamp_(0.0, ALPHA_MAX)


def blend_layers(base, anchor, mode: str, target=None):
    """Yield per layer the corrected KV and the (K, V) error left over as a
    share of the base error (None without a target). Inputs are indexed by
    layer, so a caller can keep only one layer on the device at a time.

    mode: a number is a fixed alpha (1 = the anchor's KV as is); "global" and
    "token" fit alpha on FIT_LAYER against the target, which then supplies that
    layer; "oracle" fits every layer on its own target and is an upper bound.
    """
    fitted = mode in ("global", "token")
    if (fitted or mode == "oracle") and target is None:
        raise ValueError(f"SpanDelta mode {mode!r} needs a target")
    alpha: torch.Tensor | float
    if fitted:
        b = base[FIT_LAYER].float()
        alpha = fit_alpha(
            target[FIT_LAYER].float() - b,  # type: ignore[index]
            anchor[FIT_LAYER].float() - b,
            mode == "token",
        )
    elif mode != "oracle":
        alpha = float(mode)
    for i in range(len(base)):
        b0 = base[i]
        b, d = b0.float(), anchor[i].float() - b0.float()
        t = None if target is None else target[i].float()
        if mode == "oracle":
            alpha = fit_alpha(t - b, d, False)
        hat = t if fitted and i <= FIT_LAYER else b + alpha * d
        r = None
        if t is not None:
            den = (t - b).pow(2).sum((0, 2, 3, 4)) + 1e-6
            r = ((hat - t).pow(2).sum((0, 2, 3, 4)) / den).sqrt()
            r = (r[0].item(), r[1].item())
        yield hat.to(b0.dtype), r


def blend(
    base: list[torch.Tensor],
    anchor: list[torch.Tensor],
    mode: str,
    target: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[tuple[float, float]]]:
    """All layers of blend_layers at once."""
    out = list(blend_layers(base, anchor, mode, target))
    return [h for h, _ in out], [r for _, r in out if r is not None]


class _OnDevice:
    """Layer list that moves one layer to the device when it is read."""

    def __init__(self, layers: list[torch.Tensor], pick) -> None:
        self.layers, self.pick = layers, pick

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.pick(self.layers[i])


class SpanDeltaStore:
    """Named KV snapshots of one worker, and the in-place span correction."""

    def __init__(self) -> None:
        self.snaps: dict[str, list[torch.Tensor]] = {}

    def snap(self, name: str, kv_caches: list[torch.Tensor], blocks) -> None:
        self.snaps[name] = [kv[blocks].cpu() for kv in kv_caches]
        logger.info("SpanDelta snap %s: %d blocks", name, len(blocks))

    def patch(
        self,
        kv_caches: list[torch.Tensor],
        blocks,
        anchor: str,
        mode: str,
        target: str | None,
    ) -> None:
        dev = kv_caches[0].device
        def move(t):
            return t.to(dev)

        base = _OnDevice(kv_caches, lambda kv: kv[blocks])
        tgt = None if target is None else _OnDevice(self.snaps[target], move)
        anc = _OnDevice(self.snaps[anchor], move)
        left = []
        for kv, (h, r) in zip(kv_caches, blend_layers(base, anc, mode, tgt)):
            kv[blocks] = h
            if r is not None:
                left.append(r)
        tail = left[FIT_LAYER + 1 :]
        if tail:
            k = sum(x for x, _ in tail) / len(tail)
            v = sum(x for _, x in tail) / len(tail)
            logger.info(
                "SpanDelta patch %s mode=%s: error left K %.3f V %.3f",
                anchor, mode, k, v,
            )


def parse(spec: str) -> tuple[str, int, int, list[str]]:
    """name:start:end[:more] with token bounds on block edges."""
    name, a, c, *rest = str(spec).split(":")
    return name, int(a), int(c), rest
