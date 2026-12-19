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
ALPHA_MAX = 2.0
KNN_TAU = 0.5  # softmax temperature over distance / mean distance
RIDGE = 1e-2  # DeltaModel ridge, as a share of the mean feature power
PRE_BLOCKS = 16  # prefix blocks pooled into the prefix representation


def fit_alpha(
    d_target: torch.Tensor, d_anchor: torch.Tensor, per_token: bool
) -> torch.Tensor:
    """Least-squares scale of d_anchor onto d_target, separately for K and V.

    Both are (blocks, 2, block_size, heads, dim); dim 1 holds K and V."""
    dims = (3, 4) if per_token else (0, 2, 3, 4)
    num = (d_target * d_anchor).sum(dims, keepdim=True)
    den = (d_anchor * d_anchor).sum(dims, keepdim=True)
    return (num / (den + 1e-6)).clamp_(0.0, ALPHA_MAX)


def fit_weights(d_target: torch.Tensor, ds: list[torch.Tensor]) -> list[torch.Tensor]:
    """Least-squares weight of every anchor delta onto d_target, for K and V."""
    dims = (0, 2, 3, 4)
    g = torch.stack([torch.stack([(x * y).sum(dims) for y in ds]) for x in ds])
    r = torch.stack([(d_target * x).sum(dims) for x in ds])
    g, r = g.permute(2, 0, 1).double(), r.T.double().unsqueeze(-1)
    ridge = 1e-3 * g.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None]
    w = torch.linalg.solve(g + ridge * torch.eye(len(ds), device=g.device), r)
    return [w[:, j, 0].float().view(1, 2, 1, 1, 1) for j in range(len(ds))]


def rep_weights(target: torch.Tensor, reps: list[torch.Tensor], mode: str) -> list[float]:
    """Anchor weights from the prefix representations: "mean" is uniform, "near"
    takes the closest anchor, "knn" is a softmax over scale-free cosine distance."""
    n = len(reps)
    if mode == "mean":
        return [1.0 / n] * n
    dist = torch.stack(
        [1 - torch.cosine_similarity(target, r, dim=0) for r in reps]
    )
    if mode == "near":
        return [float(j == int(dist.argmin())) for j in range(n)]
    return torch.softmax(-dist / (KNN_TAU * dist.mean() + 1e-12), 0).tolist()


def _heads(t: torch.Tensor) -> torch.Tensor:
    """(blocks, 2, block_size, heads, dim) -> (2, heads, tokens, dim)"""
    return t.permute(1, 3, 0, 2, 4).reshape(2, t.shape[3], -1, t.shape[4])


def _feat(d_anchor: torch.Tensor, d_early: torch.Tensor) -> torch.Tensor:
    """Per head features; a layer whose head layout differs from FIT_LAYER gets
    the early delta of all heads, flattened."""
    a, e = _heads(d_anchor), _heads(d_early)
    if e.shape[1] != a.shape[1]:
        e = e.transpose(1, 2).flatten(2)[:, None].expand(-1, a.shape[1], -1, -1)
    return torch.cat([a, e], -1)


class DeltaModel:
    """SpanDelta-Learned: per layer, per K and V and per head, a ridge map from
    [the anchor's delta, the reader's own FIT_LAYER delta] to the reader's delta."""

    def __init__(self) -> None:
        self.xx: dict[int, torch.Tensor] = {}
        self.xy: dict[int, torch.Tensor] = {}
        self.w: dict[int, torch.Tensor] = {}

    def add(self, base, anchor, target) -> None:
        early = target[FIT_LAYER].float() - base[FIT_LAYER].float()
        for i in range(FIT_LAYER + 1, len(base)):
            b = base[i].float()
            x = _feat(anchor[i].float() - b, early)
            y = _heads(target[i].float() - b)
            xx, xy = (x.mT @ x).cpu().double(), (x.mT @ y).cpu().double()
            self.xx[i] = self.xx.get(i, 0) + xx
            self.xy[i] = self.xy.get(i, 0) + xy
        self.w.clear()

    def predict(self, i: int, d_anchor: torch.Tensor, d_early: torch.Tensor):
        dev = d_anchor.device
        if i not in self.w:
            xx = self.xx[i]
            lam = RIDGE * xx.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
            eye = torch.eye(xx.shape[-1], dtype=xx.dtype)
            self.w[i] = torch.linalg.solve(xx + lam * eye, self.xy[i]).float()
        y = _feat(d_anchor, d_early) @ self.w[i].to(dev)
        nb, _, bs, h, d = d_anchor.shape
        return y.reshape(2, h, nb, bs, d).permute(2, 0, 3, 1, 4)


def blend_layers(base, anchors, mode: str, target=None, weights=None, model=None):
    """Yield per layer the corrected KV and the (K, V) error left over as a
    share of the base error (None without a target). base, target and every
    anchor are indexed by layer, so one layer at a time sits on the device.

    mode: a number is a fixed alpha on the first anchor (1 = its KV as is);
    "weights" sums the anchor deltas with the given weights (SpanDelta-KNN);
    "global", "token" (first anchor) and "lsq" (all anchors) fit the scale on
    FIT_LAYER against the target, which then supplies the layers up to it;
    "global4" also takes the first block and the 3 blocks that fit worst from
    the target; "learned" applies a DeltaModel; "oracle" fits every layer on
    its own target and is an upper bound.
    """
    fitted = mode in ("global", "token", "lsq", "global4", "learned")
    if (fitted or mode == "oracle") and target is None:
        raise ValueError(f"SpanDelta mode {mode!r} needs a target")
    w, fill, early = weights, None, None
    if fitted:
        b = base[FIT_LAYER].float()
        early = target[FIT_LAYER].float() - b  # type: ignore[index]
        ds = [a[FIT_LAYER].float() - b for a in anchors]
        if mode == "lsq":
            w = fit_weights(early, ds)
        elif mode != "learned":
            w = [fit_alpha(early, ds[0], mode == "token")]
        if mode == "global4":
            err = (early - w[0] * ds[0]).pow(2).sum((1, 2, 3, 4))
            err[0] = float("inf")
            fill = err.topk(min(4, len(err))).indices
        del ds
    elif mode not in ("oracle", "weights"):
        w = [float(mode)]
    for i in range(len(base)):
        b0 = base[i]
        b = b0.float()
        t = None if target is None else target[i].float()
        if fitted and i <= FIT_LAYER:
            hat = t
        elif mode == "learned":
            hat = b + model.predict(i, anchors[0][i].float() - b, early)
        elif mode == "oracle":
            d = anchors[0][i].float() - b
            hat = b + fit_alpha(t - b, d, False) * d
        else:
            hat = b.clone()
            for a, x in zip(anchors, w):
                hat += x * (a[i].float() - b)
        if fill is not None:
            hat[fill] = t[fill]
        r = None
        if t is not None:
            den = (t - b).pow(2).sum((0, 2, 3, 4)) + 1e-6
            r = ((hat - t).pow(2).sum((0, 2, 3, 4)) / den).sqrt()
            r = (r[0].item(), r[1].item())
        yield hat.to(b0.dtype), r


def blend(base, anchors, mode: str, target=None, weights=None, model=None):
    """All layers of blend_layers at once."""
    out = list(blend_layers(base, anchors, mode, target, weights, model))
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
        self.reps: dict[str, torch.Tensor] = {}
        self.models: dict[str, DeltaModel] = {}

    def snap(self, name: str, kv_caches: list[torch.Tensor], blocks, pre=None) -> None:
        self.snaps[name] = [kv[blocks].cpu() for kv in kv_caches]
        if pre is not None and len(pre):
            # prefix representation: mean V of its last tokens at a middle layer
            v = kv_caches[len(kv_caches) // 2][pre][:, 1].float()
            self.reps[name] = v.mean((0, 1)).flatten().cpu()
        logger.info("SpanDelta snap %s: %d blocks", name, len(blocks))

    def fit(self, model: str, anchor: str, target: str, base: str, dev) -> None:
        """Add one (anchor, reader) pair of a span to a DeltaModel's training set."""
        def on(name):
            return _OnDevice(self.snaps[name], lambda t: t.to(dev))

        self.models.setdefault(model, DeltaModel()).add(on(base), on(anchor), on(target))
        logger.info("SpanDelta fit %s: %s -> %s", model, anchor, target)

    def patch(
        self,
        kv_caches: list[torch.Tensor],
        blocks,
        anchors: str,
        mode: str,
        target: str | None,
    ) -> None:
        dev = kv_caches[0].device
        def move(t):
            return t.to(dev)

        names = anchors.split(",")
        weights = model = None
        if mode in ("knn", "mean", "near"):
            weights = rep_weights(
                self.reps[target], [self.reps[n] for n in names], mode  # type: ignore[index]
            )
            logger.info("SpanDelta weights %s: %s", mode, [round(x, 3) for x in weights])
            mode = "weights"
        elif mode.startswith("learned="):
            mode, model = "learned", self.models[mode.split("=", 1)[1]]
        base = _OnDevice(kv_caches, lambda kv: kv[blocks])
        tgt = None if target is None else _OnDevice(self.snaps[target], move)
        ancs = [_OnDevice(self.snaps[n], move) for n in names]
        left = []
        for kv, (h, r) in zip(
            kv_caches, blend_layers(base, ancs, mode, tgt, weights, model)
        ):
            kv[blocks] = h
            if r is not None:
                left.append(r)
        tail = left[FIT_LAYER + 1 :]
        if tail:
            k = sum(x for x, _ in tail) / len(tail)
            v = sum(x for _, x in tail) / len(tail)
            logger.info(
                "SpanDelta patch %s mode=%s: error left K %.3f V %.3f",
                anchors, mode, k, v,
            )


def parse(spec: str) -> tuple[str, int, int, list[str]]:
    """name:start:end[:more] with token bounds on block edges."""
    name, a, c, *rest = str(spec).split(":")
    return name, int(a), int(c), rest
