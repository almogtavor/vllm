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


def fit_alpha(
    d_target: torch.Tensor, d_anchor: torch.Tensor, per_token: bool
) -> torch.Tensor:
    """Least-squares scale of d_anchor onto d_target, separately for K and V.

    Both are (blocks, 2, block_size, heads, dim); dim 1 holds K and V."""
    dims = (3, 4) if per_token else (0, 2, 3, 4)
    num = (d_target * d_anchor).sum(dims, keepdim=True)
    den = (d_anchor * d_anchor).sum(dims, keepdim=True)
    return (num / (den + 1e-6)).clamp_(0.0, ALPHA_MAX)


def blend(
    base: list[torch.Tensor],
    anchor: list[torch.Tensor],
    mode: str,
    target: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[tuple[float, float]]]:
    """Corrected KV per layer, and per layer the (K, V) error left over as a
    share of the base error (only with a target).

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
    out, left = [], []
    for i, (b0, a0) in enumerate(zip(base, anchor)):
        b, d = b0.float(), a0.float() - b0.float()
        t = None if target is None else target[i].float()
        if mode == "oracle":
            alpha = fit_alpha(t - b, d, False)
        hat = t if fitted and i <= FIT_LAYER else b + alpha * d
        out.append(hat.to(b0.dtype))
        if t is not None:
            den = (t - b).pow(2).sum((0, 2, 3, 4)) + 1e-6
            r = ((hat - t).pow(2).sum((0, 2, 3, 4)) / den).sqrt()
            left.append((r[0].item(), r[1].item()))
    return out, left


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
        base = [kv[blocks] for kv in kv_caches]
        tgt = None if target is None else [t.to(dev) for t in self.snaps[target]]
        hat, left = blend(base, [a.to(dev) for a in self.snaps[anchor]], mode, tgt)
        for kv, h in zip(kv_caches, hat):
            kv[blocks] = h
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
