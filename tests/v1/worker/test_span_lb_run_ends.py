# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPANS: lb words carry where each key's same-lb run ends (pure, no engine)."""

import random
from types import SimpleNamespace

import numpy as np

from vllm.v1.worker.gpu_model_runner import (
    SPANS_FULLQ,
    SPANS_LB_MASK,
    _lb_words,
    _paint_span_lb,
    _span_lb_geom,
    compute_span_lb_regions,
)


def _check_runs(words: np.ndarray, lb: np.ndarray):
    n = len(lb)
    assert ((words & 0xFFFFFFFF) == lb).all()
    L = lb & SPANS_LB_MASK
    for p in range(n):
        end = int(words[p] >> 32) or n
        assert end > p
        assert (L[p : min(end, n)] == L[p]).all()


def test_incremental_paint_matches_regions():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randrange(1, 400)
        spans = sorted(rng.sample(range(0, 512, 16), rng.randrange(1, 6)))
        crosses = rng.sample(range(1, 520), rng.randrange(0, 4))
        gap = rng.random() < 0.3
        req = SimpleNamespace(
            sampling_params=SimpleNamespace(
                extra_args={"span_starts": spans, "cross_span_starts": crosses}
            ),
            is_gap_recompute=gap,
        )
        lb = np.zeros(n, dtype=np.int32)
        for s, e, v in compute_span_lb_regions(spans, crosses, n):
            lb[s:e] = v | (SPANS_FULLQ if gap else 0)
        words, a = np.full(n, -1, dtype=np.int64), 0
        while a < n:  # grow the row in steps, as chunked prefill and decode do
            b = min(n, a + rng.randrange(1, 64))
            if not _paint_span_lb(_span_lb_geom(req), a, b, words, 0):
                words[a:b] = 0
            a = b
        _check_runs(words, lb)


def test_packed_words_two_requests():
    rng = np.random.default_rng(0)
    lb = np.repeat(rng.integers(0, 4, 40) * 16, rng.integers(1, 9, 40)).astype(np.int32)
    lb[5:9] |= SPANS_FULLQ
    cut = len(lb) // 3
    words = _lb_words(lb, np.array([0, cut, len(lb)], dtype=np.int32))
    _check_runs(words[:cut], lb[:cut])
    _check_runs(words[cut:], lb[cut:])
