import pytest

import vllm.envs as envs
from tests.v1.core.test_prefix_caching import (
    Request,
    SamplingParams,
    get_request_block_hasher,
    make_kv_cache_config_hybrid_model,
    make_kv_cache_manager,
    sha256,
)
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager


@pytest.mark.parametrize("seed", [True, False])
@pytest.mark.parametrize("extra", [0, 15])
def test_generation_keeps_the_window_before_the_prompt_end(monkeypatch, seed, extra):
    monkeypatch.setattr(envs, "VLLM_V1_SPANS_ENABLED", True)
    monkeypatch.setattr(envs, "VLLM_V1_SPANS_SPANFUSE_SEED", seed)
    init_none_hash(sha256)
    bs = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(bs, 256, sliding_window_blocks=4),
        max_model_len=8192,
        hash_block_size=bs,
    )
    sp = SamplingParams(max_tokens=400)
    sp.update_from_generation_config({}, eos_token_id=100000)
    r = Request(
        request_id="a",
        prompt_token_ids=list(range(1000, 1000 + 14 * bs + extra)),
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(bs, sha256),
    )
    blocks, n = manager.get_computed_blocks(r)
    manager.allocate_slots(r, r.num_tokens - n, n, blocks)
    r.num_computed_tokens = r.num_tokens
    for _ in range(10 * bs):
        r.append_output_token_ids(7)
        manager.allocate_slots(r, 1, r.num_computed_tokens, None)
        r.num_computed_tokens += 1
    m = next(
        m
        for m in manager.coordinator.single_type_managers
        if isinstance(m, SlidingWindowManager)
    )
    held = [not b.is_null for b in m.req_to_blocks["a"][:14]]
    assert held[10:] == [seed] * 4
    assert not any(held[:9])
