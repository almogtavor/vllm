import vllm.envs as envs
from tests.v1.core.test_prefix_caching import (
    Request,
    SamplingParams,
    get_request_block_hasher,
    make_kv_cache_config_hybrid_model,
    make_kv_cache_manager,
    sha256,
)
from vllm.v1.core.kv_cache_utils import init_none_hash, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager


def test_span_lookup_keeps_skipped_sliding_window_copies_young(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_V1_SPANS_ENABLED", True)
    init_none_hash(sha256)
    bs = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(bs, 256, sliding_window_blocks=4),
        max_model_len=8192,
        hash_block_size=bs,
    )
    manager.coordinator.spanfuse_only = True

    def req(rid, toks):
        sp = SamplingParams(max_tokens=200, extra_args={"span_starts": [5 * bs]})
        sp.update_from_generation_config({}, eos_token_id=100000)
        return Request(
            request_id=rid,
            prompt_token_ids=toks,
            sampling_params=sp,
            pooling_params=None,
            block_hasher=get_request_block_hasher(bs, sha256),
        )

    base = list(range(1000, 1000 + 14 * bs + 1))
    a = req("a", base)
    blocks, n = manager.get_computed_blocks(a)
    manager.allocate_slots(a, a.num_tokens - n, n, blocks)
    a.num_computed_tokens = a.num_tokens
    manager.free(a)
    pool = manager.block_pool
    swa = [
        i
        for i, m in enumerate(manager.coordinator.single_type_managers)
        if isinstance(m, SlidingWindowManager)
    ]
    # block 2 lies outside every window of the hit end, so the hit skips it
    key = make_block_hash_with_group_id(a.block_hashes[2], swa[0])
    old = pool.cached_block_hash_to_block.get_one_block(key)
    assert old is not None
    filler = pool.get_new_blocks(1)
    pool.free_blocks(filler)
    order = pool.free_block_queue.get_all_free_blocks()
    assert order.index(old) < order.index(filler[0])
    manager.get_computed_blocks(req("b", base + list(range(9000, 9040))))
    order = pool.free_block_queue.get_all_free_blocks()
    assert order.index(old) > order.index(filler[0])
