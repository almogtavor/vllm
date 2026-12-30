import vllm.envs as envs
from tests.v1.core.test_prefix_caching import (
    Request,
    SamplingParams,
    get_request_block_hasher,
    make_kv_cache_config_hybrid_model,
    make_kv_cache_manager,
    sha256,
)
from vllm.v1.core.kv_cache_utils import PrefixHitSource, init_none_hash


def test_span_computed_under_a_prefix_reads_as_exact_for_that_prefix(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_V1_SPANS_ENABLED", True)
    init_none_hash(sha256)
    bs = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config_hybrid_model(bs, 256, sliding_window_blocks=4),
        max_model_len=8192,
        hash_block_size=bs,
    )
    manager.coordinator.spanfuse_only = True

    def req(rid, toks, seed=True):
        sp = SamplingParams(
            max_tokens=200,
            extra_args={
                "span_starts": [5 * bs],
                "cross_span_starts": [10 * bs],
                "spans_seed": seed,
            },
        )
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
    assert a.pic_token_ranges == [(5 * bs, 10 * bs)]
    blocks, n = manager.get_computed_blocks(a)
    manager.allocate_slots(a, a.num_tokens - n, n, blocks)
    a.num_computed_tokens = a.num_tokens
    manager.free(a)
    # the same session's next step: its own span is exact, not a shared copy
    b = req("b", base + list(range(9000, 9040)))
    manager.get_computed_blocks(b)
    assert all(s == PrefixHitSource.PD for s in b.prefix_hit_sources[5:10])
    # another prefix reading the same span text gets the shared copy
    c = req("c", list(range(5000, 5000 + 5 * bs)) + base[5 * bs :])
    manager.get_computed_blocks(c)
    assert all(s == PrefixHitSource.PIC for s in c.prefix_hit_sources[5:10])
    # without seed mode an in-span plain hit stays a shared copy
    d = req("d", base + list(range(9000, 9040)), seed=False)
    manager.get_computed_blocks(d)
    assert all(s == PrefixHitSource.PIC for s in d.prefix_hit_sources[5:10])
    # c recomputes the span itself: its next step reads its own copy, not a's
    blocks, n = manager.get_computed_blocks(c)
    manager.allocate_slots(c, c.num_tokens, 0, manager.empty_kv_cache_blocks)
    c.num_computed_tokens = c.num_tokens
    manager.free(c)
    e = req("e", list(c.prompt_token_ids) + list(range(9000, 9040)))
    manager.get_computed_blocks(e)
    assert all(s == PrefixHitSource.PD for s in e.prefix_hit_sources[5:10])
    # and a's session still reads a's copy
    f = req("f", base + list(range(9000, 9040)))
    manager.get_computed_blocks(f)
    assert all(s == PrefixHitSource.PD for s in f.prefix_hit_sources[5:10])
