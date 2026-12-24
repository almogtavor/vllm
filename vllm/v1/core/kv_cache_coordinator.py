# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import NamedTuple

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    BlockHashListWithBlockSize,
    KVCacheBlock,
    PrefixHitSource,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

logger = init_logger(__name__)


DELTA_BLEND = b"\x01"  # key suffix of a reader's blended span copy
DELTA_MAX_ROUNDS = 32  # blended or anchored spans per request, the rest stay seeded


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None:
        return

    # Retention only sparsifies sliding-window checkpoints for now; every other
    # manager (full attention, Mamba, chunked-local) caches densely and
    # ignores it to be conservative.
    # TODO: Support Mamba/linear attention.
    if not any(
        isinstance(g.kv_cache_spec, SlidingWindowSpec)
        for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            "VLLM_PREFIX_CACHE_RETENTION_INTERVAL is set but this model has "
            "no sliding-window KV cache group, so retention has no effect. "
            "Unset it (the feature only applies to sliding-window attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"VLLM_PREFIX_CACHE_RETENTION_INTERVAL ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


class KVCacheCoordinator(ABC):
    """
    Coordinate the KV cache of different KV cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.enable_caching = enable_caching
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.kv_cache_spec.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
        self.scheduler_block_size = scheduler_block_size

        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
        )
        # SPANDELTA-KNN: plain hash of a span's last block -> its in-context copies
        self.delta_anchors: dict[BlockHash, list[tuple]] = {}
        self.delta_step = self.delta_reps = 0
        # SPANS: set by the scheduler when SpanFuse is the gap policy
        self.spanfuse_only = False

        # KV cache group indices that get the EAGLE last-block drop.
        self.eagle_group_ids: set[int] = {
            i for i, g in enumerate(kv_cache_config.kv_cache_groups) if g.is_eagle_group
        }
        # Conservatively fall back to flag all groups when no group is flagged.
        if use_eagle and not self.eagle_group_ids:
            self.eagle_group_ids = set(range(len(kv_cache_config.kv_cache_groups)))

        self.single_type_managers = tuple(
            get_manager_for_kv_cache_spec(
                kv_cache_spec=kv_cache_group.kv_cache_spec,
                max_num_batched_tokens=max_num_batched_tokens,
                max_model_len=max_model_len,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                pcp_world_size=pcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )

        # A positive retention interval must be a multiple of the base hit granularity
        # (``scheduler_block_size``) to land on real cache-hit boundaries.
        # 0 = keep only the latest replay boundary; None = dense;
        self.retention_interval = envs.VLLM_PREFIX_CACHE_RETENTION_INTERVAL
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
    ) -> int:
        """
        Get the number of blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.

        Returns:
            The number of blocks to allocate.
        """
        num_blocks_to_allocate = 0
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
            else:
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                )
        return num_blocks_to_allocate

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        """
        Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return

        # Two-phase allocation (issue #33775): first touch every group's local
        # cache-hit blocks, then allocate external blocks for every group. This
        # ensures an earlier group's external `get_new_blocks` cannot evict a
        # later group's not-yet-touched cache-hit blocks.
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens > 0:
            for manager in self.single_type_managers:
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
    ) -> tuple[list[KVCacheBlock], ...]:
        """
        Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.

        Returns:
            The new allocated blocks.
        """
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
            )
            for manager in self.single_type_managers
        )

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """
        Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).
        """
        for manager in self.single_type_managers:
            manager.cache_blocks(
                request,
                num_computed_tokens,
                retention_interval=self.retention_interval,
            )

    def free(self, request_id: str) -> None:
        """
        Free the blocks for the request.

        Args:
            request_id: The request ID.
        """
        for manager in self.single_type_managers:
            manager.free(request_id)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        """
        Pop the request's bookkeeping from all single-type managers and
        return its blocks without returning them to the block pool. The
        caller must eventually pass the returned blocks to
        `block_pool.free_blocks`, freeing them in reverse order (so that
        tail blocks are evicted first).

        Args:
            request_id: The request ID.

        Returns:
            The request's blocks in allocation order.
        """
        blocks: list[KVCacheBlock] = []
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request_id))
        return blocks

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        """
        Get the number of common prefix blocks for all requests with allocated
        KV cache for each kv cache group.

        Args:
            running_request_id: The request ID of any running request, used to
                identify the common prefix blocks.

        Returns:
            list[int]: The number of common prefix blocks for each kv cache group.
        """
        return [
            manager.get_num_common_prefix_blocks(running_request_id)
            for manager in self.single_type_managers
        ]

    def remove_skipped_blocks(
        self, request_id: str, total_computed_tokens: int
    ) -> None:
        """
        Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            total_computed_tokens: The total number of computed tokens, including
                local computed tokens and external computed tokens.
        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(request_id, total_computed_tokens)

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """
        Get the blocks for the request.
        """
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        pass

    def new_step_starts(self) -> None:
        """Called when a new step is started."""
        for manager in self.single_type_managers:
            manager.new_step_starts()

    def supports_dual_cache_hit(self) -> bool:
        """SPANS: the span lookup needs one block size in every group,
        full-attention and sliding-window groups only (at least one full),
        no CP and no EAGLE."""
        ms = self.single_type_managers
        return (
            any(isinstance(m, FullAttentionManager) for m in ms)
            and all(
                isinstance(m, (FullAttentionManager, SlidingWindowManager)) for m in ms
            )
            and len({m.block_size for m in ms}) == 1
            and all(m.dcp_world_size * m.pcp_world_size == 1 for m in ms)
            and not self.eagle_group_ids
        )

    def find_longest_cache_hit_dual(
        self,
        request: Request,
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, list[PrefixHitSource]]:
        """SPANS: `find_longest_cache_hit`, but a block at or after the first
        span start is looked up under its position-dependent (pd) key first,
        falling back to its plain key (labeled PIC: its KV may not match this
        prefix); also returns each block's hit source.
        Misses before the last hit become null MISS placeholders.
        Sliding-window groups need a block only when it can be recomputed (MISS,
        or PIC; under SpanFuse only PIC in a span with no pd hit) or such a block
        or the suffix lies within its window; a needed block they miss turns
        MISS in every group."""
        ms = self.single_type_managers
        full = [i for i, m in enumerate(ms) if isinstance(m, FullAttentionManager)]
        swa = [i for i, m in enumerate(ms) if isinstance(m, SlidingWindowManager)]
        null = self.block_pool.null_block
        bs = ms[0].block_size
        assert request.span_starts
        first = min(request.span_starts)
        computed: list[list[KVCacheBlock]] = [[] for _ in ms]
        sources: list[PrefixHitSource] = []
        keys: list[BlockHash | None] = []
        knn = envs.VLLM_V1_SPANS_DELTA_ANCHORS >= 2 and request.spanfuse_seed
        plain: set[int] = set()
        for i in range(min(max_cache_hit_length // bs, len(request.block_hashes))):
            in_span = i * bs >= first
            key, blocks, source = None, None, PrefixHitSource.PD
            if in_span and i < len(request.pd_block_hashes):
                key = request.pd_block_hashes[i]
                blocks = self.block_pool.get_cached_block(key, full)
                if blocks is None and knn:
                    # this reader's blended copy: repaired like any shared copy
                    key = BlockHash(key + DELTA_BLEND)
                    blocks = self.block_pool.get_cached_block(key, full)
                    source = PrefixHitSource.PIC
            if blocks is None:
                key = request.block_hashes[i]
                own = in_span and request.spanfuse_seed
                pd = request.pd_block_hashes[i] if own and i < len(request.pd_block_hashes) else None
                blocks = self.block_pool.get_cached_block(key, full, pd)
                source = PrefixHitSource.PD
                # a copy computed under this exact prefix is this prefix's own KV
                if in_span and not (
                    request.spanfuse_seed
                    and blocks is not None
                    and i < len(request.pd_block_hashes)
                    and blocks[0].seed_pd == request.pd_block_hashes[i]
                ):
                    source = PrefixHitSource.PIC
                    plain.add(i)
            if blocks is None:
                # a miss no longer ends the walk: hits behind it are kept
                key, blocks, source = None, [null] * len(full), PrefixHitSource.MISS
            for g, blk in zip(full, blocks):
                computed[g].append(blk)
            for g in swa:
                computed[g].append(null)
            if key is not None:
                # a later recompute point may fall within a window of this block
                self.block_pool.refresh_cached_block(key, swa)
            sources.append(source)
            keys.append(key)

        _w0 = [b for b, x in enumerate(sources) if x == PrefixHitSource.MISS]
        _wsrc = "".join(str(int(x))[0] for x in sources)

        def miss(b: int) -> None:
            for c in computed:
                c[b] = null
            sources[b], keys[b] = PrefixHitSource.MISS, None

        reach = max(
            (
                cdiv(m.sliding_window - 1, bs)
                for m in ms
                if isinstance(m, SlidingWindowManager)
            ),
            default=0,
        )
        changed = True
        while changed:
            changed = False
            if request.spanfuse_seed:
                # a span whose hits stop inside it (a shared header) is cold: seed it
                for s, e in request.pic_token_ranges:
                    end = min(len(sources), (e or request.num_tokens) // bs)
                    if s // bs < end and sources[end - 1] == PrefixHitSource.MISS:
                        if any(sources[b] != PrefixHitSource.MISS for b in range(s // bs, end)):
                            logger.info("SWADIAG collapse %s span=(%s,%s) end=%d n=%d src=%s", request.request_id, s, e, end, len(sources), "".join(str(int(x))[0] for x in sources[s // bs:end])[-80:])
                        for b in range(s // bs, end):
                            if sources[b] != PrefixHitSource.MISS:
                                miss(b)
            while sources and sources[-1] == PrefixHitSource.MISS:
                for c in computed:
                    c.pop()
                sources.pop()
                keys.pop()
            if not swa:
                break
            # right to left: the nearest block at or after b + 1 that is recomputed
            nxt = len(sources)
            # SpanFuse repairs a span once per prefix: its pd hit settles it
            stale: set[int] = set()
            if self.spanfuse_only:
                for s, e in request.pic_token_ranges:
                    end = (e or request.num_tokens) // bs
                    r = range(s // bs, min(len(sources), end))
                    if all(sources[x] != PrefixHitSource.PD for x in r):
                        stale.update(r)

            def redo(b: int) -> bool:
                return sources[b] == PrefixHitSource.MISS or (
                    sources[b] == PrefixHitSource.PIC
                    and (not self.spanfuse_only or b in stale)
                )

            for b in range(len(sources) - 1, -1, -1):
                src = sources[b]
                if src != PrefixHitSource.MISS and computed[swa[0]][b].is_null and (
                    redo(b) or nxt - b <= reach
                ):
                    key = keys[b]
                    assert key is not None
                    own = request.spanfuse_seed and src == PrefixHitSource.PD and b * bs >= first
                    pd = request.pd_block_hashes[b] if own and b < len(request.pd_block_hashes) else None
                    blocks = self.block_pool.get_cached_block(key, swa, pd)
                    if blocks is None:
                        if not changed:
                            alt = [k is not None and self.block_pool.get_cached_block(k, swa) is not None for k in (request.block_hashes[b], request.pd_block_hashes[b] if request.pd_block_hashes and b < len(request.pd_block_hashes) else None)]
                            logger.info("SWADIAG alt %s b=%d plain=%s pd=%s keyisplain=%s free=%d", request.request_id, b, alt[0], alt[1], key == request.block_hashes[b], self.block_pool.get_num_free_blocks())
                            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id as _mk
                            led = {"%s%d.g%d" % (nm, bb, g): self.block_pool._dg.get(_mk(kk, g), [])[-4:] for bb in (b - 1, b, b + 1) if 0 <= bb < len(request.block_hashes) for nm, kk in (("p", request.block_hashes[bb]), ("d", request.pd_block_hashes[bb] if request.pd_block_hashes and bb < len(request.pd_block_hashes) else None)) if kk is not None for g in (full[0], swa[0])}
                            logger.info("SWADIAG ledger %s b=%d now=%d %s", request.request_id, b, self.block_pool._dn, led)
                            logger.info("SWADIAG swamiss %s b=%d src=%s redo=%s nxt=%d n=%d first=%d stale=%d ranges=%s walkmiss=%s walk=%s", request.request_id, b, src, redo(b), nxt, len(sources), first // bs, len(stale), request.pic_token_ranges[:6], _w0[:6], _wsrc[:700])
                        miss(b)
                        changed = True
                    else:
                        for g, blk in zip(swa, blocks):
                            computed[g][b] = blk
                if redo(b):
                    nxt = b
        if (
            request.spanfuse_seed
            and not request.spanfuse_otf_warmed
            and PrefixHitSource.MISS in sources
            and any(
                s >= len(sources) * bs
                and s % bs == 0
                and (e or request.num_tokens) // bs * bs > s
                for s, e in request.pic_token_ranges
            )
        ):
            # a cold span ahead is encoded in context: everything from the first hole is recomputed
            cut = sources.index(PrefixHitSource.MISS)
            from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id as _mk2
            _b = _w0[0] if _w0 else cut
            _led = {"%s%d.g%d" % (nm, bb, g): self.block_pool._dg.get(_mk2(kk, g), [])[-4:] for bb in (_b - 1, _b, _b + 1) if 0 <= bb < len(request.block_hashes) for nm, kk in (("p", request.block_hashes[bb]), ("d", request.pd_block_hashes[bb] if request.pd_block_hashes and bb < len(request.pd_block_hashes) else None)) if kk is not None for g in ([full[0]] + list(swa[:1]))}
            logger.info("SWADIAG cut %s cut=%d n=%d walkmiss=%d walkfirst=%s first=%d now=%d free=%d ranges=%s walk=%s led=%s", request.request_id, cut, len(sources), len(_w0), _w0[:4], first // bs, self.block_pool._dn, self.block_pool.get_num_free_blocks(), [(a // bs, (z or request.num_tokens) // bs) for a, z in request.pic_token_ranges][:40], _wsrc[:700], _led)
            for c in computed:
                del c[cut:]
            del sources[cut:]
        request.delta_role = None
        if knn:
            self._delta_classify(request, computed, sources, plain, bs)
        if swa:
            # SPANS: sliding-window blocks from here on stay held while the prompt runs
            src_nonpd = [b for b, s in enumerate(sources) if s != PrefixHitSource.PD]
            request.span_swa_floor = src_nonpd[0] * bs if src_nonpd else None
        return tuple(computed), len(sources) * bs, sources

    def _delta_classify(
        self,
        request: Request,
        computed: list[list[KVCacheBlock]],
        sources: list[PrefixHitSource],
        plain: set[int],
        bs: int,
    ) -> None:
        """SPANDELTA-KNN: plan the first span that hit a shared plain copy and
        cut the lookup there. Until DELTA_ANCHORS - 1 other readers hold an
        in-context copy this reader encodes one too ("anchor"); later readers
        get the weighted mean of all copies ("blend")."""
        if request.spanfuse_otf_warmed or request.delta_rounds >= DELTA_MAX_ROUNDS:
            return
        for s, e in sorted(request.pic_token_ranges, key=lambda r: r[0]):
            lo, hi = s // bs, (e or request.num_tokens) // bs
            if s % bs or hi <= lo:
                continue
            if hi > min(len(sources), len(request.pd_block_hashes)):
                return
            if not all(
                b in plain and sources[b] == PrefixHitSource.PIC for b in range(lo, hi)
            ):
                continue
            # new text right before the span is computed first; other holes are not planned
            cut = lo
            while cut and sources[cut - 1] == PrefixHitSource.MISS:
                cut -= 1
            if PrefixHitSource.MISS in sources[:cut]:
                return
            # a copy is the span's blocks in every KV cache group, group by group
            blks = [b for c in computed for b in c[lo:hi]]
            if any(b.is_null for b in blks):
                continue
            ents = self.delta_anchors.get(request.block_hashes[hi - 1], [])
            ents[:] = [
                x for x in ents if all(b.block_hash == h for b, h in zip(x[0], x[1]))
            ]
            a0 = next(
                (x for x in ents if all(a is b for a, b in zip(x[0], blks))), None
            )
            # the plain copy is this reader's own, or is written only this step
            if a0 and (
                a0[2] == request.pd_block_hashes[hi - 1] or a0[4] == self.delta_step
            ):
                continue
            others = [x for x in ents if x is not a0]
            ready = [x for x in others if x[4] != self.delta_step]
            if len(others) < envs.VLLM_V1_SPANS_DELTA_ANCHORS - 1:
                request.delta_role = ("anchor", s, hi * bs)
            elif ready:
                request.delta_role = (
                    "blend",
                    s,
                    hi * bs,
                    [blks] + [x[0] for x in ready],
                    [a0[3] if a0 else -1] + [x[3] for x in ready],
                )
            else:
                continue
            for c in computed:
                del c[cut:]
            del sources[cut:]
            return

    def delta_register(self, request: Request, blks: list[KVCacheBlock], hi: int) -> int:
        """SPANDELTA-KNN: record an in-context copy of the span ending at block
        hi; returns the id its prefix representation is stored under."""
        # crude bound on dead keys; ceiling 4096 spans, upgrade to an LRU if hit
        if len(self.delta_anchors) > 4096:
            self.delta_anchors.clear()
        self.delta_reps += 1
        self.delta_anchors.setdefault(request.block_hashes[hi - 1], []).append(
            (
                blks,
                [b.block_hash for b in blks],
                request.pd_block_hashes[hi - 1],
                self.delta_reps,
                self.delta_step,
            )
        )
        return self.delta_reps


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """
    KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        return [0] * self.num_single_type_manager

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        self.kv_cache_spec = self.kv_cache_config.kv_cache_groups[0].kv_cache_spec
        self.block_size = self.kv_cache_spec.block_size
        self.dcp_world_size = dcp_world_size
        self.pcp_world_size = pcp_world_size
        if dcp_world_size > 1:
            self.block_size *= dcp_world_size
        if pcp_world_size > 1:
            self.block_size *= pcp_world_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )
        # Single group; useless but just set ``use_eagle`` for consistency regardless.
        self.single_type_managers[0].use_eagle = 0 in self.eagle_group_ids

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        hit_blocks = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            kv_cache_spec=self.kv_cache_spec,
            drop_eagle_block=0 in self.eagle_group_ids,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            pcp_world_size=self.pcp_world_size,
        )
        return hit_blocks, len(hit_blocks[0]) * self.block_size


class SpecGroup(NamedTuple):
    """KV cache groups that share one spec, batched together for a single
    cache-hit lookup.

    ``use_eagle`` is True iff any member group is an EAGLE/MTP group. Members
    sharing a spec are cached and looked up jointly, so the EAGLE last-block drop
    is necessarily decided for the whole spec group.
    """

    spec: KVCacheSpec
    group_ids: list[int]
    manager_cls: type[SingleTypeKVCacheManager]
    use_eagle: bool


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """
    KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_num_batched_tokens: int,
        use_eagle: bool,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        pcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        assert all(
            g.kv_cache_spec.block_size % hash_block_size == 0
            for g in kv_cache_config.kv_cache_groups
        ), "block_size must be divisible by hash_block_size"
        assert dcp_world_size == 1, "DCP not support hybrid attn now."
        assert pcp_world_size == 1, "PCP not support hybrid attn now."
        # SPANS: the span lookup's block size (it requires one size in every group)
        self.block_size = self.scheduler_block_size
        self.verify_and_split_kv_cache_groups()

    def verify_and_split_kv_cache_groups(self) -> None:
        """
        Groups KV cache groups by their spec type for efficient batch processing
        during cache hit lookup.
        """
        self.attention_groups: list[SpecGroup] = []
        for i, g in enumerate(self.kv_cache_config.kv_cache_groups):
            manager_cls = self.single_type_managers[i].__class__
            spec = g.kv_cache_spec
            use_eagle = i in self.eagle_group_ids

            # Try to find an existing group with the same spec
            for idx, group in enumerate(self.attention_groups):
                if group.spec == spec:
                    assert manager_cls is group.manager_cls, (
                        "Expected same manager class for identical KV cache specs."
                    )
                    group.group_ids.append(i)
                    if use_eagle and not group.use_eagle:
                        self.attention_groups[idx] = group._replace(use_eagle=True)
                    break
            else:
                self.attention_groups.append(
                    SpecGroup(spec, [i], manager_cls, use_eagle)
                )

        assert len(self.attention_groups) > 1, (
            "HybridKVCacheCoordinator requires at least two attention groups."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not isinstance(g.spec, FullAttentionSpec)
        )

        # Propagate the eagle bit to each manager (default to ``use_eagle=False``).
        for group in self.attention_groups:
            if group.use_eagle:
                for gid in group.group_ids:
                    self.single_type_managers[gid].use_eagle = True

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        # Cache hits in this coordinator are always a multiple of
        # ``scheduler_block_size`` tokens (see ``find_longest_cache_hit``).
        # Within an aligned region, SWA groups may only consult a subset of blocks
        # per ``scheduler_block_size``-segment so the unused blocks also stay
        # out of the prefix-cache hash map.
        aligned_num_computed_tokens = (
            num_computed_tokens // self.scheduler_block_size * self.scheduler_block_size
        )
        for manager in self.single_type_managers:
            num_tokens_to_cache = aligned_num_computed_tokens
            # EAGLE groups match one block past each aligned boundary and drop
            # it, so make that lookahead block eligible to be cached.
            if manager.use_eagle and aligned_num_computed_tokens > 0:
                num_tokens_to_cache = min(
                    num_computed_tokens,
                    aligned_num_computed_tokens + manager.block_size,
                )
            # The manager already knows the fine hit granularity
            # (``scheduler_block_size``); retention is passed separately so it
            # can keep both the coarse segment tails and the fine replay
            # boundary (which needs the fine value).
            manager.cache_blocks(
                request,
                num_tokens_to_cache,
                retention_interval=self.retention_interval,
            )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """
        Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the longest cache hit.
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0].spec, FullAttentionSpec
        )

        # Attention-group indices whose EAGLE drop is verified at the current
        # ``curr_hit_length``. Each eagle group applies the drop at most once
        # per candidate length (see issue #32802).
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (spec, group_ids, manager_cls, use_eagle) in enumerate(
                self.attention_groups
            ):
                cached_blocks = hit_blocks_by_group[group_ids[0]]
                if isinstance(spec, FullAttentionSpec) and cached_blocks is not None:
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    curr_hit_length = (
                        curr_hit_length // spec.block_size * spec.block_size
                    )
                    continue

                drop_eagle_block = use_eagle and idx not in eagle_verified

                _max_length = curr_hit_length
                if drop_eagle_block:
                    # Eagle needs to match one more block and then pop the last.
                    _max_length = min(
                        curr_hit_length + spec.block_size, max_cache_hit_length
                    )
                hit_blocks = manager_cls.find_longest_cache_hit(
                    block_hashes=_get_block_hashes(spec),
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.block_pool,
                    kv_cache_spec=spec,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=self.scheduler_block_size,
                )
                _new_hit_length = len(hit_blocks[0]) * spec.block_size
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    # length shrunk; invalidate previous eagle verifications
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate full attention blocks to final hit_length (if present)
        first_group = self.attention_groups[0]
        if isinstance(first_group.spec, FullAttentionSpec):
            num_blocks = hit_length // first_group.spec.block_size
            for group_id in first_group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]

        # Uncached shared prefix detection: If any attn. group cached a longer prefix
        # than the current prefix, it is an uncached common prefix across requests:
        self.num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        return tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        ), hit_length

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)
        """

        def _get_block_hashes(kv_cache_spec: KVCacheSpec) -> BlockHashList:
            if kv_cache_spec.block_size == self.hash_block_size:
                return block_hashes
            return BlockHashListWithBlockSize(
                block_hashes, self.hash_block_size, kv_cache_spec.block_size
            )

        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups

        for spec, group_ids, manager_cls, use_eagle in self.attention_groups:
            blocks = manager_cls.find_longest_cache_hit(
                block_hashes=_get_block_hashes(spec),
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=self.block_pool,
                kv_cache_spec=spec,
                drop_eagle_block=use_eagle,
                alignment_tokens=self.scheduler_block_size,
            )
            group_hit = len(blocks[0]) * spec.block_size
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_num_batched_tokens: int,
    use_eagle: bool,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    pcp_world_size: int,
    scheduler_block_size: int,
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_num_batched_tokens,
            use_eagle,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            pcp_world_size=pcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_num_batched_tokens,
        use_eagle,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        pcp_world_size=pcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
    )
