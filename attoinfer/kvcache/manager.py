from dataclasses import dataclass, field

from attoinfer.engine.block_pool import BlockPool
from attoinfer.engine.sequence import Sequence
from attoinfer.kvcache.index import CacheIndex
from attoinfer.kvcache.layout import CacheKey, ChunkMeta, hash_chain, hash_tokens


@dataclass(slots=True)
class RemoteHit:
    tier: object
    meta: ChunkMeta
    storage_id: int
    destination: int
    nonprefix: bool = False


@dataclass(slots=True)
class MatchPlan:
    gpu_blocks: list[int] = field(default_factory=list)
    remote: list[RemoteHit] = field(default_factory=list)
    recompute: list[tuple[int, int]] = field(default_factory=list)
    prefix_tokens: int = 0
    eagle_cut: int | None = None


class KVCacheManager:

    def __init__(self, num_blocks: int, block_size: int, model_uid: str = "",
                 chunk_size: int = 64, chunk_nbytes: int = 0, cpu_tier=None,
                 disk_tier=None, codec: str = "none", enable_nonprefix_reuse: bool = False,
                 nonprefix_min_chunks: int = 2, spec_mode: str = "none"):
        self.block_size = block_size
        self.chunk_size = chunk_size
        self.chunk_nbytes = chunk_nbytes
        self.chunks_per_block = block_size // chunk_size
        self.model_uid = model_uid
        self.codec = codec
        self.enable_nonprefix_reuse = enable_nonprefix_reuse
        self.nonprefix_min_chunks = nonprefix_min_chunks
        self.spec = spec_mode != "none"
        self.index = CacheIndex()
        self.pool = BlockPool(num_blocks, self.index.evict)
        self.cpu = cpu_tier
        self.disk = disk_tier
        self.tiers = [t for t in (cpu_tier, disk_tier) if t is not None]
        self.load_ops: list[tuple[int, int, int, int, int]] = []
        self.offload_ops: list[tuple[int, int, int]] = []
        for tier in reversed(self.tiers):
            for meta in tier.metas.values():
                self.index.insert_content(meta)

    def lookup(self, seq: Sequence, extra_blocks: int = 0) -> MatchPlan | None:
        chain = self._chain(seq)
        plan = MatchPlan()
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            entry = self.index.match_prefix(chain[(i + 1) * self.chunks_per_block - 1], token_ids)
            if entry is None:
                break
            plan.gpu_blocks.append(entry.block_id)
            self._check_lookahead(plan, seq, entry.lookahead,
                                  i * self.block_size, self.block_size)
        plan.prefix_tokens = len(plan.gpu_blocks) * self.block_size
        exact_end = len(plan.gpu_blocks) * self.chunks_per_block
        if self.tiers:
            exact_end = self._match_prefix_tiers(seq, plan, chain)
        if plan.eagle_cut is not None:
            self._truncate(plan, plan.eagle_cut)
        num_new_blocks = seq.num_blocks - sum(self.pool.is_resident(b) for b in plan.gpu_blocks)
        if self.pool.num_free < num_new_blocks + extra_blocks:
            return None
        if self.enable_nonprefix_reuse:
            self._match_content(seq, plan, chain, exact_end)
        return plan

    def plan_tokens(self, plan: MatchPlan) -> int:
        return plan.prefix_tokens

    def materialize(self, seq: Sequence, plan: MatchPlan):
        assert not seq.block_table
        for block_id in plan.gpu_blocks:
            self.pool.acquire(block_id)
            seq.block_table.append(block_id)
        for _ in range(len(plan.gpu_blocks), seq.num_blocks):
            seq.block_table.append(self.pool.allocate())
        seq.num_cached_tokens = plan.prefix_tokens
        seq.nonprefix_ranges = plan.recompute.copy()
        seq.cache_store_limit = min((start for start, _ in seq.nonprefix_ranges), default=None)
        if not plan.remote:
            return
        hits: dict[str, list[int]] = {}
        for hit in plan.remote:
            slot = self._slot(seq, hit.destination)
            if hit.tier is self.cpu:
                disk_slot, slab = -1, hit.storage_id
                if self.disk is not None:
                    existing = self.disk.get(hit.meta.key.prefix_hash)
                    if existing is not None:
                        hits.setdefault(self.disk.name, []).append(hit.meta.key.prefix_hash)
                    elif not hit.nonprefix:
                        disk_slot = self._put(self.disk, hit.meta)
                        self.offload_ops.append((disk_slot, slab, slot))
            else:
                disk_slot = hit.storage_id
                slab = self._put(self.cpu, hit.meta, False)
            self.load_ops.append((disk_slot, slab, slot,
                                  hit.meta.positions[0], hit.destination))
            hits.setdefault(hit.tier.name, []).append(hit.meta.key.prefix_hash)
        for tier in self.tiers:
            if tier.name in hits:
                tier.touch(hits[tier.name])
        for i in range(len(plan.gpu_blocks), plan.prefix_tokens // self.block_size):
            self._index_block(seq, i)

    def free(self, seq: Sequence):
        self.pool.release_scratch(seq)
        for block_id in reversed(seq.block_table):
            self.pool.release(block_id)
        seq.num_cached_tokens = 0
        seq.reset_cache_state()
        seq.block_table.clear()

    def can_append(self, seq: Sequence, extra: int = 0) -> bool:
        end = seq.num_cached_tokens + seq.num_scheduled_tokens + extra
        required = (end + self.block_size - 1) // self.block_size
        return self.pool.num_free >= max(0, required - len(seq.block_table))

    def may_append(self, seq: Sequence, extra: int = 0):
        end = seq.num_cached_tokens + seq.num_scheduled_tokens + extra
        required = (end + self.block_size - 1) // self.block_size
        for _ in range(len(seq.block_table), required):
            seq.block_table.append(self.pool.allocate())

    def commit(self, seq: Sequence):
        chain = self._chain(seq)
        end_tokens = seq.num_cached_tokens + seq.num_scheduled_tokens
        if seq.cache_store_limit is not None:
            end_tokens = min(end_tokens, seq.cache_store_limit)
        for i in range(seq.num_cached_tokens // self.block_size, end_tokens // self.block_size):
            self._index_block(seq, i)
        if self.cpu is None:
            return
        for j in range(seq.num_cached_tokens // self.chunk_size, end_tokens // self.chunk_size):
            start = j * self.chunk_size
            stop = start + self.chunk_size
            tokens = tuple(seq.token_ids[start:stop])
            lookahead = seq.token_ids[stop] if stop < len(seq.token_ids) else -1
            key = CacheKey(self.model_uid, chain[j], hash_tokens(tokens), self.chunk_size)
            meta = ChunkMeta(key, (start, stop), self.codec,
                             self.chunk_nbytes, tokens, lookahead)
            self.index.insert_content(meta)
            slab = self._put(self.cpu, meta)
            new_cpu = slab >= 0
            if not new_cpu:
                slab = self.cpu.get(key.prefix_hash)
            disk_slot = self._put(self.disk, meta) if self.disk is not None else -1
            if not new_cpu and disk_slot < 0:
                continue
            self.offload_ops.append((disk_slot, slab, self._slot(seq, start)))

    def take_load_ops(self) -> list[tuple[int, int, int, int, int]]:
        ops, self.load_ops = self.load_ops, []
        return ops

    def take_offload_ops(self) -> list[tuple[int, int, int]]:
        ops, self.offload_ops = self.offload_ops, []
        return ops

    def close(self):
        if self.disk is not None:
            self.disk.close()

    def _check_lookahead(self, plan: MatchPlan, seq: Sequence, lookahead: int,
                         start: int, size: int):
        if plan.eagle_cut is None and self.spec and lookahead != seq.token_ids[start + size]:
            plan.eagle_cut = start

    def _truncate(self, plan: MatchPlan, tokens: int):
        blocks = min(len(plan.gpu_blocks), tokens // self.block_size)
        del plan.gpu_blocks[blocks:]
        chunks = (tokens - blocks * self.block_size) // self.chunk_size
        del plan.remote[chunks:]
        plan.prefix_tokens = blocks * self.block_size + chunks * self.chunk_size

    def _match_prefix_tiers(self, seq: Sequence, plan: MatchPlan, chain: list[int]) -> int:
        first_chunk = len(plan.gpu_blocks) * self.chunks_per_block
        last_chunk = (seq.num_tokens - 1) // self.chunk_size
        chunk = first_chunk
        while chunk < last_chunk:
            found = self._find_prefix(chain[chunk])
            if found is None:
                break
            tier, storage_id, meta = found
            destination = chunk * self.chunk_size
            plan.remote.append(RemoteHit(tier, meta, storage_id, destination))
            self._check_lookahead(plan, seq, meta.lookahead, destination, self.chunk_size)
            chunk += 1
        plan.prefix_tokens += (chunk - first_chunk) * self.chunk_size
        return chunk

    def _match_content(self, seq: Sequence, plan: MatchPlan, chain: list[int],
                       start_chunk: int):
        seq.eagle_ranges.clear()
        last_chunk = (seq.num_tokens - 1) // self.chunk_size
        content_hits = []
        for j in range(start_chunk, last_chunk):
            start = j * self.chunk_size
            end = start + self.chunk_size
            tokens = seq.token_ids[start:end]
            candidates = []
            for meta in list(self.index.match_content(hash_tokens(tokens), tokens)):
                found = self._find_prefix(meta.key.prefix_hash)
                if found is None:
                    self.index.remove_content(meta.key.prefix_hash)
                    continue
                candidates.append((found, meta))
            if not candidates:
                continue
            
            usable = [(found, meta) for found, meta in candidates
                      if not self.spec or meta.lookahead == seq.token_ids[end]]
            (tier, storage_id, stored_meta), meta = usable[0] if usable else candidates[0]
            if not usable:
                seq.eagle_ranges.append((end - 1, end))
            content_hits.append(RemoteHit(tier, meta, storage_id, start, True))
        if len(content_hits) >= self.nonprefix_min_chunks:
            plan.remote.extend(content_hits)
            plan.recompute.extend((hit.destination, hit.destination + self.chunk_size)
                                  for hit in content_hits)

    def _find_prefix(self, prefix_hash: int):
        for tier in self.tiers:
            storage_id = tier.get(prefix_hash)
            if storage_id is not None:
                return tier, storage_id, tier.meta(prefix_hash)
        return None

    def _put(self, tier, meta: ChunkMeta, evict: bool = True) -> int:
        if tier is None:
            return -1
        slot = tier.put(meta, evict) if tier is self.cpu else tier.put(meta)
        for prefix_hash in tier.take_evicted():
            if not any(other.get(prefix_hash) is not None for other in self.tiers):
                self.index.remove_content(prefix_hash)
        return slot

    def _chain(self, seq: Sequence) -> list[int]:
        num_chunks = seq.num_tokens // self.chunk_size
        have = len(seq.chunk_hashes)
        if num_chunks > have:
            prefix = seq.chunk_hashes[-1] if have else -1
            seq.chunk_hashes.extend(hash_chain(seq.token_ids[have * self.chunk_size:],
                                               self.chunk_size, num_chunks - have, prefix))
        return seq.chunk_hashes

    def _slot(self, seq: Sequence, position: int) -> int:
        return seq.block_table[position // self.block_size] * self.block_size + position % self.block_size

    def _index_block(self, seq: Sequence, i: int):
        token_ids = seq.block(i)
        h = seq.chunk_hashes[(i + 1) * self.chunks_per_block - 1]
        key = CacheKey(self.model_uid, h, hash_tokens(token_ids), len(token_ids))
        end = (i + 1) * self.block_size
        lookahead = seq.token_ids[end] if end < len(seq.token_ids) else -1
        self.index.insert(key, seq.block_table[i], token_ids, lookahead)
