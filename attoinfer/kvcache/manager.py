from dataclasses import dataclass, field

from attoinfer.engine.block_pool import BlockPool
from attoinfer.engine.sequence import Sequence
from attoinfer.kvcache.index import CacheIndex
from attoinfer.kvcache.layout import CacheKey, ChunkMeta, hash_chain, hash_tokens


@dataclass(slots=True)
class MatchPlan:
    gpu_blocks: list[int] = field(default_factory=list)
    remote: list[tuple[object, ChunkMeta, int]] = field(default_factory=list)
    recompute: list[tuple[int, int]] = field(default_factory=list)


class KVCacheManager:
    
    def __init__(self, num_blocks: int, block_size: int, model_uid: str = "",
                 chunk_size: int = 64, chunk_nbytes: int = 0, cpu_tier=None,
                 disk_tier=None, codec: str = "none"):
        self.block_size = block_size
        self.chunk_size = chunk_size
        self.chunk_nbytes = chunk_nbytes
        self.chunks_per_block = block_size // chunk_size
        self.model_uid = model_uid
        self.codec = codec
        self.index = CacheIndex()
        self.pool = BlockPool(num_blocks, self.index.evict)
        self.cpu = cpu_tier
        self.disk = disk_tier
        self.tiers = [t for t in (cpu_tier, disk_tier) if t is not None]
        self.load_ops: list[tuple[int, int, int]] = []
        self.offload_ops: list[tuple[int, int, int]] = []

    def lookup(self, seq: Sequence) -> MatchPlan | None:
        chain = self._chain(seq)
        plan = MatchPlan()
        num_new_blocks = seq.num_blocks
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            entry = self.index.match_prefix(chain[(i + 1) * self.chunks_per_block - 1], token_ids)
            if entry is None:
                break
            plan.gpu_blocks.append(entry.block_id)
            if self.pool.is_resident(entry.block_id):
                num_new_blocks -= 1
        if self.pool.num_free < num_new_blocks:
            return None
        if self.tiers:
            self._match_tiers(seq, plan, chain)
        return plan

    def plan_tokens(self, plan: MatchPlan) -> int:
        return len(plan.gpu_blocks) * self.block_size + len(plan.remote) * self.chunk_size

    def materialize(self, seq: Sequence, plan: MatchPlan):
        assert not seq.block_table
        for block_id in plan.gpu_blocks:
            self.pool.acquire(block_id)
            seq.block_table.append(block_id)
        for _ in range(len(plan.gpu_blocks), seq.num_blocks):
            seq.block_table.append(self.pool.allocate())
        seq.num_cached_tokens = self.plan_tokens(plan)
        if not plan.remote:
            return
        hits: dict[str, list[int]] = {}
        for tier, meta, storage_id in plan.remote:
            slot = self._slot(seq, meta.positions[0])
            if tier is self.cpu:
                self.load_ops.append((-1, storage_id, slot))
            else:
                self.load_ops.append((storage_id, self.cpu.put(meta.key.prefix_hash), slot))
            hits.setdefault(tier.name, []).append(meta.key.prefix_hash)
        for tier in self.tiers:
            if tier.name in hits:
                tier.touch(hits[tier.name])
        for i in range(len(plan.gpu_blocks), seq.num_cached_tokens // self.block_size):
            self._index_block(seq, i)

    def free(self, seq: Sequence):
        for block_id in reversed(seq.block_table):
            self.pool.release(block_id)
        seq.num_cached_tokens = 0
        seq.block_table.clear()

    def can_append(self, seq: Sequence) -> bool:
        return self.pool.num_free >= (len(seq) % self.block_size == 1)

    def may_append(self, seq: Sequence):
        if len(seq) % self.block_size == 1:
            seq.block_table.append(self.pool.allocate())

    def commit(self, seq: Sequence):
        chain = self._chain(seq)
        end_tokens = seq.num_cached_tokens + seq.num_scheduled_tokens
        for i in range(seq.num_cached_tokens // self.block_size, end_tokens // self.block_size):
            self._index_block(seq, i)
        if self.cpu is None:
            return
        for j in range(seq.num_cached_tokens // self.chunk_size, end_tokens // self.chunk_size):
            slab = self.cpu.put(chain[j])
            if slab < 0:
                continue
            disk_slot = self.disk.put(chain[j]) if self.disk is not None else -1
            self.offload_ops.append((disk_slot, slab, self._slot(seq, j * self.chunk_size)))

    def take_load_ops(self) -> list[tuple[int, int, int]]:
        ops, self.load_ops = self.load_ops, []
        return ops

    def take_offload_ops(self) -> list[tuple[int, int, int]]:
        ops, self.offload_ops = self.offload_ops, []
        return ops

    def close(self):
        if self.disk is not None:
            self.disk.close()

    def _match_tiers(self, seq: Sequence, plan: MatchPlan, chain: list[int]):
        for j in range(len(plan.gpu_blocks) * self.chunks_per_block,
                       (seq.num_tokens - 1) // self.chunk_size):
            for tier in self.tiers:
                storage_id = tier.get(chain[j])
                if storage_id is not None:
                    break
            else:
                return
            start = j * self.chunk_size
            key = CacheKey(self.model_uid, chain[j], 0, self.chunk_size)
            plan.remote.append((tier, ChunkMeta(key, (start, start + self.chunk_size),
                                                self.codec, self.chunk_nbytes), storage_id))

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
        self.index.insert(key, seq.block_table[i], token_ids)
