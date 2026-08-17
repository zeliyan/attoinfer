from dataclasses import dataclass, field

from attoinfer.engine.block_pool import BlockPool
from attoinfer.engine.sequence import Sequence
from attoinfer.kvcache.index import CacheIndex
from attoinfer.kvcache.layout import CacheKey, ChunkMeta, hash_tokens


@dataclass(slots=True)
class MatchPlan:
    gpu_blocks: list[int] = field(default_factory=list)
    remote: list[tuple[object, ChunkMeta, int]] = field(default_factory=list)
    recompute: list[tuple[int, int]] = field(default_factory=list)


class KVCacheManager:

    def __init__(self, num_blocks: int, block_size: int, model_uid: str = ""):
        self.block_size = block_size
        self.model_uid = model_uid
        self.index = CacheIndex()
        self.pool = BlockPool(num_blocks, self.index.evict)

    def lookup(self, seq: Sequence) -> MatchPlan | None:
        plan = MatchPlan()
        num_new_blocks = seq.num_blocks
        h = -1
        for i in range(seq.num_blocks - 1):
            token_ids = seq.block(i)
            h = hash_tokens(token_ids, h)
            entry = self.index.match_prefix(h, token_ids)
            if entry is None:
                break
            plan.gpu_blocks.append(entry.block_id)
            if self.pool.is_resident(entry.block_id):
                num_new_blocks -= 1
        if self.pool.num_free < num_new_blocks:
            return None
        return plan

    def materialize(self, seq: Sequence, plan: MatchPlan):
        assert not seq.block_table
        for block_id in plan.gpu_blocks:
            self.pool.acquire(block_id)
            seq.block_table.append(block_id)
        for _ in range(len(plan.gpu_blocks), seq.num_blocks):
            seq.block_table.append(self.pool.allocate())
        seq.num_cached_tokens = len(plan.gpu_blocks) * self.block_size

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
        start = seq.num_cached_tokens // self.block_size
        end = (seq.num_cached_tokens + seq.num_scheduled_tokens) // self.block_size
        if start == end:
            return
        h = self.index.prefix_of(seq.block_table[start - 1]) if start > 0 else -1
        for i in range(start, end):
            token_ids = seq.block(i)
            h = hash_tokens(token_ids, h)
            key = CacheKey(self.model_uid, h, hash_tokens(token_ids), len(token_ids))
            self.index.insert(key, seq.block_table[i], token_ids)
