from typing import Callable


class BlockPool:

    def __init__(self, num_blocks: int, on_evict: Callable[[int], None] | None = None):
        self.num_blocks = num_blocks
        self.ref_counts = [0] * num_blocks
        self.free_block_ids: dict[int, None] = dict.fromkeys(range(num_blocks))
        self.on_evict = on_evict

    @property
    def num_free(self) -> int:
        return len(self.free_block_ids)

    def is_resident(self, block_id: int) -> bool:
        return self.ref_counts[block_id] > 0

    def allocate(self) -> int:
        block_id = next(iter(self.free_block_ids))
        del self.free_block_ids[block_id]
        if self.on_evict is not None:
            self.on_evict(block_id)
        self.ref_counts[block_id] = 1
        return block_id

    def acquire(self, block_id: int):
        self.free_block_ids.pop(block_id, None)
        self.ref_counts[block_id] += 1

    def release(self, block_id: int):
        assert self.ref_counts[block_id] > 0
        self.ref_counts[block_id] -= 1
        if self.ref_counts[block_id] == 0:
            self.free_block_ids[block_id] = None
