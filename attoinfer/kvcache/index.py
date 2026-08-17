from dataclasses import dataclass

from attoinfer.kvcache.layout import CacheKey


@dataclass(slots=True)
class Entry:
    key: CacheKey
    block_id: int
    token_ids: list[int]


class CacheIndex:

    def __init__(self):
        self.prefix_index: dict[int, Entry] = {}
        self.content_index: dict[int, list[Entry]] = {}
        self.block_prefix: dict[int, int] = {}

    def match_prefix(self, prefix_hash: int, token_ids: list[int]) -> Entry | None:
        entry = self.prefix_index.get(prefix_hash)
        return entry if entry is not None and entry.token_ids == token_ids else None

    def prefix_of(self, block_id: int) -> int:
        return self.block_prefix.get(block_id, -1)

    def insert(self, key: CacheKey, block_id: int, token_ids: list[int]):
        self.evict(block_id)
        self.prefix_index[key.prefix_hash] = Entry(key, block_id, token_ids)
        self.block_prefix[block_id] = key.prefix_hash

    def evict(self, block_id: int):
        entry = self.prefix_index.get(self.block_prefix.pop(block_id, -1))
        if entry is not None and entry.block_id == block_id:
            del self.prefix_index[entry.key.prefix_hash]
