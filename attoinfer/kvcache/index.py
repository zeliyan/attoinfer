from dataclasses import dataclass

from attoinfer.kvcache.layout import CacheKey, ChunkMeta


@dataclass(slots=True)
class Entry:
    key: CacheKey
    block_id: int
    token_ids: list[int]
    lookahead: int = -1


class CacheIndex:

    def __init__(self):
        self.prefix_index: dict[int, Entry] = {}
        self.content_index: dict[int, list[ChunkMeta]] = {}
        self.content_prefix: dict[int, ChunkMeta] = {}
        self.block_prefix: dict[int, int] = {}

    def match_prefix(self, prefix_hash: int, token_ids: list[int]) -> Entry | None:
        entry = self.prefix_index.get(prefix_hash)
        return entry if entry is not None and entry.token_ids == token_ids else None

    def insert(self, key: CacheKey, block_id: int, token_ids: list[int],
               lookahead: int = -1):
        self.evict(block_id)
        self.prefix_index[key.prefix_hash] = Entry(key, block_id, token_ids, lookahead)
        self.block_prefix[block_id] = key.prefix_hash

    def match_content(self, content_hash: int, token_ids: list[int]) -> list[ChunkMeta]:
        tokens = tuple(token_ids)
        return [meta for meta in self.content_index.get(content_hash, ())
                if meta.token_ids == tokens]

    def insert_content(self, meta: ChunkMeta):
        old = self.content_prefix.get(meta.key.prefix_hash)
        if old is not None:
            if old == meta:
                return
            entries = self.content_index[old.key.content_hash]
            entries.remove(old)
            if not entries:
                del self.content_index[old.key.content_hash]
        self.content_index.setdefault(meta.key.content_hash, []).append(meta)
        self.content_prefix[meta.key.prefix_hash] = meta

    def remove_content(self, prefix_hash: int):
        meta = self.content_prefix.pop(prefix_hash, None)
        if meta is None:
            return
        entries = self.content_index[meta.key.content_hash]
        entries.remove(meta)
        if not entries:
            del self.content_index[meta.key.content_hash]

    def evict(self, block_id: int):
        entry = self.prefix_index.get(self.block_prefix.pop(block_id, -1))
        if entry is not None and entry.block_id == block_id:
            del self.prefix_index[entry.key.prefix_hash]
