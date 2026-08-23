import os
from collections import OrderedDict

import numpy as np

from attoinfer.kvcache.layout import CacheKey, ChunkMeta

MAGIC = b"ATTOKV05"


class CpuTier:
    name = "cpu"

    def __init__(self, capacity_chunks: int):
        self.capacity_chunks = capacity_chunks
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.metas: dict[int, ChunkMeta] = {}
        self.free = list(reversed(range(capacity_chunks)))
        self.evicted: list[int] = []

    def get(self, prefix_hash: int) -> int | None:
        return self.slots.get(prefix_hash)

    def meta(self, prefix_hash: int) -> ChunkMeta | None:
        return self.metas.get(prefix_hash)

    def put(self, meta: ChunkMeta, evict: bool = True) -> int:
        prefix_hash = meta.key.prefix_hash
        if prefix_hash in self.slots:
            return -1
        if not self.free:
            if not evict:
                return -1
            evicted, slab = self.slots.popitem(last=False)
            del self.metas[evicted]
            self.evicted.append(evicted)
            self.free.append(slab)
        slab = self.free.pop()
        self.slots[prefix_hash] = slab
        self.metas[prefix_hash] = meta
        return slab

    def touch(self, prefix_hashes: list[int]):
        for h in reversed(prefix_hashes):
            if h in self.slots:
                self.slots.move_to_end(h)

    def take_evicted(self) -> list[int]:
        evicted, self.evicted = self.evicted, []
        return evicted


class DiskTier:
    name = "disk"

    def __init__(self, path: str, capacity_chunks: int, model_uid: str, chunk_size: int,
                 codec: str = "none", chunk_nbytes: int = 0,
                 eagle_uid: str = "", eagle_chunk_nbytes: int = 0):
        os.makedirs(path, exist_ok=True)
        self.capacity_chunks = capacity_chunks
        self.index_path = os.path.join(path, "index.bin")
        self.header = (MAGIC + model_uid.encode().ljust(16, b"\0")
                        + eagle_uid.encode().ljust(16, b"\0")
                        + chunk_size.to_bytes(8, "little")
                        + codec.encode().ljust(8, b"\0")
                        + chunk_nbytes.to_bytes(8, "little")
                        + eagle_chunk_nbytes.to_bytes(8, "little")
                        + capacity_chunks.to_bytes(8, "little"))
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.metas: dict[int, ChunkMeta] = {}
        self.free = list(reversed(range(capacity_chunks)))
        self.evicted: list[int] = []
        self.model_uid = model_uid
        self.chunk_size = chunk_size
        self.codec = codec
        self.chunk_nbytes = chunk_nbytes
        self.record_dtype = np.dtype([
            ("valid", "u1"),
            ("prefix_hash", "<u8"),
            ("content_hash", "<u8"),
            ("position", "<i8"),
            ("lookahead", "<i8"),
            ("token_ids", "<i8", (chunk_size,)),
        ])
        self._replay()

    def _replay(self):
        if not os.path.exists(self.index_path):
            return
        with open(self.index_path, "rb") as f:
            blob = f.read()
        if blob[:len(self.header)] != self.header or \
                len(blob) != len(self.header) + self.record_dtype.itemsize * self.capacity_chunks:
            return
        used = set()
        records = np.frombuffer(blob, dtype=self.record_dtype, offset=len(self.header))
        for slot, record in enumerate(records):
            if not record["valid"]:
                continue
            prefix_hash = int(record["prefix_hash"])
            content_hash = int(record["content_hash"])
            position = int(record["position"])
            tokens = tuple(int(x) for x in record["token_ids"])
            key = CacheKey(self.model_uid, prefix_hash, content_hash, self.chunk_size)
            self.slots[prefix_hash] = slot
            self.metas[prefix_hash] = ChunkMeta(
                key, (position, position + self.chunk_size), self.codec,
                self.chunk_nbytes, tokens, int(record["lookahead"]))
            used.add(slot)
        self.free = [s for s in reversed(range(self.capacity_chunks)) if s not in used]

    def get(self, prefix_hash: int) -> int | None:
        return self.slots.get(prefix_hash)

    def meta(self, prefix_hash: int) -> ChunkMeta | None:
        return self.metas.get(prefix_hash)

    def put(self, meta: ChunkMeta) -> int:
        prefix_hash = meta.key.prefix_hash
        if prefix_hash in self.slots:
            return -1
        if not self.free:
            evicted, slot = self.slots.popitem(last=False)
            del self.metas[evicted]
            self.evicted.append(evicted)
            self.free.append(slot)
        slot = self.free.pop()
        self.slots[prefix_hash] = slot
        self.metas[prefix_hash] = meta
        return slot

    def touch(self, prefix_hashes: list[int]):
        for h in reversed(prefix_hashes):
            if h in self.slots:
                self.slots.move_to_end(h)

    def take_evicted(self) -> list[int]:
        evicted, self.evicted = self.evicted, []
        return evicted

    def close(self):
        table = np.zeros(self.capacity_chunks, dtype=self.record_dtype)
        for prefix_hash, slot in self.slots.items():
            meta = self.metas[prefix_hash]
            table[slot]["valid"] = 1
            table[slot]["prefix_hash"] = prefix_hash
            table[slot]["content_hash"] = meta.key.content_hash
            table[slot]["position"] = meta.positions[0]
            table[slot]["lookahead"] = meta.lookahead
            table[slot]["token_ids"] = meta.token_ids
        with open(self.index_path, "wb") as f:
            f.write(self.header)
            f.write(table.tobytes())
