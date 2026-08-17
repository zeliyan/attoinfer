import os
from collections import OrderedDict

import numpy as np

MAGIC = b"ATTOKV02"


class CpuTier:
    name = "cpu"

    def __init__(self, capacity_chunks: int):
        self.capacity_chunks = capacity_chunks
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.free = list(reversed(range(capacity_chunks)))

    def get(self, prefix_hash: int) -> int | None:
        return self.slots.get(prefix_hash)

    def put(self, prefix_hash: int) -> int:
        if prefix_hash in self.slots:
            return -1
        if not self.free:
            self.free.append(self.slots.popitem(last=False)[1])
        slab = self.free.pop()
        self.slots[prefix_hash] = slab
        return slab

    def touch(self, prefix_hashes: list[int]):
        for h in reversed(prefix_hashes):
            self.slots.move_to_end(h)


class DiskTier:
    name = "disk"

    def __init__(self, path: str, capacity_chunks: int, model_uid: str, chunk_size: int,
                 codec: str = "none", chunk_nbytes: int = 0):
        os.makedirs(path, exist_ok=True)
        self.capacity_chunks = capacity_chunks
        self.index_path = os.path.join(path, "index.bin")
        self.header = (MAGIC + model_uid.encode().ljust(16, b"\0")
                        + chunk_size.to_bytes(8, "little")
                        + codec.encode().ljust(8, b"\0")
                        + chunk_nbytes.to_bytes(8, "little")
                        + capacity_chunks.to_bytes(8, "little"))
        self.slots: OrderedDict[int, int] = OrderedDict()
        self.free = list(reversed(range(capacity_chunks)))
        self._replay()

    def _replay(self):
        if not os.path.exists(self.index_path):
            return
        with open(self.index_path, "rb") as f:
            blob = f.read()
        if blob[:len(self.header)] != self.header or \
                len(blob) != len(self.header) + 8 * self.capacity_chunks:
            return
        used = set()
        for slot, h in enumerate(np.frombuffer(blob, dtype=np.uint64, offset=len(self.header)).tolist()):
            if h:
                self.slots[h] = slot
                used.add(slot)
        self.free = [s for s in reversed(range(self.capacity_chunks)) if s not in used]

    def get(self, prefix_hash: int) -> int | None:
        return self.slots.get(prefix_hash)

    def put(self, prefix_hash: int) -> int:
        if prefix_hash in self.slots:
            return -1
        if not self.free:
            self.free.append(self.slots.popitem(last=False)[1])
        slot = self.free.pop()
        self.slots[prefix_hash] = slot
        return slot

    def touch(self, prefix_hashes: list[int]):
        for h in reversed(prefix_hashes):
            self.slots.move_to_end(h)

    def close(self):
        table = np.zeros(self.capacity_chunks, dtype=np.uint64)
        for h, slot in self.slots.items():
            table[slot] = h
        with open(self.index_path, "wb") as f:
            f.write(self.header)
            f.write(table.tobytes())
