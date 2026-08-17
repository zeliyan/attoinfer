import os
from concurrent.futures import ThreadPoolExecutor

import torch

from attoinfer.kvcache.codec import create_codec

STAGING_BYTES = 256 << 20
POOL_BYTES = 1 << 30


class TransferEngine:

    def __init__(self, kv_cache: torch.Tensor, chunk_size: int, num_slabs: int,
                 disk_path: str | None, rank: int, codec: str = "none"):
        self.kv_cache = kv_cache
        self.codec = create_codec(codec, kv_cache, chunk_size)
        self.chunk_nbytes = self.codec.chunk_nbytes
        self.raw_chunk_nbytes = self.codec.raw_chunk_nbytes
        self.staging_chunks = max(1, STAGING_BYTES // self.chunk_nbytes)
        self.slabs_per_buf = max(1, POOL_BYTES // self.chunk_nbytes)

        self.pool = [self.codec.allocate(min(self.slabs_per_buf, num_slabs - i), "cpu")
                      for i in range(0, num_slabs, self.slabs_per_buf)]
        self.pool_bytes = [buf.view(torch.uint8).reshape(-1).numpy() for buf in self.pool]

        self.load_stage = self.codec.allocate(self.staging_chunks, kv_cache.device)
        self.offload_stage = self.codec.allocate(self.staging_chunks, kv_cache.device)
        self.load_stream = torch.cuda.Stream()
        self.offload_stream = torch.cuda.Stream()
        self.gather_event = torch.cuda.Event()
        self.d2h_event = torch.cuda.Event()
        self.gather_event.record()
        self.d2h_event.record()

        self.fd = -1
        self.io = None
        if disk_path:
            os.makedirs(disk_path, exist_ok=True)
            self.fd = os.open(os.path.join(disk_path, f"shard{rank}.bin"),
                              os.O_RDWR | os.O_CREAT, 0o644)
            self.io = ThreadPoolExecutor(8, thread_name_prefix="kvdisk")

    def before_write(self):
        torch.cuda.current_stream().wait_event(self.gather_event)

    def load(self, ops: list[tuple[int, int, int]]):
        reads = [(disk_slot, slab) for disk_slot, slab, _ in ops if disk_slot >= 0]
        if reads:
            list(self.io.map(lambda a: self._read(*a), reads))
        self.load_stream.wait_event(self.gather_event)
        self.load_stream.wait_event(self.d2h_event)
        with torch.cuda.stream(self.load_stream):
            for batch in self._batches(ops):
                for i, (_, slab, _) in enumerate(batch):
                    self.load_stage[i].copy_(self._slab(slab), non_blocking=True)
                slots = torch.tensor([op[2] for op in batch], dtype=torch.int32, device="cuda")
                self.codec.decode(self.load_stage[:len(batch)], self.kv_cache, slots)
        torch.cuda.current_stream().wait_stream(self.load_stream)

    def offload(self, ops: list[tuple[int, int, int]]):
        self.offload_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.offload_stream):
            for batch in self._batches(ops):
                slots = torch.tensor([op[2] for op in batch], dtype=torch.int32, device="cuda")
                self.codec.encode(self.kv_cache, self.offload_stage[:len(batch)], slots)
                self.gather_event.record(self.offload_stream)
                for i, (_, slab, _) in enumerate(batch):
                    self._slab(slab).copy_(self.offload_stage[i], non_blocking=True)
                self.d2h_event.record(self.offload_stream)
                if self.io is not None:
                    for disk_slot, slab, _ in batch:
                        if disk_slot >= 0:
                            self.io.submit(self._write, disk_slot, slab, self.d2h_event)

    def close(self):
        if self.io is not None:
            self.io.shutdown(wait=True)
            os.close(self.fd)

    def _batches(self, ops):
        for i in range(0, len(ops), self.staging_chunks):
            yield ops[i:i + self.staging_chunks]

    def _slab(self, slab: int) -> torch.Tensor:
        return self.pool[slab // self.slabs_per_buf][slab % self.slabs_per_buf]

    def _slab_bytes(self, slab: int):
        offset = (slab % self.slabs_per_buf) * self.chunk_nbytes
        return self.pool_bytes[slab // self.slabs_per_buf][offset:offset + self.chunk_nbytes]

    def _read(self, disk_slot: int, slab: int):
        os.preadv(self.fd, [self._slab_bytes(slab)], disk_slot * self.chunk_nbytes)

    def _write(self, disk_slot: int, slab: int, event: torch.cuda.Event):
        event.synchronize()
        os.pwrite(self.fd, self._slab_bytes(slab), disk_slot * self.chunk_nbytes)
