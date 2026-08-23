import os
from concurrent.futures import ThreadPoolExecutor

import torch

from attoinfer.kvcache.codec import create_codec

STAGING_BYTES = 256 << 20
POOL_BYTES = 1 << 30


class TransferEngine:

    def __init__(self, kv_cache: torch.Tensor, chunk_size: int, num_slabs: int,
                  disk_path: str | None, rank: int, codec: str = "none",
                  rope: torch.Tensor | None = None, shared_pool=None, name: str = "",
                  staging_chunks: int = 0):
        self.kv_cache = kv_cache
        self.codec = create_codec(codec, kv_cache, chunk_size)
        self.chunk_nbytes = self.codec.chunk_nbytes
        self.raw_chunk_nbytes = self.codec.raw_chunk_nbytes
        self.rope = rope
        self.staging_chunks = staging_chunks or max(1, STAGING_BYTES // self.chunk_nbytes)
        self.slabs_per_buf = max(1, POOL_BYTES // self.chunk_nbytes)

        self.pool, self.pool_np, self.shared_offset, self.slab_stride = \
            self._make_pool(num_slabs, shared_pool)

        self.load_stage = self.codec.allocate(self.staging_chunks, kv_cache.device)
        self.offload_stage = self.codec.allocate(self.staging_chunks, kv_cache.device)
        self.disk_stage = (self.codec.allocate(self.staging_chunks, "cpu")
                           if disk_path else None)
        self.load_stream = torch.cuda.Stream()
        self.offload_stream = torch.cuda.Stream()
        self.gather_event = torch.cuda.Event()
        self.d2h_event = torch.cuda.Event()
        self.gather_event.record()
        self.d2h_event.record()

        self.fd = -1
        self.io = None
        self.write_futures = {}
        self.slab_futures = {}
        if disk_path:
            os.makedirs(disk_path, exist_ok=True)
            self.fd = os.open(os.path.join(disk_path, f"shard{rank}{name}.bin"),
                              os.O_RDWR | os.O_CREAT, 0o644)
            self.io = ThreadPoolExecutor(8, thread_name_prefix="kvdisk")

    def _make_pool(self, num_slabs: int, shared_pool):
        if shared_pool is None:
            buffers = [self.codec.allocate(min(self.slabs_per_buf, num_slabs - i), "cpu")
                       for i in range(0, num_slabs, self.slabs_per_buf)]
            return ([ [buf[i] for i in range(buf.size(0))] for buf in buffers],
                    [buf.view(torch.uint8).reshape(-1).numpy() for buf in buffers],
                    0, self.chunk_nbytes)
        buffers, offset, slab_nbytes = shared_pool
        self.slabs_per_buf = buffers[0].numel() // slab_nbytes
        pool = []
        for buf in buffers:
            count = buf.numel() // slab_nbytes
            pool.append([self._typed_view(buf[offset + i * slab_nbytes:
                                              offset + i * slab_nbytes + self.chunk_nbytes])
                         for i in range(count)])
        return pool, [buf.numpy() for buf in buffers], offset, slab_nbytes

    def _typed_view(self, raw: torch.Tensor) -> torch.Tensor:
        codec = self.codec
        if hasattr(codec, "chunk_shape"):
            return raw.view(codec.dtype).view(codec.chunk_shape)
        return raw

    def before_write(self):
        torch.cuda.current_stream().wait_event(self.gather_event)

    def load(self, ops: list[tuple[int, int, int, int, int]]):
        self.load_stream.wait_event(self.gather_event)
        self.load_stream.wait_event(self.d2h_event)
        with torch.cuda.stream(self.load_stream):
            for batch in self._batches(ops):
                reads = [(disk_slot, i) for i, (disk_slot, *_) in enumerate(batch)
                         if disk_slot >= 0]
                if reads:
                    for disk_slot, _ in reads:
                        future = self.write_futures.get(disk_slot)
                        if future is not None:
                            future.result()
                    list(self.io.map(lambda a: self._read_stage(*a), reads))
                for i, (disk_slot, slab, *_) in enumerate(batch):
                    source = self.disk_stage[i] if disk_slot >= 0 else self._slab(slab)
                    if disk_slot >= 0 and slab >= 0:
                        future = self.slab_futures.get(slab)
                        if future is not None:
                            future.result()
                        self._slab(slab).copy_(source)
                    self.load_stage[i].copy_(source, non_blocking=True)
                slots = torch.tensor([op[2] for op in batch], dtype=torch.int32, device="cuda")
                old_starts = torch.tensor([op[3] for op in batch], dtype=torch.int64, device="cuda")
                new_starts = torch.tensor([op[4] for op in batch], dtype=torch.int64, device="cuda")
                if old_starts.equal(new_starts):
                    self.codec.decode(self.load_stage[:len(batch)], self.kv_cache, slots)
                else:
                    self.codec.decode(self.load_stage[:len(batch)], self.kv_cache, slots,
                                      old_starts, new_starts, self.rope)
        torch.cuda.current_stream().wait_stream(self.load_stream)

    def offload(self, ops: list[tuple[int, int, int]]):
        self.offload_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.offload_stream):
            for batch in self._batches(ops, self.io is not None):
                for _, slab, _ in batch:
                    future = self.slab_futures.get(slab)
                    if future is not None:
                        future.result()
                slots = torch.tensor([op[2] for op in batch], dtype=torch.int32, device="cuda")
                self.codec.encode(self.kv_cache, self.offload_stage[:len(batch)], slots)
                self.gather_event.record(self.offload_stream)
                for i, (_, slab, _) in enumerate(batch):
                    self._slab(slab).copy_(self.offload_stage[i], non_blocking=True)
                self.d2h_event.record(self.offload_stream)
                if self.io is not None:
                    event = torch.cuda.Event()
                    event.record(self.offload_stream)
                    for disk_slot, slab, _ in batch:
                        if disk_slot >= 0:
                            previous = self.write_futures.get(disk_slot)
                            future = self.io.submit(self._write_after, previous,
                                                    event, disk_slot, slab)
                            self.write_futures[disk_slot] = future
                            self.slab_futures[slab] = future

    def close(self):
        if self.io is not None:
            self.io.shutdown(wait=True)
            os.close(self.fd)

    def _batches(self, ops, unique_storage: bool = False):
        batch = []
        slabs = set()
        disk_slots = set()
        for op in ops:
            repeated = (op[1] in slabs or op[0] >= 0 and op[0] in disk_slots)
            if len(batch) == self.staging_chunks or unique_storage and repeated:
                yield batch
                batch = []
                slabs.clear()
                disk_slots.clear()
            batch.append(op)
            slabs.add(op[1])
            if op[0] >= 0:
                disk_slots.add(op[0])
        if batch:
            yield batch

    def _slab(self, slab: int) -> torch.Tensor:
        return self.pool[slab // self.slabs_per_buf][slab % self.slabs_per_buf]

    def _slab_bytes(self, slab: int):
        index = slab % self.slabs_per_buf
        base = self.shared_offset + index * self.slab_stride
        return self.pool_np[slab // self.slabs_per_buf][base:base + self.chunk_nbytes]

    def _read_stage(self, disk_slot: int, stage: int):
        data = self.disk_stage[stage].view(torch.uint8).reshape(-1).numpy()
        os.preadv(self.fd, [data], disk_slot * self.chunk_nbytes)

    def _write_after(self, previous, event: torch.cuda.Event,
                     disk_slot: int, slab: int):
        if previous is not None:
            previous.result()
        event.synchronize()
        os.pwrite(self.fd, self._slab_bytes(slab), disk_slot * self.chunk_nbytes)


class SharedPool:

    def __init__(self, num_slabs: int, slab_nbytes: int):
        per_buf = max(1, POOL_BYTES // slab_nbytes)
        self.slab_nbytes = slab_nbytes
        self.buffers = [torch.empty(min(per_buf, num_slabs - i) * slab_nbytes,
                                    dtype=torch.uint8, device="cpu", pin_memory=True)
                        for i in range(0, num_slabs, per_buf)]


class KVTransferBundle:

    def __init__(self, engines: list[TransferEngine]):
        self.engines = engines

    def before_write(self):
        for engine in self.engines:
            engine.before_write()

    def load(self, ops):
        for engine in self.engines:
            engine.load(ops)

    def offload(self, ops):
        for engine in self.engines:
            engine.offload(ops)

    def close(self):
        for engine in self.engines:
            engine.close()
