from typing import Protocol

import torch

from attoinfer.kvcache.kernels import copy_chunks, quantized_copy_chunks

GROUP_SIZE = 64


def codec_nbytes(name: str, num_layers: int, chunk_size: int, num_kv_heads: int,
                 head_dim: int, element_size: int) -> int:
    values = num_layers * chunk_size * num_kv_heads * head_dim
    if name == "none":
        return 2 * values * element_size
    bits = 8 if name == "int8" else 4
    k_params = num_layers * num_kv_heads * head_dim * (chunk_size // GROUP_SIZE)
    v_params = num_layers * chunk_size * num_kv_heads * (head_dim // GROUP_SIZE)
    return 2 * values * bits // 8 + 4 * (k_params + v_params)


class KVCodec(Protocol):
    name: str
    chunk_nbytes: int
    raw_chunk_nbytes: int

    def allocate(self, num_chunks: int, device) -> torch.Tensor: ...
    def encode(self, kv_cache: torch.Tensor, blobs: torch.Tensor,
               slot_starts: torch.Tensor) -> None: ...
    def decode(self, blobs: torch.Tensor, kv_cache: torch.Tensor,
                slot_starts: torch.Tensor, old_starts: torch.Tensor | None = None,
                new_starts: torch.Tensor | None = None,
                rope: torch.Tensor | None = None) -> None: ...


class NoneCodec:
    name = "none"

    def __init__(self, chunk_shape: torch.Size, dtype: torch.dtype):
        self.chunk_shape = chunk_shape
        self.dtype = dtype
        self.chunk_nbytes = self.raw_chunk_nbytes = self.chunk_shape.numel() * self.dtype.itemsize

    def allocate(self, num_chunks: int, device) -> torch.Tensor:
        return torch.empty((num_chunks, *self.chunk_shape), dtype=self.dtype, device=device,
                           pin_memory=device == "cpu")

    def encode(self, kv_cache: torch.Tensor, blobs: torch.Tensor,
               slot_starts: torch.Tensor) -> None:
        copy_chunks(kv_cache, blobs, slot_starts, True)

    def decode(self, blobs: torch.Tensor, kv_cache: torch.Tensor,
                slot_starts: torch.Tensor, old_starts: torch.Tensor | None = None,
                new_starts: torch.Tensor | None = None,
                rope: torch.Tensor | None = None) -> None:
        copy_chunks(kv_cache, blobs, slot_starts, False, old_starts, new_starts, rope)


class QuantizedCodec:
    def __init__(self, name: str, num_layers: int, chunk_size: int,
                 num_kv_heads: int, head_dim: int, element_size: int):
        self.name = name
        self.num_layers = num_layers
        self.chunk_size = chunk_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.element_size = element_size
        self.bits = 8 if self.name == "int8" else 4
        self.raw_chunk_nbytes = codec_nbytes(
            "none", self.num_layers, self.chunk_size, self.num_kv_heads,
            self.head_dim, self.element_size)
        self.chunk_nbytes = codec_nbytes(
            self.name, self.num_layers, self.chunk_size, self.num_kv_heads,
            self.head_dim, self.element_size)
        self.dtype = torch.uint8
        self.chunk_shape = torch.Size((self.chunk_nbytes,))

    def allocate(self, num_chunks: int, device) -> torch.Tensor:
        return torch.empty((num_chunks, self.chunk_nbytes), dtype=torch.uint8, device=device,
                           pin_memory=device == "cpu")

    def encode(self, kv_cache: torch.Tensor, blobs: torch.Tensor,
               slot_starts: torch.Tensor) -> None:
        quantized_copy_chunks(kv_cache, blobs, slot_starts, self.chunk_size,
                              self.bits, True)

    def decode(self, blobs: torch.Tensor, kv_cache: torch.Tensor,
                slot_starts: torch.Tensor, old_starts: torch.Tensor | None = None,
                new_starts: torch.Tensor | None = None,
                rope: torch.Tensor | None = None) -> None:
        quantized_copy_chunks(kv_cache, blobs, slot_starts, self.chunk_size,
                               self.bits, False, old_starts, new_starts, rope)


def create_codec(name: str, kv_cache: torch.Tensor, chunk_size: int) -> KVCodec:
    num_layers, num_kv_heads, head_dim = kv_cache.size(1), kv_cache.size(4), kv_cache.size(5)
    if name == "none":
        shape = torch.Size((2, num_layers, chunk_size, num_kv_heads, head_dim))
        return NoneCodec(shape, kv_cache.dtype)
    return QuantizedCodec(name, num_layers, chunk_size, num_kv_heads,
                          head_dim, kv_cache.element_size())
