import torch
import triton
import triton.language as tl

BLOCK = 1024
QUANT_ROWS = 128


@triton.jit
def _copy_chunks_kernel(
    cache_ptr, stage_ptr, slot_starts_ptr,
    kv_stride, layer_stride,
    hd: tl.constexpr, chunk_size: tl.constexpr, num_layers: tl.constexpr,
    to_stage: tl.constexpr, BLOCK: tl.constexpr,
):
    chunk = tl.program_id(0)
    kvl = tl.program_id(1)
    offs = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < chunk_size * hd

    # int64 throughout: a full KV cache easily exceeds 2^31 elements
    slot = tl.load(slot_starts_ptr + chunk).to(tl.int64)
    cache_off = (kv_stride.to(tl.int64) * (kvl // num_layers)
                 + layer_stride.to(tl.int64) * (kvl % num_layers) + slot * hd)
    stage_off = (chunk * 2 * num_layers + kvl).to(tl.int64) * chunk_size * hd

    if to_stage:
        tl.store(stage_ptr + stage_off + offs,
                 tl.load(cache_ptr + cache_off + offs, mask=mask), mask=mask)
    else:
        tl.store(cache_ptr + cache_off + offs,
                 tl.load(stage_ptr + stage_off + offs, mask=mask), mask=mask)


def copy_chunks(kv_cache, staging, slot_starts, to_stage: bool):
    num_layers, num_kv_heads, head_dim = kv_cache.size(1), kv_cache.size(4), kv_cache.size(5)
    hd = num_kv_heads * head_dim
    chunk_size = staging.size(3)
    grid = (slot_starts.numel(), 2 * num_layers, triton.cdiv(chunk_size * hd, BLOCK))
    _copy_chunks_kernel[grid](
        kv_cache, staging, slot_starts,
        kv_cache.stride(0), kv_cache.stride(1),
        hd, chunk_size, num_layers, to_stage, BLOCK,
    )


@triton.jit
def _quantized_copy_chunks_kernel(
    cache_ptr, blob_ptr, meta_ptr, slot_starts_ptr,
    kv_stride, layer_stride, blob_stride,
    code_offset: tl.constexpr, scale_offset: tl.constexpr, minimum_offset: tl.constexpr,
    hd: tl.constexpr, chunk_size: tl.constexpr, group_size: tl.constexpr,
    groups_per_layer: tl.constexpr, bits: tl.constexpr,
    encode: tl.constexpr, is_key: tl.constexpr, ROWS: tl.constexpr,
):
    chunk = tl.program_id(0)
    layer_group = tl.program_id(1)
    rows = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, group_size)
    values_per_byte: tl.constexpr = 8 // bits
    group_bytes: tl.constexpr = group_size // values_per_byte
    slot = tl.load(slot_starts_ptr + chunk).to(tl.int64)

    if is_key:
        layer = layer_group // groups_per_layer
        group = layer_group % groups_per_layer
        row_mask = rows < hd
        cache_offsets = (layer_stride.to(tl.int64) * layer
                         + (slot + group * group_size + columns[None, :]) * hd
                         + rows[:, None])
        entity = layer_group * hd + rows
    else:
        layer = layer_group
        row_count: tl.constexpr = chunk_size * hd // group_size
        row_mask = rows < row_count
        cache_offsets = (kv_stride.to(tl.int64)
                         + layer_stride.to(tl.int64) * layer + slot * hd
                         + rows[:, None] * group_size + columns[None, :])
        entity = layer * row_count + rows

    blob_base = chunk.to(tl.int64) * blob_stride.to(tl.int64)
    meta_base = chunk.to(tl.int64) * (blob_stride.to(tl.int64) // 2)
    byte_columns = tl.arange(0, group_bytes)
    code_offsets = (blob_base + code_offset + entity[:, None] * group_bytes
                    + byte_columns[None, :])

    if encode:
        values = tl.load(cache_ptr + cache_offsets, mask=row_mask[:, None], other=0.0).to(tl.float32)
        minimum = tl.min(values, axis=1)
        maximum = tl.max(values, axis=1)
        scale = (maximum - minimum) / ((1 << bits) - 1)
        scale = tl.where(scale == 0.0, 1.0, scale).to(tl.float16)
        minimum = minimum.to(tl.float16)
        quantized = tl.floor((values - minimum[:, None]) / scale[:, None] + 0.5)
        quantized = tl.maximum(0.0, tl.minimum(quantized, (1 << bits) - 1)).to(tl.uint32)
        quantized = tl.reshape(quantized, (ROWS, group_bytes, values_per_byte))
        shifts = tl.arange(0, values_per_byte) * bits
        packed = tl.sum(quantized << shifts[None, None, :], axis=2)
        tl.store(blob_ptr + code_offsets, packed.to(tl.uint8), mask=row_mask[:, None])
        tl.store(meta_ptr + meta_base + scale_offset + entity, scale, mask=row_mask)
        tl.store(meta_ptr + meta_base + minimum_offset + entity, minimum, mask=row_mask)
    else:
        packed = tl.load(blob_ptr + code_offsets, mask=row_mask[:, None], other=0).to(tl.uint32)
        shifts = tl.arange(0, values_per_byte) * bits
        quantized = (packed[:, :, None] >> shifts[None, None, :]) & ((1 << bits) - 1)
        quantized = tl.reshape(quantized, (ROWS, group_size)).to(tl.float32)
        scale = tl.load(meta_ptr + meta_base + scale_offset + entity, mask=row_mask)[:, None]
        minimum = tl.load(meta_ptr + meta_base + minimum_offset + entity, mask=row_mask)[:, None]
        values = quantized * scale + minimum
        tl.store(cache_ptr + cache_offsets, values, mask=row_mask[:, None])


def quantized_copy_chunks(kv_cache, blobs, slot_starts, chunk_size: int,
                          bits: int, encode: bool):
    num_layers, num_kv_heads, head_dim = kv_cache.size(1), kv_cache.size(4), kv_cache.size(5)
    hd = num_kv_heads * head_dim
    group_size = 64
    groups_per_layer = chunk_size // group_size
    values = num_layers * chunk_size * hd
    code_bytes = values * bits // 8
    k_params = num_layers * groups_per_layer * hd
    v_params = num_layers * chunk_size * hd // group_size
    offsets = (
        (0, code_bytes, code_bytes + k_params),
        (code_bytes, code_bytes + 2 * k_params, code_bytes + 2 * k_params + v_params),
    )
    meta = blobs.view(torch.float16)
    key_grid = (slot_starts.numel(), num_layers * groups_per_layer,
                triton.cdiv(hd, QUANT_ROWS))
    value_grid = (slot_starts.numel(), num_layers,
                  triton.cdiv(chunk_size * hd // group_size, QUANT_ROWS))
    for is_key, grid in ((True, key_grid), (False, value_grid)):
        code_offset, scale_offset, minimum_offset = offsets[not is_key]
        _quantized_copy_chunks_kernel[grid](
            kv_cache, blobs, meta, slot_starts,
            kv_cache.stride(0), kv_cache.stride(1), blobs.stride(0),
            code_offset, scale_offset, minimum_offset,
            hd, chunk_size, group_size, groups_per_layer, bits,
            encode, is_key, QUANT_ROWS,
        )
