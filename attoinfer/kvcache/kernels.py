import torch
import triton
import triton.language as tl

BLOCK = 1024
QUANT_ROWS = 128


@triton.jit
def _copy_chunks_kernel(
    cache_ptr, stage_ptr, slot_starts_ptr, old_starts_ptr, new_starts_ptr, rope_ptr,
    kv_stride, layer_stride,
    hd: tl.constexpr, head_dim: tl.constexpr, chunk_size: tl.constexpr,
    num_layers: tl.constexpr, to_stage: tl.constexpr,
    reposition: tl.constexpr, BLOCK: tl.constexpr,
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
        values = tl.load(stage_ptr + stage_off + offs, mask=mask).to(tl.float32)
        if reposition and kvl < num_layers:
            token = offs // hd
            dim = offs % head_dim
            half: tl.constexpr = head_dim // 2
            pair_dim = tl.where(dim < half, dim + half, dim - half)
            pair = tl.load(stage_ptr + stage_off + offs + pair_dim - dim, mask=mask)
            x = tl.where(dim < half, values, pair).to(tl.float32)
            y = tl.where(dim < half, pair, values).to(tl.float32)
            frequency = dim % half
            old_position = tl.load(old_starts_ptr + chunk) + token
            new_position = tl.load(new_starts_ptr + chunk) + token
            old_cos = tl.load(rope_ptr + old_position * head_dim + frequency)
            old_sin = tl.load(rope_ptr + old_position * head_dim + half + frequency)
            new_cos = tl.load(rope_ptr + new_position * head_dim + frequency)
            new_sin = tl.load(rope_ptr + new_position * head_dim + half + frequency)
            reverse_x = x * old_cos + y * old_sin
            reverse_y = y * old_cos - x * old_sin
            rotated_x = reverse_x * new_cos - reverse_y * new_sin
            rotated_y = reverse_y * new_cos + reverse_x * new_sin
            rotated = tl.where(dim < half, rotated_x, rotated_y)
            values = tl.where(old_position == new_position, values, rotated)
        tl.store(cache_ptr + cache_off + offs, values, mask=mask)


def copy_chunks(kv_cache, staging, slot_starts, to_stage: bool,
                old_starts=None, new_starts=None, rope=None):
    num_layers, num_kv_heads, head_dim = kv_cache.size(1), kv_cache.size(4), kv_cache.size(5)
    hd = num_kv_heads * head_dim
    chunk_size = staging.size(3)
    reposition = old_starts is not None
    if not reposition:
        old_starts = new_starts = slot_starts
        rope = kv_cache
    grid = (slot_starts.numel(), 2 * num_layers, triton.cdiv(chunk_size * hd, BLOCK))
    _copy_chunks_kernel[grid](
        kv_cache, staging, slot_starts, old_starts, new_starts, rope,
        kv_cache.stride(0), kv_cache.stride(1),
        hd, head_dim, chunk_size, num_layers, to_stage, reposition, BLOCK,
    )


@triton.jit
def _quantized_copy_chunks_kernel(
    cache_ptr, blob_ptr, meta_ptr, slot_starts_ptr,
    old_starts_ptr, new_starts_ptr, rope_ptr,
    kv_stride, layer_stride, blob_stride,
    code_offset: tl.constexpr, scale_offset: tl.constexpr, minimum_offset: tl.constexpr,
    hd: tl.constexpr, chunk_size: tl.constexpr, group_size: tl.constexpr,
    groups_per_layer: tl.constexpr, bits: tl.constexpr,
    head_dim: tl.constexpr, encode: tl.constexpr, is_key: tl.constexpr,
    reposition: tl.constexpr, ROWS: tl.constexpr,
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
        if reposition and is_key:
            half: tl.constexpr = head_dim // 2
            dim = rows % head_dim
            pair_rows = tl.where(dim < half, rows + half, rows - half)
            pair_entity = layer_group * hd + pair_rows
            pair_code_offsets = (blob_base + code_offset + pair_entity[:, None] * group_bytes
                                 + byte_columns[None, :])
            pair_packed = tl.load(blob_ptr + pair_code_offsets,
                                  mask=row_mask[:, None], other=0).to(tl.uint32)
            pair_quantized = ((pair_packed[:, :, None] >> shifts[None, None, :])
                              & ((1 << bits) - 1))
            pair_quantized = tl.reshape(pair_quantized,
                                        (ROWS, group_size)).to(tl.float32)
            pair_scale = tl.load(meta_ptr + meta_base + scale_offset + pair_entity,
                                 mask=row_mask)[:, None]
            pair_minimum = tl.load(meta_ptr + meta_base + minimum_offset + pair_entity,
                                   mask=row_mask)[:, None]
            pair_values = pair_quantized * pair_scale + pair_minimum
            x = tl.where(dim[:, None] < half, values, pair_values)
            y = tl.where(dim[:, None] < half, pair_values, values)
            frequency = dim % half
            old_position = tl.load(old_starts_ptr + chunk) + group * group_size + columns
            new_position = tl.load(new_starts_ptr + chunk) + group * group_size + columns
            old_cos = tl.load(rope_ptr + old_position[None, :] * head_dim
                              + frequency[:, None])
            old_sin = tl.load(rope_ptr + old_position[None, :] * head_dim + half
                              + frequency[:, None])
            new_cos = tl.load(rope_ptr + new_position[None, :] * head_dim
                              + frequency[:, None])
            new_sin = tl.load(rope_ptr + new_position[None, :] * head_dim + half
                              + frequency[:, None])
            reverse_x = x * old_cos + y * old_sin
            reverse_y = y * old_cos - x * old_sin
            rotated_x = reverse_x * new_cos - reverse_y * new_sin
            rotated_y = reverse_y * new_cos + reverse_x * new_sin
            rotated = tl.where(dim[:, None] < half, rotated_x, rotated_y)
            values = tl.where(old_position[None, :] == new_position[None, :],
                              values, rotated)
        tl.store(cache_ptr + cache_offsets, values, mask=row_mask[:, None])


def quantized_copy_chunks(kv_cache, blobs, slot_starts, chunk_size: int,
                           bits: int, encode: bool, old_starts=None,
                           new_starts=None, rope=None):
    num_layers, num_kv_heads, head_dim = kv_cache.size(1), kv_cache.size(4), kv_cache.size(5)
    hd = num_kv_heads * head_dim
    group_size = 64
    groups_per_layer = chunk_size // group_size
    reposition = old_starts is not None
    if not reposition:
        old_starts = new_starts = slot_starts
        rope = kv_cache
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
            kv_cache, blobs, meta, slot_starts, old_starts, new_starts, rope,
            kv_cache.stride(0), kv_cache.stride(1), blobs.stride(0),
            code_offset, scale_offset, minimum_offset,
            hd, chunk_size, group_size, groups_per_layer, bits, head_dim,
            encode, is_key, reposition, QUANT_ROWS,
        )
