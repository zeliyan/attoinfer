import triton
import triton.language as tl

BLOCK = 1024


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
