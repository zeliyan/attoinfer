import torch
import triton
import triton.language as tl


@triton.jit
def _tree_attention_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    block_table_ptr, context_lens_ptr, tree_slots_ptr, tree_mask_ptr,
    scale,
    q_stride_n, q_stride_h,
    o_stride_n, o_stride_h,
    kv_stride_n, kv_stride_h,
    bt_stride,
    num_q, num_kv,
    GROUP: tl.constexpr,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_KV: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    kv_h = h // GROUP

    offs_t = tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, D_PAD)
    row = offs_t < num_q
    dim = offs_d < D
    q = tl.load(q_ptr + (b * num_q + offs_t)[:, None] * q_stride_n + h * q_stride_h
                + offs_d[None, :], mask=row[:, None] & dim[None, :], other=0.0)

    m_i = tl.full([BLOCK_T], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_T], tl.float32)
    acc = tl.zeros([BLOCK_T, D_PAD], tl.float32)

    context_len = tl.load(context_lens_ptr + b)
    for start in range(0, context_len, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        col = offs_n < context_len
        page = tl.load(block_table_ptr + b * bt_stride + offs_n // PAGE, mask=col, other=0)
        slot = page * PAGE + offs_n % PAGE
        base = slot[:, None] * kv_stride_n + kv_h * kv_stride_h + offs_d[None, :]
        k = tl.load(k_ptr + base, mask=col[:, None] & dim[None, :], other=0.0)
        v = tl.load(v_ptr + base, mask=col[:, None] & dim[None, :], other=0.0)
        qk = tl.dot(q, tl.trans(k)) * scale
        qk = tl.where(col[None, :], qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    offs_kv = tl.arange(0, BLOCK_KV)
    col = offs_kv < num_kv
    slot = tl.load(tree_slots_ptr + b * num_kv + offs_kv, mask=col, other=0)
    base = slot[:, None] * kv_stride_n + kv_h * kv_stride_h + offs_d[None, :]
    k = tl.load(k_ptr + base, mask=col[:, None] & dim[None, :], other=0.0)
    v = tl.load(v_ptr + base, mask=col[:, None] & dim[None, :], other=0.0)
    bits = tl.load(tree_mask_ptr + b * num_q + offs_t, mask=row, other=1)
    qk = tl.dot(q, tl.trans(k)) * scale
    visible = (((bits[:, None] >> offs_kv[None, :].to(tl.int64)) & 1) != 0) & col[None, :]
    qk = tl.where(visible, qk, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(qk, 1))
    p = tl.exp(qk - m_new[:, None])
    alpha = tl.exp(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)

    acc = acc / l_i[:, None]
    tl.store(o_ptr + (b * num_q + offs_t)[:, None] * o_stride_n + h * o_stride_h
             + offs_d[None, :], acc.to(o_ptr.dtype.element_ty),
             mask=row[:, None] & dim[None, :])


def tree_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    tree_slots: torch.Tensor,
    tree_mask: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Attention for a draft tree over paged KV.

    Every query sees the whole committed context (context_lens) plus the tree nodes allowed by
    its packed ancestor bitmask. tree_slots holds one cache slot per tree node; tree_mask holds
    one u64 per query whose bit j selects tree node j. Queries may outnumber nodes: a verify
    root whose KV already lives inside the context is a query with an all-zero mask.
    """
    batch, num_kv = tree_slots.shape
    num_q = tree_mask.size(1)
    total, num_heads, head_dim = q.shape
    assert total == batch * num_q and tree_mask.size(0) == batch
    num_kv_heads = k_cache.size(2)
    k = k_cache.view(-1, num_kv_heads, head_dim)
    v = v_cache.view(-1, num_kv_heads, head_dim)
    o = torch.empty_like(q)
    _tree_attention_kernel[(batch, num_heads)](
        q, k, v, o, block_table, context_lens, tree_slots, tree_mask, scale,
        q.stride(0), q.stride(1), o.stride(0), o.stride(1),
        k.stride(0), k.stride(1), block_table.stride(0), num_q, num_kv,
        GROUP=num_heads // num_kv_heads, PAGE=k_cache.size(1), D=head_dim,
        D_PAD=triton.next_power_of_2(head_dim),
        BLOCK_T=max(16, triton.next_power_of_2(num_q)),
        BLOCK_KV=max(16, triton.next_power_of_2(num_kv)), BLOCK_N=64, num_warps=4)
    return o
