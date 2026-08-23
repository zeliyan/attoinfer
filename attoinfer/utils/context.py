from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    blend_mask: torch.Tensor | None = None
    recompute_ratio: float = 0.0
    blend_layer: int = 1
    sample_indices: torch.Tensor | None = None
    source_rows: torch.Tensor | None = None
    forced_mask: torch.Tensor | None = None
    blend_chunk_size: int = 64
    tree_slots: torch.Tensor | None = None
    tree_mask: torch.Tensor | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0,
                max_seqlen_k=0, slot_mapping=None, context_lens=None,
                block_tables=None, blend_mask=None, recompute_ratio=0.0,
                blend_layer=1, sample_indices=None, blend_chunk_size=64,
                tree_slots=None, tree_mask=None, forced_mask=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                       max_seqlen_k, slot_mapping, context_lens, block_tables,
                       blend_mask, recompute_ratio, blend_layer, sample_indices)
    _CONTEXT.blend_chunk_size = blend_chunk_size
    _CONTEXT.tree_slots = tree_slots
    _CONTEXT.tree_mask = tree_mask
    _CONTEXT.forced_mask = forced_mask


def select_context(selected: torch.Tensor, positions: torch.Tensor):
    context = _CONTEXT
    boundaries = context.cu_seqlens_q.tolist()
    selected_list = selected.tolist()
    position_list = positions[selected].tolist()
    sequence_ids = []
    seq = 0
    for index in selected_list:
        while index >= boundaries[seq + 1]:
            seq += 1
        sequence_ids.append(seq)

    runs = []
    for compact, (seq, position) in enumerate(zip(sequence_ids, position_list)):
        if not runs or seq != runs[-1][0] or position != runs[-1][2] + 1:
            runs.append([seq, compact, position, position])
        else:
            runs[-1][2] = position

    cu_q = [0]
    cu_k = [0]
    rows = []
    for seq, start, end_position, _ in runs:
        length = end_position - position_list[start] + 1
        cu_q.append(cu_q[-1] + length)
        cu_k.append(cu_k[-1] + end_position + 1)
        rows.append(context.block_tables[seq])

    sample_indices = []
    compact_by_source = {source: compact for compact, source in enumerate(selected_list)}
    for seq in range(len(boundaries) - 1):
        sample_indices.append(compact_by_source[boundaries[seq + 1] - 1])

    device = selected.device
    context.cu_seqlens_q = torch.tensor(cu_q, dtype=torch.int32, device=device)
    context.cu_seqlens_k = torch.tensor(cu_k, dtype=torch.int32, device=device)
    context.max_seqlen_q = max(cu_q[i + 1] - cu_q[i] for i in range(len(cu_q) - 1))
    context.max_seqlen_k = max(cu_k[i + 1] - cu_k[i] for i in range(len(cu_k) - 1))
    context.slot_mapping = context.slot_mapping[selected]
    context.block_tables = torch.stack(rows)
    context.blend_mask = None
    context.sample_indices = torch.tensor(sample_indices, dtype=torch.int64, device=device)
    context.source_rows = selected

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
