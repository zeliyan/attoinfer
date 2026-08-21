import json
import os

import torch
from torch import nn

from attoinfer.layers.activation import SiluAndMul
from attoinfer.layers.attention import Attention
from attoinfer.layers.layernorm import RMSNorm
from attoinfer.layers.rotary_embedding import RotaryEmbedding
from attoinfer.spec.tree import DraftTree
from attoinfer.utils.context import set_context
from attoinfer.utils.loader import read_state_dict


class Eagle3Attention(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int, head_dim: int,
                 rope_theta: float, max_position: int):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_size = num_heads * head_dim
        self.kv_size = num_kv_heads * head_dim
        self.qkv_proj = nn.Linear(2 * hidden_size, self.q_size + 2 * self.kv_size, bias=False)
        self.o_proj = nn.Linear(self.q_size, hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(head_dim, head_dim, max_position, rope_theta)
        self.attn = Attention(num_heads, head_dim, head_dim ** -0.5, num_kv_heads)

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv_proj(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q, k = self.rotary_emb(positions, q, k)
        return self.o_proj(self.attn(q, k, v).flatten(1, -1))


class Eagle3Layer(nn.Module):

    def __init__(self, config: dict):
        super().__init__()
        hidden_size = config["hidden_size"]
        eps = config["rms_norm_eps"]
        self.self_attn = Eagle3Attention(
            hidden_size, config["num_attention_heads"], config["num_key_value_heads"],
            config.get("head_dim") or hidden_size // config["num_attention_heads"],
            config["rope_theta"], config["max_position_embeddings"])
        self.gate_up_proj = nn.Linear(hidden_size, 2 * config["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(config["intermediate_size"], hidden_size, bias=False)
        self.act_fn = SiluAndMul()
        self.input_layernorm = RMSNorm(hidden_size, eps=eps)
        self.hidden_norm = RMSNorm(hidden_size, eps=eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=eps)

    def forward(self, positions: torch.Tensor, embeds: torch.Tensor,
                hidden: torch.Tensor) -> torch.Tensor:
        x = torch.cat((self.input_layernorm(embeds), self.hidden_norm(hidden)), dim=-1)
        hidden = hidden + self.self_attn(positions, x)
        x = self.post_attention_layernorm(hidden)
        return hidden + self.down_proj(self.act_fn(self.gate_up_proj(x)))


class Eagle3Head(nn.Module):

    def __init__(self, config: dict, embed_tokens: nn.Module):
        super().__init__()
        hidden_size = config["hidden_size"]
        self.hidden_size = hidden_size
        self.draft_vocab_size = config["draft_vocab_size"]
        self.fc = nn.Linear(3 * hidden_size, hidden_size, bias=False)
        self.midlayer = Eagle3Layer(config)
        self.norm = RMSNorm(hidden_size, eps=config["rms_norm_eps"])
        self.lm_head = nn.Linear(hidden_size, self.draft_vocab_size, bias=False)
        self.embed_tokens = [embed_tokens]    # not a submodule: the target owns these weights
        self.register_buffer("d2t", torch.zeros(self.draft_vocab_size, dtype=torch.int64),
                             persistent=False)

    @property
    def attn(self) -> Attention:
        return self.midlayer.self_attn.attn

    def fuse(self, aux_hidden_states: torch.Tensor) -> torch.Tensor:
        return self.fc(aux_hidden_states)

    def forward(self, token_ids: torch.Tensor, hidden: torch.Tensor,
                positions: torch.Tensor) -> torch.Tensor:
        return self.midlayer(positions, self.embed_tokens[0](token_ids), hidden)

    def draft_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.lm_head(self.norm(hidden))

    def to_target(self, draft_ids: torch.Tensor) -> torch.Tensor:
        return draft_ids + self.d2t[draft_ids]


class Eagle3Drafter:

    def __init__(self, head: Eagle3Head, config):
        self.head = head
        self.num_iter = config.ea_num_iter
        self.topk = config.ea_topk_per_iter
        self.width = config.spec_width
        self.num_nodes = config.spec_num_nodes
        self.bit = 1 << torch.arange(self.num_nodes, dtype=torch.int64, device="cuda")

    def advance(self, aux_hidden: torch.Tensor, token_ids: torch.Tensor,
                positions: torch.Tensor, last_indices: torch.Tensor) -> torch.Tensor:
        feature = self.head(token_ids, self.head.fuse(aux_hidden), positions)
        return feature[last_indices]

    def expand(self, feature: torch.Tensor, base_positions: torch.Tensor,
               scratch_slots: torch.Tensor, block_tables: torch.Tensor,
               context_lens: torch.Tensor) -> DraftTree:
        batch, hidden_size = feature.shape
        width, topk = self.width, self.topk
        parents = feature.unsqueeze(1)
        logprob = torch.zeros(batch, 1, device=feature.device)
        tokens, parent_ids, depths, masks, logprobs = [], [], [], [], []
        for depth in range(1, self.num_iter + 1):
            scores = self.head.draft_logits(parents.flatten(0, 1)).float().log_softmax(-1)
            candidates = scores.view(batch, -1, scores.size(-1)).topk(topk, dim=-1)
            ranked = (logprob.unsqueeze(-1) + candidates.values).flatten(1).topk(width, dim=-1)
            parent_index = ranked.indices // topk
            draft_ids = candidates.indices.flatten(1).gather(1, ranked.indices)
            offset = (depth - 1) * width
            self_bits = self.bit[offset:offset + width].expand(batch, width)
            if depth == 1:
                parent_ids.append(torch.full_like(parent_index, -1, dtype=torch.int32))
                masks.append(self_bits.contiguous())
            else:
                global_parent = parent_index + (depth - 2) * width
                parent_ids.append(global_parent.to(torch.int32))
                masks.append(self_bits | torch.cat(masks, 1).gather(1, global_parent))
            tokens.append(self.head.to_target(draft_ids))
            depths.append(torch.full_like(parent_index, depth, dtype=torch.int32))
            logprobs.append(ranked.values)
            logprob = ranked.values
            if depth == self.num_iter:
                break
            slots = scratch_slots[:, offset:offset + width].contiguous()
            set_context(False, slot_mapping=slots.flatten(), context_lens=context_lens,
                        block_tables=block_tables,
                        tree_slots=scratch_slots[:, :offset + width].contiguous(),
                        tree_mask=masks[-1])
            hidden = parents.gather(1, parent_index.unsqueeze(-1).expand(-1, -1, hidden_size))
            parents = self.head(
                tokens[-1].flatten(), hidden.flatten(0, 1),
                (base_positions + depth - 1).repeat_interleave(width)).view(batch, width, -1)
        return DraftTree(torch.cat(tokens, 1), torch.cat(parent_ids, 1), torch.cat(depths, 1),
                         torch.cat(masks, 1), torch.cat(logprobs, 1))


def head_bytes(path: str, itemsize: int) -> int:
    with open(os.path.join(path, "config.json")) as f:
        c = json.load(f)
    hidden, inter = c["hidden_size"], c["intermediate_size"]
    heads, kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
    head_dim = c.get("head_dim") or hidden // heads
    params = (3 * hidden * hidden                                  # fc
              + 2 * hidden * (heads + 2 * kv_heads) * head_dim     # qkv
              + heads * head_dim * hidden                          # o
              + 3 * hidden * inter                                 # gate, up, down
              + c["draft_vocab_size"] * hidden                     # draft lm_head
              + 4 * hidden)                                        # norms
    return params * itemsize


def load_eagle_head(path: str, embed_tokens: nn.Module) -> Eagle3Head:
    with open(os.path.join(path, "config.json")) as f:
        config = json.load(f)
    head = Eagle3Head(config, embed_tokens)
    state = read_state_dict(path)
    dtype = head.fc.weight.dtype
    head.fc.weight.data.copy_(state["fc.weight"])
    head.norm.weight.data.copy_(state["norm.weight"])
    head.lm_head.weight.data.copy_(state["lm_head.weight"])
    head.d2t.copy_(state["d2t"])
    layer, prefix = head.midlayer, "midlayer."
    for name in ("input_layernorm", "hidden_norm", "post_attention_layernorm"):
        getattr(layer, name).weight.data.copy_(state[f"{prefix}{name}.weight"])
    layer.self_attn.qkv_proj.weight.data.copy_(torch.cat(
        [state[f"{prefix}self_attn.{n}_proj.weight"] for n in ("q", "k", "v")]).to(dtype))
    layer.self_attn.o_proj.weight.data.copy_(state[f"{prefix}self_attn.o_proj.weight"])
    layer.gate_up_proj.weight.data.copy_(torch.cat(
        [state[f"{prefix}mlp.{n}_proj.weight"] for n in ("gate", "up")]).to(dtype))
    layer.down_proj.weight.data.copy_(state[f"{prefix}mlp.down_proj.weight"])
    return head
