import torch
from torch import nn
import torch.distributed as dist
from transformers import Qwen3Config

from attoinfer.layers.activation import SiluAndMul
from attoinfer.layers.attention import Attention
from attoinfer.layers.layernorm import RMSNorm
from attoinfer.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from attoinfer.layers.rotary_embedding import get_rope
from attoinfer.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from attoinfer.offload.offloader import bind_host
from attoinfer.utils.context import get_context, select_context


class Qwen3Attention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
        layer_id: int = 0,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias
        self.layer_id = layer_id

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        if isinstance(rope_scaling, dict):
            rope_theta = rope_scaling.get("rope_theta", rope_theta)
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        selected = None
        context = get_context()
        if context.blend_mask is not None and self.layer_id == context.blend_layer:
            slots = context.slot_mapping.to(torch.int64)
            cached_k = self.attn.k_cache.view(-1, self.num_kv_heads, self.head_dim)[slots]
            cached_v = self.attn.v_cache.view(-1, self.num_kv_heads, self.head_dim)[slots]
            scores = ((k.float() - cached_k.float()).square().sum((1, 2))
                      + (v.float() - cached_v.float()).square().sum((1, 2)))
            if dist.get_world_size() > 1:
                dist.all_reduce(scores)
            required = ~context.blend_mask
            boundaries = context.cu_seqlens_q
            required[boundaries[1:] - 1] = True
            if context.forced_mask is not None: 
                required |= context.forced_mask
            selected_mask = required.clone()
            for left, right in zip(boundaries[:-1].tolist(), boundaries[1:].tolist()):
                hit_mask = context.blend_mask[left:right]
                count = min(int(hit_mask.sum()), int((right - left) * context.recompute_ratio))
                if count:
                    chunk_ids = positions[left:right] // context.blend_chunk_size
                    candidates = chunk_ids[hit_mask].unique()
                    chunk_scores = torch.stack([
                        scores[left:right].masked_fill(
                            ~(hit_mask & (chunk_ids == chunk_id)), -1.0).max()
                        for chunk_id in candidates])
                    num_chunks = min(len(candidates),
                                     (count + context.blend_chunk_size - 1)
                                     // context.blend_chunk_size)
                    chosen = candidates[chunk_scores.topk(num_chunks).indices]
                    selected_mask[left:right] |= hit_mask & torch.isin(chunk_ids, chosen)
            selected = selected_mask.nonzero().flatten()
            select_context(selected, positions)
            q, k, v = q[selected], k[selected], v[selected]
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output, selected


class Qwen3MLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3DecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
        layer_id: int,
    ) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.offloader = None
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
            layer_id=layer_id,
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.offloader is not None:
            self.offloader.step(self.layer_id)
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states, selected = self.self_attn(positions, hidden_states)
        if selected is not None:
            residual = residual[selected]
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual, selected


def aux_layer_ids(num_layers: int) -> tuple[int, int, int]:
    return 2, num_layers // 2, num_layers - 3


class Qwen3Model(nn.Module):

    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(bind_host(Qwen3DecoderLayer(config, i)
                                              for i in range(config.num_hidden_layers)))
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.aux_layers: tuple[int, ...] = ()
        self.aux_hidden_states: torch.Tensor | None = None

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        aux = []
        for i, layer in enumerate(self.layers):
            if i in self.aux_layers:
                aux.append(hidden_states if residual is None else hidden_states + residual)
            hidden_states, residual, selected = layer(positions, hidden_states, residual)
            if selected is not None:
                positions = positions[selected]
        self.aux_hidden_states = torch.cat(aux, dim=-1) if aux else None
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


class Qwen3ForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)
