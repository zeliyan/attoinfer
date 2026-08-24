import hashlib
import json
import os
from dataclasses import dataclass
from transformers import AutoConfig

from attoinfer.kvcache.codec import GROUP_SIZE, codec_nbytes
from attoinfer.offload.planner import POLICIES


@dataclass(slots=True)
class Config:
    # ---- Basics ----
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256   # GPU paged granularity; must be a multiple of 256 for FA-2
    num_kvcache_blocks: int = -1

    # ---- KV Cache optimization ----
    kvcache_chunk_size: int = 64    # reuse granularity for CPU/disk tiers, decoupled from the GPU page size
    cpu_cache_gb: float = 0.0       # 0 = CPU tier disabled
    disk_cache_path: str | None = None
    disk_cache_gb: float = 0.0      # 0 = disk tier disabled
    kv_storage_codec: str = "none"  # none | int8 | int4; offload tiers only, does not affect resident GPU KV
    enable_nonprefix_reuse: bool = False
    recompute_ratio: float = 0.15   # selective recompute ratio for non-prefix reuse (CacheBlend)
    nonprefix_min_chunks: int = 2   # skip the non-prefix path if fewer chunks than this are hit

    # ---- Weight offloading ----
    weight_offload_gb: float = 0.0  # weight bytes offloaded to host, 0 = all resident
    vram_budget_gb: float = 0.0     # 0 = fall back to gpu_memory_utilization; >0 overrides it to emulate edge VRAM
    vram_reserve_gb: float = 2.0    # activation working set held back from the weight budget; the CUDA context is measured
    weight_offload_buffers: int = 2
    weight_offload_placement: str = "prefix_resident"

    # ---- Speculative decoding ----
    spec_mode: str = "none"         # none | eagle (two-level) | hier (three-level)
    eagle_path: str | None = None
    ea_num_iter: int = 6            # EAGLE-3 drafting rounds
    ea_topk_per_iter: int = 10      # top-k expansion per round
    tree_size: int = 60             # pruned draft-tree nodes
    min_draft_length: int = 8       # minimum length of the sequence draft
    substitute_path: str | None = None    # quantized intermediate model
    bundle_nbytes: int = 0          # per-chunk bytes of one cache entry; gains the EAGLE payload in spec modes

    def __post_init__(self):
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8

        assert self.kvcache_block_size % self.kvcache_chunk_size == 0, "chunk must divide page"
        assert self.kv_storage_codec in ("none", "int8", "int4")
        # The disk tier reads through a pinned CPU slab, so it cannot stand alone
        assert self.disk_cache_gb == 0.0 or self.cpu_cache_gb > 0.0
        assert 0.0 <= self.recompute_ratio <= 1.0
        assert self.nonprefix_min_chunks > 0
        assert not self.enable_nonprefix_reuse or self.cpu_cache_gb > 0.0

        assert self.weight_offload_buffers >= 2, "prefetch needs at least double buffering"
        assert self.weight_offload_placement in POLICIES

        assert self.spec_mode in ("none", "eagle", "hier")
        assert self.tree_size + 1 <= 64, "the root plus every node must fit one u64 mask row"
        assert self.spec_mode == "none" or self.eagle_path is not None
        assert self.eagle_path is None or os.path.isdir(self.eagle_path)
        assert self.spec_mode != "hier" or self.substitute_path is not None
        assert self.ea_num_iter >= 1 and self.ea_topk_per_iter >= 1
        assert self.min_draft_length >= 1
        assert self.ea_num_iter + self.max_draft_length <= 64, \
            "the substitute's autoregressive tail shares one u64 visibility mask"
        assert self.spec_mode == "none" or self.max_num_batched_tokens >= self.max_model_len
        assert self.substitute_path is None or os.path.isdir(self.substitute_path)
        assert self.substitute_path is None or self.weight_offload_gb or self.vram_budget_gb, \
            "the substitute only replaces offloaded layers, so offloading must be active"
        # Edge-device positioning: the speculative path does not support TP
        assert self.spec_mode == "none" or self.tensor_parallel_size == 1

        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        head_dim = getattr(self.hf_config, "head_dim",
                           self.hf_config.hidden_size // self.hf_config.num_attention_heads)
        if self.kv_storage_codec != "none":
            assert self.kvcache_chunk_size % GROUP_SIZE == 0
            assert head_dim % GROUP_SIZE == 0

        self.bundle_nbytes = self.chunk_nbytes
        if self.spec_mode != "none":
            self.bundle_nbytes += self._eagle_chunk_nbytes(head_dim)

    def _eagle_chunk_nbytes(self, head_dim: int) -> int:
        with open(os.path.join(self.eagle_path, "config.json")) as f:
            c = json.load(f)
        kv_heads = c["num_key_value_heads"]
        eagle_head_dim = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        return 2 * self.kvcache_chunk_size * kv_heads * eagle_head_dim * self.hf_config.dtype.itemsize

    @property
    def model_uid(self) -> str:
        c = self.hf_config
        head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        sig = (f"{c.model_type}|{c.num_hidden_layers}|{c.num_key_value_heads}|{head_dim}"
               f"|{c.vocab_size}|{c.dtype}|tp{self.tensor_parallel_size}")
        return hashlib.sha256(sig.encode()).hexdigest()[:16]

    @property
    def chunk_nbytes(self) -> int:
        c = self.hf_config
        head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        return codec_nbytes(self.kv_storage_codec, c.num_hidden_layers,
                            self.kvcache_chunk_size,
                            c.num_key_value_heads // self.tensor_parallel_size,
                            head_dim, c.dtype.itemsize)

    @property
    def cpu_cache_chunks(self) -> int:
        return int(self.cpu_cache_gb * 2**30) // self.bundle_nbytes

    @property
    def disk_cache_chunks(self) -> int:
        return int(self.disk_cache_gb * 2**30) // self.bundle_nbytes

    @property
    def eagle_uid(self) -> str:
        h = hashlib.sha256()
        for name in sorted(os.listdir(self.eagle_path)):
            path = os.path.join(self.eagle_path, name)
            h.update(f"{name}:{os.path.getsize(path)}".encode())
            if os.path.isfile(path):
                with open(path, "rb") as f:
                    h.update(f.read(1 << 16))
        return h.hexdigest()[:16]

    @property
    def spec_width(self) -> int:
        """Frontier width per drafting round; tree_size buys width at a fixed depth."""
        return max(1, min(self.tree_size // self.ea_num_iter, self.ea_topk_per_iter))

    @property
    def spec_num_nodes(self) -> int:
        return self.spec_width * self.ea_num_iter

    @property
    def max_draft_length(self) -> int:
        return self.min_draft_length + self.ea_num_iter

    @property
    def kv_bytes_per_token(self) -> int:
        c = self.hf_config
        head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
        num_kv_heads = c.num_key_value_heads // self.tensor_parallel_size
        return 2 * c.num_hidden_layers * num_kv_heads * head_dim * c.dtype.itemsize
