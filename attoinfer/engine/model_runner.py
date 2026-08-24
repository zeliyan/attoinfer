import pickle
import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from attoinfer.config import Config
from attoinfer.engine.sequence import Sequence
from attoinfer.models.qwen3 import Qwen3ForCausalLM
from attoinfer.layers.sampler import Sampler
from attoinfer.layers.rotary_embedding import get_rope
from attoinfer.kvcache.transfer import STAGING_BYTES, TransferEngine
from attoinfer.offload.offloader import Offloader, set_offload_layers
from attoinfer.offload.planner import Placement, plan
from attoinfer.utils.context import set_context, get_context, reset_context
from attoinfer.utils.loader import load_model


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.transfer: TransferEngine | None = None
        self.offloader: Offloader | None = None
        self.substitute: torch.nn.Module | None = None
        self.drafter = None
        self.spec = None

        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        torch.cuda.set_device(rank)
        default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(hf_config.dtype)
        torch.set_default_device("cuda")
        self.placement = placement = self.plan_offload()
        self.model = Qwen3ForCausalLM(hf_config)
        load_model(self.model, config.model)
        if placement.offloaded:
            self.offloader = Offloader(self.model.model.layers, placement,
                                       config.weight_offload_buffers)
            self.enforce_eager = True    # CUDA Graph cannot capture the prefetch stream
            torch.cuda.empty_cache()
        self.load_peak = torch.cuda.max_memory_allocated()
        self.sampler = Sampler()
        self.warmup_model()
        if config.substitute_path and placement.offloaded:
            from attoinfer.offload.substitute import build_substitute
            self.substitute = build_substitute(self.model, placement, config.substitute_path)
        self.setup_spec()
        self.allocate_kv_cache()
        if not self.enforce_eager:
            self.capture_cudagraph()
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)

        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(name="attoinfer", create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name="attoinfer")
                self.loop()

    def exit(self):
        if self.world_size > 1:
            self.shm.close()
            dist.barrier()
            if self.rank == 0:
                self.shm.unlink()
        if not self.enforce_eager:
            del self.graphs, self.graph_pool
        torch.cuda.synchronize()
        if self.transfer is not None:
            self.transfer.close()
        dist.destroy_process_group()

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        while any(event.is_set() for event in self.event):    # the buffer is still being read
            pass
        data = pickle.dumps([method_name, *args])
        n = len(data)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        method = getattr(self, method_name, None)
        return method(*args)

    def plan_offload(self) -> Placement:
        config = self.config
        torch.zeros(1)
        free, total = torch.cuda.mem_get_info()
        set_offload_layers([])
        with torch.device("meta"):
            probe = Qwen3ForCausalLM(config.hf_config)
        num_layers = len(probe.model.layers)
        layer_bytes = sum(p.numel() * p.element_size()
                          for p in probe.model.layers[0].parameters())
        other_bytes = sum(p.numel() * p.element_size()
                          for name, p in probe.named_parameters()
                          if not name.startswith("model.layers."))
        if config.hf_config.tie_word_embeddings:
            other_bytes -= probe.lm_head.weight.numel() * probe.lm_head.weight.element_size()
        substitute_bytes = 0
        if config.substitute_path:
            from attoinfer.offload.substitute import substitute_layer_bytes
            substitute_bytes = substitute_layer_bytes(probe.model.layers[0])
        del probe
        get_rope.cache_clear()    # the probe poisoned the shared rope cache with meta tensors

        spec_bytes = 0
        if config.spec_mode != "none":
            from attoinfer.spec.eagle import head_bytes
            spec_bytes = head_bytes(config.eagle_path, config.hf_config.dtype.itemsize)
        budget = config.vram_budget_gb * 2**30 or total * config.gpu_memory_utilization
        reserve = (config.max_model_len * config.kv_bytes_per_token
                   + (total - free - torch.cuda.memory_reserved())
                   + int(config.vram_reserve_gb * 2**30) + spec_bytes)
        placement = plan(num_layers, layer_bytes, other_bytes, int(budget), int(reserve),
                         int(config.weight_offload_gb * 2**30),
                         config.weight_offload_buffers, config.weight_offload_placement,
                         substitute_bytes)
        set_offload_layers(placement.offloaded)
        return placement

    def warmup_model(self):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        num_seqs = min(max_num_batched_tokens // seq_len, self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
        self.run(seqs, True)
        torch.cuda.empty_cache()

    def setup_spec(self):
        """Build the EAGLE-3 drafter. Its KV cache is allocated with the target's, sharing the
        same paging so a sequence's block table indexes both."""
        config = self.config
        if config.spec_mode == "none":
            return
        from attoinfer.spec.eagle import Eagle3Drafter, load_eagle_head
        from attoinfer.models.qwen3 import aux_layer_ids
        self.model.model.aux_layers = aux_layer_ids(config.hf_config.num_hidden_layers)
        self.eagle_head = load_eagle_head(config.eagle_path, self.model.model.embed_tokens)
        self.drafter = Eagle3Drafter(self.eagle_head, config)
        self.enforce_eager = True    # the tree paths run at q_len > 1, outside any captured graph

    def allocate_kv_cache(self):
        config = self.config
        hf_config = config.hf_config
        free, total = torch.cuda.mem_get_info()
        used = total - free
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * hf_config.dtype.itemsize
        draft_attn = self.eagle_head.midlayer.self_attn if self.drafter is not None else None
        if draft_attn is not None:
            block_bytes += (2 * self.block_size * draft_attn.num_kv_heads
                            * draft_attn.head_dim * hf_config.dtype.itemsize)
        budget = total * config.gpu_memory_utilization
        if config.vram_budget_gb:
            budget = min(budget, config.vram_budget_gb * 2**30)
        staging = 0
        if config.cpu_cache_chunks:
            staging = 2 * (STAGING_BYTES
                           + max(1, STAGING_BYTES // config.chunk_nbytes)
                           * (config.bundle_nbytes - config.chunk_nbytes))
        if config.num_kvcache_blocks <= 0:
            config.num_kvcache_blocks = int(budget - used - peak + current - staging) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        for model in filter(None, (self.model, self.substitute)):
            layer_id = 0
            for module in model.modules():
                if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                    module.k_cache = self.kv_cache[0, layer_id]
                    module.v_cache = self.kv_cache[1, layer_id]
                    layer_id += 1
        if draft_attn is not None:
            self.eagle_kv_cache = torch.empty(2, config.num_kvcache_blocks, self.block_size,
                                              draft_attn.num_kv_heads, draft_attn.head_dim)
            draft_attn.attn.k_cache = self.eagle_kv_cache[0]
            draft_attn.attn.v_cache = self.eagle_kv_cache[1]
            from attoinfer.spec.pipeline import SpecPipeline
            tree_filter = None
            if config.spec_mode == "hier":
                from attoinfer.spec.filter import QuantTreeFilter
                tree_filter = QuantTreeFilter(self, config)
            self.spec = SpecPipeline(self, self.eagle_head, self.drafter, self.eagle_kv_cache,
                                     tree_filter)
        if config.cpu_cache_chunks:
            from attoinfer.kvcache.codec import codec_nbytes
            from attoinfer.kvcache.transfer import KVTransferBundle, SharedPool
            rope = self.model.model.layers[0].self_attn.rotary_emb.cos_sin_cache
            disk_path = config.disk_cache_path if config.disk_cache_chunks else None
            if draft_attn is None:
                self.transfer = TransferEngine(self.kv_cache, config.kvcache_chunk_size,
                                               config.cpu_cache_chunks, disk_path, self.rank,
                                               config.kv_storage_codec, rope)
            else:
                target_nbytes = codec_nbytes(config.kv_storage_codec, hf_config.num_hidden_layers,
                                             config.kvcache_chunk_size, num_kv_heads, head_dim,
                                             hf_config.dtype.itemsize)
                eagle_nbytes = codec_nbytes("none", 1, config.kvcache_chunk_size,
                                            draft_attn.num_kv_heads, draft_attn.head_dim,
                                            hf_config.dtype.itemsize)
                shared = SharedPool(config.cpu_cache_chunks, target_nbytes + eagle_nbytes)
                eagle_rope = self.eagle_head.midlayer.self_attn.rotary_emb.cos_sin_cache
                target = TransferEngine(self.kv_cache, config.kvcache_chunk_size,
                                        config.cpu_cache_chunks, disk_path, self.rank,
                                        config.kv_storage_codec, rope,
                                        (shared.buffers, 0, target_nbytes + eagle_nbytes))
                eagle = TransferEngine(self.eagle_kv_cache.unsqueeze(1),
                                       config.kvcache_chunk_size, config.cpu_cache_chunks,
                                       disk_path, self.rank, "none", eagle_rope,
                                       (shared.buffers, target_nbytes,
                                        target_nbytes + eagle_nbytes), ".eagle",
                                       target.staging_chunks)
                self.transfer = KVTransferBundle([target, eagle])

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        return block_tables

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        blend_mask = []
        forced_mask = []
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            for position in range(start, end):
                blend_mask.append(any(left <= position < right
                                      for left, right in seq.nonprefix_ranges))
                forced_mask.append(any(left <= position < right
                                       for left, right in seq.eagle_ranges))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        if cu_seqlens_k[-1] > cu_seqlens_q[-1] or any(blend_mask):    # prefix cache
            block_tables = self.prepare_block_tables(seqs)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        blend_mask = torch.tensor(blend_mask, dtype=torch.bool, pin_memory=True).cuda(non_blocking=True)
        if not blend_mask.any():
            blend_mask = None
        forced = None
        if any(forced_mask):
            forced = torch.tensor(forced_mask, dtype=torch.bool,
                                  pin_memory=True).cuda(non_blocking=True)
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
                    slot_mapping, None, block_tables, blend_mask,
                    self.config.recompute_ratio,
                    min(1, self.config.hf_config.num_hidden_layers - 1),
                    blend_chunk_size=self.config.kvcache_chunk_size, forced_mask=forced)
        return input_ids, positions

    def prepare_extend(self, seqs: list[Sequence]):
        if any(seq.num_scheduled_tokens > 1 for seq in seqs):
            input_ids = []
            positions = []
            slot_mapping = []
            cu_seqlens_q = [0]
            cu_seqlens_k = [0]
            max_seqlen_q = 0
            max_seqlen_k = 0
            for seq in seqs:
                assert seq.num_cached_tokens == seq.num_committed_tokens - 1
                seqlen_q = seq.num_scheduled_tokens
                assert len(seq.draft_token_ids) == seqlen_q - 1
                start = seq.num_cached_tokens
                end = start + seqlen_q
                input_ids.extend([seq.last_token, *seq.draft_token_ids])
                positions.extend(range(start, end))
                slot_mapping.extend(seq.block_table[position // self.block_size]
                                    * self.block_size + position % self.block_size
                                    for position in range(start, end))
                cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
                cu_seqlens_k.append(cu_seqlens_k[-1] + end)
                max_seqlen_q = max(max_seqlen_q, seqlen_q)
                max_seqlen_k = max(max_seqlen_k, end)
            input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
            positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
            slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
            block_tables = self.prepare_block_tables(seqs)
            set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q,
                        max_seqlen_k, slot_mapping, block_tables=block_tables)
            return input_ids, positions

        input_ids = []
        positions = []
        slot_mapping = []
        context_lens = []
        for seq in seqs:
            assert seq.num_cached_tokens == seq.num_committed_tokens - 1
            input_ids.append(seq.last_token)
            position = seq.num_committed_tokens - 1
            positions.append(position)
            context_lens.append(seq.num_committed_tokens)
            slot_mapping.append(seq.block_table[position // self.block_size]
                                * self.block_size + position % self.block_size)
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        block_tables = self.prepare_block_tables(seqs)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence]):
        temperatures = [seq.temperature for seq in seqs]
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        return temperatures

    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            return self.model.compute_logits(self.model(input_ids, positions))
        else:
            bs = input_ids.size(0)
            context = get_context()
            graph = self.graphs[next(key for key in self.graph_bs if key[0] >= bs)]
            graph_vars = self.graph_vars
            graph_vars["input_ids"][:bs] = input_ids
            graph_vars["positions"][:bs] = positions
            graph_vars["slot_mapping"].fill_(-1)
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            graph_vars["context_lens"].zero_()
            graph_vars["context_lens"][:bs] = context.context_lens
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            graph.replay()
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    def kv_offload(self, ops: list[tuple[int, int, int]]):
        self.transfer.offload(ops)

    def run(self, seqs: list[Sequence], is_prefill: bool, load_ops: list | None = None) -> list[int]:
        if self.transfer is not None:
            self.transfer.before_write()
            if load_ops:
                self.transfer.load(load_ops)
        if self.spec is not None:
            token_ids = self.spec.step(seqs, is_prefill)
            reset_context()
            return token_ids
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_extend(seqs)
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        logits = self.run_model(input_ids, positions, get_context().is_prefill)
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        reset_context()
        return token_ids

    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        graph_sizes = {size for size in [1, 2, 4, 8, *range(16, max_bs + 1, 16)]
                       if size <= max_bs}
        graph_sizes.add(max_bs)
        self.graph_bs = [(size, 1) for size in sorted(graph_sizes)]
        self.graphs = {}
        self.graph_pool = None

        for key in reversed(self.graph_bs):
            bs, _ = key
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # warmup
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])    # capture
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[key] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )
