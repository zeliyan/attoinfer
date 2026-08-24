from collections import deque

from attoinfer.config import Config
from attoinfer.engine.sequence import Sequence, SequenceStatus
from attoinfer.kvcache.manager import KVCacheManager
from attoinfer.kvcache.tiers import CpuTier, DiskTier
from attoinfer.utils.stats import CacheStats


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.max_model_len = config.max_model_len
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.chunk_size = config.kvcache_chunk_size
        cpu = CpuTier(config.cpu_cache_chunks) if config.cpu_cache_chunks else None
        disk = (DiskTier(config.disk_cache_path, config.disk_cache_chunks,
                          config.model_uid, config.kvcache_chunk_size,
                          config.kv_storage_codec, config.chunk_nbytes,
                          config.eagle_uid if config.spec_mode != "none" else "",
                          config.bundle_nbytes - config.chunk_nbytes
                          if config.spec_mode != "none" else 0)
                if cpu and config.disk_cache_path and config.disk_cache_chunks else None)
        self.kvcache = KVCacheManager(config.num_kvcache_blocks, config.kvcache_block_size,
                                       config.model_uid, config.kvcache_chunk_size,
                                       config.chunk_nbytes, cpu, disk,
                                       config.kv_storage_codec,
                                       config.enable_nonprefix_reuse,
                                       config.nonprefix_min_chunks,
                                       config.spec_mode)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.stats = CacheStats()
        # a speculative step commits up to ea_num_iter + 1 tokens and parks its draft tree in
        # scratch slots that never join the prefix index
        self.spec_nodes = config.spec_num_nodes if config.spec_mode != "none" else 0
        self.spec_extra = config.ea_num_iter if config.spec_mode != "none" else 0
        if config.spec_mode == "hier":
            self.spec_nodes += config.max_draft_length
            self.spec_extra = config.max_draft_length
        self.spec_blocks = -(-self.spec_nodes // self.block_size) if self.spec_nodes else 0

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> tuple[list[Sequence], bool]:
        scheduled_seqs = []
        num_batched_tokens = 0

        # prefill
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs:
            seq = self.waiting[0]
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            if not seq.block_table:
                plan = self.kvcache.lookup(seq, self.spec_blocks)
                if plan is None:
                    break
                num_tokens = seq.num_tokens - self.kvcache.plan_tokens(plan)
            else:
                num_tokens = seq.num_tokens - seq.num_cached_tokens
            if remaining < num_tokens and scheduled_seqs:  # only allow chunked prefill for the first seq
                break
            if not seq.block_table:
                num_remote = {"cpu": 0, "disk": 0}
                nonprefix_tokens = 0
                for hit in plan.remote:
                    if hit.nonprefix:
                        nonprefix_tokens += self.chunk_size
                    else:
                        num_remote[hit.tier.name] += self.chunk_size
                self.kvcache.materialize(seq, plan)
                if self.spec_nodes:
                    self.kvcache.pool.reserve_scratch(seq, self.spec_nodes)
                self.stats.record_admit(seq.num_tokens, len(plan.gpu_blocks) * self.block_size,
                                        num_remote["cpu"], num_remote["disk"],
                                        nonprefix_tokens)
            seq.num_scheduled_tokens = min(num_tokens, remaining)
            num_batched_tokens += seq.num_scheduled_tokens
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                seq.status = SequenceStatus.RUNNING
                self.waiting.popleft()
                self.running.append(seq)
            scheduled_seqs.append(seq)

        if scheduled_seqs:
            return scheduled_seqs, True

        # decode
        while self.running and len(scheduled_seqs) < self.max_num_seqs:
            remaining = self.max_num_batched_tokens - num_batched_tokens
            if remaining == 0:
                break
            seq = self.running.popleft()
            if not seq.ignore_eos and self.eos in seq.draft_token_ids:
                seq.trim_drafts(seq.draft_token_ids.index(self.eos) + 1)
            max_drafts = min(len(seq.draft_token_ids), remaining - 1,
                             seq.max_tokens - seq.num_completion_tokens - 1,
                             self.max_model_len - seq.num_committed_tokens)
            seq.trim_drafts(max(0, max_drafts))
            seq.num_scheduled_tokens = 1 + len(seq.draft_token_ids)
            while not self.kvcache.can_append(seq, self.spec_extra):
                if self.running:
                    self.preempt(self.running.pop())
                elif seq.num_scheduled_tokens > 1:
                    capacity = ((len(seq.block_table) + self.kvcache.pool.num_free)
                                * self.block_size - seq.num_cached_tokens)
                    seq.trim_drafts(max(0, capacity - 1))
                    seq.num_scheduled_tokens = 1 + len(seq.draft_token_ids)
                else:
                    self.preempt(seq)
                    break
            else:
                seq.is_prefill = False
                self.kvcache.may_append(seq, self.spec_extra)
                scheduled_seqs.append(seq)
                num_batched_tokens += seq.num_scheduled_tokens
        assert scheduled_seqs
        self.running.extendleft(reversed(scheduled_seqs))
        return scheduled_seqs, False

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.num_scheduled_tokens = 0
        seq.discard_drafts()
        self.kvcache.free(seq)
        self.waiting.appendleft(seq)
        self.stats.record_preempt()

    def postprocess(self, seqs: list[Sequence], token_ids, is_prefill: bool):
        if self.spec_nodes:
            return self.postprocess_spec(seqs, token_ids)
        for seq, token_id in zip(seqs, token_ids):
            draft_finished = not seq.ignore_eos and self.eos in seq.draft_token_ids
            if not is_prefill:
                seq.commit_drafts()
            self.kvcache.commit(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if is_prefill and seq.num_cached_tokens < seq.num_tokens:
                continue
            if draft_finished:
                seq.status = SequenceStatus.FINISHED
                self.kvcache.free(seq)
                self.running.remove(seq)
                continue
            seq.append_token(token_id)
            if self.is_finished_after(seq, token_id):
                seq.status = SequenceStatus.FINISHED
                self.kvcache.free(seq)
                self.running.remove(seq)

    def is_finished_after(self, seq: Sequence, token_id: int) -> bool:
        return ((not seq.ignore_eos and token_id == self.eos)
                or seq.num_completion_tokens >= seq.max_tokens
                or seq.num_committed_tokens > self.max_model_len
                or seq.num_committed_tokens > self.kvcache.pool.num_blocks * self.block_size)

    def postprocess_spec(self, seqs: list[Sequence], token_ids: list[list[int]]):
        """Commit however many tokens the target authorised this step.

        The invariant `num_cached_tokens == num_committed_tokens - 1` is restored at the end: the
        newest committed token is the next step's verify root and its KV is written then.
        """
        for seq, tokens in zip(seqs, token_ids):
            finished = False
            for token_id in tokens:
                seq.append_token(token_id)
                if self.is_finished_after(seq, token_id):
                    finished = True
                    break
            end = seq.num_committed_tokens - 1
            seq.num_scheduled_tokens = end - seq.num_cached_tokens
            self.kvcache.commit(seq)
            seq.num_cached_tokens = end
            seq.num_scheduled_tokens = 0
            if finished:
                seq.status = SequenceStatus.FINISHED
                self.kvcache.free(seq)
                if seq in self.running:
                    self.running.remove(seq)
