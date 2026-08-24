from copy import copy
from enum import Enum, auto
from itertools import count

from attoinfer.sampling_params import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()


class Sequence:
    block_size = 256
    counter = count()

    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        self.seq_id = next(Sequence.counter)
        self.status = SequenceStatus.WAITING
        self.token_ids = copy(token_ids)
        self.last_token = token_ids[-1]
        self.num_tokens = len(self.token_ids)
        self.num_committed_tokens = self.num_tokens
        self.num_prompt_tokens = len(token_ids)
        self.num_cached_tokens = 0
        self.num_scheduled_tokens = 0
        self.draft_token_ids: list[int] = []
        self.scratch_slots: list[int] = []
        self.draft_tree = None 
        self.is_prefill = True
        self.block_table = []
        self.chunk_hashes: list[int] = []
        self.nonprefix_ranges: list[tuple[int, int]] = []
        self.eagle_ranges: list[tuple[int, int]] = []
        self.cache_store_limit: int | None = None
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, key):
        return self.token_ids[key]

    @property
    def is_finished(self):
        return self.status == SequenceStatus.FINISHED

    @property
    def num_completion_tokens(self):
        return self.num_committed_tokens - self.num_prompt_tokens

    @property
    def prompt_token_ids(self):
        return self.token_ids[:self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:self.num_committed_tokens]

    @property
    def num_blocks(self):
        return (self.num_tokens + self.block_size - 1) // self.block_size

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    def append_token(self, token_id: int):
        assert not self.draft_token_ids
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1
        self.num_committed_tokens += 1

    def set_draft_tokens(self, token_ids: list[int]):
        assert not self.draft_token_ids
        self.draft_token_ids = copy(token_ids)
        self.token_ids.extend(token_ids)
        self.num_tokens += len(token_ids)

    def trim_drafts(self, n: int):
        removed = len(self.draft_token_ids) - n
        del self.draft_token_ids[n:]
        if removed:
            del self.token_ids[-removed:]
            self.num_tokens -= removed

    def commit_drafts(self, n: int | None = None):
        n = len(self.draft_token_ids) if n is None else n
        assert 0 <= n <= len(self.draft_token_ids)
        rejected = len(self.draft_token_ids) - n
        if rejected:
            del self.token_ids[-rejected:]
            self.num_tokens -= rejected
        self.draft_token_ids.clear()
        if n:
            self.num_committed_tokens += n
            self.last_token = self.token_ids[self.num_committed_tokens - 1]

    def discard_drafts(self):
        if self.draft_token_ids:
            del self.token_ids[-len(self.draft_token_ids):]
            self.num_tokens -= len(self.draft_token_ids)
        self.draft_token_ids.clear()

    def reset_cache_state(self):
        self.nonprefix_ranges.clear()
        self.eagle_ranges.clear()
        self.cache_store_limit = None

    def __getstate__(self):
        last_state = self.last_token if not self.is_prefill else self.token_ids
        return (self.num_tokens, self.num_committed_tokens, self.num_prompt_tokens,
                self.num_cached_tokens, self.num_scheduled_tokens, self.block_table,
                last_state, self.draft_token_ids, self.scratch_slots,
                self.nonprefix_ranges, self.eagle_ranges, self.cache_store_limit)

    def __setstate__(self, state):
        (self.num_tokens, self.num_committed_tokens, self.num_prompt_tokens,
         self.num_cached_tokens, self.num_scheduled_tokens, self.block_table,
         last_state, self.draft_token_ids, self.scratch_slots,
         self.nonprefix_ranges, self.eagle_ranges, self.cache_store_limit) = state
        if isinstance(last_state, list):
            self.token_ids = last_state
            self.last_token = self.token_ids[-1]
        else:
            self.token_ids = []
            self.last_token = last_state
