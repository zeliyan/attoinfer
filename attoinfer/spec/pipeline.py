import torch

from attoinfer.engine.sequence import Sequence
from attoinfer.spec.eagle import Eagle3Drafter, Eagle3Head
from attoinfer.spec.verify import accept, move_kv, slot_of
from attoinfer.utils.context import get_context, set_context


class SpecPipeline:

    def __init__(self, runner, head: Eagle3Head, drafter: Eagle3Drafter, eagle_kv_cache,
                 filter=None):
        self.runner = runner
        self.head = head
        self.drafter = drafter
        self.eagle_kv_cache = eagle_kv_cache
        self.filter = filter
        self.accepted_tokens = 0
        self.verify_steps = 0

    @property
    def mean_accept_length(self) -> float:
        return self.accepted_tokens / max(self.verify_steps, 1)

    @torch.inference_mode()
    def step(self, seqs: list[Sequence], is_prefill: bool) -> list[list[int]]:
        if is_prefill:
            outputs = self._prefill(seqs)
        elif self.filter is None:
            outputs = self._verify(seqs)
        else:
            outputs = self._verify_sequence(seqs)
        self._expand(seqs, outputs)
        return outputs

    def _slot(self, seq: Sequence, position: int) -> int:
        return slot_of(seq, position, self.runner.block_size)

    def _prefill(self, seqs: list[Sequence]) -> list[list[int]]:
        runner = self.runner
        input_ids, positions = runner.prepare_prefill(seqs)
        boundaries = get_context().cu_seqlens_q[1:] - 1
        hidden = runner.model(input_ids, positions)
        sampled = runner.sampler(runner.model.compute_logits(hidden), runner.prepare_sample(seqs))
        embed_ids = torch.roll(input_ids, -1)
        embed_ids[boundaries] = sampled
        context = get_context()
        aux = runner.model.model.aux_hidden_states
        if context.source_rows is not None:
            self.feature = self.drafter.advance(aux, embed_ids[context.source_rows],
                                                positions[context.source_rows],
                                                context.sample_indices)
        else:
            self.feature = self.drafter.advance(aux, embed_ids, positions, boundaries)
        return [[token] for token in sampled.tolist()]

    def _verify(self, seqs: list[Sequence]) -> list[list[int]]:
        runner = self.runner
        trees = [seq.draft_tree for seq in seqs]
        num_nodes = len(trees[0].tokens)
        last = [seq.num_committed_tokens - 1 for seq in seqs]

        input_ids, positions, slot_mapping, tree_slots, tree_mask = [], [], [], [], []
        for seq, tree, m in zip(seqs, trees, last):
            input_ids.append([seq.last_token, *tree.tokens])
            positions.append([m, *(m + d for d in tree.depth)])
            slot_mapping.append([self._slot(seq, m), *seq.scratch_slots[:num_nodes]])
            tree_slots.append(seq.scratch_slots[:num_nodes])
            tree_mask.append([0, *tree.mask])
        context_lens = [m + 1 for m in last]

        set_context(False, slot_mapping=_int32(slot_mapping).flatten(),
                    context_lens=_int32(context_lens), block_tables=runner.prepare_block_tables(seqs),
                    tree_slots=_int32(tree_slots), tree_mask=_int64(tree_mask))
        hidden = runner.model(_int64(input_ids).flatten(), _int64(positions).flatten())
        argmax = runner.model.compute_logits(hidden).argmax(-1).view(len(seqs), -1).tolist()

        outputs = []
        aux_rows, advance_ids, advance_positions, advance_slots, lengths = [], [], [], [], []
        aux = runner.model.model.aux_hidden_states
        for index, (seq, tree, m, (path, tokens)) in enumerate(
                zip(seqs, trees, last, accept(trees, argmax))):
            move_kv(runner.kv_cache, [seq.scratch_slots[j] for j in path],
                    [self._slot(seq, m + 1 + step) for step in range(len(path))])
            base = index * (num_nodes + 1)
            aux_rows.extend([base] + [base + 1 + j for j in path])
            advance_ids.extend(tokens)
            advance_positions.extend(range(m, m + len(tokens)))
            advance_slots.extend(self._slot(seq, p) for p in range(m, m + len(tokens)))
            lengths.append(len(tokens))
            outputs.append(tokens)
            self.accepted_tokens += len(path)
        self.verify_steps += len(seqs)

        self._advance(seqs, aux[_int64(aux_rows)], advance_ids, advance_positions,
                      advance_slots, lengths, last)
        return outputs

    def _verify_sequence(self, seqs: list[Sequence]) -> list[list[int]]:
        runner = self.runner
        drafts = self.filter.filter(seqs)
        last = [seq.num_committed_tokens - 1 for seq in seqs]

        input_ids, positions, slot_mapping, cu_q, cu_k = [], [], [], [0], [0]
        for seq, tokens, m in zip(seqs, drafts, last):
            end = m + 1 + len(tokens)
            input_ids.extend([seq.last_token, *tokens])
            positions.extend(range(m, end))
            slot_mapping.extend(self._slot(seq, p) for p in range(m, end))
            cu_q.append(cu_q[-1] + 1 + len(tokens))
            cu_k.append(cu_k[-1] + end)
        set_context(True, _int32(cu_q), _int32(cu_k), max(map(len, drafts)) + 1,
                    max(cu_k[i + 1] - cu_k[i] for i in range(len(seqs))),
                    _int32(slot_mapping), block_tables=runner.prepare_block_tables(seqs),
                    sample_indices=torch.arange(cu_q[-1], device="cuda"))
        hidden = runner.model(_int64(input_ids), _int64(positions))
        argmax = runner.model.compute_logits(hidden).argmax(-1).tolist()

        outputs, accepted = [], []
        aux_rows, advance_ids, advance_positions, advance_slots, lengths = [], [], [], [], []
        aux = runner.model.model.aux_hidden_states
        for index, (seq, draft, m) in enumerate(zip(seqs, drafts, last)):
            base = cu_q[index]
            n = 0
            while n < len(draft) and argmax[base + n] == draft[n]:
                n += 1
            tokens = draft[:n] + [argmax[base + n]]
            aux_rows.extend(range(base, base + n + 1))
            advance_ids.extend(tokens)
            advance_positions.extend(range(m, m + len(tokens)))
            advance_slots.extend(self._slot(seq, p) for p in range(m, m + len(tokens)))
            lengths.append(len(tokens))
            outputs.append(tokens)
            accepted.append(n)
            self.accepted_tokens += n
        self.verify_steps += len(seqs)
        self.filter.adapt(accepted)

        self._advance(seqs, aux[_int64(aux_rows)], advance_ids, advance_positions,
                      advance_slots, lengths, last)
        return outputs

    def _advance(self, seqs, aux, token_ids, positions, slots, lengths, last):
        cu_q, cu_k = [0], [0]
        for m, length in zip(last, lengths):
            cu_q.append(cu_q[-1] + length)
            cu_k.append(cu_k[-1] + m + length)
        set_context(True, _int32(cu_q), _int32(cu_k), max(lengths),
                    max(m + n for m, n in zip(last, lengths)), _int32(slots),
                    block_tables=self.runner.prepare_block_tables(seqs))
        self.feature = self.drafter.advance(aux, _int64(token_ids), _int64(positions),
                                            _int64([c - 1 for c in cu_q[1:]]))

    def _expand(self, seqs: list[Sequence], outputs: list[list[int]]) -> None:
        if self.runner.offloader is not None:
            self.runner.offloader.prime()
        base = _int64([seq.num_committed_tokens + len(tokens) - 1
                       for seq, tokens in zip(seqs, outputs)])
        scratch = _int32([seq.scratch_slots[:self.drafter.num_nodes] for seq in seqs])
        tree = self.drafter.expand(self.feature, base, scratch,
                                   self.runner.prepare_block_tables(seqs), _int32(base))
        for seq, seq_tree in zip(seqs, tree.split()):
            seq.draft_tree = seq_tree


def _int32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _int64(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")
