import torch

from attoinfer.engine.sequence import Sequence
from attoinfer.spec.verify import accept, slot_of
from attoinfer.utils.context import set_context


class QuantTreeFilter:

    def __init__(self, runner, config):
        self.runner = runner
        self.model = runner.substitute
        self.tail_base = config.spec_num_nodes
        self.min_length = config.min_draft_length
        self.max_length = config.max_draft_length
        self.length = config.min_draft_length
        self.accept_ema = 0.0

    def filter(self, seqs: list[Sequence]) -> list[list[int]]:
        runner = self.runner
        block = runner.block_size
        trees = [seq.draft_tree for seq in seqs]
        num_nodes = len(trees[0].tokens)
        last = [seq.num_committed_tokens - 1 for seq in seqs]

        input_ids, positions, slot_mapping, tree_slots, tree_mask = [], [], [], [], []
        for seq, tree, m in zip(seqs, trees, last):
            input_ids.append([seq.last_token, *tree.tokens])
            positions.append([m, *(m + d for d in tree.depth)])
            slot_mapping.append([slot_of(seq, m, block), *seq.scratch_slots[:num_nodes]])
            tree_slots.append(seq.scratch_slots[:num_nodes])
            tree_mask.append([0, *tree.mask])
        block_tables = runner.prepare_block_tables(seqs)
        context_lens = _int32([m + 1 for m in last])

        set_context(False, slot_mapping=_int32(slot_mapping).flatten(),
                    context_lens=context_lens, block_tables=block_tables,
                    tree_slots=_int32(tree_slots), tree_mask=_int64(tree_mask))
        hidden = self.model(_int64(input_ids).flatten(), _int64(positions).flatten())
        argmax = self.model.compute_logits(hidden).argmax(-1).view(len(seqs), -1).tolist()

        drafts, paths = [], []
        for path, tokens in accept(trees, argmax):
            drafts.append(tokens[:self.length])
            paths.append(path[:self.length])
        if min(map(len, drafts)) < self.length:
            self._extend(seqs, drafts, paths, last, block_tables, context_lens)
        return drafts

    def adapt(self, accepted: list[int]) -> None:
        self.accept_ema += 0.2 * (sum(accepted) / len(accepted) - self.accept_ema)
        if self.accept_ema > self.length - 1:
            self.length = min(self.length + 1, self.max_length)
        elif self.accept_ema < self.length - 2:
            self.length = max(self.length - 1, self.min_length)

    def _extend(self, seqs, drafts, paths, last, block_tables, context_lens) -> None:
        rounds = self.length - min(map(len, drafts))
        width = max(map(len, paths))
        slots = [[seq.scratch_slots[j] for j in path]
                 + [seq.scratch_slots[0]] * (width + rounds - len(path))
                 for seq, path in zip(seqs, paths)]
        bits = [(1 << len(path)) - 1 for path in paths]
        for r in range(rounds):
            for i, seq in enumerate(seqs):
                slots[i][width + r] = seq.scratch_slots[self.tail_base + r]
                bits[i] |= 1 << (width + r)
            fresh = [row[width + r] for row in slots]
            set_context(False, slot_mapping=_int32(fresh), context_lens=context_lens,
                        block_tables=block_tables, tree_slots=_int32(slots),
                        tree_mask=_int64([[b] for b in bits]))
            hidden = self.model(_int64([d[-1] for d in drafts]),
                                _int64([m + len(d) for m, d in zip(last, drafts)]))
            for i, token in enumerate(self.model.compute_logits(hidden).argmax(-1).tolist()):
                if len(drafts[i]) < self.length:
                    drafts[i].append(token)


def _int32(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def _int64(values) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int64, device="cuda")
