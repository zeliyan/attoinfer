from dataclasses import dataclass

import torch


@dataclass(slots=True)
class SeqTree:
    tokens: list[int]
    parent: list[int]
    depth: list[int]
    mask: list[int]


@dataclass(slots=True)
class DraftTree:
    token_ids: torch.Tensor    # [batch, num_nodes] target-vocabulary ids
    parent: torch.Tensor       # [batch, num_nodes] int32, parent node's index; -1 when the parent is the root
    depth: torch.Tensor        # [batch, num_nodes] int32 
    mask: torch.Tensor         # [batch, num_nodes] int64; one u64 per node, bit k set = the node can see tree node k; only its own and its ancestors' bits are set
    logprob: torch.Tensor      # [batch, num_nodes] draft log-probability accumulated along the root-to-node path

    @property
    def batch(self) -> int:
        return self.token_ids.size(0)

    @property
    def num_nodes(self) -> int:
        return self.token_ids.size(1)

    def verify_mask(self) -> torch.Tensor:
        root = torch.zeros(self.batch, 1, dtype=torch.int64, device=self.mask.device)
        return torch.cat((root, self.mask), dim=1).contiguous()

    def split(self) -> list[SeqTree]:
        return [SeqTree(*rows) for rows in zip(self.token_ids.tolist(), self.parent.tolist(),
                                               self.depth.tolist(), self.mask.tolist())]
