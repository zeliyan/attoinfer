import torch
from torch import nn

import attoinfer_kernels

GROUP_SIZE = 128
NUM_BITS = 4
PACK_FACTOR = 32 // NUM_BITS
_SCALE_PERM = [i + 8 * j for i in range(8) for j in range(8)]


def _shifts(device: torch.device) -> torch.Tensor:
    return torch.arange(PACK_FACTOR, device=device, dtype=torch.int32) * NUM_BITS


def to_marlin(packed: torch.Tensor, scale: torch.Tensor,
              input_size: int, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    output_size = packed.size(0)
    shifts = _shifts(packed.device)
    u4 = ((packed.unsqueeze(-1) >> shifts) & 0xF).reshape(output_size, input_size)
    u4 = u4.t().contiguous().view(input_size // PACK_FACTOR, PACK_FACTOR, output_size)
    k_major = (u4 << shifts.view(1, PACK_FACTOR, 1)).sum(1, dtype=torch.int32)
    qweight = attoinfer_kernels.repack(k_major, input_size, output_size, NUM_BITS)

    perm = torch.tensor(_SCALE_PERM, device=scale.device)
    scales = scale.t().contiguous().reshape(-1, len(_SCALE_PERM))[:, perm]
    return qweight, scales.reshape(-1, output_size).contiguous()


class W4A16Linear(nn.Module):

    def __init__(self, input_size: int, output_size: int, group_size: int = GROUP_SIZE):
        super().__init__()
        assert input_size % group_size == 0
        assert output_size % 64 == 0 and input_size % 128 == 0
        self.input_size = input_size
        self.output_size = output_size
        self.group_size = group_size
        self.register_buffer("qweight", torch.empty(
            input_size // 16, output_size * 16 // PACK_FACTOR, dtype=torch.int32))
        self.register_buffer("scales", torch.empty(input_size // group_size, output_size))
        self.register_buffer("workspace", torch.zeros(
            output_size // 64 * 16, dtype=torch.int32))
        self._zeros = torch.empty(0, dtype=torch.int32)

    def load(self, packed: torch.Tensor, scale: torch.Tensor) -> None:
        qweight, scales = to_marlin(packed.cuda(), scale.cuda().to(self.scales.dtype),
                                    self.input_size, self.group_size)
        self.qweight.copy_(qweight)
        self.scales.copy_(scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return attoinfer_kernels.gemm(x, self.qweight, self.scales, self._zeros,
                                      self.workspace, self.output_size,
                                      self.group_size, False)
