import torch


def reposition_keys(keys: torch.Tensor, old_positions: torch.Tensor,
                    new_positions: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    half = keys.size(-1) // 2
    x, y = keys.float().split(half, dim=-1)
    old_cos, old_sin = rope[old_positions].squeeze(1).split(half, dim=-1)
    new_cos, new_sin = rope[new_positions].squeeze(1).split(half, dim=-1)
    while old_cos.ndim < x.ndim:
        old_cos = old_cos.unsqueeze(-2)
        old_sin = old_sin.unsqueeze(-2)
        new_cos = new_cos.unsqueeze(-2)
        new_sin = new_sin.unsqueeze(-2)
    reverse_x = x * old_cos + y * old_sin
    reverse_y = y * old_cos - x * old_sin
    return torch.cat((reverse_x * new_cos - reverse_y * new_sin,
                      reverse_y * new_cos + reverse_x * new_sin), -1).to(keys.dtype)
