import copy
import os
from glob import glob

import torch
from torch import nn
from safetensors import safe_open

from attoinfer.offload.planner import Placement
from attoinfer.quant.w4a16 import GROUP_SIZE, PACK_FACTOR, W4A16Linear

TARGETS = (
    ("self_attn", "qkv_proj", ("q_proj", "k_proj", "v_proj")),
    ("self_attn", "o_proj", ("o_proj",)),
    ("mlp", "gate_up_proj", ("gate_proj", "up_proj")),
    ("mlp", "down_proj", ("down_proj",)),
)


def _read(path: str, layer_ids: list[int]) -> dict[str, torch.Tensor]:
    prefix = tuple(f"model.layers.{i}." for i in layer_ids)
    shards = {}
    for file in glob(os.path.join(path, "*.safetensors")):
        with safe_open(file, "pt", "cpu") as f:
            for key in f.keys():
                if key.startswith(prefix):
                    shards[key] = f.get_tensor(key)
    return shards


def _build(shards: dict[str, torch.Tensor], base: str, names: tuple[str, ...],
           group_size: int) -> W4A16Linear:
    assert f"{base}.{names[0]}.bias" not in shards, "W4A16Linear carries no bias"
    packed = torch.cat([shards[f"{base}.{n}.weight_packed"] for n in names])
    scale = torch.cat([shards[f"{base}.{n}.weight_scale"] for n in names])
    linear = W4A16Linear(packed.size(1) * PACK_FACTOR, packed.size(0), group_size)
    linear.load(packed, scale)
    return linear


def build_substitute(target: nn.Module, placement: Placement, quant_path: str,
                     group_size: int = GROUP_SIZE) -> nn.Module:
    memo = {id(t): t for t in (*target.parameters(), *target.buffers())}
    for module in target.modules():
        for name in ("k_cache", "v_cache"):
            tensor = getattr(module, name, None)
            if tensor is not None:
                memo[id(tensor)] = tensor
        offloader = getattr(module, "offloader", None)
        if offloader is not None:
            memo[id(offloader)] = offloader

    model = copy.deepcopy(target, memo)
    for layer in model.model.layers:
        layer.offloader = None
    shards = _read(quant_path, placement.offloaded)
    for layer_id in placement.offloaded:
        layer = model.model.layers[layer_id]
        base = f"model.layers.{layer_id}"
        for parent, child, names in TARGETS:
            setattr(getattr(layer, parent), child,
                    _build(shards, f"{base}.{parent}", names, group_size))
        for name, param in list(layer.named_parameters()):
            module, _, attr = name.rpartition(".")
            weight = shards[f"{base}.{name}"].to(param.dtype).cuda()
            setattr(layer.get_submodule(module) if module else layer, attr,
                    nn.Parameter(weight, requires_grad=False))
        placement.substitute[layer_id] = "w4a16"
    return model


def substitute_layer_bytes(layer: nn.Module, group_size: int = GROUP_SIZE) -> int:
    total = 0
    for parent, child, _ in TARGETS:
        out_size, in_size = getattr(getattr(layer, parent), child).weight.shape
        total += (in_size * out_size // 2
                  + in_size // group_size * out_size * 2
                  + out_size // 64 * 16 * 4)
    quantized = {f"{parent}.{child}" for parent, child, _ in TARGETS}
    for name, param in layer.named_parameters():
        if name.rsplit(".", 1)[0] not in quantized:
            total += param.numel() * param.element_size()
    return total
