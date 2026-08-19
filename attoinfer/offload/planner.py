from dataclasses import dataclass, field

POLICIES = ("prefix_resident", "interleaved")


@dataclass(slots=True)
class Placement:
    resident: list[int]
    offloaded: list[int]
    substitute: dict[int, str] = field(default_factory=dict)

    @property
    def num_offloaded(self) -> int:
        return len(self.offloaded)


def _select(num_layers: int, num: int, policy: str) -> list[int]:
    if not num:
        return []
    if policy == "prefix_resident":
        return list(range(num_layers - num, num_layers))
    return sorted(num_layers - 1 - i * num_layers // num for i in range(num))


def plan(num_layers: int, layer_bytes: int, other_bytes: int, vram_budget: int,
         kv_reserve: int = 0, weight_offload: int = 0, num_buffers: int = 2,
         policy: str = "prefix_resident") -> Placement:
    assert policy in POLICIES
    deficit = other_bytes + num_layers * layer_bytes + kv_reserve - vram_budget
    if deficit > 0:
        deficit += num_buffers * layer_bytes
    need = max(deficit, weight_offload)
    num = min(num_layers, max(0, -(-need // layer_bytes)))
    offloaded = _select(num_layers, num, policy)
    resident = set(range(num_layers)) - set(offloaded)
    return Placement(resident=sorted(resident), offloaded=offloaded)
