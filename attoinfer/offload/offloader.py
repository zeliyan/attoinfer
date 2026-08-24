import torch
from torch import nn

from attoinfer.offload.planner import Placement

_offload_layers: set[int] = set()
_host_buffers: dict[int, torch.Tensor] = {}


def set_offload_layers(layer_ids: list[int]) -> None:
    _offload_layers.clear()
    _offload_layers.update(layer_ids)
    _host_buffers.clear()


def bind_host(modules):
    for layer_id, module in enumerate(modules):
        if layer_id in _offload_layers:
            _host_buffers[layer_id] = to_host(module)
        yield module


def to_host(module: nn.Module, copy: bool = False) -> torch.Tensor:
    nbytes = sum(p.numel() * p.element_size() for p in module.parameters())
    host = torch.empty(nbytes, dtype=torch.uint8, device="cpu", pin_memory=True)
    offset = 0
    for p in module.parameters():
        n = p.numel() * p.element_size()
        view = host[offset:offset + n].view(p.dtype).view(p.shape)
        if copy:
            view.copy_(p.data)
        p.data = view
        offset += n
    return host


class Offloader:

    def __init__(self, layers: nn.ModuleList, placement: Placement, num_buffers: int = 2):
        self.offloaded = placement.offloaded
        self.num_buffers = num_buffers = min(num_buffers, len(self.offloaded))
        self.layer_bytes = sum(p.numel() * p.element_size()
                               for p in layers[self.offloaded[0]].parameters())
        self.buffers = [torch.empty(self.layer_bytes, dtype=torch.uint8, device="cuda")
                        for _ in range(num_buffers)]
        self.stream = torch.cuda.Stream()
        self.host: dict[int, torch.Tensor] = {}
        self.slots: dict[int, torch.Tensor] = {}
        self.events: dict[int, torch.cuda.Event] = {}
        self.order = {layer_id: i for i, layer_id in enumerate(self.offloaded)}
        self.entry = max(0, self.offloaded[0] - 1)
        self.issued = 0
        self.primed = False

        for i, layer_id in enumerate(self.offloaded):
            host = _host_buffers.pop(layer_id, None)
            if host is None:
                host = to_host(layers[layer_id], copy=True)
            buffer = self.buffers[i % num_buffers]
            offset = 0
            for p in layers[layer_id].parameters():
                nbytes = p.numel() * p.element_size()
                p.data = buffer[offset:offset + nbytes].view(p.dtype).view(p.shape)
                offset += nbytes
            self.host[layer_id] = host
            self.slots[layer_id] = buffer
            self.events[layer_id] = torch.cuda.Event()

        for layer_id in {self.entry, *self.offloaded}:
            layers[layer_id].offloader = self

    def prefetch(self, count: int) -> None:
        count = min(count, len(self.offloaded))
        if count <= self.issued:
            return
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            while self.issued < count:
                layer_id = self.offloaded[self.issued]
                self.slots[layer_id].copy_(self.host[layer_id], non_blocking=True)
                self.events[layer_id].record(self.stream)
                self.issued += 1

    def prime(self) -> None:
        self.issued = 0
        self.prefetch(self.num_buffers)
        self.primed = True

    def rewind(self) -> None:
        if self.primed:
            self.primed = False
        else:
            self.issued = 0

    def step(self, layer_id: int) -> None:
        if layer_id == self.entry:
            self.rewind()
        self.prefetch(self.order.get(layer_id, 0) + self.num_buffers)
        event = self.events.get(layer_id)
        if event is not None:
            torch.cuda.current_stream().wait_event(event)
