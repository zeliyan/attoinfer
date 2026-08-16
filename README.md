# attoinfer

A lightweight on-device LLM inference engine focused on the **limited on-device VRAM** scenario, with two main thrusts:

1. **KV Cache Optimization** — persistent hierarchical offloading, cross-request/session reuse, non-prefix reuse, quantization
2. **Tiered Speculative Decoding** — EAGLE-3 tree drafting → W4A8 intermediate model tree verification → target model sequence verification

## Installation

```bash
uv sync
```

## Quick Start

```python
from attoinfer import LLM, SamplingParams

llm = LLM("/path/to/Qwen3-8B", enforce_eager=False)
outputs = llm.generate(["introduce yourself"], SamplingParams(temperature=0.6, max_tokens=256))
print(outputs[0]["text"])
```

## Benchmarks & Tests

```bash
python bench.py --model /path/to/Qwen3-8B --out benchmarks/results/baseline_p0.json

pytest tests/ -v                 # fast tests (tiny random-weight models)
pytest tests/ -v -m slow         # slow tests (requires real model weights)
```

## Acknowledgements

This project is inspired by the architecture of [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), which is used as the initial codebase.
