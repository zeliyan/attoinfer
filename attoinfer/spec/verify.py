import torch

from attoinfer.spec.tree import SeqTree


def accept(trees: list[SeqTree], argmax: list[list[int]]) -> list[tuple[list[int], list[int]]]:
    result = []
    for tree, predictions in zip(trees, argmax):
        path, query = [], 0
        while True:
            predicted = predictions[query]
            match = next((child for child, parent in enumerate(tree.parent)
                          if parent == query - 1 and tree.tokens[child] == predicted), None)
            if match is None:
                break
            path.append(match)
            query = match + 1
        result.append((path, [tree.tokens[j] for j in path] + [predictions[query]]))
    return result


def slot_of(seq, position: int, block_size: int) -> int:
    return seq.block_table[position // block_size] * block_size + position % block_size


def move_kv(kv_cache: torch.Tensor, source: list[int], destination: list[int]) -> None:
    if not source:
        return
    flat = kv_cache.flatten(2, 3)
    index = torch.tensor([source, destination], dtype=torch.int64, device=kv_cache.device)
    flat[:, :, index[1]] = flat[:, :, index[0]]
