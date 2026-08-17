from dataclasses import dataclass

import numpy as np
import xxhash


@dataclass(frozen=True, slots=True)
class CacheKey:
    model_uid: str
    prefix_hash: int
    content_hash: int
    num_tokens: int


@dataclass(slots=True)
class ChunkMeta:
    key: CacheKey
    positions: tuple[int, int]
    codec: str
    nbytes: int


def hash_tokens(token_ids: list[int], prefix: int = -1) -> int:
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
    return h.intdigest()
