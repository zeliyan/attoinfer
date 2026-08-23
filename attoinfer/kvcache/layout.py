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
    token_ids: tuple[int, ...] = ()
    lookahead: int = -1


def hash_tokens(token_ids, prefix: int = -1) -> int:
    h = xxhash.xxh64()
    if prefix != -1:
        h.update(prefix.to_bytes(8, "little"))
    h.update(np.asarray(token_ids, dtype=np.int64).tobytes())
    return h.intdigest()


def hash_chain(token_ids: list[int], chunk_size: int, num_chunks: int, prefix: int = -1) -> list[int]:
    tokens = np.asarray(token_ids[:num_chunks * chunk_size], dtype=np.int64)
    chain = []
    for i in range(num_chunks):
        prefix = hash_tokens(tokens[i * chunk_size:(i + 1) * chunk_size], prefix)
        chain.append(prefix)
    return chain
