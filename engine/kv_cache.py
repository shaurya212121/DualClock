"""KV cache management supporting both HuggingFace DynamicCache and CPU mock caches."""

from __future__ import annotations

from typing import Any, List, Tuple

import torch


def _has_transformers_cache() -> bool:
    try:
        from transformers.cache_utils import DynamicCache  # noqa: F401
        return True
    except Exception:
        return False


class KVCacheManager:
    """Manages per-request KV cache state, cloning, batching, and rollback."""

    @staticmethod
    def new_cache() -> Any:
        if _has_transformers_cache():
            from transformers.cache_utils import DynamicCache
            return DynamicCache()
        return []

    @staticmethod
    def get_seq_len(cache: Any) -> int:
        if cache is None:
            return 0
        if hasattr(cache, "get_seq_length"):
            return int(cache.get_seq_length())
        if isinstance(cache, list) and len(cache) > 0:
            k = cache[0][0]
            return int(k.shape[-2])
        return 0

    @staticmethod
    def rollback(cache: Any, target_seq_len: int) -> Any:
        """Truncate KV cache back to `target_seq_len` (used on speculative rejection)."""
        if cache is None:
            return None
        if hasattr(cache, "crop"):
            cache.crop(target_seq_len)
            return cache
        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            for i in range(len(cache.key_cache)):
                cache.key_cache[i] = cache.key_cache[i][..., :target_seq_len, :]
                cache.value_cache[i] = cache.value_cache[i][..., :target_seq_len, :]
            return cache
        if isinstance(cache, list):
            return [(k[..., :target_seq_len, :], v[..., :target_seq_len, :]) for (k, v) in cache]
        if hasattr(cache, "layers"):
            for layer in cache.layers:
                if layer.keys is not None:
                    layer.keys = layer.keys[..., :target_seq_len, :]
                    layer.values = layer.values[..., :target_seq_len, :]
            return cache
        return cache

    @staticmethod
    def to_legacy_tuples(cache: Any) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        if cache is None:
            return []
        if isinstance(cache, list):
            return cache
        if hasattr(cache, "layers"):
            return [(layer.keys, layer.values) for layer in cache.layers if layer.keys is not None]
        if hasattr(cache, "to_legacy_cache"):
            return list(cache.to_legacy_cache())
        if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
            return list(zip(cache.key_cache, cache.value_cache))
        return []

    @staticmethod
    def from_legacy_tuples(tuples: List[Tuple[torch.Tensor, torch.Tensor]]) -> Any:
        if _has_transformers_cache():
            from transformers.cache_utils import DynamicCache
            cache = DynamicCache()
            for i, (k, v) in enumerate(tuples):
                cache.update(k, v, i)
            return cache
        return list(tuples)
