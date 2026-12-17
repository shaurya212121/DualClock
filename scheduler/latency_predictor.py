"""Lightweight online latency predictor for prefill chunks and decode batches."""

from __future__ import annotations


class LatencyPredictor:
    """Exponential moving average (EMA) cost model for GPU step latency."""

    def __init__(
        self,
        alpha: float = 0.25,
        init_decode_base_ms: float = 12.0,
        init_decode_per_req_ms: float = 0.6,
        init_prefill_per_tok_ms: float = 0.18,
    ) -> None:
        self.alpha = alpha
        self.decode_base_ms = init_decode_base_ms
        self.decode_per_req_ms = init_decode_per_req_ms
        self.prefill_per_tok_ms = init_prefill_per_tok_ms

    def predict_decode_ms(self, batch_size: int) -> float:
        if batch_size <= 0:
            return 0.0
        return self.decode_base_ms + self.decode_per_req_ms * batch_size

    def predict_prefill_ms(self, chunk_tokens: int) -> float:
        if chunk_tokens <= 0:
            return 0.0
        return 4.0 + self.prefill_per_tok_ms * chunk_tokens

    def observe_decode(self, batch_size: int, elapsed_ms: float) -> None:
        if batch_size <= 0 or elapsed_ms <= 0:
            return
        est_base = max(1.0, elapsed_ms - self.decode_per_req_ms * batch_size)
        self.decode_base_ms = (1.0 - self.alpha) * self.decode_base_ms + self.alpha * est_base

    def observe_prefill(self, chunk_tokens: int, elapsed_ms: float) -> None:
        if chunk_tokens <= 0 or elapsed_ms <= 0:
            return
        per_tok = max(0.01, (elapsed_ms - 4.0) / chunk_tokens)
        self.prefill_per_tok_ms = (1.0 - self.alpha) * self.prefill_per_tok_ms + self.alpha * per_tok
