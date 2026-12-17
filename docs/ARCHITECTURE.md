# ChronoServe Architecture (Phase 2)

## 1. Data & Execution Flow
1. **Admission & Queueing (`scheduler/priority_queue.py`)**: Incoming `Request` objects enter a pending queue and are admitted up to `context.max_active`.
2. **ChronoScheduler (`scheduler/adaptive.py`)**:
   - Inspects active decode requests, prefill-remaining requests, request age, and predicted execution cost (`scheduler/latency_predictor.py`).
   - Selects whether the current step executes a **batched decode**, an **adaptive prefill chunk**, or **speculative verification**.
3. **Engine & KV Cache (`engine/`)**:
   - `kv_cache.py`: Manages per-request KV cache (`DynamicCache` / tuple fallback for mock/CPU testing), supporting truncation/rollback on speculative rejection.
   - `prefill.py` & `decode.py`: Execute single or batched forward passes using `context.target`.
4. **Optimizations (`optimizations/`)**:
   - `continuous_batching.py`: Left-pads KV caches and builds `attention_mask` + `position_ids` for multi-request batched decode.
   - `chunked_prefill.py`: Computes chunk size `C` inversely proportional to decode queue pressure.
   - `speculative_decode.py`: Drafts `k` tokens from draft model, verifies in 1 target forward pass, commits longest matching greedy prefix, rolls back rejected KV entries.
5. **Telemetry & Control Centre (`backend/` & `frontend/`)**:
   - Streams step-level TTFT, ITG, batch size, chunk size, and scheduler decisions over WebSockets to the ChronoServe UI.
