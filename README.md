# DualClock — Dual-Clock LLM Inference Engine & Control Centre

**DualClock** is a modular, latency-aware LLM inference engine built for the **IICPC Winter AI Hackathon '26 (Track 1: Drafts on Two Clocks)**. It optimizes the fundamental trade-off between **Time to First Token (TTFT)** on burst arrivals and **Inter-Token Gap (ITG)** on active streaming requests on a single NVIDIA T4 GPU while preserving **100% exact greedy output** against `Qwen/Qwen2.5-1.5B` (FP16).

---

## Core Innovations

1. **Continuous Decode Batching (`optimizations/continuous_batching.py`)**
   - Batches all active decode-phase requests into a single padded GPU forward pass with attention-mask + `position_ids` alignment and DynamicCache KV management.
2. **Adaptive Chunked Prefill (`optimizations/chunked_prefill.py`)**
   - Dynamically shrinks prefill chunk sizes when active decode streams are waiting to protect p95 ITG, and expands chunk sizes during burst-only phases to minimize p95 TTFT.
3. **ChronoScheduler (`scheduler/adaptive.py`)**
   - Urgency- and age-aware GPU scheduler balancing decode deadline urgency, request waiting time, predicted step latency (`scheduler/latency_predictor.py`), and `max_active` admission capacity.
4. **Adaptive Speculative Decoding (`optimizations/speculative_decode.py`)**
   - Uses `Qwen/Qwen2.5-0.5B` as a draft model with dynamic draft length $k$, verifying against `Qwen/Qwen2.5-1.5B` in a single target pass and rolling back KV cache state on any greedy mismatch so output remains 100% exact.
5. **ChronoServe Control Centre (`backend/` + `frontend/`)**
   - FastAPI + WebSocket monitoring server and dark-themed infrastructure dashboard (Overview, Live Lab, Scheduler Timeline, Benchmark Lab, Speculation & GPU Monitor).

---

## Repository Structure

```text
chronoserve (IICPC)/
├── submission.py                  # Official Track 1 adapter entrypoint (make_engine)
├── engine/                        # Core inference primitives (model, prefill, decode, kv_cache)
├── scheduler/                     # Baseline FIFO & ChronoScheduler (adaptive, priority_queue, predictor)
├── optimizations/                 # Continuous batching, adaptive chunked prefill, speculative decode
├── benchmarks/                    # Benchmark A (Burst), Benchmark B (Pressure), correctness & profiler
├── backend/                       # FastAPI REST + WebSocket telemetry server
├── frontend/                      # ChronoServe Control Centre UI (Next.js/TS + standalone dashboard)
├── tests/                         # Pytest CPU verification suite
├── docs/                          # Technical requirements & architecture specs
├── notebooks/                     # Colab T4 execution notebook
├── results/                       # Practice & ablation JSON outputs
└── official_kit/                  # Official Track 1 participant kit & fixtures
```

---

## Quick Start

### 1. Run CPU Tests
```bash
python -m pytest tests/ -v
```

### 2. Run Official T4 Practice Reproduction (`results/practice.json`)
On a **Google Colab NVIDIA T4** runtime (or run `notebooks/DualClock_Colab_T4.ipynb`):
```bash
python official_kit/drafts-on-two-clocks/benchmark/setup_t4.py
python official_kit/drafts-on-two-clocks/benchmark/prepare_inputs.py --out public-inputs.json
python -m benchmarks.run_practice --mode t4 --inputs public-inputs.json --trials 3 --out results/practice.json
```

### 3. Run Local CPU Mock Benchmark (Separate Output)
```bash
python -m benchmarks.run_practice --mode mock --trials 3 --out results/practice_cpu_mock.json
```

### 4. Launch DualClock Control Centre
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8015 --reload
```
Open `http://127.0.0.1:8015` in your browser.
