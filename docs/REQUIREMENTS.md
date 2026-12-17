# Technical Requirements Specification (Phase 0)

## 1. Official Runtime & Hardware Envelope
- **Target GPU:** Single NVIDIA T4 (16 GB VRAM) in Google Colab hosted runtime.
- **Target Model:** `Qwen/Qwen2.5-1.5B` (FP16), exposed via `context.target`.
- **Optional Draft Model:** `Qwen/Qwen2.5-0.5B` (FP16) on the same GPU.
- **Admission Limit:** Up to `context.max_active` (8) concurrent active requests.
- **EOS Handling:** `context.eos_id` is treated as an ordinary token; every request must emit exactly `output_tokens` tokens.
- **Timeout:** 90 seconds per timed trace replay.

## 2. Scoring Breakdown (100 Points)
| Criterion | Points | Requirement |
|---|---:|---|
| Exact greedy output | 30 | 100% exact token IDs and counts vs independent oracle |
| Benchmark A (Burst) | 20 | Minimize p95 TTFT; median makespan <= 125% of baseline |
| Benchmark B (Pressure) | 20 | Minimize p95 worst inter-token gap on steady streams; TTFT & makespan <= 125% of baseline |
| Report & ablation | 20 | Baseline vs Optimized vs Ablation on public workloads (`results/practice.json`) |
| Live technical check | 10 | Fresh mini-trace + code walkthrough |

## 3. Submission Interface (`submission.py`)
```python
def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine: ...
```
- `Engine.step(arrivals: list[Request], emit: Callable[[str, int], None]) -> None`
- Must support both `"optimized"` and `"ablation"` (disabling/swapping one named mechanism for controlled comparison).
