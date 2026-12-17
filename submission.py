"""Official Track 1 submission adapter for Drafts on Two Clocks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Literal, Protocol, TypedDict

from engine.inference import ChronoEngine
from engine.model import ModelRunner

if TYPE_CHECKING:
    from transformers import Qwen2ForCausalLM


class Request(TypedDict):
    request_id: str
    arrival_ms: float
    prompt_ids: list[int]
    output_tokens: int


class Engine(Protocol):
    def step(self, arrivals: list[Request], emit: Callable[[str, int], None]) -> None: ...


class Context(Protocol):
    target: Qwen2ForCausalLM
    device: str
    eos_id: int
    max_active: int


def make_engine(context: Context, variant: Literal["optimized", "ablation"]) -> Engine:
    """Create the ChronoServe engine conforming to the Track 1 driver contract."""
    draft = getattr(context, "draft", None)
    runner = ModelRunner(target_model=context.target, device=context.device, draft_model=draft)
    mode: Literal["optimized", "ablation"] = "ablation" if variant == "ablation" else "optimized"
    return ChronoEngine(
        runner=runner,
        eos_id=context.eos_id,
        max_active=context.max_active,
        mode=mode,
        enable_speculative=(mode == "optimized" and draft is not None),
    )
