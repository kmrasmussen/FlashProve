"""
Zero-Rewrite Stream-Injection Adapters for PyTorch `AutoModelForCausalLM` and `vLLM` (P2-M3).

Provides two clean integration points that require zero modifications to model weights,
attention kernels, or KV-cache layouts:

  1. `VerifiableServingSession`:
     Multi-turn session controller wrapping `StageAwareGreenCtxScheduler` for PyTorch
     `AutoModelForCausalLM` (HuggingFace `transformers`) decode loops, tracking per-turn
     and cumulative session telemetry.

  2. `patch_vllm_decode_stream(worker, scheduler)` & `vllm_decode_hook(scheduler)`:
     Reversible, zero-rewrite stream injector for `vLLM` Worker / GPUModelRunner
     `execute_model` loops that transparently routes each decode step through
     `with scheduler.decode_step():`.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from .scheduler import (
    StageAwareGreenCtxScheduler,
    TurnTelemetry,
    ZKStage,
)

ProverStageSpec = Tuple[str, Union[float, ZKStage], Callable[..., Any]]


@dataclass
class SessionTelemetry:
    """Cumulative multi-turn telemetry across an agentic verifiable serving session."""

    turns: List[TurnTelemetry] = field(default_factory=list)

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def total_decode_ms(self) -> float:
        return sum(t.decode_ms for t in self.turns)

    @property
    def total_wait_ms(self) -> float:
        return sum(t.post_answer_wait_ms for t in self.turns)

    @property
    def total_wall_ms(self) -> float:
        return sum(t.total_wall_ms for t in self.turns)

    @property
    def promotion_steps(self) -> List[Optional[int]]:
        return [t.promoted_at_step for t in self.turns]

    @property
    def total_billed_wall_saved_pct(self) -> Optional[float]:
        if not self.turns or any(t.sequential_wall_ms is None for t in self.turns):
            return None
        seq_total = sum(t.sequential_wall_ms or 0.0 for t in self.turns)
        if seq_total <= 0.0:
            return None
        return 100.0 * (1.0 - self.total_wall_ms / seq_total)


class VerifiableServingSession:
    """Zero-rewrite multi-turn serving session for PyTorch `AutoModelForCausalLM`.

    Example (HuggingFace `AutoModelForCausalLM`):
        with VerifiableServingSession(scheduler) as session:
            tokens, telemetry = session.generate_turn(
                model=model,
                input_ids=input_ids,
                max_new_tokens=32,
                prover_stages=[
                    ("blake2b", ZKStage.BLAKE2B_MERKLE, run_blake),
                    ("sumcheck", ZKStage.SUMCHECK_ALU, run_sc),
                    ("rs_ntt", ZKStage.RS_NTT, run_ntt),
                ],
            )
    """

    def __init__(self, scheduler: StageAwareGreenCtxScheduler) -> None:
        self.scheduler = scheduler
        self.telemetry = SessionTelemetry()

    def run_prefill(
        self,
        prefill_fn: Callable[[Any], Any],
    ) -> Any:
        """Execute prefill on `full_stream` (100% SMs) and return its output."""
        with self.scheduler.backend.stream_context(self.scheduler.full_stream):
            result = prefill_fn(self.scheduler.full_stream)
        self.scheduler.full_stream.synchronize()
        return result

    def generate_turn(
        self,
        *,
        model: Any,
        input_ids: Any,
        max_new_tokens: int,
        prover_stages: Sequence[ProverStageSpec] = (),
        prefill_fn: Optional[Callable[[Any, Any], Tuple[Any, Any]]] = None,
        decode_step_fn: Optional[Callable[[Any, Any, Any], Tuple[Any, Any]]] = None,
        extract_token_id: Optional[Callable[[Any], int]] = None,
        isolated_decode_ms: Optional[float] = None,
        isolated_prover_alu_ms: Optional[float] = None,
        isolated_prover_deferred_ms: Optional[float] = None,
    ) -> Tuple[List[int], TurnTelemetry]:
        """Run one complete verifiable turn: Prefill (full SMs) -> Concurrent Decode + ALU Prover
        with Dynamic Two-Phase Promotion -> Deferred DRAM Prover (full SMs).

        Works unmodified with HuggingFace `AutoModelForCausalLM` (using `DynamicCache` when
        `prefill_fn` / `decode_step_fn` are omitted) and with lightweight mock models in tests.
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be >= 1")

        # 1. Prefill on full_stream (100% SMs)
        if prefill_fn is not None:
            with self.scheduler.backend.stream_context(self.scheduler.full_stream):
                cur_tok, cache = prefill_fn(model, input_ids)
        else:
            cur_tok, cache = self._default_hf_prefill(model, input_ids)

        tok_fn = extract_token_id or self._default_extract_token_id
        generated: List[int] = [tok_fn(cur_tok)]

        # 2. Begin Green Context turn & submit prover stages via Roofline eligibility
        self.scheduler.begin_turn(prefill_stream=self.scheduler.full_stream)
        for stage_name, intensity, stage_fn in prover_stages:
            self.scheduler.submit_prover_stage(stage_name, intensity, stage_fn)

        # 3. Autoregressive decode loop with Dynamic Two-Phase Promotion
        step_fn = decode_step_fn or self._default_hf_decode_step
        for _ in range(max_new_tokens - 1):
            with self.scheduler.decode_step():
                cur_tok, cache = step_fn(model, cur_tok, cache)
                generated.append(tok_fn(cur_tok))

        # 4. Join streams, execute deferred DRAM stages on full_stream, record telemetry
        turn_tel = self.scheduler.finish_turn(
            run_deferred=True,
            isolated_decode_ms=isolated_decode_ms,
            isolated_prover_alu_ms=isolated_prover_alu_ms,
            isolated_prover_deferred_ms=isolated_prover_deferred_ms,
        )
        self.telemetry.turns.append(turn_tel)
        return generated, turn_tel

    def _default_hf_prefill(self, model: Any, input_ids: Any) -> Tuple[Any, Any]:
        import torch
        from transformers import DynamicCache

        with torch.inference_mode():
            with self.scheduler.backend.stream_context(self.scheduler.full_stream):
                cache = DynamicCache()
                out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        return next_tok, cache

    @staticmethod
    def _default_hf_decode_step(model: Any, cur_tok: Any, cache: Any) -> Tuple[Any, Any]:
        import torch

        with torch.inference_mode():
            out = model(input_ids=cur_tok, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1:, :].argmax(dim=-1)
        return next_tok, cache

    @staticmethod
    def _default_extract_token_id(tok: Any) -> int:
        if isinstance(tok, int):
            return tok
        if hasattr(tok, "item"):
            try:
                return int(tok[0].item())
            except Exception:
                return int(tok.item())
        return int(tok[0])

    def close(self) -> None:
        self.scheduler.close()

    def __enter__(self) -> "VerifiableServingSession":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class VLLMStreamPatch:
    """Reversible monkey-patch handle returned by `patch_vllm_decode_stream`."""

    def __init__(
        self,
        worker: Any,
        method_name: str,
        original_method: Callable[..., Any],
        scheduler: StageAwareGreenCtxScheduler,
    ) -> None:
        self._worker = worker
        self._method_name = method_name
        self._original_method = original_method
        self.scheduler = scheduler
        self._patched = True
        self.intercepted_calls: int = 0

    @property
    def is_patched(self) -> bool:
        return self._patched

    def unpatch(self) -> None:
        if self._patched:
            setattr(self._worker, self._method_name, self._original_method)
            self._patched = False

    def __enter__(self) -> "VLLMStreamPatch":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.unpatch()


def vllm_decode_hook(
    scheduler: StageAwareGreenCtxScheduler,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator wrapping a vLLM decode step function in `with scheduler.decode_step():`."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not scheduler._turn_active:
                return fn(*args, **kwargs)
            with scheduler.decode_step():
                return fn(*args, **kwargs)

        return wrapped

    return decorator


def patch_vllm_decode_stream(
    worker: Any,
    scheduler: StageAwareGreenCtxScheduler,
    method_name: str = "execute_model",
) -> VLLMStreamPatch:
    """Zero-rewrite stream injector for vLLM `Worker` / `GPUModelRunner` decode loops.

    Replaces `getattr(worker, method_name)` with a thin wrapper that enters
    `with scheduler.decode_step():` whenever a Green Context turn is active, and passes
    through transparently when no turn is active.

    Can be used either as a context manager or via explicit `.unpatch()`:
        with patch_vllm_decode_stream(vllm_worker, scheduler):
            scheduler.begin_turn()
            scheduler.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, run_blake)
            for req in decode_steps:
                vllm_worker.execute_model(req)
            telemetry = scheduler.finish_turn()
    """
    if not hasattr(worker, method_name):
        raise AttributeError(
            f"Target vLLM worker {worker!r} has no method {method_name!r}"
        )

    original = getattr(worker, method_name)
    handle = VLLMStreamPatch(
        worker=worker,
        method_name=method_name,
        original_method=original,
        scheduler=scheduler,
    )

    @functools.wraps(original)
    def patched_execute(*args: Any, **kwargs: Any) -> Any:
        if not scheduler._turn_active:
            return original(*args, **kwargs)
        handle.intercepted_calls += 1
        with scheduler.decode_step():
            return original(*args, **kwargs)

    setattr(worker, method_name, patched_execute)
    return handle
