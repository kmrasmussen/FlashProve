"""
Stage-Aware Dynamic Two-Phase CUDA Green Context Scheduler (Project 2, Milestone P2-M3).

Implements the Roofline-guided co-scheduling and Dynamic Two-Phase promotion protocol
proven across Runs #1-#14 on NVIDIA L4 silicon (`sm_89`) and formally modeled in
`kv-prove/KVProve/CoDesignModel.lean`:

  1. Roofline Stage Eligibility (`should_overlap`):
     Co-schedule a ZK prover stage concurrently with autoregressive LLM decode on
     partitioned SMs iff `I_stage > R_GPU` (ALU-bound regime). DRAM-bound stages
     (e.g. RS NTT at 60 ops/byte on L4/4090/5090) are automatically deferred to the
     full-GPU stream after decode, while flipping to concurrent overlap on HBM3 GPUs
     like H100 (`R_GPU = 25 ops/byte < 60`).

  2. Dynamic Two-Phase Promotion (`with scheduler.decode_step():`):
     Between decode steps, polls a non-blocking CUDA event (`prover_done_event.query()`).
     The instant the ALU prover finishes, inserts `full_st.wait_stream(st_dec)` and
     promotes all remaining decode steps to `full_st` (100% of GPU SMs), eliminating
     static work-ratio imbalance across batch sizes `B = 1, 4, 8, 16`.

  3. Clean CPU/Mock Fallback (`MockGreenCtxBackend`):
     Zero-GPU deterministic backend exposing identical stream/event/barrier semantics
     so the full scheduler and PyTorch/vLLM hooks can be unit-tested on CPU-only hosts.
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union


# ---------------------------------------------------------------------------
# 1. GPU Roofline & ZK Stage Profiles (matching KVProve/CoDesignModel.lean)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GPUProfile:
    """GPU microarchitecture profile matching `KVProve.CoDesign.GPUCoDesignProfile`."""

    name: str
    arch: str
    sm_count: int
    sustained_bw_gbs: float
    alu_peak_gflops: float
    ridge_ops_per_byte: float
    decode_sat_sms: int
    l2_cache_mb: int
    vram_gb: int


GPU_L4 = GPUProfile(
    name="NVIDIA L4",
    arch="sm_89",
    sm_count=58,
    sustained_bw_gbs=260.0,
    alu_peak_gflops=30_300.0,
    ridge_ops_per_byte=115.0,
    decode_sat_sms=12,
    l2_cache_mb=48,
    vram_gb=24,
)

GPU_RTX_4090 = GPUProfile(
    name="NVIDIA RTX 4090",
    arch="sm_89",
    sm_count=128,
    sustained_bw_gbs=820.0,
    alu_peak_gflops=82_600.0,
    ridge_ops_per_byte=101.0,
    decode_sat_sms=24,
    l2_cache_mb=72,
    vram_gb=24,
)

GPU_RTX_5090 = GPUProfile(
    name="NVIDIA RTX 5090",
    arch="sm_120",
    sm_count=170,
    sustained_bw_gbs=1_500.0,
    alu_peak_gflops=104_800.0,
    ridge_ops_per_byte=70.0,
    decode_sat_sms=28,
    l2_cache_mb=96,
    vram_gb=32,
)

GPU_H100 = GPUProfile(
    name="NVIDIA H100 SXM5",
    arch="sm_90a",
    sm_count=132,
    sustained_bw_gbs=2_600.0,
    alu_peak_gflops=67_000.0,
    ridge_ops_per_byte=25.0,
    decode_sat_sms=24,
    l2_cache_mb=50,
    vram_gb=80,
)

GPU_PROFILES: Dict[str, GPUProfile] = {
    "L4": GPU_L4,
    "RTX_4090": GPU_RTX_4090,
    "RTX_5090": GPU_RTX_5090,
    "H100": GPU_H100,
}


class ZKStage(str, Enum):
    """Major GPU execution stages of FlashProve / KV-Prove (`ZKStageKind`)."""

    RS_NTT = "rs_ntt"
    BLAKE2B_MERKLE = "blake2b_merkle"
    SUMCHECK_ALU = "sumcheck_alu"
    WEIGHT_OPEN = "weight_open"

    @property
    def ops_per_byte(self) -> float:
        return ZK_STAGE_INTENSITY_OPS_PER_BYTE[self]


ZK_STAGE_INTENSITY_OPS_PER_BYTE: Dict[ZKStage, float] = {
    ZKStage.RS_NTT: 60.0,
    ZKStage.BLAKE2B_MERKLE: 250.0,
    ZKStage.SUMCHECK_ALU: 400.0,
    ZKStage.WEIGHT_OPEN: 4.0,
}


def should_overlap(
    stage_intensity_ops_per_byte: Union[float, ZKStage],
    gpu_ridge_ops_per_byte: float,
) -> bool:
    """Roofline stage-eligibility predicate matching `CoDesignModel.lean`.

    A ZK prover stage is eligible for concurrent Green Context co-scheduling alongside
    autoregressive decode iff its arithmetic intensity strictly exceeds the GPU's
    hardware ridge point (`I_stage > R_GPU`), placing it in the ALU-bound regime
    orthogonal to decode's DRAM bandwidth reads.

    Examples:
        - RS NTT (60 ops/B): False on L4 (115), RTX 4090 (101), RTX 5090 (70);
                             True on H100 (25).
        - BLAKE2b Merkle (250 ops/B): True on L4, RTX 4090, RTX 5090, H100.
        - Sumcheck ALU (400 ops/B):   True on L4, RTX 4090, RTX 5090, H100.
        - Weight Open (4 ops/B):      False on all GPUs.
    """
    intensity = (
        stage_intensity_ops_per_byte.ops_per_byte
        if isinstance(stage_intensity_ops_per_byte, ZKStage)
        else float(stage_intensity_ops_per_byte)
    )
    return intensity > float(gpu_ridge_ops_per_byte)


# ---------------------------------------------------------------------------
# 2. Telemetry Accounting (matching Run #13, Run #14, and CoDesignModel.lean)
# ---------------------------------------------------------------------------

@dataclass
class TurnTelemetry:
    """Per-turn serving & co-scheduling KPI telemetry."""

    decode_ms: float
    total_wall_ms: float
    post_answer_wait_ms: float
    promoted: bool
    promoted_at_step: Optional[int]
    total_decode_steps: int
    dec_sms: int
    prv_sms: int
    overlapped_stages: List[str] = field(default_factory=list)
    deferred_stages: List[str] = field(default_factory=list)
    # Optional comparative KPIs populated when isolated baselines are supplied
    isolated_decode_ms: Optional[float] = None
    isolated_prover_alu_ms: Optional[float] = None
    isolated_prover_total_ms: Optional[float] = None
    concurrent_prover_alu_ms: Optional[float] = None
    sequential_wall_ms: Optional[float] = None
    alpha: Optional[float] = None
    eta: Optional[float] = None
    eff: Optional[float] = None
    billed_wall_saved_pct: Optional[float] = None
    wait_reduction_pct: Optional[float] = None


def compute_turn_telemetry(
    *,
    decode_ms: float,
    total_wall_ms: float,
    promoted: bool,
    promoted_at_step: Optional[int],
    total_decode_steps: int,
    dec_sms: int,
    prv_sms: int,
    overlapped_stages: Optional[Sequence[str]] = None,
    deferred_stages: Optional[Sequence[str]] = None,
    isolated_decode_ms: Optional[float] = None,
    isolated_prover_alu_ms: Optional[float] = None,
    isolated_prover_deferred_ms: Optional[float] = None,
    isolated_prover_total_ms: Optional[float] = None,
    concurrent_prover_alu_ms: Optional[float] = None,
) -> TurnTelemetry:
    """Compute Run #13 / Run #14 / `CoDesignModel.lean` telemetry metrics.

    Formulas:
      - `post_answer_wait_ms = max(0.0, total_wall_ms - decode_ms)`
      - `alpha = decode_ms / isolated_decode_ms`  (decode slowdown, 1.0 = no slowdown)
      - `eta   = isolated_prover_alu_ms / concurrent_prover_alu_ms` (prover relative speed)
      - `Eff   = (1.0 / alpha) + eta`             (combined GPU efficiency, > 1.0 harvests idle units)
      - `sequential_wall_ms = isolated_decode_ms + isolated_prover_total_ms`
      - `billed_wall_saved_pct = 100.0 * (1.0 - total_wall_ms / sequential_wall_ms)`
      - `wait_reduction_pct    = 100.0 * (1.0 - post_answer_wait_ms / isolated_prover_total_ms)`
    """
    post_answer_wait_ms = max(0.0, float(total_wall_ms) - float(decode_ms))

    if isolated_prover_total_ms is None and (
        isolated_prover_alu_ms is not None or isolated_prover_deferred_ms is not None
    ):
        isolated_prover_total_ms = (isolated_prover_alu_ms or 0.0) + (
            isolated_prover_deferred_ms or 0.0
        )

    alpha: Optional[float] = None
    if isolated_decode_ms is not None and isolated_decode_ms > 0.0:
        alpha = float(decode_ms) / float(isolated_decode_ms)

    eta: Optional[float] = None
    if (
        isolated_prover_alu_ms is not None
        and concurrent_prover_alu_ms is not None
        and concurrent_prover_alu_ms > 0.0
    ):
        eta = float(isolated_prover_alu_ms) / float(concurrent_prover_alu_ms)

    eff: Optional[float] = None
    if alpha is not None and alpha > 0.0 and eta is not None:
        eff = (1.0 / alpha) + eta

    sequential_wall_ms: Optional[float] = None
    billed_wall_saved_pct: Optional[float] = None
    if isolated_decode_ms is not None and isolated_prover_total_ms is not None:
        sequential_wall_ms = float(isolated_decode_ms) + float(isolated_prover_total_ms)
        if sequential_wall_ms > 0.0:
            billed_wall_saved_pct = 100.0 * (1.0 - float(total_wall_ms) / sequential_wall_ms)

    wait_reduction_pct: Optional[float] = None
    if isolated_prover_total_ms is not None and isolated_prover_total_ms > 0.0:
        wait_reduction_pct = 100.0 * (1.0 - post_answer_wait_ms / float(isolated_prover_total_ms))

    return TurnTelemetry(
        decode_ms=float(decode_ms),
        total_wall_ms=float(total_wall_ms),
        post_answer_wait_ms=post_answer_wait_ms,
        promoted=promoted,
        promoted_at_step=promoted_at_step,
        total_decode_steps=total_decode_steps,
        dec_sms=dec_sms,
        prv_sms=prv_sms,
        overlapped_stages=list(overlapped_stages or ()),
        deferred_stages=list(deferred_stages or ()),
        isolated_decode_ms=isolated_decode_ms,
        isolated_prover_alu_ms=isolated_prover_alu_ms,
        isolated_prover_total_ms=isolated_prover_total_ms,
        concurrent_prover_alu_ms=concurrent_prover_alu_ms,
        sequential_wall_ms=sequential_wall_ms,
        alpha=alpha,
        eta=eta,
        eff=eff,
        billed_wall_saved_pct=billed_wall_saved_pct,
        wait_reduction_pct=wait_reduction_pct,
    )


# ---------------------------------------------------------------------------
# 3. Backends: CUDA 12.4+ Green Contexts & Deterministic CPU/Mock Backend
# ---------------------------------------------------------------------------

class GreenCtxBackend:
    """Abstract runtime backend for CUDA Green Context streams & events."""

    dec_stream: Any
    prv_stream: Any
    full_stream: Any
    dec_sms: int
    prv_sms: int
    sm_count: int
    ridge_ops_per_byte: float

    def create_event(self, enable_timing: bool = True) -> Any:
        raise NotImplementedError

    @contextlib.contextmanager
    def stream_context(self, stream: Any) -> Iterator[Any]:
        raise NotImplementedError

    def synchronize_device(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class CudaGreenCtxBackend(GreenCtxBackend):
    """Real CUDA 12.4+ Green Context backend using `libkvprove_greenctx.so` + PyTorch."""

    def __init__(
        self,
        device_id: int = 0,
        req_dec_sms: int = 16,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; use MockGreenCtxBackend on CPU-only hosts.")
        torch.cuda.init()
        self._torch = torch
        self._device_id = int(device_id)
        self._handle = ctypes.c_void_p()

        so_path = (
            Path(lib_path)
            if lib_path is not None
            else Path(__file__).resolve().parent / "libkvprove_greenctx.so"
        )
        if not so_path.exists():
            raise FileNotFoundError(
                f"Green Context shared library not found at {so_path}. "
                f"Build it with `make -C {so_path.parent}`."
            )

        self._lib = ctypes.CDLL(str(so_path))
        self._bind_symbols()

        sm_count = ctypes.c_uint()
        ridge = ctypes.c_double()
        rc = self._lib.kvp_device_roofline_info(
            self._device_id, ctypes.byref(sm_count), ctypes.byref(ridge)
        )
        if rc != 0:
            raise RuntimeError(f"kvp_device_roofline_info failed: {self._strerror(rc)}")
        self.sm_count = int(sm_count.value)
        self.ridge_ops_per_byte = float(ridge.value)

        rc = self._lib.kvp_green_ctx_create(
            self._device_id, int(req_dec_sms), ctypes.byref(self._handle)
        )
        if rc != 0:
            raise RuntimeError(f"kvp_green_ctx_create failed: {self._strerror(rc)}")

        dec_ptr = ctypes.c_uint64()
        prv_ptr = ctypes.c_uint64()
        dec_sms = ctypes.c_uint()
        prv_sms = ctypes.c_uint()
        rc = self._lib.kvp_green_ctx_get_streams(
            self._handle,
            ctypes.byref(dec_ptr),
            ctypes.byref(prv_ptr),
            ctypes.byref(dec_sms),
            ctypes.byref(prv_sms),
        )
        if rc != 0:
            self.close()
            raise RuntimeError(f"kvp_green_ctx_get_streams failed: {self._strerror(rc)}")

        self.dec_sms = int(dec_sms.value)
        self.prv_sms = int(prv_sms.value)
        self.dec_stream = torch.cuda.ExternalStream(dec_ptr.value, device=self._device_id)
        self.prv_stream = torch.cuda.ExternalStream(prv_ptr.value, device=self._device_id)
        self.full_stream = torch.cuda.Stream(device=self._device_id)

    def _bind_symbols(self) -> None:
        self._lib.kvp_green_ctx_strerror.argtypes = [ctypes.c_int]
        self._lib.kvp_green_ctx_strerror.restype = ctypes.c_char_p
        self._lib.kvp_green_ctx_create.argtypes = [
            ctypes.c_int,
            ctypes.c_uint,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.kvp_green_ctx_create.restype = ctypes.c_int
        self._lib.kvp_green_ctx_destroy.argtypes = [ctypes.c_void_p]
        self._lib.kvp_green_ctx_destroy.restype = ctypes.c_int
        self._lib.kvp_green_ctx_get_streams.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        ]
        self._lib.kvp_green_ctx_get_streams.restype = ctypes.c_int
        self._lib.kvp_device_roofline_info.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._lib.kvp_device_roofline_info.restype = ctypes.c_int

    def _strerror(self, rc: int) -> str:
        msg = self._lib.kvp_green_ctx_strerror(rc)
        return msg.decode("utf-8", errors="replace") if msg else f"error {rc}"

    def create_event(self, enable_timing: bool = True) -> Any:
        return self._torch.cuda.Event(enable_timing=enable_timing)

    @contextlib.contextmanager
    def stream_context(self, stream: Any) -> Iterator[Any]:
        with self._torch.cuda.stream(stream):
            yield stream

    def synchronize_device(self) -> None:
        self._torch.cuda.synchronize(self._device_id)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.kvp_green_ctx_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class MockStream:
    """CPU/mock stand-in for `torch.cuda.Stream` / `ExternalStream`."""

    def __init__(self, name: str, sm_count: int, stream_id: int) -> None:
        self.name = name
        self.sm_count = sm_count
        self.cuda_stream = stream_id
        self.wait_history: List[str] = []
        self.sync_count: int = 0

    def wait_stream(self, other: "MockStream") -> None:
        self.wait_history.append(other.name)

    def synchronize(self) -> None:
        self.sync_count += 1

    def __repr__(self) -> str:
        return f"MockStream(name={self.name!r}, sms={self.sm_count})"


class MockEvent:
    """CPU/mock stand-in for `torch.cuda.Event` with deterministic query & timing."""

    def __init__(self, backend: "MockGreenCtxBackend", enable_timing: bool = True) -> None:
        self._backend = backend
        self.enable_timing = enable_timing
        self.recorded_stream: Optional[str] = None
        self.timestamp_ms: float = 0.0
        self._is_prover_done_marker: bool = False
        self.query_calls: int = 0

    def record(self, stream: MockStream) -> None:
        self.recorded_stream = stream.name
        self.timestamp_ms = self._backend.now_ms

    def query(self) -> bool:
        self.query_calls += 1
        if self._is_prover_done_marker:
            return self._backend.is_prover_done_now()
        return self.recorded_stream is not None

    def synchronize(self) -> None:
        pass

    def elapsed_time(self, end_event: "MockEvent") -> float:
        return max(0.0, end_event.timestamp_ms - self.timestamp_ms)


class MockGreenCtxBackend(GreenCtxBackend):
    """Deterministic zero-GPU backend for testing and CPU-only development."""

    def __init__(
        self,
        gpu_profile: GPUProfile = GPU_L4,
        req_dec_sms: int = 16,
        prover_done_at_step: Optional[int] = None,
        step_ms_on_dec: float = 10.0,
        step_ms_on_full: float = 9.0,
        deferred_stage_ms: float = 50.0,
        prover_tail_ms_if_unpromoted: float = 20.0,
    ) -> None:
        if req_dec_sms <= 0 or req_dec_sms >= gpu_profile.sm_count:
            raise ValueError(
                f"req_dec_sms ({req_dec_sms}) must be in (0, {gpu_profile.sm_count})"
            )
        self.gpu_profile = gpu_profile
        self.sm_count = gpu_profile.sm_count
        self.ridge_ops_per_byte = gpu_profile.ridge_ops_per_byte
        self.dec_sms = int(req_dec_sms)
        self.prv_sms = self.sm_count - self.dec_sms

        self.dec_stream = MockStream("st_dec", self.dec_sms, stream_id=0xD001)
        self.prv_stream = MockStream("st_prv", self.prv_sms, stream_id=0xD002)
        self.full_stream = MockStream("full_st", self.sm_count, stream_id=0xD003)

        self.prover_done_at_step = prover_done_at_step
        self.step_ms_on_dec = float(step_ms_on_dec)
        self.step_ms_on_full = float(step_ms_on_full)
        self.deferred_stage_ms = float(deferred_stage_ms)
        self.prover_tail_ms_if_unpromoted = float(prover_tail_ms_if_unpromoted)

        self.now_ms: float = 0.0
        self.current_step: int = 0
        self.current_stream: Optional[MockStream] = None
        self.stream_trace: List[str] = []
        self.barrier_log: List[Tuple[int, str, str]] = []  # (step, waiter, target)

        # Wrap full_stream.wait_stream to also record step-indexed barriers
        orig_full_wait = self.full_stream.wait_stream

        def _tracked_full_wait(other: MockStream) -> None:
            self.barrier_log.append((self.current_step, self.full_stream.name, other.name))
            orig_full_wait(other)

        self.full_stream.wait_stream = _tracked_full_wait  # type: ignore[method-assign]

    def set_prover_done_at_step(self, step: Optional[int]) -> None:
        """Configure which decode step causes `prover_done_event.query()` to return True."""
        self.prover_done_at_step = step

    def is_prover_done_now(self) -> bool:
        if self.prover_done_at_step is None:
            return False
        return self.current_step >= self.prover_done_at_step

    def advance_time(self, delta_ms: float) -> None:
        self.now_ms += max(0.0, float(delta_ms))

    def create_event(self, enable_timing: bool = True) -> MockEvent:
        return MockEvent(self, enable_timing=enable_timing)

    @contextlib.contextmanager
    def stream_context(self, stream: MockStream) -> Iterator[MockStream]:
        prev = self.current_stream
        self.current_stream = stream
        self.stream_trace.append(stream.name)
        try:
            yield stream
        finally:
            self.current_stream = prev

    def synchronize_device(self) -> None:
        self.dec_stream.synchronize()
        self.prv_stream.synchronize()
        self.full_stream.synchronize()


# ---------------------------------------------------------------------------
# 4. Stage-Aware Dynamic Two-Phase Green Context Scheduler
# ---------------------------------------------------------------------------

@dataclass
class _DeferredStage:
    name: str
    intensity: float
    fn: Callable[..., Any]
    args: Tuple[Any, ...]
    kwargs: Dict[str, Any]


class StageAwareGreenCtxScheduler:
    """Reusable Stage-Aware Dynamic Two-Phase CUDA Green Context Scheduler.

    Lifecycle per serving turn:
        scheduler.begin_turn(prefill_stream=full_st)
        scheduler.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, run_blake)
        scheduler.submit_prover_stage("sumcheck", ZKStage.SUMCHECK_ALU, run_sc)
        scheduler.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, run_ntt)
        for _ in range(max_new_tokens):
            with scheduler.decode_step() as stream:
                next_tok = decode_one_token(model, cur, kv_cache)
        telemetry = scheduler.finish_turn()
    """

    def __init__(
        self,
        device_id: int = 0,
        req_dec_sms: int = 16,
        backend: Optional[GreenCtxBackend] = None,
        gpu_profile: Optional[GPUProfile] = None,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if backend is not None:
            self.backend = backend
        else:
            self.backend = self._auto_select_backend(
                device_id=device_id,
                req_dec_sms=req_dec_sms,
                gpu_profile=gpu_profile,
                lib_path=lib_path,
            )

        self._turn_active: bool = False
        self._alu_submitted: bool = False
        self._promoted: bool = False
        self._promoted_at_step: Optional[int] = None
        self._step_index: int = 0
        self._steps_on_dec: int = 0
        self._steps_on_full: int = 0
        self._overlapped_stages: List[str] = []
        self._deferred_queue: List[_DeferredStage] = []

        self._ev_start: Any = None
        self._ev_dec_end: Any = None
        self._ev_alu_done: Any = None
        self._ev_turn_end: Any = None

    @staticmethod
    def _auto_select_backend(
        device_id: int,
        req_dec_sms: int,
        gpu_profile: Optional[GPUProfile],
        lib_path: Optional[Union[str, Path]],
    ) -> GreenCtxBackend:
        try:
            import torch

            if torch.cuda.is_available():
                return CudaGreenCtxBackend(
                    device_id=device_id,
                    req_dec_sms=req_dec_sms,
                    lib_path=lib_path,
                )
        except Exception:
            pass
        return MockGreenCtxBackend(
            gpu_profile=gpu_profile or GPU_L4,
            req_dec_sms=req_dec_sms,
        )

    # -- Properties ---------------------------------------------------------

    @property
    def dec_stream(self) -> Any:
        return self.backend.dec_stream

    @property
    def prover_stream(self) -> Any:
        return self.backend.prv_stream

    @property
    def full_stream(self) -> Any:
        return self.backend.full_stream

    @property
    def dec_sms(self) -> int:
        return self.backend.dec_sms

    @property
    def prv_sms(self) -> int:
        return self.backend.prv_sms

    @property
    def sm_count(self) -> int:
        return self.backend.sm_count

    @property
    def ridge_ops_per_byte(self) -> float:
        return self.backend.ridge_ops_per_byte

    @property
    def promoted(self) -> bool:
        return self._promoted

    @property
    def promoted_at_step(self) -> Optional[int]:
        return self._promoted_at_step

    @property
    def step_index(self) -> int:
        return self._step_index

    # -- Roofline Stage Eligibility -----------------------------------------

    def should_overlap(self, stage_intensity_ops_per_byte: Union[float, ZKStage]) -> bool:
        """Return True iff `I_stage > R_GPU` for this device's roofline ridge point."""
        return should_overlap(stage_intensity_ops_per_byte, self.ridge_ops_per_byte)

    def partition_stages(
        self, stages: Sequence[Tuple[str, Union[float, ZKStage]]]
    ) -> Tuple[List[str], List[str]]:
        """Partition `(name, intensity)` pairs into `(overlapped, deferred)` lists."""
        overlapped: List[str] = []
        deferred: List[str] = []
        for name, intensity in stages:
            if self.should_overlap(intensity):
                overlapped.append(name)
            else:
                deferred.append(name)
        return overlapped, deferred

    # -- Per-Turn Dynamic Two-Phase Lifecycle -------------------------------

    def begin_turn(self, prefill_stream: Optional[Any] = None) -> None:
        """Reset per-turn promotion state and synchronize green streams with prefill."""
        self._turn_active = True
        self._alu_submitted = False
        self._promoted = False
        self._promoted_at_step = None
        self._step_index = 0
        self._steps_on_dec = 0
        self._steps_on_full = 0
        self._overlapped_stages = []
        self._deferred_queue = []

        if isinstance(self.backend, MockGreenCtxBackend):
            self.backend.current_step = 0

        if prefill_stream is not None:
            self.dec_stream.wait_stream(prefill_stream)
            self.prover_stream.wait_stream(prefill_stream)

        self._ev_start = self.backend.create_event(enable_timing=True)
        self._ev_dec_end = self.backend.create_event(enable_timing=True)
        self._ev_alu_done = self.backend.create_event(enable_timing=True)
        self._ev_turn_end = self.backend.create_event(enable_timing=True)
        if isinstance(self._ev_alu_done, MockEvent):
            self._ev_alu_done._is_prover_done_marker = True

        self._ev_start.record(self.prover_stream)

    def submit_prover_stage(
        self,
        stage_name: str,
        intensity_ops_per_byte: Union[float, ZKStage],
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> bool:
        """Schedule a prover stage via Roofline eligibility.

        - If `should_overlap(intensity)` is True: executes `fn(self.prover_stream, *args, **kwargs)`
          immediately on `st_prv` and records `prover_done_event` on `st_prv`.
        - Otherwise: enqueues `fn` to run on `full_stream` after decode completes in `finish_turn()`.

        Returns True if overlapped concurrently on `st_prv`, False if deferred to `full_stream`.
        """
        if not self._turn_active:
            raise RuntimeError("begin_turn() must be called before submit_prover_stage().")

        intensity = (
            intensity_ops_per_byte.ops_per_byte
            if isinstance(intensity_ops_per_byte, ZKStage)
            else float(intensity_ops_per_byte)
        )
        if self.should_overlap(intensity):
            self._overlapped_stages.append(stage_name)
            with self.backend.stream_context(self.prover_stream):
                fn(self.prover_stream, *args, **kwargs)
            self.mark_alu_prover_submitted()
            return True

        self._deferred_queue.append(
            _DeferredStage(
                name=stage_name,
                intensity=intensity,
                fn=fn,
                args=args,
                kwargs=kwargs,
            )
        )
        return False

    def mark_alu_prover_submitted(self) -> None:
        """Record the non-blocking prover completion event on `st_prv`.

        Called automatically by `submit_prover_stage()` for overlapping stages, or
        manually by callers who launch raw CUDA kernels directly on `scheduler.prover_stream`.
        """
        if not self._turn_active:
            raise RuntimeError("begin_turn() must be called before mark_alu_prover_submitted().")
        self._alu_submitted = True
        self._ev_alu_done.record(self.prover_stream)

    @contextlib.contextmanager
    def decode_step(self) -> Iterator[Any]:
        """Dynamic Two-Phase decode context manager.

        - While the ALU prover is still running on `st_prv`, runs the decode step on `st_dec`.
        - The instant `prover_done_event.query()` returns True, inserts
          `full_stream.wait_stream(dec_stream)` and promotes this and all subsequent decode
          steps to `full_stream` (100% of GPU SMs).
        - If no ALU prover stage was overlapped this turn, runs directly on `full_stream`.
        """
        if not self._turn_active:
            raise RuntimeError("begin_turn() must be called before decode_step().")

        if isinstance(self.backend, MockGreenCtxBackend):
            self.backend.current_step = self._step_index

        if not self._alu_submitted:
            active_stream = self.full_stream
        else:
            if not self._promoted and self._ev_alu_done.query():
                self._promoted = True
                self._promoted_at_step = self._step_index
                self.full_stream.wait_stream(self.dec_stream)
            active_stream = self.full_stream if self._promoted else self.dec_stream

        with self.backend.stream_context(active_stream):
            yield active_stream

        if active_stream is self.dec_stream:
            self._steps_on_dec += 1
            if isinstance(self.backend, MockGreenCtxBackend):
                self.backend.advance_time(self.backend.step_ms_on_dec)
        else:
            self._steps_on_full += 1
            if isinstance(self.backend, MockGreenCtxBackend):
                self.backend.advance_time(self.backend.step_ms_on_full)

        self._step_index += 1

    def finish_turn(
        self,
        *,
        run_deferred: bool = True,
        isolated_decode_ms: Optional[float] = None,
        isolated_prover_alu_ms: Optional[float] = None,
        isolated_prover_deferred_ms: Optional[float] = None,
        isolated_prover_total_ms: Optional[float] = None,
        concurrent_prover_alu_ms: Optional[float] = None,
    ) -> TurnTelemetry:
        """Close the decode phase, wait for ALU prover completion, run deferred DRAM stages,
        synchronize, and return `TurnTelemetry`."""
        if not self._turn_active:
            raise RuntimeError("begin_turn() must be called before finish_turn().")

        if isinstance(self.backend, MockGreenCtxBackend):
            self.backend.current_step = self._step_index

        # 1. Mark end of decode on whichever stream executed the final decode step
        if not self._alu_submitted or self._promoted:
            self._ev_dec_end.record(self.full_stream)
        else:
            self._ev_dec_end.record(self.dec_stream)
            self.full_stream.wait_stream(self.dec_stream)

        # 2. Join ALU prover stream onto full_stream before deferred DRAM stages
        if self._alu_submitted:
            self.full_stream.wait_stream(self.prover_stream)
            if isinstance(self.backend, MockGreenCtxBackend) and not self._promoted:
                self.backend.advance_time(self.backend.prover_tail_ms_if_unpromoted)

        # 3. Execute DRAM-bound deferred stages (e.g., RS NTT on L4/4090) on full_stream
        deferred_names = [stage.name for stage in self._deferred_queue]
        if run_deferred:
            for stage in self._deferred_queue:
                with self.backend.stream_context(self.full_stream):
                    stage.fn(self.full_stream, *stage.args, **stage.kwargs)
                if isinstance(self.backend, MockGreenCtxBackend):
                    self.backend.advance_time(self.backend.deferred_stage_ms)

        self._ev_turn_end.record(self.full_stream)
        self.full_stream.synchronize()

        decode_ms = self._ev_start.elapsed_time(self._ev_dec_end)
        total_wall_ms = self._ev_start.elapsed_time(self._ev_turn_end)

        self._turn_active = False
        return compute_turn_telemetry(
            decode_ms=decode_ms,
            total_wall_ms=total_wall_ms,
            promoted=self._promoted,
            promoted_at_step=self._promoted_at_step,
            total_decode_steps=self._step_index,
            dec_sms=self.dec_sms,
            prv_sms=self.prv_sms,
            overlapped_stages=self._overlapped_stages,
            deferred_stages=deferred_names,
            isolated_decode_ms=isolated_decode_ms,
            isolated_prover_alu_ms=isolated_prover_alu_ms,
            isolated_prover_deferred_ms=isolated_prover_deferred_ms,
            isolated_prover_total_ms=isolated_prover_total_ms,
            concurrent_prover_alu_ms=concurrent_prover_alu_ms,
        )

    def close(self) -> None:
        self.backend.close()

    def __enter__(self) -> "StageAwareGreenCtxScheduler":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
