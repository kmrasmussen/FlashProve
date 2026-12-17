#!/usr/bin/env python3
"""
Zero-GPU Unit Test Suite for Project 2 Milestone P2-M3:
Stage-Aware Dynamic Two-Phase CUDA Green Context Scheduler & PyTorch/vLLM Hook.

Run directly on any CPU-only host (e.g. formality-cax41) or CUDA host:
    python3 kv-prove/p2_green_ctx/test_p2_m3_scheduler.py
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, List, Tuple

# Allow running directly as `python3 kv-prove/p2_green_ctx/test_p2_m3_scheduler.py`
_PKG_PARENT = str(Path(__file__).resolve().parent.parent)
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from p2_green_ctx.scheduler import (
    GPU_H100,
    GPU_L4,
    GPU_RTX_4090,
    GPU_RTX_5090,
    MockGreenCtxBackend,
    StageAwareGreenCtxScheduler,
    ZKStage,
    compute_turn_telemetry,
    should_overlap,
)
from p2_green_ctx.vllm_hook import (
    VerifiableServingSession,
    patch_vllm_decode_stream,
    vllm_decode_hook,
)


class TestRooflineEligibility(unittest.TestCase):
    """Test Suite 1: Roofline stage eligibility matching `KVProve/CoDesignModel.lean`."""

    def test_rs_ntt_regime_flip_across_gpus(self) -> None:
        # RS NTT = 60 ops/byte: DRAM-bound on L4 (115), RTX 4090 (101), RTX 5090 (70);
        # flips to ALU-bound on H100 (25 ops/byte)!
        self.assertFalse(should_overlap(ZKStage.RS_NTT, GPU_L4.ridge_ops_per_byte))
        self.assertFalse(should_overlap(ZKStage.RS_NTT, GPU_RTX_4090.ridge_ops_per_byte))
        self.assertFalse(should_overlap(ZKStage.RS_NTT, GPU_RTX_5090.ridge_ops_per_byte))
        self.assertTrue(should_overlap(ZKStage.RS_NTT, GPU_H100.ridge_ops_per_byte))

        # Raw numeric intensity check
        self.assertFalse(should_overlap(60.0, 115.0))
        self.assertFalse(should_overlap(60.0, 101.0))
        self.assertTrue(should_overlap(60.0, 25.0))

    def test_alu_stages_overlap_on_all_gpus(self) -> None:
        for gpu in (GPU_L4, GPU_RTX_4090, GPU_RTX_5090, GPU_H100):
            self.assertTrue(
                should_overlap(ZKStage.BLAKE2B_MERKLE, gpu.ridge_ops_per_byte),
                f"BLAKE2b (250) should overlap on {gpu.name} ({gpu.ridge_ops_per_byte})",
            )
            self.assertTrue(
                should_overlap(ZKStage.SUMCHECK_ALU, gpu.ridge_ops_per_byte),
                f"Sumcheck (400) should overlap on {gpu.name} ({gpu.ridge_ops_per_byte})",
            )
            self.assertFalse(
                should_overlap(ZKStage.WEIGHT_OPEN, gpu.ridge_ops_per_byte),
                f"Weight Open (4) should be deferred on {gpu.name} ({gpu.ridge_ops_per_byte})",
            )

    def test_strict_inequality_boundary(self) -> None:
        # CoDesignModel.lean: `decide (gpu.ridgeOpsPerByte < stage.opsPerByte)`
        self.assertFalse(should_overlap(115.0, 115.0))
        self.assertTrue(should_overlap(115.01, 115.0))
        self.assertFalse(should_overlap(25.0, 25.0))
        self.assertTrue(should_overlap(25.1, 25.0))

    def test_scheduler_partition_stages_per_gpu(self) -> None:
        stages = [
            ("blake2b", ZKStage.BLAKE2B_MERKLE),
            ("sumcheck", ZKStage.SUMCHECK_ALU),
            ("rs_ntt", ZKStage.RS_NTT),
            ("weight_open", ZKStage.WEIGHT_OPEN),
        ]

        for gpu, expected_ov, expected_def in [
            (GPU_L4, ["blake2b", "sumcheck"], ["rs_ntt", "weight_open"]),
            (GPU_RTX_4090, ["blake2b", "sumcheck"], ["rs_ntt", "weight_open"]),
            (GPU_H100, ["blake2b", "sumcheck", "rs_ntt"], ["weight_open"]),
        ]:
            sched = StageAwareGreenCtxScheduler(
                backend=MockGreenCtxBackend(gpu_profile=gpu, req_dec_sms=16)
            )
            ov, df = sched.partition_stages(stages)
            self.assertEqual(ov, expected_ov, f"Overlapped mismatch on {gpu.name}")
            self.assertEqual(df, expected_def, f"Deferred mismatch on {gpu.name}")


class TestDynamicTwoPhasePromotion(unittest.TestCase):
    """Test Suite 2: Dynamic Two-Phase promotion state machine, barriers, and multi-turn reset."""

    def test_exact_step_promotion_and_barrier(self) -> None:
        backend = MockGreenCtxBackend(
            gpu_profile=GPU_L4,
            req_dec_sms=16,
            prover_done_at_step=7,
        )
        sched = StageAwareGreenCtxScheduler(backend=backend)
        executed: List[Tuple[str, str]] = []

        sched.begin_turn(prefill_stream=sched.full_stream)
        ov_blake = sched.submit_prover_stage(
            "blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: executed.append(("blake2b", st.name))
        )
        ov_sc = sched.submit_prover_stage(
            "sumcheck", ZKStage.SUMCHECK_ALU, lambda st: executed.append(("sumcheck", st.name))
        )
        ov_ntt = sched.submit_prover_stage(
            "rs_ntt", ZKStage.RS_NTT, lambda st: executed.append(("rs_ntt", st.name))
        )
        self.assertTrue(ov_blake)
        self.assertTrue(ov_sc)
        self.assertFalse(ov_ntt)
        # RS NTT must NOT have executed yet (deferred until finish_turn)
        self.assertEqual(executed, [("blake2b", "st_prv"), ("sumcheck", "st_prv")])

        step_streams: List[str] = []
        for _ in range(16):
            with sched.decode_step() as st:
                step_streams.append(st.name)

        # Steps 0..6 on st_dec, promotion at step 7, steps 7..15 on full_st
        self.assertEqual(step_streams[:7], ["st_dec"] * 7)
        self.assertEqual(step_streams[7:], ["full_st"] * 9)
        self.assertTrue(sched.promoted)
        self.assertEqual(sched.promoted_at_step, 7)

        # Verify `full_st.wait_stream(st_dec)` barrier was invoked at exact step 7
        dec_barriers = [b for b in backend.barrier_log if b == (7, "full_st", "st_dec")]
        self.assertEqual(len(dec_barriers), 1)

        tel = sched.finish_turn()
        self.assertTrue(tel.promoted)
        self.assertEqual(tel.promoted_at_step, 7)
        self.assertEqual(tel.total_decode_steps, 16)
        self.assertEqual(tel.overlapped_stages, ["blake2b", "sumcheck"])
        self.assertEqual(tel.deferred_stages, ["rs_ntt"])
        # RS NTT ran on full_st during finish_turn
        self.assertEqual(executed[-1], ("rs_ntt", "full_st"))
        # `full_st.wait_stream(st_prv)` barrier was invoked at finish_turn (step 16)
        self.assertIn((16, "full_st", "st_prv"), backend.barrier_log)

    def test_unpromoted_turn_joins_both_streams_at_finish(self) -> None:
        backend = MockGreenCtxBackend(
            gpu_profile=GPU_L4,
            req_dec_sms=24,
            prover_done_at_step=None,  # Prover outlasts decode
        )
        sched = StageAwareGreenCtxScheduler(backend=backend)
        ntt_streams: List[str] = []

        sched.begin_turn()
        sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)
        sched.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, lambda st: ntt_streams.append(st.name))

        step_streams = []
        for _ in range(12):
            with sched.decode_step() as st:
                step_streams.append(st.name)

        self.assertEqual(step_streams, ["st_dec"] * 12)
        self.assertFalse(sched.promoted)
        self.assertIsNone(sched.promoted_at_step)
        self.assertEqual(backend.barrier_log, [])

        tel = sched.finish_turn()
        self.assertFalse(tel.promoted)
        self.assertIsNone(tel.promoted_at_step)
        self.assertEqual(ntt_streams, ["full_st"])
        # Both st_dec and st_prv must be joined onto full_st in order
        self.assertEqual(
            backend.barrier_log,
            [(12, "full_st", "st_dec"), (12, "full_st", "st_prv")],
        )

    def test_immediate_promotion_at_step_zero(self) -> None:
        backend = MockGreenCtxBackend(gpu_profile=GPU_L4, req_dec_sms=16, prover_done_at_step=0)
        sched = StageAwareGreenCtxScheduler(backend=backend)
        sched.begin_turn()
        sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)

        streams = []
        for _ in range(5):
            with sched.decode_step() as st:
                streams.append(st.name)

        self.assertEqual(streams, ["full_st"] * 5)
        self.assertTrue(sched.promoted)
        self.assertEqual(sched.promoted_at_step, 0)
        self.assertIn((0, "full_st", "st_dec"), backend.barrier_log)
        sched.finish_turn()

    def test_dram_only_turn_never_restricts_decode_sms(self) -> None:
        backend = MockGreenCtxBackend(gpu_profile=GPU_L4, req_dec_sms=16, prover_done_at_step=None)
        sched = StageAwareGreenCtxScheduler(backend=backend)
        sched.begin_turn()
        # Only DRAM-bound stage submitted -> nothing runs on st_prv
        overlapped = sched.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, lambda st: None)
        self.assertFalse(overlapped)

        streams = []
        for _ in range(6):
            with sched.decode_step() as st:
                streams.append(st.name)

        self.assertEqual(streams, ["full_st"] * 6)
        tel = sched.finish_turn()
        self.assertEqual(tel.overlapped_stages, [])
        self.assertEqual(tel.deferred_stages, ["rs_ntt"])

    def test_multi_turn_reset_across_5_agentic_turns(self) -> None:
        backend = MockGreenCtxBackend(gpu_profile=GPU_L4, req_dec_sms=16)
        sched = StageAwareGreenCtxScheduler(backend=backend)
        promotion_schedule = [5, 11, None, 2, 8]
        observed_promotions = []

        for turn_idx, target_step in enumerate(promotion_schedule):
            backend.set_prover_done_at_step(target_step)
            deferred_ran: List[str] = []

            sched.begin_turn(prefill_stream=sched.full_stream)
            self.assertFalse(sched.promoted, f"Turn {turn_idx} did not reset promoted")
            self.assertIsNone(sched.promoted_at_step)
            self.assertEqual(sched.step_index, 0)

            sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)
            sched.submit_prover_stage("sumcheck", ZKStage.SUMCHECK_ALU, lambda st: None)
            sched.submit_prover_stage(
                "rs_ntt", ZKStage.RS_NTT, lambda st, out=deferred_ran: out.append(st.name)
            )

            streams = []
            for _ in range(16):
                with sched.decode_step() as st:
                    streams.append(st.name)

            if target_step is None:
                self.assertEqual(streams, ["st_dec"] * 16)
            else:
                self.assertEqual(streams[:target_step], ["st_dec"] * target_step)
                self.assertEqual(streams[target_step:], ["full_st"] * (16 - target_step))

            tel = sched.finish_turn()
            observed_promotions.append(tel.promoted_at_step)
            self.assertEqual(deferred_ran, ["full_st"])

        self.assertEqual(observed_promotions, promotion_schedule)


class TestTelemetryAccounting(unittest.TestCase):
    """Test Suite 3: Telemetry KPIs matching Run #13, Run #14, and `CoDesignModel.lean`."""

    def test_run13_qwen3b_and_run14_qwen7b_formulas(self) -> None:
        # Run #14 Qwen2.5-7B-Instruct reference point:
        # alpha = 1.064x, post_answer_wait reduced by 61.0%, billed wall saved = +12.2%
        iso_dec = 1000.0
        iso_alu = 244.0
        iso_ntt = 156.0
        iso_prover = iso_alu + iso_ntt  # 400.0 ms -> seq_wall = 1400.0 ms
        dec_ms = 1064.0  # alpha = 1.064x
        # Deferred RS-NTT runs at full speed after decode -> post_answer_wait = 156.0 ms
        # wait_red = 100 * (1 - 156 / 400) = 61.0%
        total_wall = dec_ms + iso_ntt  # 1220.0 ms
        # billed_wall_saved = 100 * (1 - 1220 / 1400) = 12.857%
        tel = compute_turn_telemetry(
            decode_ms=dec_ms,
            total_wall_ms=total_wall,
            promoted=True,
            promoted_at_step=14,
            total_decode_steps=32,
            dec_sms=24,
            prv_sms=34,
            overlapped_stages=["blake2b", "sumcheck"],
            deferred_stages=["rs_ntt"],
            isolated_decode_ms=iso_dec,
            isolated_prover_alu_ms=iso_alu,
            isolated_prover_deferred_ms=iso_ntt,
            concurrent_prover_alu_ms=371.4,  # eta = 244 / 371.4 = 0.657x
        )

        self.assertAlmostEqual(tel.alpha or 0.0, 1.064, places=3)
        self.assertAlmostEqual(tel.eta or 0.0, 244.0 / 371.4, places=4)
        self.assertAlmostEqual(
            tel.eff or 0.0, (1.0 / 1.064) + (244.0 / 371.4), places=4
        )
        self.assertAlmostEqual(tel.post_answer_wait_ms, 156.0, places=3)
        self.assertAlmostEqual(tel.wait_reduction_pct or 0.0, 61.0, places=2)
        self.assertAlmostEqual(
            tel.billed_wall_saved_pct or 0.0,
            100.0 * (1.0 - 1220.0 / 1400.0),
            places=3,
        )

    def test_codesign_lean_l4_empirical_witness(self) -> None:
        # Matches CoDesignModel.lean: alpha = 1.059, eta = 0.657 -> Eff = 1.601
        tel = compute_turn_telemetry(
            decode_ms=1059.0,
            total_wall_ms=1200.0,
            promoted=True,
            promoted_at_step=12,
            total_decode_steps=32,
            dec_sms=16,
            prv_sms=42,
            isolated_decode_ms=1000.0,
            isolated_prover_alu_ms=657.0,
            isolated_prover_deferred_ms=141.0,
            concurrent_prover_alu_ms=1000.0,
        )
        self.assertAlmostEqual(tel.alpha or 0.0, 1.059, places=3)
        self.assertAlmostEqual(tel.eta or 0.0, 0.657, places=3)
        self.assertAlmostEqual(tel.eff or 0.0, 1.601, places=3)

    def test_end_to_end_mock_backend_timing_telemetry(self) -> None:
        # 16 steps: 6 steps on st_dec (10 ms each = 60 ms) + 10 steps on full_st (9 ms each = 90 ms)
        # => decode_ms = 150 ms; deferred RS-NTT = 40 ms => total_wall_ms = 190 ms
        # Isolated: decode = 16 * 9 = 144 ms, ALU = 55 ms, NTT = 40 ms => seq_wall = 239 ms
        backend = MockGreenCtxBackend(
            gpu_profile=GPU_L4,
            req_dec_sms=16,
            prover_done_at_step=6,
            step_ms_on_dec=10.0,
            step_ms_on_full=9.0,
            deferred_stage_ms=40.0,
        )
        sched = StageAwareGreenCtxScheduler(backend=backend)
        sched.begin_turn()
        sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)
        sched.submit_prover_stage("rs_ntt", ZKStage.RS_NTT, lambda st: None)
        for _ in range(16):
            with sched.decode_step():
                pass
        tel = sched.finish_turn(
            isolated_decode_ms=144.0,
            isolated_prover_alu_ms=55.0,
            isolated_prover_deferred_ms=40.0,
            concurrent_prover_alu_ms=60.0,
        )
        self.assertAlmostEqual(tel.decode_ms, 150.0, places=3)
        self.assertAlmostEqual(tel.total_wall_ms, 190.0, places=3)
        self.assertAlmostEqual(tel.post_answer_wait_ms, 40.0, places=3)
        self.assertAlmostEqual(tel.alpha or 0.0, 150.0 / 144.0, places=4)
        self.assertAlmostEqual(tel.eta or 0.0, 55.0 / 60.0, places=4)
        self.assertAlmostEqual(tel.eff or 0.0, (144.0 / 150.0) + (55.0 / 60.0), places=4)
        self.assertAlmostEqual(
            tel.billed_wall_saved_pct or 0.0, 100.0 * (1.0 - 190.0 / 239.0), places=3
        )
        self.assertAlmostEqual(
            tel.wait_reduction_pct or 0.0, 100.0 * (1.0 - 40.0 / 95.0), places=3
        )


class _MockVLLMWorker:
    """Minimal stand-in for a vLLM Worker / GPUModelRunner."""

    def __init__(self, backend: MockGreenCtxBackend) -> None:
        self.backend = backend
        self.observed_streams: List[str] = []

    def execute_model(self, token_in: int) -> int:
        stream_name = self.backend.current_stream.name if self.backend.current_stream else "default"
        self.observed_streams.append(stream_name)
        return (token_in * 3 + 7) % 1000


class _MockCausalLM:
    """Deterministic token generator mimicking HuggingFace `AutoModelForCausalLM`."""

    def step(self, token_id: int, cache: List[int]) -> Tuple[int, List[int]]:
        next_tok = (token_id * 13 + len(cache) + 5) % 32000
        return next_tok, cache + [next_tok]


class TestVLLMAndPyTorchHooks(unittest.TestCase):
    """Test Suite 4: Zero-rewrite `patch_vllm_decode_stream` & `VerifiableServingSession`."""

    def test_patch_vllm_decode_stream_lifecycle(self) -> None:
        backend = MockGreenCtxBackend(gpu_profile=GPU_L4, req_dec_sms=16, prover_done_at_step=4)
        sched = StageAwareGreenCtxScheduler(backend=backend)
        worker = _MockVLLMWorker(backend)

        with patch_vllm_decode_stream(worker, sched) as patch_handle:
            self.assertTrue(patch_handle.is_patched)
            # Outside an active turn, execute_model passes through transparently
            out_idle = worker.execute_model(10)
            self.assertEqual(out_idle, 37)
            self.assertEqual(worker.observed_streams[-1], "default")
            self.assertEqual(patch_handle.intercepted_calls, 0)

            # Inside an active turn, execute_model is routed through st_dec -> full_st
            sched.begin_turn()
            sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)
            tok = 1
            for _ in range(10):
                tok = worker.execute_model(tok)
            tel = sched.finish_turn()

            self.assertEqual(patch_handle.intercepted_calls, 10)
            self.assertEqual(tel.promoted_at_step, 4)
            self.assertEqual(worker.observed_streams[1:5], ["st_dec"] * 4)
            self.assertEqual(worker.observed_streams[5:], ["full_st"] * 6)

        # After exiting context manager, original method is cleanly restored
        self.assertFalse(patch_handle.is_patched)
        worker.observed_streams.clear()
        sched.begin_turn()
        sched.submit_prover_stage("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None)
        worker.execute_model(2)
        sched.finish_turn()
        self.assertEqual(worker.observed_streams, ["default"])

    def test_vllm_decode_hook_decorator(self) -> None:
        backend = MockGreenCtxBackend(gpu_profile=GPU_L4, req_dec_sms=16, prover_done_at_step=2)
        sched = StageAwareGreenCtxScheduler(backend=backend)
        seen: List[str] = []

        @vllm_decode_hook(sched)
        def run_step(x: int) -> int:
            seen.append(backend.current_stream.name if backend.current_stream else "default")
            return x + 1

        sched.begin_turn()
        sched.submit_prover_stage("sumcheck", ZKStage.SUMCHECK_ALU, lambda st: None)
        vals = [run_step(i) for i in range(5)]
        sched.finish_turn()

        self.assertEqual(vals, [1, 2, 3, 4, 5])
        self.assertEqual(seen, ["st_dec", "st_dec", "full_st", "full_st", "full_st"])

    def test_verifiable_serving_session_exact_match_and_gpu_adaptation(self) -> None:
        model = _MockCausalLM()

        def prefill(m: _MockCausalLM, prompt_tok: int) -> Tuple[int, List[int]]:
            return m.step(prompt_tok, [])

        def decode_step(m: _MockCausalLM, cur: int, cache: List[int]) -> Tuple[int, List[int]]:
            return m.step(cur, cache)

        # Sequential ground truth
        seq_tokens: List[List[int]] = []
        for prompt in (42, 99, 7):
            cur, cache = prefill(model, prompt)
            gen = [cur]
            for _ in range(15):
                cur, cache = decode_step(model, cur, cache)
                gen.append(cur)
            seq_tokens.append(gen)

        # Test on both L4 (RS-NTT deferred) and H100 (RS-NTT overlapped)
        for gpu, expect_ntt_overlapped in [(GPU_L4, False), (GPU_H100, True)]:
            backend = MockGreenCtxBackend(gpu_profile=gpu, req_dec_sms=16, prover_done_at_step=6)
            sched = StageAwareGreenCtxScheduler(backend=backend)
            with VerifiableServingSession(sched) as session:
                for idx, prompt in enumerate((42, 99, 7)):
                    tokens, tel = session.generate_turn(
                        model=model,
                        input_ids=prompt,
                        max_new_tokens=16,
                        prover_stages=[
                            ("blake2b", ZKStage.BLAKE2B_MERKLE, lambda st: None),
                            ("sumcheck", ZKStage.SUMCHECK_ALU, lambda st: None),
                            ("rs_ntt", ZKStage.RS_NTT, lambda st: None),
                        ],
                        prefill_fn=prefill,
                        decode_step_fn=decode_step,
                        isolated_decode_ms=135.0,
                        isolated_prover_alu_ms=60.0,
                        isolated_prover_deferred_ms=50.0,
                    )
                    # Bit-for-bit ExactMatch against sequential baseline
                    self.assertEqual(tokens, seq_tokens[idx])
                    self.assertEqual("rs_ntt" in tel.overlapped_stages, expect_ntt_overlapped)
                    self.assertEqual("rs_ntt" in tel.deferred_stages, not expect_ntt_overlapped)

                self.assertEqual(session.telemetry.num_turns, 3)
                self.assertEqual(session.telemetry.promotion_steps, [6, 6, 6])
                self.assertIsNotNone(session.telemetry.total_billed_wall_saved_pct)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
