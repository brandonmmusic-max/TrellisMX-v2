# SPDX-License-Identifier: Apache-2.0

"""Unit and tiny GPU 3 verification tests for SM120 CE+GreenCtx AllReduce and PDL Verifier."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kernels_sm120.ce_greenctx_allreduce import (
    CEGreenCtxAllReduce,
    CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING,
    CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER,
    CudaDriverBindings,
    GB202_DEFAULT_COMM_SMS,
    GB202_DEFAULT_COMPUTE_SMS,
    GB202_TOTAL_SMS,
    REQUIRED_DRIVER_SYMBOLS,
    TwoPhaseEpochSpec,
    create_green_context_partition,
    plan_bf16_slab_schedule,
    probe_driver_capabilities,
)
from kernels_sm120.pdl_megakernel_audit import (
    RULE_CONDITIONAL_SETMAXNREG,
    RULE_CUTLASS_GDC_MACRO,
    RULE_MISSING_ASYNC_BARRIER,
    RULE_PRODUCER_TMA_BEFORE_WAIT,
    RULE_TRANSITIVE_PDL,
    STATIC_WEIGHT_ALLOW_MARKER,
    audit_file,
    audit_pdl_chain,
    audit_source,
)


# ---------------------------------------------------------------------------
# 1. Static PDL Verifier Tests (PDL-001 through PDL-005)
# ---------------------------------------------------------------------------


def test_pdl_positive_ptx_tma_store_with_fence_and_wait_group_0():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry producer_tma_pdl_ok(.param .u64 p_desc) {
        .reg .u32 %r0, %r1;
        setmaxnreg.inc.sync.aligned.u32 232;
        fence.proxy.async.shared::cta;
        cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%r0, {%r1, %r1}], [%r0];
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group 0;
        bar.sync 0;
        griddepcontrol.launch_dependents;
        ret;
    }
    """
    report = audit_source(ptx, filename="producer_ok.ptx")
    assert report.passed, f"Expected PASS, got violations: {report.violations}"
    assert report.launch_dependents_count == 1
    assert report.wait_count == 0


def test_pdl_positive_ptx_consumer_with_static_weight_preload_and_wait():
    ptx = f"""
    .version 8.7
    .target sm_120a
    .visible .entry consumer_pdl_ok(.param .u64 p_w, .param .u64 p_act) {{
        .reg .u32 %r0, %r1;
        // {STATIC_WEIGHT_ALLOW_MARKER}
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r0], [w_static], 4096, [%r1];
        griddepcontrol.wait;
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r0], [act_buf], 4096, [%r1];
        ret;
    }}
    """
    report = audit_source(ptx, filename="consumer_ok.ptx")
    assert report.passed, f"Expected PASS, got violations: {report.violations}"
    assert report.wait_count == 1


def test_pdl_positive_cuda_explicit_inline_ptx_with_memory_clobber():
    cu = """
    __global__ void sm120_explicit_pdl_kernel(float* dst, const float* src) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        dst[threadIdx.x] = src[threadIdx.x];
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    """
    report = audit_source(cu, filename="explicit_pdl.cu")
    assert report.passed, f"Expected PASS, got violations: {report.violations}"
    assert report.wait_count == 1
    assert report.launch_dependents_count == 1


def test_pdl_negative_missing_wait_group_0_before_launch_dependents():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry producer_missing_wait_group(.param .u64 p_desc) {
        .reg .u32 %r0, %r1;
        fence.proxy.async.shared::cta;
        cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group [%r0, {%r1, %r1}], [%r0];
        cp.async.bulk.commit_group;
        griddepcontrol.launch_dependents;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_missing_wg.ptx")
    assert not report.passed
    assert RULE_MISSING_ASYNC_BARRIER in report.rule_ids()


def test_pdl_negative_nonzero_wait_group_before_launch_dependents():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry producer_wait_group_1(.param .u64 p_desc) {
        .reg .u32 %r0, %r1;
        fence.proxy.async.shared::cta;
        cp.async.bulk.global.shared::cta.bulk_group [%r0], [%r1], 256;
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group 1;
        griddepcontrol.launch_dependents;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_wg1.ptx")
    assert not report.passed
    assert RULE_MISSING_ASYNC_BARRIER in report.rule_ids()


def test_pdl_negative_missing_fence_proxy_async_before_launch_dependents():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry producer_missing_fence(.param .u64 p_desc) {
        .reg .u32 %r0, %r1;
        cp.async.bulk.global.shared::cta.bulk_group [%r0], [%r1], 256;
        cp.async.bulk.commit_group;
        cp.async.bulk.wait_group 0;
        griddepcontrol.launch_dependents;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_no_fence.ptx")
    assert not report.passed
    assert RULE_MISSING_ASYNC_BARRIER in report.rule_ids()


def test_pdl_negative_producer_tma_load_before_wait():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry consumer_bad_early_tma(.param .u64 p_act) {
        .reg .u32 %r0, %r1;
        cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r0], [act_input], 4096, [%r1];
        griddepcontrol.wait;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_early_tma.ptx")
    assert not report.passed
    assert RULE_PRODUCER_TMA_BEFORE_WAIT in report.rule_ids()


def test_pdl_negative_unannotated_tma_load_before_wait_fails_closed():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry consumer_unannotated_tma(.param .u64 p_buf) {
        .reg .u32 %r0, %r1;
        cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%r0], [desc0, {%r1, %r1}], [%r1];
        griddepcontrol.wait;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_unannotated_tma.ptx")
    assert not report.passed
    assert RULE_PRODUCER_TMA_BEFORE_WAIT in report.rule_ids()


def test_pdl_negative_conditional_setmaxnreg_after_work_stealing():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry bad_worksteal_setmaxnreg(.param .u64 cursor) {
        .reg .pred %p1;
        .reg .u32 %r0, %r1;
        atom.global.acq_rel.gpu.add.u32 %r0, [cursor], 1;
        setp.lt.u32 %p1, %r0, %r1;
        @%p1 bra L_work;
    L_work:
        setmaxnreg.inc.sync.aligned.u32 232;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_setmaxnreg_ws.ptx")
    assert not report.passed
    assert RULE_CONDITIONAL_SETMAXNREG in report.rule_ids()


def test_pdl_negative_predicated_setmaxnreg():
    ptx = """
    .version 8.7
    .target sm_120a
    .visible .entry bad_pred_setmaxnreg() {
        .reg .pred %p0;
        @%p0 setmaxnreg.dec.sync.aligned.u32 24;
        ret;
    }
    """
    report = audit_source(ptx, filename="bad_pred_setmaxnreg.ptx")
    assert not report.passed
    assert RULE_CONDITIONAL_SETMAXNREG in report.rule_ids()


def test_pdl_negative_cutlass_gdc_macro_on_sm120a():
    cu = """
    #ifdef CUTLASS_ENABLE_GDC_FOR_SM100
    __global__ void bad_cutlass_gdc() {
        cutlass::arch::wait_on_dependent_grids();
        cutlass::arch::launch_dependent_grids();
    }
    #endif
    """
    report = audit_source(cu, filename="bad_cutlass_gdc.cu")
    assert not report.passed
    assert RULE_CUTLASS_GDC_MACRO in report.rule_ids()


def test_pdl_negative_inline_asm_missing_memory_clobber():
    cu = """
    __global__ void bad_missing_clobber(float* dst) {
        asm volatile("griddepcontrol.wait;");
        dst[0] = 1.0f;
    }
    """
    report = audit_source(cu, filename="bad_clobber.cu")
    assert not report.passed
    assert RULE_CUTLASS_GDC_MACRO in report.rule_ids()


def test_pdl005_negative_predicated_or_warp_restricted_wait():
    ptx_pred = """
    .version 8.7
    .target sm_120a
    .visible .entry bad_pred_wait() {
        .reg .pred %p0;
        @%p0 griddepcontrol.wait;
        ret;
    }
    """
    r1 = audit_source(ptx_pred, filename="bad_pred_wait.ptx")
    assert not r1.passed
    assert RULE_TRANSITIVE_PDL in r1.rule_ids()

    cu_warp = """
    __global__ void bad_warp_restricted_wait(float* dst, const float* src) {
        int warp_id = threadIdx.x >> 5;
        if (warp_id == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
        }
        dst[threadIdx.x] = src[threadIdx.x];
    }
    """
    r2 = audit_source(cu_warp, filename="bad_warp_wait.cu")
    assert not r2.passed
    assert RULE_TRANSITIVE_PDL in r2.rule_ids()


def test_pdl005_elected_thread_wait_group_requires_cta_barrier_before_launch():
    cu_bad = """
    __global__ void bad_elected_tma_no_cta_sync(void* gmem, void* smem) {
        int tid = threadIdx.x;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (tid == 0) {
            cp_async_bulk_store(gmem, smem, 4096);
            cp_async_bulk_wait_group(0);
        }
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    """
    r_bad = audit_source(cu_bad, filename="bad_elected_no_sync.cu")
    assert not r_bad.passed
    assert RULE_TRANSITIVE_PDL in r_bad.rule_ids()

    cu_ok = """
    __global__ void ok_elected_tma_with_cta_sync(void* gmem, void* smem) {
        int tid = threadIdx.x;
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (tid == 0) {
            cp_async_bulk_store(gmem, smem, 4096);
            cp_async_bulk_wait_group(0);
        }
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    """
    r_ok = audit_source(cu_ok, filename="ok_elected_sync.cu")
    assert r_ok.passed, f"Expected PASS, got: {r_ok.violations}"


def test_pdl005_transitive_a_b_c_chain_enforcement():
    stage_a = """
    __global__ void stage_a(float* out) {
        out[threadIdx.x] = 1.0f;
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    """
    stage_b_missing_wait = """
    __global__ void stage_b(float* out, const float* inp) {
        out[threadIdx.x] = inp[threadIdx.x] * 2.0f;
    }
    """
    stage_b_valid = """
    __global__ void stage_b(float* out, const float* inp) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        out[threadIdx.x] = inp[threadIdx.x] * 2.0f;
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
    """
    stage_c = """
    __global__ void stage_c(float* out, const float* inp) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        out[threadIdx.x] = inp[threadIdx.x] + 1.0f;
    }
    """

    broken = audit_pdl_chain(
        [("stage_a.cu", stage_a), ("stage_b.cu", stage_b_missing_wait), ("stage_c.cu", stage_c)],
        dialect="cuda",
    )
    assert not broken.passed
    assert RULE_TRANSITIVE_PDL in broken.rule_ids()

    valid = audit_pdl_chain(
        [("stage_a.cu", stage_a), ("stage_b.cu", stage_b_valid), ("stage_c.cu", stage_c)],
        dialect="cuda",
    )
    assert valid.passed, f"Expected PASS for valid A->B->C chain, got: {valid.all_violations()}"


def test_pdl_real_fi_main_fp4_template_flagged_for_cutlass_gdc_macro():
    fi_root = os.environ.get("FLASHINFER_ROOT", "").strip()
    if not fi_root:
        pytest.skip("FLASHINFER_ROOT not set on this host")
    target = Path(fi_root) / "include/flashinfer/gemm/fp4_gemm_template_sm120.h"
    if not target.is_file():
        pytest.skip("flashinfer fp4_gemm_template_sm120.h not present under FLASHINFER_ROOT")
    report = audit_file(target)
    assert not report.passed
    assert RULE_CUTLASS_GDC_MACRO in report.rule_ids()


# ---------------------------------------------------------------------------
# 2. BF16 Slab Schedule, TwoPhaseEpochSpec, & Green Context Partition Logic
# ---------------------------------------------------------------------------


def test_bf16_slab_schedule_tp2_and_tp4_full_coverage():
    for world in (2, 4):
        num_elems = 1024 * 5120
        sched = plan_bf16_slab_schedule(num_elems, world_size=world, rank=0, num_slabs=4)
        assert sched.total_bytes == num_elems * 2
        assert sched.shard_elements == num_elems // world
        assert sched.num_slabs == 4
        assert sum(s.elem_count for s in sched.slabs_per_shard) == sched.shard_elements
        assert sum(s.byte_count for s in sched.slabs_per_shard) == sched.shard_bytes
        for s in sched.slabs_per_shard:
            assert s.byte_offset % 16 == 0
            assert s.byte_count % 16 == 0
        rs_hops = [h for h in sched.hops if h.phase == "reduce_scatter"]
        ag_hops = [h for h in sched.hops if h.phase == "all_gather"]
        assert len(rs_hops) == (world - 1) * sched.num_slabs
        assert len(ag_hops) == (world - 1) * sched.num_slabs


def test_two_phase_epoch_ping_pong_bank_selection():
    spec = TwoPhaseEpochSpec(num_banks=2)
    assert spec.initial_ready_value == 0
    assert spec.initial_ack_value == 1
    assert [spec.bank_for_epoch(e) for e in range(4)] == [0, 1, 0, 1]


def test_green_ctx_rejects_odd_comm_sm_count():
    with pytest.raises(ValueError, match="2-SM TPC alignment"):
        create_green_context_partition(0, comm_sm_count=3)


def test_green_ctx_graceful_fallback_when_api_unavailable():
    class _LegacyBindings(CudaDriverBindings):
        def __init__(self) -> None:
            self._driver = None
            self._lib = None
            self.backend = "mock-legacy"

    part = create_green_context_partition(
        0,
        comm_sm_count=GB202_DEFAULT_COMM_SMS,
        allow_fallback=True,
        bindings=_LegacyBindings(),
    )
    assert not part.is_green_ctx
    assert part.fallback_reason is not None
    assert part.compute_sm_count == 0
    part.close()


# ---------------------------------------------------------------------------
# 3. Live Tiny GPU 3 Hardware Probe (CUDA_VISIBLE_DEVICES=3, < 1 MiB VRAM)
# ---------------------------------------------------------------------------


def _has_cuda_device() -> bool:
    try:
        import torch

        return torch.cuda.is_available() and torch.cuda.device_count() >= 1
    except Exception:
        return False


@pytest.mark.skipif(not _has_cuda_device(), reason="No visible CUDA device")
def test_live_driver_symbols_memops_and_184_plus_4_green_context():
    report = probe_driver_capabilities(0)
    assert report.driver_available, f"Driver probe failed: {report.error}"
    assert report.error is None, f"Driver probe error: {report.error}"

    for sym in REQUIRED_DRIVER_SYMBOLS:
        assert report.symbols.get(sym, False), f"Missing CUDA Driver symbol: {sym}"

    assert report.stream_memops_supported, "Stream MemOps must be supported on SM120"
    assert report.green_ctx_supported, "Green Context API must be supported on CUDA 12.8+"

    with create_green_context_partition(
        0, comm_sm_count=GB202_DEFAULT_COMM_SMS, allow_fallback=False
    ) as part:
        assert part.is_green_ctx is True
        assert part.comm_sm_count == GB202_DEFAULT_COMM_SMS
        assert part.compute_sm_count + part.comm_sm_count == part.total_sms
        if report.sm_count == GB202_TOTAL_SMS:
            # Verify A6: compute_sm_count exposes 184 (NOT physical 188) for grids & AOT cache keys
            assert part.compute_sm_count == GB202_DEFAULT_COMPUTE_SMS
            assert part.compute_sm_count != GB202_TOTAL_SMS
            assert part.persistent_grid_ctas(1) == 184
            assert part.persistent_grid_ctas(2) == 368
            assert part.aot_cache_key(report.compute_capability) == (12, 0, 184)
            assert part.split_flags == CU_DEV_SM_RESOURCE_SPLIT_IGNORE_SM_COSCHEDULING


@pytest.mark.skipif(not _has_cuda_device(), reason="No visible CUDA device")
def test_live_d19_receiver_vram_flag_enforcement_rejects_host_ram_and_no_barrier():
    import torch

    dev = torch.device("cuda", 0)
    vram_flag = torch.zeros((32,), dtype=torch.int32, device=dev)
    host_pinned_flag = torch.zeros((32,), dtype=torch.int32, pin_memory=True)

    with CEGreenCtxAllReduce(
        rank=0,
        world_size=2,
        device_ordinal=0,
        comm_sm_count=GB202_DEFAULT_COMM_SMS,
        allow_green_ctx_fallback=False,
    ) as ar:
        # Receiver GPU VRAM flag passes cleanly
        ar.memops.verify_flag_in_vram(int(vram_flag.data_ptr()), expected_device_ordinal=0)

        # Host pinned RAM flag MUST fail closed (D19)
        with pytest.raises(ValueError, match="receiver GPU VRAM"):
            ar.memops.verify_flag_in_vram(int(host_pinned_flag.data_ptr()))

        with pytest.raises(ValueError, match="receiver GPU VRAM"):
            ar.memops.signal_ready(
                ar.partition.ce_copy_stream, int(host_pinned_flag.data_ptr()), value=1
            )

        # NO_MEMORY_BARRIER MUST fail closed (D19)
        with pytest.raises(ValueError, match="CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER"):
            ar.memops.signal_ready(
                ar.partition.ce_copy_stream,
                int(vram_flag.data_ptr()),
                value=1,
                flags=CU_STREAM_WRITE_VALUE_NO_MEMORY_BARRIER,
            )


@pytest.mark.skipif(not _has_cuda_device(), reason="No visible CUDA device")
def test_live_ce_2phase_memops_greenctx_bf16_and_multi_replay_cuda_graph():
    import torch

    dev = torch.device("cuda", 0)
    # Tiny tensor: 32 x 5120 BF16 = 320 KiB (< 1 MiB total VRAM footprint)
    gen = torch.Generator(device=dev).manual_seed(42)
    a0 = torch.randn((32, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
    b0 = torch.randn((32, 5120), dtype=torch.bfloat16, device=dev, generator=gen)

    with CEGreenCtxAllReduce(
        rank=0,
        world_size=2,
        device_ordinal=0,
        comm_sm_count=GB202_DEFAULT_COMM_SMS,
        num_slabs=4,
        allow_green_ctx_fallback=False,
    ) as ar:
        # 1. Eager 2-phase CE + VRAM MemOps + 4-SM GreenCtx BF16 reduction
        out_eager, sched = ar.run_single_gpu_bf16_self_test(a0, b0, num_slabs=4)
        expected0 = (a0.float() + b0.float()).to(torch.bfloat16)
        assert sched.num_slabs == 4
        assert torch.equal(out_eager, expected0)

        # 2. Full CUDA-Graph capture with explicit event-fork + event-join across CE &
        # 4-SM GreenCtx streams + 2-phase ack/ready MemOps, replayed 3 times with
        # fresh inputs to prove zero stale reads and zero omitted AllReduce nodes!
        graph, static_a, static_b, static_out, _ = ar.capture_single_gpu_bf16_graph(
            a0, b0, num_slabs=4
        )
        for replay_idx in range(3):
            new_a = torch.randn((32, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
            new_b = torch.randn((32, 5120), dtype=torch.bfloat16, device=dev, generator=gen)
            static_a.copy_(new_a)
            static_b.copy_(new_b)
            static_out.zero_()
            torch.cuda.synchronize(dev)

            graph.replay()
            torch.cuda.synchronize(dev)

            expected = (new_a.float() + new_b.float()).to(torch.bfloat16)
            assert torch.equal(static_out, expected), (
                f"CUDA Graph replay {replay_idx} produced stale or missing AllReduce output"
            )
