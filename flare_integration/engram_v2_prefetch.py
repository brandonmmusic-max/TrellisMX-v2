"""Async pinned-host-RAM gather and CUDA-stream prefetch for Host-RAM Engram v2.

Hides PCIe transfer latency for mid/late Host-RAM Dual-Trellis Engram v2 banks
behind early-layer compute slack (14 layers of slack before layer 14, 23+ layers
before layer 24, 32+ layers before layer 34) and speculative draft token lookahead.

Dynamo and Flare AOT preflight invariants:
- Static capability booleans and shapes are frozen in ``__init__``.
- Traced GPU consumption modules (``StaticEngramV2Consumer``) never call
  ``inspect.signature``, ``callable()``, or branch on CUDA stream handles.
- Rank-sliced projection weights are materialized as zero-offset contiguous copies
  (``storage_offset() == 0``) before entering compiled forward graphs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from qad.host_dual_trellis_engram_v2 import (
    DualTrellisEngramV2Layer,
    HostDualTrellisBank,
    HostDualTrellisEngramV2,
)


def materialize_zero_offset_copy(tensor: torch.Tensor) -> torch.Tensor:
    """Materialize a fresh contiguous copy guaranteed to have ``storage_offset() == 0``.

    Tensor-parallel rank slices (``full[r0:r1]``) on non-zero ranks carry a
    non-zero ``storage_offset`` that passes rank-0 AOT compilation and fails
    cross-rank binding validation. Calling this helper ensures every tensor
    entering a compiled forward graph starts at offset zero.
    """
    out = tensor.detach().contiguous().clone()
    if out.storage_offset() != 0:
        raise RuntimeError(f"expected storage_offset == 0, got {out.storage_offset()}")
    return out


@dataclass(frozen=True)
class BankPrefetchWindow:
    """Scheduling descriptor for one host-RAM Engram v2 bank."""

    bank_name: str
    launch_layer: int
    first_consume_layer: int
    consume_layers: tuple[int, ...]
    slack_layers: int


@dataclass(frozen=True)
class PrefetchSchedule:
    """Deterministic layer-indexed launch and consume schedule across all banks."""

    windows: tuple[BankPrefetchWindow, ...]
    launch_at_layer: Mapping[int, tuple[str, ...]]
    consume_at_layer: Mapping[int, str]

    def slack_for_layer(self, layer_idx: int) -> int:
        bname = self.consume_at_layer[int(layer_idx)]
        for win in self.windows:
            if win.bank_name == bname:
                return int(layer_idx) - win.launch_layer
        raise KeyError(f"bank {bname!r} missing from schedule")


def build_prefetch_schedule(
    bank_groups: Mapping[str, Sequence[int]],
    *,
    stagger_launches: bool = True,
    min_slack_layers: int = 13,
) -> PrefetchSchedule:
    """Construct a deterministic DMA launch schedule maximizing early-layer compute slack.

    Banks are ordered by their earliest consumer layer. The first bank launches at
    layer 0 (14 layers of slack before layer 14); subsequent banks stagger by 1
    layer when ``stagger_launches=True`` and ``first_consume_layer - launch_layer``
    remains at least ``min_slack_layers`` (giving 23 layers before layer 24 and
    32 layers before layer 34).
    """
    ordered = sorted(
        ((str(name), tuple(sorted(int(x) for x in layers))) for name, layers in bank_groups.items() if layers),
        key=lambda item: item[1][0],
    )
    windows: list[BankPrefetchWindow] = []
    launch_map: dict[int, list[str]] = {}
    consume_map: dict[int, str] = {}

    for idx, (bname, layers) in enumerate(ordered):
        first_layer = layers[0]
        if stagger_launches and idx > 0:
            candidate_launch = min(idx, max(0, first_layer - min_slack_layers))
        else:
            candidate_launch = 0
        slack = first_layer - candidate_launch
        if first_layer >= min_slack_layers and slack < min_slack_layers:
            candidate_launch = 0
            slack = first_layer
        windows.append(
            BankPrefetchWindow(
                bank_name=bname,
                launch_layer=candidate_launch,
                first_consume_layer=first_layer,
                consume_layers=layers,
                slack_layers=slack,
            )
        )
        launch_map.setdefault(candidate_launch, []).append(bname)
        for layer_idx in layers:
            consume_map[layer_idx] = bname

    return PrefetchSchedule(
        windows=tuple(windows),
        launch_at_layer={k: tuple(v) for k, v in launch_map.items()},
        consume_at_layer=consume_map,
    )


class _PinnedBankSlot:
    """One slot of a double-buffered pinned-CPU -> GPU DMA staging ring."""

    def __init__(
        self,
        max_batch: int,
        max_seq: int,
        total_dim: int,
        dtype: torch.dtype,
        device: torch.device,
        use_cuda_stream: bool,
    ) -> None:
        self.max_batch = int(max_batch)
        self.max_seq = int(max_seq)
        self.total_dim = int(total_dim)
        self.dtype = dtype
        self.device = device
        self.use_cuda_stream = bool(use_cuda_stream)

        cpu_buf = torch.empty((self.max_batch, self.max_seq, self.total_dim), dtype=dtype, device="cpu")
        if self.use_cuda_stream:
            cpu_buf = cpu_buf.pin_memory()
        self.host_buf = cpu_buf

        if self.device.type == "cuda":
            self.dev_buf = torch.empty(
                (self.max_batch, self.max_seq, self.total_dim), dtype=dtype, device=self.device
            )
            self.ready_event: torch.cuda.Event | None = torch.cuda.Event(enable_timing=False)
        else:
            self.dev_buf = torch.empty(
                (self.max_batch, self.max_seq, self.total_dim), dtype=dtype, device="cpu"
            )
            self.ready_event = None

        self.active_bsz: int = 0
        self.active_seq: int = 0
        self.in_flight: bool = False


class StaticEngramV2Consumer(nn.Module):
    """TorchDynamo-safe GPU consumer for a prefetched packed bank tensor.

    All architectural booleans, split offsets, and contiguous zero-offset weight
    buffers are fixed in ``__init__``. Forward takes pure GPU tensors without
    calling ``inspect.signature``, ``callable()``, or inspecting CUDA stream
    handles, enabling ``torch.compile(..., fullgraph=True)``.
    """

    def __init__(
        self,
        layer: DualTrellisEngramV2Layer,
        bank: HostDualTrellisBank,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        target_dev = device if device is not None else layer.h_scale.device
        self.hidden_size: int = int(layer.hidden_size)
        self.gate_groups: int = int(layer.gate_groups)
        self.group_dim: int = int(layer.group_dim)
        self.inv_sqrt_group_dim: float = 1.0 / math.sqrt(float(self.group_dim))
        self.pos_threshold: float = float(layer.pos_threshold)
        self.inv_pos_ramp: float = 1.0 / float(layer.pos_ramp)
        self.long_context_only: bool = bool(layer.long_context_only)

        # Static slice boundaries fixed at construction time.
        self._d_uni: int = int(bank.d_uni)
        self._d_bi: int = int(bank.d_bi_tot)
        self._d_tri: int = int(bank.d_tri_tot)
        self._d_skip: int = int(bank.d_skip_tot)
        self._off_uni: int = 0
        self._off_bi: int = self._off_uni + self._d_uni
        self._off_tri: int = self._off_bi + self._d_bi
        self._off_skip: int = self._off_tri + self._d_tri
        self._total_dim: int = self._off_skip + self._d_skip

        self._has_uni: bool = self._d_uni > 0 and layer.w_k_uni is not None and layer.w_v_uni is not None
        self._has_bi: bool = self._d_bi > 0 and layer.w_k_bi is not None and layer.w_v_bi is not None
        self._has_tri: bool = self._d_tri > 0 and layer.w_k_tri is not None and layer.w_v_tri is not None
        self._has_skip: bool = self._d_skip > 0 and layer.w_k_skip is not None and layer.w_v_skip is not None
        self._has_causal_conv: bool = bool(
            layer.use_causal_conv and layer.dw_conv is not None and layer.conv_norm_scale is not None
        )

        def _reg_zero_offset(name: str, t: torch.Tensor | None) -> None:
            if t is None:
                self.register_buffer(name, None)
            else:
                mat = materialize_zero_offset_copy(t.to(device=target_dev, dtype=dtype))
                self.register_buffer(name, mat)

        _reg_zero_offset("h_scale", layer.h_scale)
        _reg_zero_offset("k_scales", layer.k_scales)
        _reg_zero_offset("gate_bias", layer.gate_bias)
        _reg_zero_offset("pos_gate_w", layer.pos_gate_w)
        _reg_zero_offset("uni_out_gate", layer.uni_out_gate)

        _reg_zero_offset("w_k_uni", layer.w_k_uni.weight if self._has_uni and layer.w_k_uni is not None else None)
        _reg_zero_offset("w_v_uni", layer.w_v_uni.weight if self._has_uni and layer.w_v_uni is not None else None)
        _reg_zero_offset("w_k_bi", layer.w_k_bi.weight if self._has_bi and layer.w_k_bi is not None else None)
        _reg_zero_offset("w_v_bi", layer.w_v_bi.weight if self._has_bi and layer.w_v_bi is not None else None)
        _reg_zero_offset("w_k_tri", layer.w_k_tri.weight if self._has_tri and layer.w_k_tri is not None else None)
        _reg_zero_offset("w_v_tri", layer.w_v_tri.weight if self._has_tri and layer.w_v_tri is not None else None)
        _reg_zero_offset("w_k_skip", layer.w_k_skip.weight if self._has_skip and layer.w_k_skip is not None else None)
        _reg_zero_offset("w_v_skip", layer.w_v_skip.weight if self._has_skip and layer.w_v_skip is not None else None)

        if self._has_causal_conv and layer.dw_conv is not None and layer.conv_norm_scale is not None:
            _reg_zero_offset("conv_norm_scale", layer.conv_norm_scale)
            _reg_zero_offset("dw_conv_weight", layer.dw_conv.weight)
        else:
            self.register_buffer("conv_norm_scale", None)
            self.register_buffer("dw_conv_weight", None)

    def _apply_order_static(
        self,
        h_norm_g: torch.Tensor,
        e_slice: torch.Tensor,
        wk: torch.Tensor,
        wv: torch.Tensor,
        order_idx: int,
        pos_feat: torch.Tensor | None,
    ) -> torch.Tensor:
        e_f = e_slice.float()
        k = F.linear(e_f, wk.float())
        k_norm = (
            k
            * torch.rsqrt(k.square().mean(dim=-1, keepdim=True) + 1e-6)
            * self.k_scales[order_idx].float()
        )
        bsz, seq_len, hdim = k_norm.shape
        k_g = k_norm.view(bsz, seq_len, self.gate_groups, self.group_dim)
        score = (h_norm_g * k_g).sum(dim=-1) * self.inv_sqrt_group_dim
        logits = score + self.gate_bias[order_idx].float().view(1, 1, self.gate_groups)
        if pos_feat is not None:
            logits = logits + pos_feat.unsqueeze(-1) * self.pos_gate_w[order_idx].float().view(1, 1, 1)
        alpha = torch.sigmoid(logits).unsqueeze(-1)
        v = F.linear(e_f, wv.float()).view(bsz, seq_len, self.gate_groups, self.group_dim)
        out = (alpha * v).reshape(bsz, seq_len, hdim)
        if order_idx == 0:
            out = out * self.uni_out_gate.float().view(1, 1, hdim)
        return out

    def forward(
        self,
        hidden: torch.Tensor,
        packed_bank_gpu: torch.Tensor,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute residual Engram v2 correction ``delta`` in a static Dynamo-clean graph."""
        h_f = hidden.float()
        bsz, seq_len, hdim = h_f.shape
        h_norm = (
            h_f
            * torch.rsqrt(h_f.square().mean(dim=-1, keepdim=True) + 1e-6)
            * self.h_scale.float()
        )
        h_norm_g = h_norm.view(bsz, seq_len, self.gate_groups, self.group_dim)

        pos_feat: torch.Tensor | None = None
        hard_mask: torch.Tensor | None = None
        if position_ids is not None:
            pos = position_ids.float()
            if pos.ndim == 1:
                pos = pos.unsqueeze(0).expand(bsz, seq_len)
            pos_feat = ((pos - self.pos_threshold) * self.inv_pos_ramp).clamp(0.0, 1.0)
            if self.long_context_only:
                hard_mask = (pos > self.pos_threshold).float()

        y = torch.zeros_like(h_f)
        if self._has_uni:
            e_uni = packed_bank_gpu[:, :, self._off_uni : self._off_uni + self._d_uni]
            y = y + self._apply_order_static(h_norm_g, e_uni, self.w_k_uni, self.w_v_uni, 0, pos_feat)
        if self._has_bi:
            e_bi = packed_bank_gpu[:, :, self._off_bi : self._off_bi + self._d_bi]
            y = y + self._apply_order_static(h_norm_g, e_bi, self.w_k_bi, self.w_v_bi, 1, pos_feat)
        if self._has_tri:
            e_tri = packed_bank_gpu[:, :, self._off_tri : self._off_tri + self._d_tri]
            y = y + self._apply_order_static(h_norm_g, e_tri, self.w_k_tri, self.w_v_tri, 2, pos_feat)
        if self._has_skip:
            e_skip = packed_bank_gpu[:, :, self._off_skip : self._off_skip + self._d_skip]
            y = y + self._apply_order_static(h_norm_g, e_skip, self.w_k_skip, self.w_v_skip, 3, pos_feat)

        if hard_mask is not None:
            y = y * hard_mask.unsqueeze(-1)

        if self._has_causal_conv:
            y_norm = (
                y
                * torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + 1e-6)
                * self.conv_norm_scale.float()
            )
            y_pad = F.pad(y_norm.transpose(1, 2), (3, 0))
            conv_out = F.silu(
                F.conv1d(y_pad, self.dw_conv_weight.float(), groups=hdim).transpose(1, 2)
            )
            y = y + conv_out

        return y.to(dtype=hidden.dtype)


class EngramV2PrefetchEngine:
    """Async pinned-host-RAM gather + CUDA-stream DMA engine for Flare serving.

    Orchestrates non-blocking H2D transfers on a dedicated auxiliary CUDA stream
    outside the Dynamo-compiled GPU graph boundary, while delegating GPU-side
    projection and gating to ``StaticEngramV2Consumer`` instances.
    """

    def __init__(
        self,
        sidecar: HostDualTrellisEngramV2,
        *,
        device: str | torch.device = "cpu",
        transfer_dtype: torch.dtype = torch.float32,
        max_batch: int = 8,
        max_seq: int = 8192,
        num_ring_slots: int = 2,
        stagger_launches: bool = True,
        min_slack_layers: int = 13,
    ) -> None:
        self.sidecar = sidecar
        self.device = torch.device(device)
        self.transfer_dtype = transfer_dtype
        self.max_batch = int(max_batch)
        self.max_seq = int(max_seq)
        self.num_ring_slots = max(1, int(num_ring_slots))

        # Precompute all capability flags statically in __init__ for TorchDynamo safety.
        self._use_cuda_stream: bool = self.device.type == "cuda" and torch.cuda.is_available()
        self._dma_stream: torch.cuda.Stream | None = (
            torch.cuda.Stream(device=self.device) if self._use_cuda_stream else None
        )

        self.schedule = build_prefetch_schedule(
            sidecar.bank_groups,
            stagger_launches=stagger_launches,
            min_slack_layers=min_slack_layers,
        )

        self._ring_slots: dict[str, list[_PinnedBankSlot]] = {}
        self._slot_cursor: dict[str, int] = {}
        self._active_slot_idx: dict[str, int] = {}
        for bname, bank in sidecar.banks.items():
            assert isinstance(bank, HostDualTrellisBank)
            self._ring_slots[bname] = [
                _PinnedBankSlot(
                    max_batch=self.max_batch,
                    max_seq=self.max_seq,
                    total_dim=bank.total_dim,
                    dtype=self.transfer_dtype,
                    device=self.device,
                    use_cuda_stream=self._use_cuda_stream,
                )
                for _ in range(self.num_ring_slots)
            ]
            self._slot_cursor[bname] = 0
            self._active_slot_idx[bname] = -1

        self.consumers: dict[int, StaticEngramV2Consumer] = {}
        for layer_idx in sidecar.engram_layers:
            bname = sidecar.bank_map[layer_idx]
            bank_mod = sidecar.banks[bname]
            layer_mod = sidecar.layers[str(layer_idx)]
            assert isinstance(bank_mod, HostDualTrellisBank)
            assert isinstance(layer_mod, DualTrellisEngramV2Layer)
            self.consumers[layer_idx] = StaticEngramV2Consumer(
                layer_mod,
                bank_mod,
                device=self.device,
                dtype=self.transfer_dtype,
            )

    def staging_gpu_bytes(self) -> int:
        if self.device.type != "cuda":
            return 0
        total = 0
        for slots in self._ring_slots.values():
            for slot in slots:
                total += int(slot.dev_buf.numel() * slot.dev_buf.element_size())
        return total

    def staging_host_bytes(self) -> int:
        total = 0
        for slots in self._ring_slots.values():
            for slot in slots:
                total += int(slot.host_buf.numel() * slot.host_buf.element_size())
        return total

    @torch.compiler.disable
    def prefetch_bank(
        self,
        bank_name: str,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
    ) -> None:
        """Gather ``bank_name`` into a pinned host slot and issue async H2D DMA."""
        bsz, seq_len = int(token_ids.shape[0]), int(token_ids.shape[1])
        if bsz > self.max_batch or seq_len > self.max_seq:
            raise ValueError(
                f"batch/seq ({bsz}, {seq_len}) exceeds pre-allocated staging ({self.max_batch}, {self.max_seq})"
            )

        slot_idx = self._slot_cursor[bank_name]
        self._slot_cursor[bank_name] = (slot_idx + 1) % self.num_ring_slots
        slot = self._ring_slots[bank_name][slot_idx]

        bank = self.sidecar.banks[bank_name]
        assert isinstance(bank, HostDualTrellisBank)

        # Ensure prior DMA reading this host staging slot has completed before overwriting.
        if self._use_cuda_stream and slot.in_flight and slot.ready_event is not None:
            slot.ready_event.synchronize()

        bank.gather_host_packed(
            token_ids,
            prev_tokens=prev_tokens,
            out_dtype=self.transfer_dtype,
            out_buffer=slot.host_buf,
        )
        slot.active_bsz = bsz
        slot.active_seq = seq_len

        if self._use_cuda_stream and self._dma_stream is not None and slot.ready_event is not None:
            with torch.cuda.stream(self._dma_stream):
                slot.dev_buf[:bsz, :seq_len].copy_(slot.host_buf[:bsz, :seq_len], non_blocking=True)
                slot.ready_event.record(self._dma_stream)
            slot.in_flight = True
        else:
            slot.dev_buf[:bsz, :seq_len].copy_(slot.host_buf[:bsz, :seq_len])
            slot.in_flight = False

        self._active_slot_idx[bank_name] = slot_idx

    @torch.compiler.disable
    def on_layer_begin(
        self,
        layer_idx: int,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
    ) -> tuple[str, ...]:
        """Launch all banks scheduled for ``layer_idx`` and return their names."""
        banks_to_launch = self.schedule.launch_at_layer.get(int(layer_idx), ())
        for bname in banks_to_launch:
            self.prefetch_bank(bname, token_ids, prev_tokens=prev_tokens)
        return banks_to_launch

    @torch.compiler.disable
    def prefetch_all_banks(
        self,
        token_ids: torch.Tensor,
        *,
        prev_tokens: torch.Tensor | None = None,
    ) -> None:
        """Eagerly queue async DMA for every bank at step start (e.g. before layer 0)."""
        for win in self.schedule.windows:
            self.prefetch_bank(win.bank_name, token_ids, prev_tokens=prev_tokens)

    @torch.compiler.disable
    def wait_and_get_bank_tensor(self, layer_idx: int) -> torch.Tensor:
        """Enqueue stream-to-stream event wait (zero host stall) and return GPU bank view."""
        bname = self.schedule.consume_at_layer[int(layer_idx)]
        slot_idx = self._active_slot_idx[bname]
        if slot_idx < 0:
            raise RuntimeError(f"bank {bname!r} for layer {layer_idx} was not prefetched")
        slot = self._ring_slots[bname][slot_idx]
        if self._use_cuda_stream and slot.in_flight and slot.ready_event is not None:
            current_stream = torch.cuda.current_stream(self.device)
            current_stream.wait_event(slot.ready_event)
        return slot.dev_buf[: slot.active_bsz, : slot.active_seq]

    def apply_layer(
        self,
        layer_idx: int,
        hidden: torch.Tensor,
        *,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Consume the prefetched bank for ``layer_idx`` and return residual ``delta``."""
        packed_gpu = self.wait_and_get_bank_tensor(layer_idx)
        consumer = self.consumers[int(layer_idx)]
        return consumer(hidden, packed_gpu, position_ids)


class SpeculativeEngramPrefetcher:
    """Rolling 2-token history manager for speculative draft/verify Engram v2 prefetch.

    Maintains per-sequence ``prev_tokens`` of shape ``[B, 2]`` so 1-token decode
    and ``(1 + K_draft)``-token speculative verify passes compute bit-identical
    bigram, trigram, and skip-gram hashes to contiguous full-sequence prefill,
    even when speculative drafts are partially accepted.
    """

    def __init__(self, engine: EngramV2PrefetchEngine, batch_size: int) -> None:
        self.engine = engine
        self.batch_size = int(batch_size)
        self.sentinel = int(engine.sidecar.config.vocab_size)
        self._prev_tokens = torch.full(
            (self.batch_size, 2), self.sentinel, dtype=torch.int64, device="cpu"
        )

    @property
    def prev_tokens(self) -> torch.Tensor:
        return self._prev_tokens

    def reset(self) -> None:
        self._prev_tokens.fill_(self.sentinel)

    def prefetch_step(
        self,
        step_tokens: torch.Tensor,
        *,
        layer_idx: int | None = None,
    ) -> None:
        """Launch async prefetch for ``step_tokens`` (prefill chunk or ``1+K`` draft block)."""
        if int(step_tokens.shape[0]) != self.batch_size:
            raise ValueError(
                f"expected batch_size {self.batch_size}, got {int(step_tokens.shape[0])}"
            )
        if layer_idx is None:
            self.engine.prefetch_all_banks(step_tokens, prev_tokens=self._prev_tokens)
        else:
            self.engine.on_layer_begin(layer_idx, step_tokens, prev_tokens=self._prev_tokens)

    def commit_accepted_tokens(
        self,
        candidate_tokens: torch.Tensor,
        accepted_lengths: Sequence[int] | torch.Tensor,
    ) -> None:
        """Advance rolling 2-token history using only the accepted prefix per sequence."""
        cand_cpu = candidate_tokens.detach().to(device="cpu", dtype=torch.int64)
        if int(cand_cpu.shape[0]) != self.batch_size:
            raise ValueError(
                f"expected batch_size {self.batch_size}, got {int(cand_cpu.shape[0])}"
            )
        max_len = int(cand_cpu.shape[1])
        lengths = (
            accepted_lengths.detach().cpu().tolist()
            if isinstance(accepted_lengths, torch.Tensor)
            else list(accepted_lengths)
        )
        if len(lengths) != self.batch_size:
            raise ValueError(
                f"expected {self.batch_size} accepted_lengths, got {len(lengths)}"
            )
        for b, acc in enumerate(lengths):
            acc_i = int(acc)
            if acc_i < 0 or acc_i > max_len:
                raise ValueError(f"accepted length {acc_i} out of range [0, {max_len}]")
            if acc_i == 0:
                continue
            if acc_i == 1:
                self._prev_tokens[b, 0] = self._prev_tokens[b, 1]
                self._prev_tokens[b, 1] = cand_cpu[b, 0]
            else:
                self._prev_tokens[b, 0] = cand_cpu[b, acc_i - 2]
                self._prev_tokens[b, 1] = cand_cpu[b, acc_i - 1]
