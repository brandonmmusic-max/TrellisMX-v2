"""CPU-offloaded rank-sharded FP32 AdamW optimizer and exact FP32 mixed-dtype grad clipping.

Designed for 8x H100 80GB HBM3 continuous QAD on DeepSeek-V4.1-Flash-1214 (6.60B dense params):
- Small FP32 parameters (`numel < offload_min_numel`, e.g. `s0`, `s0_dense`, norms, mHC, sinks,
  Rank-64 sidecar, total `< 0.5 GB`) keep FP32 AdamW state directly on GPU.
- Large 2D BF16 parameters (`numel >= offload_min_numel` or any BF16/FP16 parameter) maintain exact
  FP32 master weights + FP32 `exp_avg` + FP32 `exp_avg_sq` in host CPU RAM, sharded across EP ranks
  (`~1/world_size` CPU RAM per rank, `0 B` GPU optimizer state).
- On `step()`, each rank updates its owned offloaded parameters in exact CPU FP32, writes the updated
  BF16 weights back synchronously, and broadcasts updated BF16 data over NVLink via `dist.broadcast`.
- EP-sharded parameter groups (e.g. `"s0"`) remain strictly local and are never broadcast across ranks.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import torch
import torch.distributed as dist


def is_ep_sharded_param_name(name: str, sharding: str = "ep") -> bool:
    """Return True for expert-parallel sharded parameters disjoint across ranks under `sharding='ep'`."""
    return sharding == "ep" and (".s0_gate" in name or ".s0_up" in name or ".s0_down" in name)


def clip_grad_norm_fp32_distributed_(
    model_or_named_params: torch.nn.Module | Iterable[tuple[str, torch.Tensor]],
    max_norm: float,
    *,
    pg: dist.ProcessGroup | None = None,
    sharding: str = "ep",
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Clip global gradient norm in exact FP32 with identical `total_norm` and `clip_coef` across EP ranks.

    Separates replicated parameters (whose gradients are already identical across ranks after
    `sync_replicated_gradients`) from EP-sharded per-expert parameters (disjoint across ranks under
    `sharding='ep'`), reduces only the sharded norm contribution across `pg`, and applies the
    resulting identical global clip scale to every local parameter gradient.
    """
    if isinstance(model_or_named_params, torch.nn.Module):
        named_params = [
            (n, p) for n, p in model_or_named_params.named_parameters() if p.requires_grad and p.grad is not None
        ]
    else:
        named_params = [(n, p) for n, p in model_or_named_params if p.grad is not None]

    max_norm_f = float(max_norm)
    norm_type_f = float(norm_type)
    if not named_params:
        return torch.tensor(0.0, dtype=torch.float32)

    ref_device = named_params[0][1].grad.device
    dist_ep = (
        sharding == "ep"
        and pg is not None
        and dist.is_initialized()
        and dist.get_world_size(pg) > 1
    )

    rep_grads: list[torch.Tensor] = []
    sharded_grads: list[torch.Tensor] = []
    for name, p in named_params:
        assert p.grad is not None
        if is_ep_sharded_param_name(name, sharding):
            sharded_grads.append(p.grad.detach())
        else:
            rep_grads.append(p.grad.detach())

    if math.isinf(norm_type_f):
        rep_max = (
            torch.max(torch.stack([g.abs().max().to(device=ref_device, dtype=torch.float32) for g in rep_grads]))
            if rep_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        sharded_max = (
            torch.max(torch.stack([g.abs().max().to(device=ref_device, dtype=torch.float32) for g in sharded_grads]))
            if sharded_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        if dist_ep:
            assert pg is not None
            dist.all_reduce(sharded_max, op=dist.ReduceOp.MAX, group=pg)
        total_norm = torch.maximum(rep_max, sharded_max)
    elif norm_type_f == 2.0:
        rep_sq = (
            torch.stack([g.float().square().sum().to(device=ref_device, dtype=torch.float32) for g in rep_grads]).sum()
            if rep_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        sharded_sq = (
            torch.stack(
                [g.float().square().sum().to(device=ref_device, dtype=torch.float32) for g in sharded_grads]
            ).sum()
            if sharded_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        if dist_ep:
            assert pg is not None
            dist.all_reduce(sharded_sq, op=dist.ReduceOp.SUM, group=pg)
        total_norm = torch.sqrt(rep_sq + sharded_sq)
    else:
        rep_pow = (
            torch.stack(
                [
                    torch.linalg.vector_norm(g.float(), ord=norm_type_f).pow(norm_type_f).to(
                        device=ref_device, dtype=torch.float32
                    )
                    for g in rep_grads
                ]
            ).sum()
            if rep_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        sharded_pow = (
            torch.stack(
                [
                    torch.linalg.vector_norm(g.float(), ord=norm_type_f).pow(norm_type_f).to(
                        device=ref_device, dtype=torch.float32
                    )
                    for g in sharded_grads
                ]
            ).sum()
            if sharded_grads
            else torch.zeros((), dtype=torch.float32, device=ref_device)
        )
        if dist_ep:
            assert pg is not None
            dist.all_reduce(sharded_pow, op=dist.ReduceOp.SUM, group=pg)
        total_norm = (rep_pow + sharded_pow).pow(1.0 / norm_type_f)

    if error_if_nonfinite and (torch.isnan(total_norm) or torch.isinf(total_norm)):
        raise RuntimeError(f"Non-finite gradient norm detected: {float(total_norm.item())}")

    clip_coef = max_norm_f / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    if float(clip_coef_clamped.item()) < 1.0:
        scale_val = float(clip_coef_clamped.item())
        for _, p in named_params:
            assert p.grad is not None
            p.grad.detach().mul_(scale_val)
    return total_norm


def clip_grad_norm_fp32_(
    parameters: Iterable[torch.Tensor] | torch.Tensor,
    max_norm: float,
    norm_type: float = 2.0,
    error_if_nonfinite: bool = False,
) -> torch.Tensor:
    """Clip global gradient norm in exact FP32 across mixed BF16/FP16/FP32 parameter gradients."""
    if isinstance(parameters, torch.Tensor):
        params = [parameters]
    else:
        params = [p for p in parameters if p.grad is not None]
    max_norm_f = float(max_norm)
    norm_type_f = float(norm_type)
    if not params:
        return torch.tensor(0.0, dtype=torch.float32)

    ref_device = params[0].grad.device
    if math.isinf(norm_type_f):
        norms = [p.grad.detach().abs().max().to(device=ref_device, dtype=torch.float32) for p in params]
        total_norm = norms[0] if len(norms) == 1 else torch.max(torch.stack(norms))
    else:
        norms = [
            torch.linalg.vector_norm(p.grad.detach().float(), ord=norm_type_f).to(device=ref_device, dtype=torch.float32)
            for p in params
        ]
        total_norm = torch.linalg.vector_norm(torch.stack(norms), ord=norm_type_f)

    if error_if_nonfinite and (torch.isnan(total_norm) or torch.isinf(total_norm)):
        raise RuntimeError(f"Non-finite gradient norm detected: {float(total_norm.item())}")

    clip_coef = max_norm_f / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    if float(clip_coef_clamped.item()) < 1.0:
        scale_val = float(clip_coef_clamped.item())
        for p in params:
            assert p.grad is not None
            p.grad.detach().mul_(scale_val)
    return total_norm


def should_use_cpu_offload_optimizer(
    params: Iterable[torch.nn.Parameter],
    *,
    device: torch.device,
    enabled: bool = True,
    min_trainable_bytes: int = 2 * (1 << 30),
) -> bool:
    """Select `CPUOffloadedFP32AdamW` when running on CUDA with large or low-precision trainable weights."""
    if not enabled or device.type != "cuda":
        return False
    total_bytes = 0
    has_low_prec = False
    for p in params:
        if not p.requires_grad:
            continue
        total_bytes += int(p.numel() * p.element_size())
        if p.dtype in (torch.bfloat16, torch.float16):
            has_low_prec = True
    return has_low_prec or (total_bytes > int(min_trainable_bytes))


class CPUOffloadedFP32AdamW(torch.optim.Optimizer):
    """Drop-in decoupled AdamW with rank-sharded CPU FP32 master/moments for large or BF16 parameters.

    Parameters with `numel < offload_min_numel` and `dtype == torch.float32` keep FP32 `exp_avg` and
    `exp_avg_sq` directly on their compute device (GPU). Larger or BF16/FP16 parameters maintain exact
    FP32 `master_fp32`, `exp_avg`, and `exp_avg_sq` in CPU RAM, sharded across `pg` ranks by balanced
    parameter count so each rank holds ~`1/world_size` of CPU optimizer state and `0 B` GPU optimizer
    state. Replicated gradients must be synchronized across ranks before `step()`.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        *,
        offload_min_numel: int = 1_000_000,
        pg: dist.ProcessGroup | None = None,
        rank: int | None = None,
        world_size: int | None = None,
        local_only_group_names: Sequence[str] = ("s0",),
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
            raise ValueError(f"Invalid beta parameters: {betas}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=float(lr), betas=(float(betas[0]), float(betas[1])), eps=float(eps), weight_decay=float(weight_decay))
        self.offload_min_numel = int(offload_min_numel)
        self.pg = pg
        self.local_only_group_names = frozenset(str(n) for n in local_only_group_names)

        if rank is not None and world_size is not None:
            self.rank = int(rank)
            self.world_size = max(1, int(world_size))
        elif pg is not None and dist.is_initialized():
            self.rank = int(dist.get_rank(pg))
            self.world_size = max(1, int(dist.get_world_size(pg)))
        else:
            self.rank = 0
            self.world_size = 1

        self._param_offloaded: dict[int, bool] = {}
        self._param_owner: dict[int, int] = {}
        self._param_broadcast: dict[int, bool] = {}
        super().__init__(params, defaults)
        self._rebuild_ownership()

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        super().add_param_group(param_group)
        if hasattr(self, "_param_offloaded"):
            self._rebuild_ownership()

    def _is_param_offloaded(self, p: torch.Tensor) -> bool:
        return (int(p.numel()) >= self.offload_min_numel) or (p.dtype in (torch.bfloat16, torch.float16))

    def _rebuild_ownership(self) -> None:
        """Deterministically partition replicated offloaded parameters across ranks by balanced numel."""
        self._param_offloaded.clear()
        self._param_owner.clear()
        self._param_broadcast.clear()
        rank_loads = [0 for _ in range(self.world_size)]
        for group in self.param_groups:
            gname = str(group.get("name", ""))
            is_local_only = bool(group.get("ep_sharded", False)) or (gname in self.local_only_group_names)
            for p in group["params"]:
                pid = id(p)
                offloaded = self._is_param_offloaded(p)
                self._param_offloaded[pid] = offloaded
                if not offloaded:
                    self._param_owner[pid] = self.rank
                    self._param_broadcast[pid] = False
                elif is_local_only or self.world_size <= 1:
                    self._param_owner[pid] = self.rank
                    self._param_broadcast[pid] = False
                else:
                    # Identical greedy least-loaded assignment on every rank (param shapes match identically).
                    owner = min(range(self.world_size), key=lambda r: rank_loads[r])
                    rank_loads[owner] += int(p.numel())
                    self._param_owner[pid] = owner
                    self._param_broadcast[pid] = True

    def is_param_offloaded(self, p: torch.Tensor) -> bool:
        return bool(self._param_offloaded.get(id(p), self._is_param_offloaded(p)))

    def param_owner(self, p: torch.Tensor) -> int:
        return int(self._param_owner.get(id(p), self.rank))

    def memory_stats(self) -> dict[str, int | float]:
        """Return exact GPU vs CPU optimizer state byte footprint for this rank."""
        gpu_bytes = 0
        cpu_bytes = 0
        n_gpu_params = 0
        n_cpu_owned = 0
        n_cpu_remote = 0
        for group in self.param_groups:
            for p in group["params"]:
                pid = id(p)
                offloaded = self._param_offloaded.get(pid, self._is_param_offloaded(p))
                if not offloaded:
                    n_gpu_params += 1
                elif self._param_owner.get(pid, self.rank) == self.rank:
                    n_cpu_owned += 1
                else:
                    n_cpu_remote += 1
                st = self.state.get(p)
                if not st:
                    continue
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        nb = int(v.numel() * v.element_size())
                        if v.device.type == "cuda":
                            gpu_bytes += nb
                        else:
                            cpu_bytes += nb
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "gpu_state_bytes": gpu_bytes,
            "cpu_state_bytes": cpu_bytes,
            "gpu_state_mib": round(gpu_bytes / float(1 << 20), 3),
            "cpu_state_mib": round(cpu_bytes / float(1 << 20), 3),
            "n_gpu_params": n_gpu_params,
            "n_cpu_owned_params": n_cpu_owned,
            "n_cpu_remote_params": n_cpu_remote,
        }

    @torch.no_grad()
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss: float | None = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        dist_ready = self.pg is not None and dist.is_initialized() and self.world_size > 1
        # Stage 1: run GPU small-param updates and all ranks' owned 1/world_size CPU FP32 AdamW
        # shards in parallel (never block inside the param loop waiting on remote ranks' CPU updates).
        to_broadcast: list[tuple[torch.Tensor, int]] = []

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = float(group["betas"][0]), float(group["betas"][1])
            eps = float(group["eps"])
            wd = float(group["weight_decay"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError("CPUOffloadedFP32AdamW does not support sparse gradients")

                pid = id(p)
                offloaded = self._param_offloaded.get(pid, self._is_param_offloaded(p))
                if not offloaded:
                    # Small FP32 parameter: fast in-place AdamW directly on p.device (GPU)
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)

                    state["step"] += 1
                    step_i = int(state["step"])
                    exp_avg: torch.Tensor = state["exp_avg"]
                    exp_avg_sq: torch.Tensor = state["exp_avg_sq"]
                    g = p.grad.detach()
                    if g.dtype != torch.float32:
                        g = g.float()

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1 ** step_i)
                    bc2 = 1.0 - (beta2 ** step_i)
                    step_size = lr / bc1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)
                    continue

                # Large or BF16/FP16 parameter: rank-sharded CPU FP32 master + AdamW state
                owner = self._param_owner.get(pid, self.rank)
                do_bcast = dist_ready and self._param_broadcast.get(pid, False)

                if owner == self.rank:
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["master_fp32"] = p.detach().to(device="cpu", dtype=torch.float32, non_blocking=False).clone()
                        state["exp_avg"] = torch.zeros_like(state["master_fp32"])
                        state["exp_avg_sq"] = torch.zeros_like(state["master_fp32"])

                    state["step"] += 1
                    step_i = int(state["step"])
                    master: torch.Tensor = state["master_fp32"]
                    exp_avg_c: torch.Tensor = state["exp_avg"]
                    exp_avg_sq_c: torch.Tensor = state["exp_avg_sq"]

                    g_cpu = p.grad.detach().to(device="cpu", dtype=torch.float32, non_blocking=False)

                    if wd != 0.0:
                        master.mul_(1.0 - lr * wd)
                    exp_avg_c.mul_(beta1).add_(g_cpu, alpha=1.0 - beta1)
                    exp_avg_sq_c.mul_(beta2).addcmul_(g_cpu, g_cpu, value=1.0 - beta2)

                    bc1 = 1.0 - (beta1 ** step_i)
                    bc2 = 1.0 - (beta2 ** step_i)
                    step_size = lr / bc1
                    denom = (exp_avg_sq_c.sqrt() / math.sqrt(bc2)).add_(eps)
                    master.addcdiv_(exp_avg_c, denom, value=-step_size)

                    p.data.copy_(master.to(device=p.device, dtype=p.dtype, non_blocking=False))
                    del g_cpu

                if do_bcast:
                    to_broadcast.append((p.data, owner))

        # Stage 2: broadcast all updated replicated BF16 weights over NVLink once parallel CPU steps finish
        if to_broadcast:
            assert self.pg is not None
            for p_data, owner in to_broadcast:
                src_global = dist.get_global_rank(self.pg, owner)
                dist.broadcast(p_data, src=src_global, group=self.pg)

        return loss

    @torch.no_grad()
    def state_dict(self) -> dict[str, Any]:
        """Serialize optimizer hyperparameters and per-parameter state (keeping CPU tensors on CPU)."""
        param_to_idx: dict[int, int] = {}
        packed_groups: list[dict[str, Any]] = []
        idx = 0
        for group in self.param_groups:
            g_copy = {k: v for k, v in group.items() if k != "params"}
            p_ids: list[int] = []
            for p in group["params"]:
                pid = id(p)
                if pid not in param_to_idx:
                    param_to_idx[pid] = idx
                    idx += 1
                p_ids.append(param_to_idx[pid])
            g_copy["params"] = p_ids
            packed_groups.append(g_copy)

        packed_state: dict[int, dict[str, Any]] = {}
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                p_idx = param_to_idx[id(p)]
                entry: dict[str, Any] = {}
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        entry[k] = v.detach().to(device="cpu", dtype=torch.float32, non_blocking=False).clone()
                    else:
                        entry[k] = v
                packed_state[p_idx] = entry

        return {
            "state": packed_state,
            "param_groups": packed_groups,
            "offload_meta": {
                "rank": self.rank,
                "world_size": self.world_size,
                "offload_min_numel": self.offload_min_numel,
            },
        }

    @torch.no_grad()
    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        """Restore state strictly keeping offloaded FP32 masters/moments on CPU and small states on GPU."""
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups):
            raise ValueError(
                f"Loaded state_dict has {len(saved_groups)} param_groups, expected {len(self.param_groups)}"
            )

        idx_to_param: dict[int, torch.nn.Parameter] = {}
        for cur_g, saved_g in zip(self.param_groups, saved_groups):
            if len(cur_g["params"]) != len(saved_g["params"]):
                raise ValueError("Loaded param_group size mismatch in CPUOffloadedFP32AdamW.load_state_dict")
            for k, v in saved_g.items():
                if k != "params":
                    cur_g[k] = v
            for p, p_idx in zip(cur_g["params"], saved_g["params"]):
                idx_to_param[int(p_idx)] = p

        self._rebuild_ownership()
        self.state.clear()
        saved_state = state_dict.get("state", {})
        for raw_idx, entry in saved_state.items():
            p_idx = int(raw_idx)
            if p_idx not in idx_to_param:
                continue
            p = idx_to_param[p_idx]
            pid = id(p)
            offloaded = self._param_offloaded.get(pid, self._is_param_offloaded(p))
            if offloaded:
                if self._param_owner.get(pid, self.rank) != self.rank:
                    continue
                restored: dict[str, Any] = {}
                for k, v in entry.items():
                    if isinstance(v, torch.Tensor):
                        restored[k] = v.detach().to(device="cpu", dtype=torch.float32, non_blocking=False).clone()
                    else:
                        restored[k] = int(v) if k == "step" else v
                if "master_fp32" in restored:
                    p.data.copy_(restored["master_fp32"].to(device=p.device, dtype=p.dtype, non_blocking=False))
                self.state[p] = restored
            else:
                restored_gpu: dict[str, Any] = {}
                for k, v in entry.items():
                    if isinstance(v, torch.Tensor):
                        restored_gpu[k] = v.detach().to(device=p.device, dtype=torch.float32, non_blocking=False).clone()
                    else:
                        restored_gpu[k] = int(v) if k == "step" else v
                self.state[p] = restored_gpu
