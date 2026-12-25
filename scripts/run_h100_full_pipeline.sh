#!/usr/bin/env bash
# End-to-end resumable tmux runner for TrellisMX v2 (procedural NPK 2.0) on 8x NVIDIA H100.
#
# Executes all eight stages under ${TRELLISMX_ROOT:-./work} with atomic per-stage checkpoints,
# structured logs, pre-flight environment/download validation, and deterministic resumption:
#   Step 1: Data split + 55/45 Equal-11 build + zero-leakage verification + .pt adapter sync
#   Step 2: 2-layer PTQ smoke test (layers 0..1, direct mode lock, half2 Viterbi determinism)
#   Step 3: Full 40-layer 8x H100 TrellisMX v2 PTQ (2.445 bpw, direct) + Step-0 zero-floor KLD eval
#   Step 4: Wave-1 8K-16K continuous QAD + Step-20 canary
#   Step 5: 64-step & 192-step discrete QAD A/B gate (>= 3% extra KLD drop on 2K and OOD)
#   Step 6: Wave-2 Student-OPD + 32K indexer recall (> 0.95) & router drift (< 3 pp) canary
#   Step 7: Post-QAD HSM+HSGD LocalSpark v4 / MTP-7 draft alignment (P_DRAFT, T=1.0)
#   Step 8: Final zero-floor Equal-11 / OOD-15 / 2K / 8K / 32K evaluation

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DEFAULT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ---------------------------------------------------------------------------
# Environment & Canonical Paths
# ---------------------------------------------------------------------------
export PATH="${HOME}/.local/bin:/usr/local/cuda/bin:${PATH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0a}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# Prevent PyTorch 2.7 pt_nccl_watchdg::pncclCommGetAsyncError() vs ncclGroupEndInternal()
# double-pthread_join deadlock on comm->groupJob under libnccl 2.26.2 non-blocking mode.
export NCCL_COMM_BLOCKING="${NCCL_COMM_BLOCKING:-1}"
export NCCL_RUNTIME_CONNECT="${NCCL_RUNTIME_CONNECT:-0}"
export TORCH_NCCL_USE_COMM_NONBLOCKING="${TORCH_NCCL_USE_COMM_NONBLOCKING:-0}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

ROOT_DIR="${TRELLISMX_ROOT:-${REPO_DEFAULT}/work}"
if [[ -n "${TRELLISMX_CODE_DIR:-}" ]]; then
    CODE_DIR="${TRELLISMX_CODE_DIR}"
elif [[ -d "${ROOT_DIR}/code" ]]; then
    CODE_DIR="${ROOT_DIR}/code"
else
    CODE_DIR="${REPO_DEFAULT}"
fi

MODEL_DIR="${TRELLISMX_MODEL_DIR:-${ROOT_DIR}/models/DeepSeek-V4.1-Flash-1214}"
ROLLOUTS_DIR="${TRELLISMX_ROLLOUTS_DIR:-${ROOT_DIR}/datasets/dsv41_opd_t1_rollouts/data}"
SPLITS_DIR="${TRELLISMX_SPLITS_DIR:-${ROOT_DIR}/datasets/disjoint_splits_v2}"
EVAL_DATA_DIR="${TRELLISMX_EVAL_DATA_DIR:-${ROOT_DIR}/datasets/sealed_eval_v2}"
CKPT_DIR="${TRELLISMX_CKPT_DIR:-${ROOT_DIR}/checkpoints}"
EVAL_OUT_DIR="${TRELLISMX_EVAL_OUT_DIR:-${ROOT_DIR}/evals}"
LOG_DIR="${TRELLISMX_LOG_DIR:-${ROOT_DIR}/logs}"
STATE_DIR="${LOG_DIR}/pipeline_state"
TEACHER_CACHE_DIR="${TRELLISMX_TEACHER_CACHE_DIR:-${ROOT_DIR}/cache/teacher_targets}"

LOCK_FILE="${TRELLISMX_LOCK_FILE:-${CODE_DIR}/spec/npk2_lock.json}"
BIT_MODE="${TRELLISMX_BIT_MODE:-direct}"
PYTHON_BIN="${TRELLISMX_PYTHON:-python3}"

TMUX_SESSION="${TRELLISMX_TMUX_SESSION:-trellismx_v2_pipeline}"
NPROC="${TRELLISMX_NPROC:-8}"
TARGET_BPW="${TRELLISMX_TARGET_BPW:-2.445}"
SEED="${TRELLISMX_SEED:-20261223}"
RAW_LOCAL_DIR="${TRELLISMX_RAW_LOCAL_DIR:-}"
NO_STREAMING="${TRELLISMX_NO_STREAMING:-0}"
EXCLUDE_SHARE_ALIKE="${TRELLISMX_EXCLUDE_SHARE_ALIKE:-1}"

export PYTHONPATH="${CODE_DIR}:${PYTHONPATH:-}"

FROM_STEP=1
TO_STEP=8
FORCE_STEPS=""
RUN_IN_TMUX=0
DRY_RUN=0
STATUS_ONLY=0
PREFLIGHT_ONLY=0
ENV_FILE=""

STAGE_NAMES=(
    ""
    "step1_data_splits_equal11"
    "step2_ptq_2layer_smoke"
    "step3_ptq_40layer_step0_eval"
    "step4_wave1_qad_step20_canary"
    "step5_discrete_qad_64_192_ab"
    "step6_wave2_opd_32k_canary"
    "step7_postqad_hsm_hsgd_draft"
    "step8_final_zero_floor_eval"
)

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Resumable 8-step TrellisMX v2 (procedural NPK 2.0) pipeline runner for Lambda 8x H100.

Options:
  --tmux               Launch (or re-verify) execution inside detached tmux session '${TMUX_SESSION}'
  --session NAME       Override tmux session name (default: ${TMUX_SESSION})
  --from-step N        Start at step N (1..8, default: 1)
  --to-step N          Stop after step N (1..8, default: 8)
  --only-step N        Execute only step N
  --force-step N       Re-run step N even if its .done marker exists (repeatable)
  --env-file PATH      Source custom STEP{1..8}_CMD or path overrides before running
  --status             Print per-step completion state and exit
  --preflight          Validate host GPUs, downloads, Python stack, lock file, and stage entrypoints, then exit
  --dry-run            Validate lock file and stage entrypoints, print resolved commands without executing
  -h, --help           Show this help message

Stage Command Overrides:
  Set STEP1_CMD .. STEP8_CMD in the environment or via --env-file to override the
  default stage driver command.
EOF
}

ORIG_ARGS=("$@")

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tmux)        RUN_IN_TMUX=1; shift ;;
        --session)     TMUX_SESSION="$2"; shift 2 ;;
        --from-step)   FROM_STEP="$2"; shift 2 ;;
        --to-step)     TO_STEP="$2"; shift 2 ;;
        --only-step)   FROM_STEP="$2"; TO_STEP="$2"; shift 2 ;;
        --force-step)  FORCE_STEPS="${FORCE_STEPS} $2 "; shift 2 ;;
        --env-file)    ENV_FILE="$2"; shift 2 ;;
        --status)      STATUS_ONLY=1; shift ;;
        --preflight)   PREFLIGHT_ONLY=1; shift ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -n "${ENV_FILE}" ]]; then
    if [[ ! -f "${ENV_FILE}" ]]; then
        echo "ERROR: --env-file not found: ${ENV_FILE}" >&2
        exit 1
    fi
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
fi

if [[ "${DRY_RUN}" -eq 0 && "${STATUS_ONLY}" -eq 0 ]]; then
    mkdir -p "${LOG_DIR}" "${STATE_DIR}" "${CKPT_DIR}" "${EVAL_OUT_DIR}" "${SPLITS_DIR}" "${EVAL_DATA_DIR}"
fi

# ---------------------------------------------------------------------------
# Tmux Self-Launch Helper
# ---------------------------------------------------------------------------
if [[ "${RUN_IN_TMUX}" -eq 1 && -z "${TMUX:-}" ]]; then
    if tmux has-session -t "${TMUX_SESSION}" 2>/dev/null; then
        echo "[pipeline] tmux session '${TMUX_SESSION}' is already running."
        echo "[pipeline] Attach with: tmux attach -t ${TMUX_SESSION}"
        exit 0
    fi
    INNER_CMD="$(printf '%q' "$(readlink -f "$0")")"
    for arg in "${ORIG_ARGS[@]}"; do
        if [[ "${arg}" != "--tmux" ]]; then
            INNER_CMD+=" $(printf '%q' "${arg}")"
        fi
    done
    MASTER_LOG="${LOG_DIR}/pipeline_master.log"
    tmux new-session -d -s "${TMUX_SESSION}" \
        "bash -lc '${INNER_CMD} 2>&1 | tee -a $(printf '%q' "${MASTER_LOG}")'"
    echo "[pipeline] Launched tmux session '${TMUX_SESSION}'."
    echo "[pipeline] Master log: ${MASTER_LOG}"
    echo "[pipeline] Monitor:    tail -f ${MASTER_LOG}"
    exit 0
fi

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
ts() { date -u +"%Y-%m-%dT%H:%M:%SZ"; }

log() { echo "[$(ts)] [pipeline] $*"; }

is_forced() {
    local step="$1"
    [[ "${FORCE_STEPS}" == *" ${step} "* ]]
}

stage_status() {
    local name="$1"
    if [[ -f "${STATE_DIR}/${name}.done" ]]; then
        echo "DONE"
    elif [[ -f "${STATE_DIR}/${name}.running" ]]; then
        echo "RUNNING"
    elif [[ -f "${STATE_DIR}/${name}.failed" ]]; then
        echo "FAILED"
    else
        echo "PENDING"
    fi
}

print_status() {
    echo "=== TrellisMX v2 H100 Pipeline State (${STATE_DIR}) ==="
    for i in $(seq 1 8); do
        local name="${STAGE_NAMES[$i]}"
        local st
        st="$(stage_status "${name}")"
        printf "  Step %d (%-30s): %s\n" "${i}" "${name}" "${st}"
    done
}

# Resolve first existing Python entrypoint from candidate relative paths under CODE_DIR.
resolve_script() {
    for rel in "$@"; do
        if [[ -f "${CODE_DIR}/${rel}" ]]; then
            echo "${CODE_DIR}/${rel}"
            return 0
        fi
    done
    return 1
}

preflight_check() {
    log "Running pre-flight environment and asset verification (DRY_RUN=${DRY_RUN})..."
    local errors=0

    # 0. Verify signed NPK2 codec lock file exists
    if [[ ! -f "${LOCK_FILE}" ]]; then
        echo "FAIL: Missing signed codec lock file at ${LOCK_FILE}" >&2
        errors=$((errors + 1))
    else
        log "Codec lock: verified present at ${LOCK_FILE} (bit_mode=${BIT_MODE})"
    fi

    if [[ "${DRY_RUN}" -eq 0 ]]; then
        # 1. Verify 8 GPUs
        local gpu_cnt
        gpu_cnt="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
        if [[ "${gpu_cnt}" -lt "${NPROC}" ]]; then
            echo "FAIL: Expected ${NPROC} GPUs, detected ${gpu_cnt}" >&2
            errors=$((errors + 1))
        else
            log "GPUs: ${gpu_cnt} visible (required: ${NPROC})"
        fi

        # 2. Verify model & rollout downloads completed cleanly
        if [[ ! -f "${LOG_DIR}/download_done.flag" ]]; then
            echo "FAIL: Missing ${LOG_DIR}/download_done.flag (downloads incomplete)" >&2
            errors=$((errors + 1))
        fi
        local model_shards
        model_shards="$(find "${MODEL_DIR}" -maxdepth 1 -name 'model-*-of-*.safetensors' 2>/dev/null | wc -l || echo 0)"
        if [[ "${model_shards}" -ne 48 || ! -f "${MODEL_DIR}/model.safetensors.index.json" || ! -f "${MODEL_DIR}/tokenizer.json" ]]; then
            echo "FAIL: Model directory incomplete (${model_shards}/48 shards, index/tokenizer check)" >&2
            errors=$((errors + 1))
        else
            log "Model: 48/48 safetensors shards + index + tokenizer verified at ${MODEL_DIR}"
        fi
        local ds_shards
        ds_shards="$(find "${ROLLOUTS_DIR}" -maxdepth 1 -name '*.parquet' 2>/dev/null | wc -l || echo 0)"
        if [[ "${ds_shards}" -ne 17 ]]; then
            echo "FAIL: Rollouts parquet count ${ds_shards}/17 at ${ROLLOUTS_DIR}" >&2
            errors=$((errors + 1))
        else
            log "Rollouts: 17/17 parquet shards verified at ${ROLLOUTS_DIR}"
        fi

        # 3. Verify Python + toolchain + ninja + nvcc
        if ! command -v nvcc >/dev/null 2>&1 || ! command -v ninja >/dev/null 2>&1; then
            echo "FAIL: nvcc or ninja missing on PATH (${PATH})" >&2
            errors=$((errors + 1))
        fi
        if ! "${PYTHON_BIN}" -c "import torch, numpy, scipy, pyarrow, datasets, safetensors, transformers, tokenizers, zstandard, einops; assert torch.cuda.device_count() >= ${NPROC}" 2>/dev/null; then
            echo "FAIL: Python dependency/CUDA import check failed" >&2
            errors=$((errors + 1))
        else
            log "Python/CUDA stack: verified (torch, numpy, scipy, pyarrow, datasets, safetensors, transformers, tokenizers, zstandard, einops)"
        fi
    else
        log "[DRY-RUN] Skipping live GPU/download host checks; enforcing lock file and stage entrypoint wiring."
    fi

    # 4. Report and enforce resolved entrypoints for Steps 1..8
    log "Stage entrypoint resolution under ${CODE_DIR}:"
    for i in $(seq 1 8); do
        local cmd_var="STEP${i}_CMD"
        if [[ -n "${!cmd_var:-}" ]]; then
            log "  Step ${i}: OVERRIDE (${!cmd_var})"
            continue
        fi
        local ep=""
        case "${i}" in
            1) ep="$(resolve_script data/build_disjoint_splits.py || true)" ;;
            2) ep="$(resolve_script encoder/run_8xh100_ptq.py || true)" ;;
            3) ep="$(resolve_script encoder/run_8xh100_ptq.py || true)" ;;
            4) ep="$(resolve_script qad/run_wave1_qad.py || true)" ;;
            5) ep="$(resolve_script qad/run_discrete_qad.py || true)" ;;
            6) ep="$(resolve_script qad/run_wave2_opd.py || true)" ;;
            7) ep="$(resolve_script qad/run_draft_align.py || true)" ;;
            8) ep="$(resolve_script encoder/eval_kld_zerofloor.py || true)" ;;
        esac
        if [[ -n "${ep}" ]]; then
            log "  Step ${i}: ${ep}"
        else
            echo "FAIL: Step ${i} entrypoint missing under ${CODE_DIR}" >&2
            errors=$((errors + 1))
        fi
    done

    if [[ "${errors}" -gt 0 ]]; then
        echo "ERROR: Pre-flight failed with ${errors} error(s)." >&2
        return 1
    fi
    log "Pre-flight checks passed."
}

run_stage() {
    local step_num="$1"
    local stage_fn="$2"
    local name="${STAGE_NAMES[$step_num]}"
    local done_file="${STATE_DIR}/${name}.done"
    local run_file="${STATE_DIR}/${name}.running"
    local fail_file="${STATE_DIR}/${name}.failed"
    local stage_log="${LOG_DIR}/${name}.log"

    if [[ -f "${done_file}" ]] && ! is_forced "${step_num}"; then
        log "Skipping Step ${step_num} (${name}): already DONE (${done_file})"
        return 0
    fi

    if [[ "${DRY_RUN}" -eq 1 ]]; then
        log "[DRY-RUN] Would execute Step ${step_num} (${name}) -> ${stage_log}"
        "${stage_fn}"
        return 0
    fi

    rm -f "${fail_file}" "${done_file}"
    printf "started_utc=%s\npid=%d\n" "$(ts)" "$$" > "${run_file}"
    log "========== START Step ${step_num}: ${name} =========="
    local t0
    t0="$(date +%s)"

    set +e
    ( set -euo pipefail; "${stage_fn}" ) 2>&1 | tee -a "${stage_log}"
    local rc="${PIPESTATUS[0]}"
    set -e

    local dt=$(( $(date +%s) - t0 ))
    rm -f "${run_file}"
    if [[ "${rc}" -ne 0 ]]; then
        printf "failed_utc=%s\nrc=%d\nelapsed_s=%d\n" "$(ts)" "${rc}" "${dt}" > "${fail_file}"
        log "========== FAILED Step ${step_num}: ${name} (rc=${rc}, ${dt}s) =========="
        return "${rc}"
    fi

    printf "completed_utc=%s\nelapsed_s=%d\n" "$(ts)" "${dt}" > "${done_file}"
    log "========== DONE Step ${step_num}: ${name} (${dt}s) =========="
}

exec_cmd() {
    if [[ "${DRY_RUN}" -eq 1 ]]; then
        echo "[DRY-RUN CMD] $*"
        return 0
    fi
    log "CMD: $*"
    eval "$@"
}

# ---------------------------------------------------------------------------
# Step 1 (.safetensors + manifest) -> Steps 2/3/8 (.pt) Format Adapters
# ---------------------------------------------------------------------------
# Step 1 writes sealed `.safetensors` tensors (`packs/P_CAL.safetensors`,
# `equal11/equal11_{2k,8k}_all.safetensors`, `ood15/ood15_all.safetensors`,
# `longctx_32k/longctx_32k_needles.safetensors`) with JSON manifests, while
# `encoder/run_8xh100_ptq.py` and `encoder/eval_kld_zerofloor.py` read `.pt`.
# The idempotent helpers below materialize `.pt` views directly from the sealed
# `.safetensors` files without modifying any Step 1 or encoder source file.

ensure_pcal_pt() {
    exec_cmd "${PYTHON_BIN} - << 'PYEOF'
import json, os, pathlib, torch
from safetensors.torch import load_file

splits_dir = pathlib.Path('${SPLITS_DIR}')
st_cands = [splits_dir / 'packs' / 'P_CAL.safetensors', splits_dir / 'P_CAL.safetensors']
st_path = next((p for p in st_cands if p.is_file()), None)
if st_path is None:
    raise SystemExit(f'Missing P_CAL.safetensors under {splits_dir}')
pt_path = st_path.with_suffix('.pt')
if pt_path.is_file() and pt_path.stat().st_mtime >= st_path.stat().st_mtime:
    print(f'[adapter] P_CAL.pt up to date: {pt_path}')
    raise SystemExit(0)

ids = load_file(str(st_path))['input_ids'].to(torch.long).contiguous()
n_win = int(ids.shape[0])
domains = ['general'] * n_win
man_path = splits_dir / 'splits_manifest.json'
if man_path.is_file():
    man = json.loads(man_path.read_text(encoding='utf-8'))
    shares = man.get('splits', {}).get('P_CAL', {}).get('domain_shares', {})
    if shares:
        assigned = []
        for dom, sh in sorted(shares.items()):
            cnt = int(round(float(sh) * n_win))
            assigned.extend([str(dom)] * cnt)
        if len(assigned) < n_win:
            assigned.extend(['general'] * (n_win - len(assigned)))
        domains = assigned[:n_win]

tmp = pt_path.with_suffix('.pt.tmp')
torch.save({'input_ids': ids, 'domains': domains, 'source_safetensors': str(st_path)}, tmp)
os.replace(tmp, pt_path)
print(f'[adapter] Materialized {pt_path} from {st_path} shape={tuple(ids.shape)}')
PYEOF"
}

ensure_eval_windows_pt() {
    exec_cmd "${PYTHON_BIN} - << 'PYEOF'
import json, os, pathlib, torch
from safetensors.torch import load_file

eval_dir = pathlib.Path('${EVAL_DATA_DIR}')

def _write_windows_pt(st_path: pathlib.Path, out_pt: pathlib.Path, domains: list[str], extra_meta: list[dict] | None = None) -> None:
    if not st_path.is_file():
        return
    if out_pt.is_file() and out_pt.stat().st_mtime >= st_path.stat().st_mtime:
        print(f'[adapter] Up to date: {out_pt}')
        return
    ids = load_file(str(st_path))['input_ids'].to(torch.long).contiguous()
    records = []
    for i in range(int(ids.shape[0])):
        rec = {
            'input_ids': ids[i].clone(),
            'domain': str(domains[i]) if i < len(domains) else 'general',
            'cal_13gram_fraction': 0.0,
        }
        if extra_meta and i < len(extra_meta):
            rec['needle_meta'] = extra_meta[i]
        records.append(rec)
    tmp = out_pt.with_suffix('.pt.tmp')
    torch.save(records, tmp)
    os.replace(tmp, out_pt)
    print(f'[adapter] Materialized {out_pt} ({len(records)} windows) from {st_path}')

e11_man = eval_dir / 'equal11' / 'equal11_manifest.json'
if e11_man.is_file():
    e11 = json.loads(e11_man.read_text(encoding='utf-8')).get('suites', {})
    for key, out_name in (('equal11_2k', 'equal11_2k_windows.pt'), ('equal11_8k', 'equal11_8k_windows.pt')):
        if key in e11:
            st = pathlib.Path(e11[key].get('combined_path', eval_dir / 'equal11' / f'{key}_all.safetensors'))
            if not st.is_file():
                st = eval_dir / 'equal11' / f'{key}_all.safetensors'
            _write_windows_pt(st, eval_dir / out_name, list(e11[key].get('window_domains', [])))

ood_man = eval_dir / 'ood15' / 'ood15_manifest.json'
if ood_man.is_file():
    ood = json.loads(ood_man.read_text(encoding='utf-8'))
    st = pathlib.Path(ood.get('combined_path', eval_dir / 'ood15' / 'ood15_all.safetensors'))
    if not st.is_file():
        st = eval_dir / 'ood15' / 'ood15_all.safetensors'
    _write_windows_pt(st, eval_dir / 'ood15_2k_windows.pt', list(ood.get('window_domains', [])))

lc_man = eval_dir / 'longctx_32k' / 'longctx_32k_manifest.json'
if lc_man.is_file():
    lc = json.loads(lc_man.read_text(encoding='utf-8'))
    st = pathlib.Path(lc.get('path', eval_dir / 'longctx_32k' / 'longctx_32k_needles.safetensors'))
    if not st.is_file():
        st = eval_dir / 'longctx_32k' / 'longctx_32k_needles.safetensors'
    wins_meta = list(lc.get('windows', []))
    _write_windows_pt(st, eval_dir / 'longctx_32k_windows.pt', ['longctx'] * len(wins_meta), extra_meta=wins_meta)
PYEOF"
}

resolve_pcal_path() {
    for cand in \
        "${SPLITS_DIR}/packs/P_CAL.pt" \
        "${SPLITS_DIR}/P_CAL.pt" \
        "${SPLITS_DIR}/p_cal.pt" \
        "${SPLITS_DIR}/p_cal_tokens.pt"; do
        if [[ -f "${cand}" ]]; then
            echo "${cand}"
            return 0
        fi
    done
    echo "${SPLITS_DIR}/packs/P_CAL.pt"
}

run_eval_suite_zerofloor() {
    local student_dir="$1"
    local tag="$2"
    shift 2
    local eval_driver
    eval_driver="$(resolve_script encoder/eval_kld_zerofloor.py || true)"
    if [[ -z "${eval_driver}" ]]; then
        echo "ERROR: No zero-floor KLD evaluator found under ${CODE_DIR}." >&2
        return 1
    fi
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        ensure_eval_windows_pt
    fi
    for spec in "$@"; do
        IFS=':' read -r suite_name suite_type win_file dsa_topk <<< "${spec}"
        local win_path="${EVAL_DATA_DIR}/${win_file}"
        local out_json="${EVAL_OUT_DIR}/${tag}_${suite_name}.json"
        exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
            $(printf '%q' "${eval_driver}") \
            --model-dir $(printf '%q' "${MODEL_DIR}") \
            --v3-dir $(printf '%q' "${student_dir}") \
            --windows-pt $(printf '%q' "${win_path}") \
            --suite-name $(printf '%q' "${suite_name}") \
            --suite-type $(printf '%q' "${suite_type}") \
            --tp-size 2 \
            --dsa-topk ${dsa_topk} \
            --out-json $(printf '%q' "${out_json}")"
    done
}

# ---------------------------------------------------------------------------
# Stage Definitions (Steps 1..8)
# ---------------------------------------------------------------------------

stage_1_data_splits_equal11() {
    if [[ -n "${STEP1_CMD:-}" ]]; then
        exec_cmd "${STEP1_CMD}"
        return 0
    fi

    local eval_builder="${CODE_DIR}/data/build_equal11_eval.py"
    local split_builder="${CODE_DIR}/data/build_disjoint_splits.py"
    [[ -f "${eval_builder}" ]] || { echo "ERROR: Missing ${eval_builder}" >&2; return 1; }
    [[ -f "${split_builder}" ]] || { echo "ERROR: Missing ${split_builder}" >&2; return 1; }

    local extra_flags=""
    if [[ "${NO_STREAMING}" -eq 1 ]]; then
        extra_flags+=" --no-streaming"
    fi
    local split_extra="${extra_flags}"
    if [[ -n "${RAW_LOCAL_DIR}" ]]; then
        split_extra+=" --raw-local-dir $(printf '%q' "${RAW_LOCAL_DIR}")"
    fi
    if [[ "${EXCLUDE_SHARE_ALIKE}" -eq 1 ]]; then
        split_extra+=" --exclude-share-alike"
    fi

    # 1a. Build sealed Equal-11 (2K/8K), OOD-15, and 32K long-context evaluation packs first.
    exec_cmd "OMP_NUM_THREADS=16 ${PYTHON_BIN} -u $(printf '%q' "${eval_builder}") \
        --out-dir $(printf '%q' "${EVAL_DATA_DIR}") \
        --tokenizer-dir $(printf '%q' "${MODEL_DIR}") \
        --seed ${SEED}${extra_flags}"

    # 1b. Union-Find dedup + 13-gram screen vs sealed eval + disjoint P_VAL/P_CAL/P_DRAFT/P_QAD + 55/45 Equal-11 blend.
    exec_cmd "OMP_NUM_THREADS=16 ${PYTHON_BIN} -u $(printf '%q' "${split_builder}") \
        --rollouts-dir $(printf '%q' "${ROLLOUTS_DIR}") \
        --out-dir $(printf '%q' "${SPLITS_DIR}") \
        --eval-screen-path $(printf '%q' "${EVAL_DATA_DIR}") \
        --tokenizer-dir $(printf '%q' "${MODEL_DIR}") \
        --seed ${SEED}${split_extra}"

    # 1c. Zero-leakage verification across splits and sealed eval packs.
    local leak_verifier
    leak_verifier="$(resolve_script data/verify_zero_leakage.py || true)"
    if [[ -n "${leak_verifier}" ]]; then
        exec_cmd "${PYTHON_BIN} -u $(printf '%q' "${leak_verifier}") \
            --splits-dir $(printf '%q' "${SPLITS_DIR}") \
            --eval-dir $(printf '%q' "${EVAL_DATA_DIR}")"
    else
        echo "ERROR: Missing data/verify_zero_leakage.py under ${CODE_DIR}" >&2
        return 1
    fi

    # 1d. Materialize .pt adapter views from sealed .safetensors packs for PTQ & zero-floor eval.
    ensure_pcal_pt
    ensure_eval_windows_pt
}

stage_2_ptq_2layer_smoke() {
    if [[ -n "${STEP2_CMD:-}" ]]; then
        exec_cmd "${STEP2_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script encoder/run_8xh100_ptq.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 2 PTQ smoke driver found under ${CODE_DIR}/encoder/." >&2
        return 1
    fi
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        ensure_pcal_pt
    fi
    local out_smoke="${CKPT_DIR}/ptq_2layer_smoke"
    local pcal_path
    pcal_path="$(resolve_pcal_path)"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_smoke}"
    fi
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --model-dir $(printf '%q' "${MODEL_DIR}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --pcal-path $(printf '%q' "${pcal_path}") \
        --out-dir $(printf '%q' "${out_smoke}") \
        --target-bpw ${TARGET_BPW} \
        --bit-mode ${BIT_MODE} \
        --arithmetic half2 \
        --tp-size 2 \
        --sidecar-rank 64 \
        --smoke-layers 2"
}

stage_3_ptq_40layer_step0_eval() {
    if [[ -n "${STEP3_CMD:-}" ]]; then
        exec_cmd "${STEP3_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script encoder/run_8xh100_ptq.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 3 full PTQ driver found under ${CODE_DIR}/encoder/." >&2
        return 1
    fi
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        ensure_pcal_pt
    fi
    local out_ptq="${CKPT_DIR}/ptq_40layer_npk2_2p445bpw"
    local pcal_path
    pcal_path="$(resolve_pcal_path)"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_ptq}"
    fi
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --model-dir $(printf '%q' "${MODEL_DIR}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --pcal-path $(printf '%q' "${pcal_path}") \
        --out-dir $(printf '%q' "${out_ptq}") \
        --target-bpw ${TARGET_BPW} \
        --bit-mode ${BIT_MODE} \
        --arithmetic half2 \
        --tp-size 2 \
        --sidecar-rank 64 \
        --resume"

    run_eval_suite_zerofloor "${out_ptq}" "step0_ptq" \
        "equal11_2k:equal11:equal11_2k_windows.pt:0" \
        "equal11_8k:equal11:equal11_8k_windows.pt:0" \
        "ood15_2k:ood15:ood15_2k_windows.pt:0"
}

stage_4_wave1_qad_step20_canary() {
    if [[ -n "${STEP4_CMD:-}" ]]; then
        exec_cmd "${STEP4_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script qad/run_wave1_qad.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 4 Wave-1 continuous QAD driver found under ${CODE_DIR}/qad/." >&2
        return 1
    fi
    local in_ckpt="${CKPT_DIR}/ptq_40layer_npk2_2p445bpw"
    local out_w1="${CKPT_DIR}/wave1_continuous_qad"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_w1}" "${TEACHER_CACHE_DIR}"
    fi
    local w1_lr_flags=""
    [[ -n "${WAVE1_LR_DENSE:-}" ]] && w1_lr_flags+=" --lr-dense ${WAVE1_LR_DENSE}"
    [[ -n "${WAVE1_LR_S0:-}" ]] && w1_lr_flags+=" --lr-s0 ${WAVE1_LR_S0}"
    [[ -n "${WAVE1_LR_SIDECAR:-}" ]] && w1_lr_flags+=" --lr-sidecar ${WAVE1_LR_SIDECAR}"
    [[ -n "${WAVE1_LR_NORM:-}" ]] && w1_lr_flags+=" --lr-norm ${WAVE1_LR_NORM}"
    [[ "${WAVE1_FREEZE_SIDECAR:-0}" == "1" ]] && w1_lr_flags+=" --freeze-sidecar"
    [[ "${WAVE1_FREEZE_MHC:-0}" == "1" ]] && w1_lr_flags+=" --freeze-mhc"
    [[ "${WAVE1_FREEZE_SINK:-0}" == "1" ]] && w1_lr_flags+=" --freeze-sink"
    [[ "${WAVE1_FREEZE_KV_SOURCE_NORMS:-0}" == "1" ]] && w1_lr_flags+=" --freeze-kv-source-norms"
    [[ "${WAVE1_FREEZE_FINAL_NORM:-0}" == "1" ]] && w1_lr_flags+=" --freeze-final-norm"
    [[ "${WAVE1_FREEZE_S0_DENSE:-0}" == "1" ]] && w1_lr_flags+=" --freeze-s0-dense"
    [[ "${WAVE1_FREEZE_NORMS:-0}" == "1" ]] && w1_lr_flags+=" --freeze-norms"
    [[ "${WAVE1_NORM_FP32_FORWARD:-0}" == "1" ]] && w1_lr_flags+=" --norm-fp32-forward"
    [[ -n "${WAVE1_NORM_FREEZE_SMALL_THRESH:-}" ]] && w1_lr_flags+=" --norm-freeze-small-thresh ${WAVE1_NORM_FREEZE_SMALL_THRESH}"
    [[ -n "${WAVE1_ADAM_BETA2:-}" ]] && w1_lr_flags+=" --adam-beta2 ${WAVE1_ADAM_BETA2}"
    [[ -n "${WAVE1_MAX_GRAD_NORM:-}" ]] && w1_lr_flags+=" --max-grad-norm ${WAVE1_MAX_GRAD_NORM}"
    [[ -n "${WAVE1_SKIP_GRAD_SPIKE_NORM:-}" ]] && w1_lr_flags+=" --skip-grad-spike-norm ${WAVE1_SKIP_GRAD_SPIKE_NORM}"
    [[ -n "${WAVE1_MAX_PVAL_WINDOWS:-}" ]] && w1_lr_flags+=" --max-pval-windows ${WAVE1_MAX_PVAL_WINDOWS}"
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --teacher-dir $(printf '%q' "${MODEL_DIR}") \
        --student-dir $(printf '%q' "${in_ckpt}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --splits-dir $(printf '%q' "${SPLITS_DIR}") \
        --eval-dir $(printf '%q' "${EVAL_DATA_DIR}") \
        --out-dir $(printf '%q' "${out_w1}") \
        --teacher-mode nvme_cache \
        --teacher-cache-dir $(printf '%q' "${TEACHER_CACHE_DIR}") \
        --seq-len-min 8192 \
        --seq-len-max 16384 \
        --total-steps ${WAVE1_STEPS:-150} \
        --grad-accum ${WAVE1_GRAD_ACCUM:-64} \
        --warmup-steps ${WAVE1_WARMUP_STEPS:-8}${w1_lr_flags} \
        --canary-step ${WAVE1_CANARY_STEP:-20} \
        --schedule-offset 0 \
        --canary-out-json $(printf '%q' "${EVAL_OUT_DIR}/step4_wave1_step20_canary.json") \
        --metrics-jsonl $(printf '%q' "${LOG_DIR}/step4_wave1_qad_metrics.jsonl") \
        --resume \
        --seed ${SEED}"
}

stage_5_discrete_qad_64_192_ab() {
    if [[ -n "${STEP5_CMD:-}" ]]; then
        exec_cmd "${STEP5_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script qad/run_discrete_qad.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 5 discrete QAD driver found under ${CODE_DIR}/qad/." >&2
        return 1
    fi
    local in_w1="${CKPT_DIR}/wave1_continuous_qad"
    local out_64="${CKPT_DIR}/discrete_qad_64step"
    local out_192="${CKPT_DIR}/discrete_qad_192step"
    local gate_64_json="${EVAL_OUT_DIR}/step5_discrete_qad_64_ab_gate.json"
    local gate_json="${EVAL_OUT_DIR}/step5_discrete_qad_ab_gate.json"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_64}" "${out_192}" "${TEACHER_CACHE_DIR}"
    fi

    local run_step5b="${DISCRETE_RUN_STEP5B:-1}"
    local disc_offset="${DISCRETE_SCHEDULE_OFFSET:-9600}"
    local step5a_sel_flag=""
    if [[ "${run_step5b}" -eq 0 ]]; then
        step5a_sel_flag=" --selected-pointer $(printf '%q' "${CKPT_DIR}/post_step5_selected.txt")"
    fi

    # 5a. 64-step high-SNR discrete QAD pass (543.6B CPU-pinned int8 dW streaming)
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --teacher-dir $(printf '%q' "${MODEL_DIR}") \
        --student-dir $(printf '%q' "${in_w1}") \
        --baseline-dir $(printf '%q' "${in_w1}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --splits-dir $(printf '%q' "${SPLITS_DIR}") \
        --eval-dir $(printf '%q' "${EVAL_DATA_DIR}") \
        --out-dir $(printf '%q' "${out_64}") \
        --teacher-mode nvme_cache \
        --teacher-cache-dir $(printf '%q' "${TEACHER_CACHE_DIR}") \
        --steps ${DISCRETE_STEP5A_STEPS:-64} \
        --grad-accum ${DISCRETE_GRAD_ACCUM:-64} \
        --schedule-offset ${disc_offset} \
        --hysteresis-tau 0.05 \
        --min-relative-drop 0.03 \
        --gate-out-json $(printf '%q' "${gate_64_json}")${step5a_sel_flag} \
        --metrics-jsonl $(printf '%q' "${LOG_DIR}/step5_discrete_64_metrics.jsonl") \
        --resume \
        --seed ${SEED}"

    if [[ "${run_step5b}" -eq 0 ]]; then
        return 0
    fi

    # 5b. Continuation pass (default 128 total steps) + A/B adoption gate (>= 3% extra KLD drop on 2K and OOD)
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --teacher-dir $(printf '%q' "${MODEL_DIR}") \
        --student-dir $(printf '%q' "${out_64}") \
        --baseline-dir $(printf '%q' "${in_w1}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --splits-dir $(printf '%q' "${SPLITS_DIR}") \
        --eval-dir $(printf '%q' "${EVAL_DATA_DIR}") \
        --out-dir $(printf '%q' "${out_192}") \
        --teacher-mode nvme_cache \
        --teacher-cache-dir $(printf '%q' "${TEACHER_CACHE_DIR}") \
        --steps ${DISCRETE_STEP5B_STEPS:-128} \
        --grad-accum ${DISCRETE_GRAD_ACCUM:-64} \
        --schedule-offset ${disc_offset} \
        --hysteresis-tau 0.05 \
        --min-relative-drop 0.03 \
        --prev-gate-json $(printf '%q' "${gate_64_json}") \
        --gate-out-json $(printf '%q' "${gate_json}") \
        --selected-pointer $(printf '%q' "${CKPT_DIR}/post_step5_selected.txt") \
        --metrics-jsonl $(printf '%q' "${LOG_DIR}/step5_discrete_192_metrics.jsonl") \
        --resume \
        --seed ${SEED}"
}

stage_6_wave2_opd_32k_canary() {
    if [[ -n "${STEP6_CMD:-}" ]]; then
        exec_cmd "${STEP6_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script qad/run_wave2_opd.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 6 Wave-2 Student-OPD driver found under ${CODE_DIR}/qad/." >&2
        return 1
    fi
    local in_ckpt="${CKPT_DIR}/wave1_continuous_qad"
    if [[ -f "${CKPT_DIR}/post_step5_selected.txt" ]]; then
        in_ckpt="$(tr -d '[:space:]' < "${CKPT_DIR}/post_step5_selected.txt")"
    fi
    local out_w2="${CKPT_DIR}/wave2_student_opd_final"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_w2}"
    fi
    local w2_lr_flags=""
    [[ -n "${WAVE2_LR_DENSE:-}" ]] && w2_lr_flags+=" --lr-dense ${WAVE2_LR_DENSE}"
    [[ -n "${WAVE2_LR_S0:-}" ]] && w2_lr_flags+=" --lr-s0 ${WAVE2_LR_S0}"
    [[ -n "${WAVE2_LR_SIDECAR:-}" ]] && w2_lr_flags+=" --lr-sidecar ${WAVE2_LR_SIDECAR}"
    [[ -n "${WAVE2_LR_NORM:-}" ]] && w2_lr_flags+=" --lr-norm ${WAVE2_LR_NORM}"
    local w2_freeze_sidecar="${WAVE2_FREEZE_SIDECAR-${WAVE1_FREEZE_SIDECAR:-0}}"
    local w2_freeze_mhc="${WAVE2_FREEZE_MHC-${WAVE1_FREEZE_MHC:-0}}"
    local w2_freeze_sink="${WAVE2_FREEZE_SINK-${WAVE1_FREEZE_SINK:-0}}"
    local w2_freeze_kv_norms="${WAVE2_FREEZE_KV_SOURCE_NORMS-${WAVE1_FREEZE_KV_SOURCE_NORMS:-0}}"
    local w2_freeze_final_norm="${WAVE2_FREEZE_FINAL_NORM-${WAVE1_FREEZE_FINAL_NORM:-0}}"
    local w2_freeze_s0_dense="${WAVE2_FREEZE_S0_DENSE-${WAVE1_FREEZE_S0_DENSE:-0}}"
    local w2_freeze_norms="${WAVE2_FREEZE_NORMS-${WAVE1_FREEZE_NORMS:-0}}"
    local w2_norm_fp32="${WAVE2_NORM_FP32_FORWARD-${WAVE1_NORM_FP32_FORWARD:-0}}"
    local w2_norm_small="${WAVE2_NORM_FREEZE_SMALL_THRESH-${WAVE1_NORM_FREEZE_SMALL_THRESH:-}}"
    local w2_adam_beta2="${WAVE2_ADAM_BETA2-${WAVE1_ADAM_BETA2:-}}"
    local w2_max_gn="${WAVE2_MAX_GRAD_NORM-${WAVE1_MAX_GRAD_NORM:-}}"
    [[ "${w2_freeze_sidecar}" == "1" ]] && w2_lr_flags+=" --freeze-sidecar"
    [[ "${w2_freeze_mhc}" == "1" ]] && w2_lr_flags+=" --freeze-mhc"
    [[ "${w2_freeze_sink}" == "1" ]] && w2_lr_flags+=" --freeze-sink"
    [[ "${w2_freeze_kv_norms}" == "1" ]] && w2_lr_flags+=" --freeze-kv-source-norms"
    [[ "${w2_freeze_final_norm}" == "1" ]] && w2_lr_flags+=" --freeze-final-norm"
    [[ "${w2_freeze_s0_dense}" == "1" ]] && w2_lr_flags+=" --freeze-s0-dense"
    [[ "${w2_freeze_norms}" == "1" ]] && w2_lr_flags+=" --freeze-norms"
    [[ "${w2_norm_fp32}" == "1" ]] && w2_lr_flags+=" --norm-fp32-forward"
    [[ -n "${w2_norm_small}" ]] && w2_lr_flags+=" --norm-freeze-small-thresh ${w2_norm_small}"
    [[ -n "${w2_adam_beta2}" ]] && w2_lr_flags+=" --adam-beta2 ${w2_adam_beta2}"
    [[ -n "${w2_max_gn}" ]] && w2_lr_flags+=" --max-grad-norm ${w2_max_gn}"
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --teacher-dir $(printf '%q' "${MODEL_DIR}") \
        --student-dir $(printf '%q' "${in_ckpt}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --splits-dir $(printf '%q' "${SPLITS_DIR}") \
        --eval-dir $(printf '%q' "${EVAL_DATA_DIR}") \
        --out-dir $(printf '%q' "${out_w2}") \
        --teacher-mode pinned_cpu_stream \
        --student-rollout-frac 0.25 \
        --rollout-seq-len ${WAVE2_ROLLOUT_LEN:-1024} \
        --rollout-concurrency ${WAVE2_ROLLOUT_CONC:-16} \
        --total-steps ${WAVE2_STEPS:-48} \
        --schedule-offset ${WAVE2_SCHEDULE_OFFSET:-22000} \
        --temperature 1.0 \
        --router-lr-scale 0.1 \
        --aux-bias-gamma ${WAVE2_AUX_BIAS_GAMMA:-0.0}${w2_lr_flags} \
        --min-recall-32k 0.95 \
        --max-jaccard-drift-pp ${WAVE2_MAX_JACCARD_DRIFT_PP:-20.0} \
        --canary-out-json $(printf '%q' "${EVAL_OUT_DIR}/step6_wave2_32k_recall_canary.json") \
        --metrics-jsonl $(printf '%q' "${LOG_DIR}/step6_wave2_opd_metrics.jsonl") \
        --resume \
        --seed ${SEED}"
}

stage_7_postqad_hsm_hsgd_draft() {
    if [[ -n "${STEP7_CMD:-}" ]]; then
        exec_cmd "${STEP7_CMD}"
        return 0
    fi
    local driver
    driver="$(resolve_script qad/run_draft_align.py || true)"
    if [[ -z "${driver}" ]]; then
        echo "ERROR: No Step 7 HSM+HSGD draft alignment driver found under ${CODE_DIR}/qad/." >&2
        return 1
    fi
    local in_target="${CKPT_DIR}/wave2_student_opd_final"
    local out_draft="${CKPT_DIR}/draft_localspark_v4_mtp7_hsm_hsgd"
    if [[ "${DRY_RUN}" -eq 0 ]]; then
        mkdir -p "${out_draft}"
    fi
    exec_cmd "OMP_NUM_THREADS=8 torchrun --standalone --nproc_per_node=${NPROC} \
        $(printf '%q' "${driver}") \
        --target-dir $(printf '%q' "${in_target}") \
        --base-model-dir $(printf '%q' "${MODEL_DIR}") \
        --lock-file $(printf '%q' "${LOCK_FILE}") \
        --splits-dir $(printf '%q' "${SPLITS_DIR}") \
        --split P_DRAFT \
        --out-dir $(printf '%q' "${out_draft}") \
        --temperature 1.0 \
        --metrics-jsonl $(printf '%q' "${LOG_DIR}/step7_draft_align_metrics.jsonl") \
        --eval-out-json $(printf '%q' "${EVAL_OUT_DIR}/step7_draft_t1_acceptance.json") \
        --resume \
        --seed ${SEED}"
}

stage_8_final_zero_floor_eval() {
    if [[ -n "${STEP8_CMD:-}" ]]; then
        exec_cmd "${STEP8_CMD}"
        return 0
    fi
    local final_ckpt="${CKPT_DIR}/wave2_student_opd_final"
    run_eval_suite_zerofloor "${final_ckpt}" "step8_final" \
        "equal11_2k:equal11:equal11_2k_windows.pt:0" \
        "equal11_8k:equal11:equal11_8k_windows.pt:0" \
        "ood15_2k:ood15:ood15_2k_windows.pt:0" \
        "longctx_32k:custom:longctx_32k_windows.pt:512"
}

# ---------------------------------------------------------------------------
# Main Dispatch
# ---------------------------------------------------------------------------
if [[ "${STATUS_ONLY}" -eq 1 ]]; then
    print_status
    exit 0
fi

preflight_check

if [[ "${PREFLIGHT_ONLY}" -eq 1 ]]; then
    print_status
    exit 0
fi

STAGE_FNS=(
    ""
    stage_1_data_splits_equal11
    stage_2_ptq_2layer_smoke
    stage_3_ptq_40layer_step0_eval
    stage_4_wave1_qad_step20_canary
    stage_5_discrete_qad_64_192_ab
    stage_6_wave2_opd_32k_canary
    stage_7_postqad_hsm_hsgd_draft
    stage_8_final_zero_floor_eval
)

log "Executing TrellisMX v2 H100 pipeline: Steps ${FROM_STEP}..${TO_STEP} (NPROC=${NPROC}, TARGET_BPW=${TARGET_BPW}, BIT_MODE=${BIT_MODE}, DRY_RUN=${DRY_RUN})"

for step_i in $(seq "${FROM_STEP}" "${TO_STEP}"); do
    run_stage "${step_i}" "${STAGE_FNS[$step_i]}"
done

if [[ "${DRY_RUN}" -eq 0 ]]; then
    print_status
fi
log "Pipeline run finished cleanly."
