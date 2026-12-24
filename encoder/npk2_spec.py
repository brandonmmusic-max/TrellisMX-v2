"""Frozen specification constants for TrellisMX v2 (procedural NPK 2.0).

Defines all normative codec parameters, bit-ring geometry, E4M3 half-binade
palette tables, SM120 QMMA warp-tile lane-ring descriptors, gain-absorption
invariants, and lock-manifest validation for machine label ``procedural-npk2``.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

# ---------------------------------------------------------------------------
# Codec Identity & Frozen Mode Lock
# ---------------------------------------------------------------------------
SCHEMA_VERSION: str = "trellismx.v2.procedural-npk2.v3"
CODEC_NAME: str = "procedural-npk2"
DISPLAY_NAME: str = "TrellisMX v2 (procedural NPK 2.0)"
CODEC_VARIANT: str = "utcvq2-direct-u4096"
LAYOUT_VERSION: str = "trle-v1"

BIT_MODE_DIRECT: int = 0
BIT_MODE_MONOKOR: int = 1

LOCKED_MODE: str = "direct"
BIT_MODE: int = BIT_MODE_DIRECT

# Multiplicative upper-half hash: h = (uint32(w) * M_CONST + C_CONST) & 0xFFFFFFFF
# M_CONST is odd (full reach over all 20 window bits) and distinct from C_CONST.
M_CONST: int = 0x61C86A4D
C_CONST: int = 0x85EBCA6B
M_CONST_MONOKOR: int = 0x61C86A4D
M_CONST_LEGACY_DIRECT: int = 0x85EBCA6B

# Explicit sign polarity documentation per bit_mode:
# - bit_mode == 0 (direct, locked):
#     sgn = u & 0x80 -> u >= 128 is negative (0x80), u < 128 is positive (0x00)
#     hb  = PAL_HB16[(u >> 2) & 0xF]
#     m2  = u & 0x03
#     eb  = sgn | hb | m2        (u[6] unused)
# - bit_mode == 1 (monokor, reference):
#     sgn  = (~u) & 0x80 -> u < 128 is negative (0x80), u >= 128 is positive (0x00)
#     mag7 = (127 - u) if u < 128 else (u - 128)
#     hb   = PAL_HB16[(mag7 >> 3) & 0xF]
#     m2   = (mag7 >> 1) & 0x03
#     eb   = sgn | hb | m2       (u[0] unused)
SIGN_POLARITY: Mapping[int, str] = {
    BIT_MODE_DIRECT: "u >= 128 -> negative (0x80); u < 128 -> positive (0x00); unused byte bit = 6",
    BIT_MODE_MONOKOR: "u < 128 -> negative (0x80); u >= 128 -> positive (0x00); unused byte bit = 0",
}

# ---------------------------------------------------------------------------
# Trellis Ring Geometry & 5-Rate Menu (Constant U = 4,096 States)
# ---------------------------------------------------------------------------
VECTOR_DIM: int = 2          # V = 2 weights per trellis transition
TILE_WEIGHTS: int = 256      # T = 256 weights per closed circular ring
TILE_STEPS: int = 128        # M = 128 steps per ring (T // V)
STATE_BITS: int = 12         # S_bits = 12 -> U = 2^12 = 4,096 states
U_STATES: int = 1 << STATE_BITS

RATES: tuple[str, ...] = ("r20", "r25", "r30", "r35", "r40")
RATE_IDS: Mapping[str, int] = {r: i for i, r in enumerate(RATES)}
RATE_BY_ID: tuple[str, ...] = RATES

RATE_BPW: Mapping[str, float] = {
    "r20": 2.0,
    "r25": 2.5,
    "r30": 3.0,
    "r35": 3.5,
    "r40": 4.0,
}

K_STEP: Mapping[str, int] = {
    "r20": 4,
    "r25": 5,
    "r30": 6,
    "r35": 7,
    "r40": 8,
}

L_WINDOW: Mapping[str, int] = {r: STATE_BITS + K_STEP[r] for r in RATES}
RING_BITS: Mapping[str, int] = {r: TILE_STEPS * K_STEP[r] for r in RATES}
TILE_BYTES: Mapping[str, int] = {r: RING_BITS[r] // 8 for r in RATES}
TILE_U32: Mapping[str, int] = {r: TILE_BYTES[r] // 4 for r in RATES}
STRIPE_BYTES: int = 16
TILE_STRIPES_16B: Mapping[str, int] = {r: TILE_BYTES[r] // STRIPE_BYTES for r in RATES}

# ---------------------------------------------------------------------------
# 16-Entry Half-Binade E4M3 Palette (PAL_HB16, max finite E4M3(0x23) = 11/64 = 0.171875)
# 9 distinct half-binade prefixes x 4 mantissas = 36 magnitudes -> 71 distinct
# numerical values (72 distinct signed E4M3 bytes, including +0.0 and -0.0).
# Every entry is < 0x80 (safe for prmt.b32 sign-extend selection); NaN (0x7F/0xFF)
# is unreachable.
# ---------------------------------------------------------------------------
PAL_HB16: tuple[int, ...] = (
    0x00, 0x04, 0x04, 0x08, 0x0C, 0x0C, 0x10, 0x10,
    0x14, 0x14, 0x18, 0x18, 0x18, 0x1C, 0x1C, 0x20,
)

HB0_LO: int = 0x08040400
HB0_HI: int = 0x10100C0C
HB1_LO: int = 0x18181414
HB1_HI: int = 0x201C1C18
PAL_HB16_IMMEDIATES: tuple[int, int, int, int] = (HB0_LO, HB0_HI, HB1_LO, HB1_HI)

# ---------------------------------------------------------------------------
# Default Unit-Variance Gaussian Encoder Gains (Informational Metadata Only)
# Gain Absorption Law:
#   W_hat_rot[n, k] = s0[n] * E4M3(byte)
#   where per-row FP16 s0[n] absorbs gain[r]. Runtime kernels apply s0[n] only
#   and never multiply by metadata default_gain a second time.
# ---------------------------------------------------------------------------
GAIN_ABSORPTION_LAW: str = (
    "W_hat_rot[n, k] = s0[n] * E4M3(byte); gain[r] is absorbed into FP16 per-row "
    "s0[n] at export; metadata default_gain is informational only"
)
S0_DTYPE: str = "float16"
S0_FP16_MIN_NORMAL: float = 2.0 ** -14  # 6.103515625e-5 (smallest positive normal FP16)

DEFAULT_GAIN: Mapping[str, float] = {
    "r20": 15.0317,
    "r25": 16.1652,
    "r30": 17.0393,
    "r35": 18.0824,
    "r40": 18.3260,
}

DEFAULT_GAIN_MONOKOR: Mapping[str, float] = {
    "r20": 15.0303,
    "r25": 16.1655,
    "r30": 17.0388,
    "r35": 17.3867,
    "r40": 17.9521,
}

# Hand-computed and silicon-verified golden vectors (eb0, eb1) for M_CONST=0x61C86A4D, C_CONST=0x85EBCA6B.
GOLDEN_VECTORS: Mapping[tuple[int, int], tuple[int, int]] = {
    (BIT_MODE_DIRECT, 0): (0x9B, 0x85),
    (BIT_MODE_DIRECT, 1): (0x9C, 0x97),
    (BIT_MODE_MONOKOR, 0): (0x1D, 0x02),
    (BIT_MODE_MONOKOR, 1): (0x12, 0x1B),
}

# ---------------------------------------------------------------------------
# SM120 Lane-Local QMMA m16n8k32 B-Fragment Warp-Tile Specifications
# ---------------------------------------------------------------------------
WARP_LANES: int = 32
QMMA_ATOM_N: int = 8
QMMA_ATOM_K: int = 32
WARP_TILE_WEIGHTS: int = WARP_LANES * TILE_WEIGHTS  # 8,192 weights = 32 m16n8k32 atoms

# Logical non-QMMA 2D ring factorization dividing 5120, 2304, 1152, and 576 cleanly:
LOGICAL_RING_BLOCK_SHAPE: tuple[int, int] = (4, 64)  # 4 rows x 64 K = 256 weights


@dataclass(frozen=True)
class LaneRingTileSpec:
    """SM120 warp-tile geometry mapping 32 lane rings to 32 m16n8k32 B-fragments.

    Each lane ``l = 4 * g + q`` (``g in 0..7``, ``q in 0..3``) streams one closed
    256-weight (128-step) TRLE ring forward across ``n_stripes = TILE_BYTES // 16``
    coalesced 16-byte (``uint4``) warp stripes ``[n_stripes, 32, 16]``.
    Atoms are ordered K-major: ``atom = k_atom * n_atoms + n_atom`` (``0..31``),
    with 4 trellis steps per atom emitting ``b0`` (steps 0..1, ``k_local in 0..15``)
    and ``b1`` (steps 2..3, ``k_local in 16..31``) directly in QMMA register order.
    """

    name: str
    n_tile: int
    k_tile: int
    n_atoms: int
    k_atoms: int
    warp_lanes: int = WARP_LANES
    stripe_bytes: int = STRIPE_BYTES
    atom_n: int = QMMA_ATOM_N
    atom_k: int = QMMA_ATOM_K

    def __post_init__(self) -> None:
        if self.n_tile != self.n_atoms * self.atom_n:
            raise ValueError(f"{self.name}: n_tile != n_atoms * atom_n")
        if self.k_tile != self.k_atoms * self.atom_k:
            raise ValueError(f"{self.name}: k_tile != k_atoms * atom_k")
        if self.n_tile * self.k_tile != WARP_TILE_WEIGHTS:
            raise ValueError(f"{self.name}: warp tile weights must equal {WARP_TILE_WEIGHTS}")

    def check_matrix_shape(self, n: int, k: int) -> None:
        if n <= 0 or k <= 0 or (n % self.n_tile) != 0 or (k % self.k_tile) != 0:
            raise ValueError(
                f"Matrix shape ({n}, {k}) is incompatible with tile_mode={self.name!r} "
                f"(requires N % {self.n_tile} == 0 and K % {self.k_tile} == 0)"
            )

    def warp_tile_bytes(self, rate: str) -> int:
        validate_rate(rate)
        return self.warp_lanes * TILE_BYTES[rate]

    def stripes_per_ring(self, rate: str) -> int:
        validate_rate(rate)
        return TILE_STRIPES_16B[rate]


# K128xN64: default for gate/up at TP=1,2,4 and down at TP=1,2,3,6 (84-96 GPRs fused QMMA).
# K64xN128: required for down at TP=4 (K=576=9*64, N=5120=40*128); valid for TP=1,2 (118-124 GPRs).
LANE_RING_SPECS: Mapping[str, LaneRingTileSpec] = {
    "K128": LaneRingTileSpec(name="K128", n_tile=64, k_tile=128, n_atoms=8, k_atoms=4),
    "K64": LaneRingTileSpec(name="K64", n_tile=128, k_tile=64, n_atoms=16, k_atoms=2),
}

# Intermediate Hadamard block size constraints by TP degree for DeepSeek-V4.1 (I_full=2304):
# TP=2 (I_tp2 = 1152 = 9 * 128) supports H128; TP=4 (I_tp4 = 576 = 9 * 64) requires H64.
HADAMARD_TP_RULES: Mapping[int, Mapping[str, Any]] = {
    1: {"intermediate_size": 2304, "intermediate_hadamard": 128, "hidden_size": 5120, "hidden_hadamard": 512},
    2: {"intermediate_size": 1152, "intermediate_hadamard": 128, "hidden_size": 5120, "hidden_hadamard": 512},
    4: {
        "intermediate_size": 576,
        "intermediate_hadamard": 64,
        "hidden_size": 5120,
        "hidden_hadamard": 512,
        "note": "H128 does not divide I_tp4=576 (576/128=4.5); H64 is mandatory for TP=4",
    },
}

LOCK_FILE_PATH: Path = Path(__file__).resolve().parent.parent / "spec" / "npk2_lock.json"


# ---------------------------------------------------------------------------
# Validation & Metadata Helpers
# ---------------------------------------------------------------------------
def validate_rate(rate: str) -> str:
    """Validate and return a canonical rate string in ``RATES``."""
    if rate not in K_STEP:
        raise ValueError(f"Unsupported procedural-npk2 rate {rate!r}; expected one of {RATES}")
    return rate


def validate_tile_mode(tile_mode: str) -> LaneRingTileSpec:
    """Validate and return the ``LaneRingTileSpec`` for ``K64`` or ``K128``."""
    if tile_mode not in LANE_RING_SPECS:
        raise ValueError(
            f"Unsupported tile_mode {tile_mode!r}; expected one of {tuple(LANE_RING_SPECS)}"
        )
    return LANE_RING_SPECS[tile_mode]


def select_tile_mode(n: int, k: int, *, prefer: str = "K128") -> str:
    """Select a valid SM120 warp-tile mode for matrix shape ``(n, k)``."""
    validate_tile_mode(prefer)
    order = (prefer, "K64" if prefer == "K128" else "K128")
    for mode in order:
        spec = LANE_RING_SPECS[mode]
        if n > 0 and k > 0 and (n % spec.n_tile) == 0 and (k % spec.k_tile) == 0:
            return mode
    raise ValueError(
        f"Matrix shape ({n}, {k}) fits neither K128 (N%64==0, K%128==0) "
        f"nor K64 (N%128==0, K%64==0)"
    )


def checkpoint_codec_metadata() -> dict[str, Any]:
    """Return canonical codec metadata fields for checkpoint ``__metadata__``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "codec_name": CODEC_NAME,
        "display_name": DISPLAY_NAME,
        "codec_variant": CODEC_VARIANT,
        "layout_version": LAYOUT_VERSION,
        "bit_mode": BIT_MODE,
        "m_const": f"0x{M_CONST:08X}",
        "c_const": f"0x{C_CONST:08X}",
        "s0_dtype": S0_DTYPE,
        "gain_absorbed_in_s0": True,
        "default_gain": dict(DEFAULT_GAIN),
    }


def normalize_bit_mode(bit_mode: int | str) -> int:
    """Normalize ``bit_mode`` from integer (``0``/``1``) or name (``direct``/``monokor``)."""
    if isinstance(bit_mode, bool):
        raise ValueError(f"Invalid bit_mode {bit_mode!r}")
    if isinstance(bit_mode, int):
        if bit_mode in (BIT_MODE_DIRECT, BIT_MODE_MONOKOR):
            return bit_mode
        raise ValueError(f"Unsupported integer bit_mode {bit_mode!r}; expected 0 or 1")
    if isinstance(bit_mode, str):
        key = bit_mode.strip().lower()
        if key == "direct":
            return BIT_MODE_DIRECT
        if key == "monokor":
            return BIT_MODE_MONOKOR
    raise ValueError(f"Unsupported bit_mode {bit_mode!r}; expected 0/'direct' or 1/'monokor'")


def validate_checkpoint_codec_metadata(meta: Mapping[str, Any]) -> None:
    """Reject unknown or mismatched ``(codec_name, bit_mode, M, C, layout_version)`` tuples."""
    if meta.get("codec_name") != CODEC_NAME:
        raise ValueError(f"Expected codec_name={CODEC_NAME!r}, got {meta.get('codec_name')!r}")
    if meta.get("layout_version") != LAYOUT_VERSION:
        raise ValueError(
            f"Expected layout_version={LAYOUT_VERSION!r}, got {meta.get('layout_version')!r}"
        )
    bm_raw = meta.get("bit_mode")
    if bm_raw is None or normalize_bit_mode(bm_raw) != BIT_MODE:
        raise ValueError(f"Expected locked bit_mode={BIT_MODE} ({LOCKED_MODE!r}), got {bm_raw!r}")

    def _parse_u32(val: Any, name: str) -> int:
        if isinstance(val, bool):
            raise ValueError(f"Invalid {name}: {val!r}")
        if isinstance(val, int):
            return val
        if isinstance(val, str):
            return int(val, 0)
        raise ValueError(f"Invalid {name}: {val!r}")

    m_val = _parse_u32(meta.get("M_CONST", meta.get("m_const")), "m_const")
    c_val = _parse_u32(meta.get("C_CONST", meta.get("c_const")), "c_const")
    if m_val != M_CONST or c_val != C_CONST:
        raise ValueError(
            f"Hash constant mismatch: got (M=0x{m_val:08X}, C=0x{c_val:08X}), "
            f"expected (M=0x{M_CONST:08X}, C=0x{C_CONST:08X})"
        )


def verify_lock_file(path: Path | str = LOCK_FILE_PATH) -> dict[str, Any]:
    """Verify SHA-256 integrity and constant parity of ``spec/npk2_lock.json``."""
    lock_path = Path(path)
    doc = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or "lock_sha256" not in doc:
        raise ValueError(f"Malformed lock manifest at {lock_path}")
    body = {k: v for k, v in doc.items() if k != "lock_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    actual_sha = hashlib.sha256(canonical).hexdigest()
    if actual_sha != doc["lock_sha256"]:
        raise ValueError(
            f"Lock manifest SHA-256 mismatch at {lock_path}: "
            f"expected {doc['lock_sha256']}, computed {actual_sha}"
        )
    validate_checkpoint_codec_metadata(body)
    if body.get("codec_variant") != CODEC_VARIANT:
        raise ValueError(
            f"Lock variant mismatch: {body.get('codec_variant')!r} != {CODEC_VARIANT!r}"
        )
    if tuple(body.get("pal_hb16", ())) != PAL_HB16:
        raise ValueError("Lock manifest PAL_HB16 mismatch")
    return body
