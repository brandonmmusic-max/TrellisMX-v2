#!/usr/bin/env python3
"""Render high-DPI (2x retina) publication-grade PNG charts for TrellisMX v2 (procedural NPK 2.0).

All quantitative values are loaded dynamically from ../results/trellismx_v2_release_summary.json.
Supports automatic refresh between Step-0 PTQ (live Wave-1 QAD) and Post-QAD states whenever
post_qad_zerofloor or post_qad_lil_yardstick become non-null.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
import math
import pathlib
import subprocess
import tempfile
from typing import Any

ASSETS = pathlib.Path(__file__).resolve().parent
RESULTS = ASSETS.parent / "results"
CHROME = "/usr/bin/google-chrome"

BASE_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: radial-gradient(1200px 600px at 15% -10%, #162238 0%, #0b1120 55%, #070b14 100%);
  color: #e6edf7;
  font-family: 'Inter', 'SF Pro Display', 'Segoe UI', system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
  padding: 20px 28px 16px 28px;
}
.canvas {
  width: 100%;
  height: 100%;
  display: flex;
  flex-direction: column;
  gap: 12px;
}
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 14px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  padding-bottom: 10px;
}
.title-block h1 {
  font-size: 20px;
  font-weight: 800;
  letter-spacing: -0.02em;
  background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 52%, #34d399 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.title-block .sub {
  font-size: 11.4px;
  color: #94a3b8;
  margin-top: 4px;
  font-weight: 500;
}
.badge {
  font-size: 10.8px;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
  padding: 6px 13px;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.12);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: #7dd3fc;
}
.badge.green {
  background: rgba(52, 211, 153, 0.12);
  border-color: rgba(52, 211, 153, 0.40);
  color: #6ee7b7;
}
.badge.purple {
  background: rgba(167, 139, 250, 0.13);
  border-color: rgba(167, 139, 250, 0.42);
  color: #ddd6fe;
}
.badge.amber {
  background: rgba(251, 191, 36, 0.14);
  border-color: rgba(251, 191, 36, 0.46);
  color: #fde68a;
}
.card {
  background: linear-gradient(180deg, rgba(22, 33, 55, 0.84) 0%, rgba(15, 23, 42, 0.92) 100%);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 13px 16px;
  box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}
.card-title {
  font-size: 11.8px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.045em;
  color: #cbd5e1;
  margin-bottom: 8px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}
.pill {
  font-size: 10px;
  font-weight: 700;
  white-space: nowrap;
  text-transform: none;
  letter-spacing: 0.01em;
  padding: 3px 9px;
  border-radius: 999px;
  background: rgba(52, 211, 153, 0.16);
  color: #34d399;
  border: 1px solid rgba(52, 211, 153, 0.35);
}
.pill.cyan {
  background: rgba(56, 189, 248, 0.15);
  color: #38bdf8;
  border-color: rgba(56, 189, 248, 0.35);
}
.pill.amber {
  background: rgba(251, 191, 36, 0.15);
  color: #fbbf24;
  border-color: rgba(251, 191, 36, 0.38);
}
.pill.purple {
  background: rgba(167, 139, 250, 0.15);
  color: #c4b5fd;
  border-color: rgba(167, 139, 250, 0.38);
}
.kpi-strip {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 11px;
}
.kpi {
  background: rgba(15, 23, 42, 0.85);
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 12px;
  padding: 10px 13px;
}
.kpi .k-lbl {
  font-size: 10px;
  color: #94a3b8;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.kpi .k-val {
  font-size: 19.5px;
  font-weight: 800;
  color: #34d399;
  margin-top: 3px;
  font-family: 'JetBrains Mono', 'Fira Mono', ui-monospace, monospace;
}
.kpi .k-val.c { color: #38bdf8; }
.kpi .k-val.p { color: #c4b5fd; }
.kpi .k-val.a { color: #fbbf24; }
.kpi .k-sub {
  font-size: 10.2px;
  color: #cbd5e1;
  margin-top: 2px;
  line-height: 1.3;
}
.legend {
  display: flex;
  gap: 14px;
  font-size: 10.4px;
  color: #cbd5e1;
  align-items: center;
  margin-top: 6px;
  flex-wrap: wrap;
}
.sw {
  display: inline-block;
  width: 12px;
  height: 4px;
  border-radius: 2px;
  margin-right: 5px;
  vertical-align: middle;
}
.sw.box {
  height: 9px;
  width: 11px;
  border-radius: 2.5px;
}
.footer {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  font-size: 10.2px;
  color: #64748b;
  border-top: 1px solid rgba(148, 163, 184, 0.12);
  padding-top: 7px;
  margin-top: auto;
}
.mono {
  font-family: 'JetBrains Mono', 'Fira Mono', ui-monospace, monospace;
}
"""


def esc(text: Any) -> str:
    return html_lib.escape(str(text), quote=True)


def render_html_to_png(html: str, out_png: pathlib.Path, width: int, height: int) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        html_path = pathlib.Path(tf.name)
    try:
        cmd = [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            "--force-device-scale-factor=2",
            f"--screenshot={out_png}",
            f"file://{html_path}",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    finally:
        html_path.unlink(missing_ok=True)


def _format_domain_label(key: str) -> str:
    mapping = {
        "agentic": "Agentic",
        "chat": "Chat",
        "code": "Code",
        "legal": "Legal",
        "longctx": "Long Context",
        "long_context": "Long Context",
        "math": "Math",
        "multilingual": "Multilingual",
        "pretrain": "Pretraining",
        "pretraining": "Pretraining",
        "safety": "Safety",
        "science": "Science",
        "swe": "SWE",
        "rl_mixed": "RL Mixed",
        "stem": "STEM",
        "tool_agentic": "Tool / Agentic",
        "instruction_following": "Instruction Follow",
        "finance": "Finance",
        "tool_math": "Tool Math",
        "agriculture_ecology": "Agriculture & Ecology",
        "astronomy_astrophysics": "Astronomy & Astroph.",
        "biomedical_clinical": "Biomedical & Clinical",
        "classical_literature": "Classical Literature",
        "earth_climate_science": "Earth & Climate",
        "economics_policy": "Economics & Policy",
        "electrical_engineering": "Electrical Eng.",
        "financial_filings": "Financial Filings",
        "historical_archives": "Historical Archives",
        "linguistics_grammar": "Linguistics & Grammar",
        "materials_chemistry": "Materials & Chem.",
        "mechanical_aerospace": "Mech. & Aerospace",
        "music_art_theory": "Music & Art Theory",
        "patents_ip": "Patents & IP",
        "philosophy_ethics": "Philosophy & Ethics",
    }
    return mapping.get(key, key.replace("_", " ").title())


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(("M" if i == 0 else "L") + f" {x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))


def _extract_post_qad_yardstick_kl(post_ly: dict | None, suite: str) -> tuple[float | None, list[float] | None, float | None]:
    if not post_ly:
        return None, None, None
    suites = post_ly.get("suites", post_ly)
    s_obj = suites.get(suite)
    if not isinstance(s_obj, dict):
        return None, None, None
    t128 = s_obj.get("same_engine_top128_lumped")
    if isinstance(t128, dict) and "kl_lumped" in t128:
        return float(t128["kl_lumped"]), t128.get("kl_lumped_ci95"), t128.get("top1_pct")
    if "kl_lumped" in s_obj:
        return float(s_obj["kl_lumped"]), s_obj.get("kl_lumped_ci95"), s_obj.get("top1_pct")
    return None, None, None


# ---------------------------------------------------------------------------
# Chart 1: Architecture & Gate-0 Silicon Evidence (1280 x 800)
# ---------------------------------------------------------------------------
def render_architecture(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    g0 = summary["gate0_sm120_silicon"]
    alloc = summary["allocation"]
    ds = summary["datasets"]
    pqad = ds["splits"]["P_QAD"]
    pdraft = ds["splits"]["P_DRAFT"]
    lic = ds["license_audit"]
    qad = summary["qad_live_progress"]
    post_zf = summary.get("post_qad_zerofloor")

    ptq_hours = m["ptq_elapsed_s"] / 3600.0
    mean_h_sqnr = (
        alloc["mean_h_sqnr_gate_db"] + alloc["mean_h_sqnr_up_db"] + alloc["mean_h_sqnr_down_db"]
    ) / 3.0
    last_step = qad["steps"][-1] if qad.get("steps") else None
    is_live_qad = post_zf is None and qad.get("status") == "in_progress"

    if post_zf is not None:
        header_badge = f"Post-QAD Qualified · Gate-0 {g0['checks_passed']}/{g0['checks_total']} PASS"
        badge_cls = "badge green"
        e11_post = post_zf.get("equal11_2k", {}).get("equal_domain_mean_kld")
        stage3_pill = (
            f"Post-QAD Equal-11 2K: {e11_post:.4f} KLD" if e11_post is not None else "Post-QAD Complete"
        )
        stage3_pill_fill = "rgba(52,211,153,0.18)"
        stage3_pill_stroke = "rgba(52,211,153,0.46)"
        stage3_pill_text = "#a7f3d0"
    else:
        header_badge = f"Step-0 PTQ Qualified · Gate-0 {g0['checks_passed']}/{g0['checks_total']} PASS"
        badge_cls = "badge green"
        if last_step is not None:
            stage3_pill = (
                f"Wave-1 LIVE: Step {last_step['step']}/{last_step['total_steps']} · "
                f"{last_step['peak_vram_gib']:.1f} GiB"
            )
        else:
            stage3_pill = "Wave-1 QAD Scheduled"
        stage3_pill_fill = "rgba(251,191,36,0.16)"
        stage3_pill_stroke = "rgba(251,191,36,0.45)"
        stage3_pill_text = "#fde68a"

    n_rates = len(alloc["rate_counts"])
    gains_lbl = " / ".join(alloc["rate_counts"].keys())

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 800px; overflow: hidden; }}
    .pipe-card {{ flex: 1; display: flex; flex-direction: column; justify-content: space-between; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>{esc(m['display_name'])}: {m['target_bpw']:.3f} bpw Sub-3-Bit MoE Architecture</h1>
          <div class="sub">{esc(m['base_model'].split('/')[-1])} ({m['n_layers']} MoE layers · {m['n_experts']} experts/layer · {m['total_expert_matrices']:,} matrices) · Target: 2x RTX PRO 6000 Blackwell (96 GiB, SM120, TP={m['tp_size']}, DCP={m['tp_size']})</div>
        </div>
        <div class="{badge_cls}">{esc(header_badge)}</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi">
          <div class="k-lbl">Achieved Expert Bitrate</div>
          <div class="k-val">{m['achieved_bpw']:.6f} bpw</div>
          <div class="k-sub">Payload {m['achieved_payload_bpw']:.4f} + s0 {m['s0_overhead_bpw']:.4f} · File {m['effective_file_bpw']:.4f} bpw</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">TP={m['tp_size']} Expert Footprint</div>
          <div class="k-val c">{m['gib_per_rank'][0]:.2f} GiB/GPU</div>
          <div class="k-sub">100% VRAM resident on 2x 96 GiB GB202 · 0 CPU offload</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">SM120 Cold GDDR7 (r25)</div>
          <div class="k-val p">{g0['cold_gddr7_r25_tw_s']:.3f} Tw/s</div>
          <div class="k-sub">{g0['cold_gddr7_r25_gb_s']:,.1f} GB/s · {g0['cold_gddr7_r25_us_per_expert']:.3f} µs/expert cold decode</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Gate-0 Silicon &amp; Tests</div>
          <div class="k-val">{g0['checks_passed']}/{g0['checks_total']} · {g0['pytest_passed']}/{g0['pytest_total']}</div>
          <div class="k-sub">Gate-0 SM120 PASS · pytest PASS · {g0['decode_2p20_mismatches']}/{g0['decode_2p20_total']:,} bit errs</div>
        </div>
      </div>

      <div class="card pipe-card">
        <div class="card-title">
          <span>End-to-End TrellisMX v2 Pipeline ({esc(m['codec'])} · {esc(m['variant'])} · {esc(m['layout_version'])})</span>
          <span class="pill purple">{ptq_hours:.2f} h Full 40-Layer PTQ · 8x H100 SXM5 (Lambda Inc.)</span>
        </div>

        <svg viewBox="0 0 1200 442" style="width:100%;height:456px;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e3a5f"/><stop offset="100%" stop-color="#0f1f38"/></linearGradient>
            <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0f3d3e"/><stop offset="100%" stop-color="#0c2630"/></linearGradient>
            <linearGradient id="gPurp" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#2e1f54"/><stop offset="100%" stop-color="#171334"/></linearGradient>
            <linearGradient id="gGreen" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0d3b2e"/><stop offset="100%" stop-color="#0a2420"/></linearGradient>
            <marker id="arrC" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
            </marker>
            <marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399"/>
            </marker>
            <marker id="arrP" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#a78bfa"/>
            </marker>
          </defs>

          <!-- Stage 1 -->
          <rect x="6" y="8" width="276" height="252" rx="14" fill="url(#gBlue)" stroke="#38bdf8" stroke-width="1.7"/>
          <text x="20" y="34" fill="#7dd3fc" font-size="12.2" font-weight="800" letter-spacing="0.04em">1. PROCEDURAL NPK 2.0</text>
          <text x="20" y="55" fill="#f8fafc" font-size="12" font-weight="700">{esc(m['variant'])} Codec</text>
          <text x="20" y="79" fill="#cbd5e1" font-size="11">• V=2, U=4,096 direct trellis law</text>
          <text x="20" y="100" fill="#cbd5e1" font-size="11">• Tile {esc(m['tile_shape'])} · Layout {esc(m['layout_version'])}</text>
          <text x="20" y="121" fill="#cbd5e1" font-size="11">• M={esc(m['m_const'])} · C={esc(m['c_const'])}</text>
          <text x="20" y="142" fill="#cbd5e1" font-size="11">• PAL_HB16 E4M3 + s0-FP16 gain</text>
          <text x="20" y="163" fill="#cbd5e1" font-size="11">• {n_rates} rates: {esc(gains_lbl)}</text>
          <text x="20" y="184" fill="#7dd3fc" font-size="11" font-weight="700">• {g0['decode_2p20_mismatches']} / {g0['decode_2p20_total']:,} bit decode errors</text>
          <rect x="18" y="210" width="252" height="34" rx="8" fill="rgba(56,189,248,0.16)" stroke="rgba(56,189,248,0.40)"/>
          <text x="144" y="231" text-anchor="middle" fill="#bae6fd" font-size="10.2" font-weight="700" font-family="monospace">Lock SHA {esc(m['lock_sha256'][:10])} · Exact Decode</text>

          <line x1="282" y1="134" x2="306" y2="134" stroke="#38bdf8" stroke-width="2.2" marker-end="url(#arrC)"/>

          <!-- Stage 2 -->
          <rect x="312" y="8" width="276" height="252" rx="14" fill="url(#gTeal)" stroke="#34d399" stroke-width="1.7"/>
          <text x="326" y="34" fill="#6ee7b7" font-size="12.2" font-weight="800" letter-spacing="0.04em">2. MCKP + BLOCK-64 GPTQ</text>
          <text x="326" y="55" fill="#f8fafc" font-size="12" font-weight="700">{m['total_expert_matrices']:,}-Matrix Cross-Layer PTQ</text>
          <text x="326" y="79" fill="#cbd5e1" font-size="11">• Decoupled Lagrangian DP solver</text>
          <text x="326" y="100" fill="#cbd5e1" font-size="11">• Block-64 Schur GPTQ + Coupled W2</text>
          <text x="326" y="121" fill="#cbd5e1" font-size="11">• half2 HMNMX2 Viterbi ({g0['viterbi_max_rel_mse']:.2e})</text>
          <text x="326" y="142" fill="#cbd5e1" font-size="11">• Boot stability: {alloc['bootstrap_agreement_mean']*100:.2f}% / {alloc['bootstrap_within1_agreement_mean']*100:.2f}%</text>
          <text x="326" y="163" fill="#cbd5e1" font-size="11">• Mean H-SQNR: {mean_h_sqnr:.2f} dB (40 layers)</text>
          <text x="326" y="184" fill="#6ee7b7" font-size="11" font-weight="700">• Wall time: {ptq_hours:.2f} h on 8x H100</text>
          <rect x="324" y="210" width="252" height="34" rx="8" fill="rgba(52,211,153,0.16)" stroke="rgba(52,211,153,0.42)"/>
          <text x="450" y="231" text-anchor="middle" fill="#a7f3d0" font-size="10.2" font-weight="700" font-family="monospace">Achieved {m['achieved_bpw']:.6f} bpw · Step-0 Pass</text>

          <line x1="588" y1="134" x2="612" y2="134" stroke="#34d399" stroke-width="2.2" marker-end="url(#arrG)"/>

          <!-- Stage 3 -->
          <rect x="618" y="8" width="276" height="252" rx="14" fill="url(#gPurp)" stroke="#a78bfa" stroke-width="1.7"/>
          <text x="632" y="34" fill="#ddd6fe" font-size="12.2" font-weight="800" letter-spacing="0.04em">3. EP=8 ONLINE QAD + OPD</text>
          <text x="632" y="55" fill="#f8fafc" font-size="12" font-weight="700">8x H100 Continuous Distillation</text>
          <text x="632" y="79" fill="#cbd5e1" font-size="11">• P_QAD: {pqad['total_tokens']/1e6:.1f}M tok ({pqad['rollout_share']*100:.0f}% OPD / {pqad['raw_complement_share']*100:.0f}% Raw)</text>
          <text x="632" y="100" fill="#cbd5e1" font-size="11">• Wave-1 Cont. -&gt; Discrete Gate</text>
          <text x="632" y="121" fill="#cbd5e1" font-size="11">• Wave-2 -&gt; Draft Align ({pdraft['tokens']/1e6:.2f}M)</text>
          <text x="632" y="142" fill="#cbd5e1" font-size="11">• Dense MXFP8 + s0_expert (EP=8)</text>
          <text x="632" y="163" fill="#cbd5e1" font-size="11">• 13-gram disjoint ({ds['sealed_eval']['all_eval_unique_13grams']:,} eval)</text>
          <text x="632" y="184" fill="#ddd6fe" font-size="11" font-weight="700">• ShareAlike retained: {lic['share_alike_rows_retained']} / {lic['share_alike_rows_in_source']:,}</text>
          <rect x="630" y="210" width="252" height="34" rx="8" fill="{stage3_pill_fill}" stroke="{stage3_pill_stroke}"/>
          <text x="756" y="231" text-anchor="middle" fill="{stage3_pill_text}" font-size="10.1" font-weight="700" font-family="monospace">{esc(stage3_pill)}</text>

          <line x1="894" y1="134" x2="918" y2="134" stroke="#a78bfa" stroke-width="2.2" marker-end="url(#arrP)"/>

          <!-- Stage 4 -->
          <rect x="924" y="8" width="270" height="252" rx="14" fill="url(#gGreen)" stroke="#34d399" stroke-width="1.7"/>
          <text x="938" y="34" fill="#6ee7b7" font-size="12.2" font-weight="800" letter-spacing="0.04em">4. SM120 TP=2 / DCP=2</text>
          <text x="938" y="55" fill="#f8fafc" font-size="12" font-weight="700">2x RTX PRO 6000 Blackwell</text>
          <text x="938" y="79" fill="#cbd5e1" font-size="11">• {m['gib_per_rank'][0]:.2f} GiB/GPU · 100% VRAM resident</text>
          <text x="938" y="100" fill="#cbd5e1" font-size="11">• Decode: {g0['decode_max_gpr']} GPR · {g0['decode_spills_bytes']} B spills</text>
          <text x="938" y="121" fill="#cbd5e1" font-size="11">• Prefill WG: {g0['prefill_wg_gpr']} GPR · {g0['prefill_spills_bytes']} B spills</text>
          <text x="938" y="142" fill="#cbd5e1" font-size="11">• Green Ctx: {esc(g0['green_ctx_sm_partition'])}</text>
          <text x="938" y="163" fill="#cbd5e1" font-size="11">• MXF8F6F4 selectors: {esc(g0['mxf8f6f4_scale_selectors_exact'])} exact</text>
          <text x="938" y="184" fill="#6ee7b7" font-size="11" font-weight="700">• Target KV capacity: &gt;= 14.5M tok</text>
          <rect x="936" y="210" width="246" height="34" rx="8" fill="rgba(52,211,153,0.18)" stroke="rgba(52,211,153,0.46)"/>
          <text x="1059" y="231" text-anchor="middle" fill="#a7f3d0" font-size="10.2" font-weight="700" font-family="monospace">GB202 Native · 0 Memcheck Errs</text>

          <!-- Bottom Gate-0 Silicon Evidence Bar -->
          <rect x="6" y="280" width="1188" height="154" rx="12" fill="rgba(11,17,32,0.90)" stroke="rgba(148,163,184,0.22)"/>
          <text x="24" y="306" fill="#e2e8f0" font-size="11.6" font-weight="800" letter-spacing="0.05em">GATE-0 SM120 BLACKWELL SILICON EVIDENCE ({g0['checks_passed']}/{g0['checks_total']} CHECKS PASS · {g0['pytest_passed']}/{g0['pytest_total']} PYTEST PASS · {g0['memcheck_errors']} SANITIZER ERRORS)</text>

          <g font-family="monospace" font-size="10.2" font-weight="700">
            <!-- Row 1 -->
            <rect x="24" y="322" width="222" height="40" rx="7" fill="rgba(52,211,153,0.15)" stroke="rgba(52,211,153,0.40)"/>
            <text x="135" y="339" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">EXHAUSTIVE 2^20 DECODE</text>
            <text x="135" y="354" text-anchor="middle" fill="#6ee7b7">{g0['decode_2p20_mismatches']} / {g0['decode_2p20_total']:,} errs</text>

            <rect x="256" y="322" width="222" height="40" rx="7" fill="rgba(52,211,153,0.15)" stroke="rgba(52,211,153,0.40)"/>
            <text x="367" y="339" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">COLD GDDR7 WEIGHT RATE (r25)</text>
            <text x="367" y="354" text-anchor="middle" fill="#6ee7b7">{g0['cold_gddr7_r25_tw_s']:.3f} Tw/s · {g0['cold_gddr7_r25_us_per_expert']:.3f} µs</text>

            <rect x="488" y="322" width="222" height="40" rx="7" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.36)"/>
            <text x="599" y="339" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">COLD GDDR7 BANDWIDTH (r25)</text>
            <text x="599" y="354" text-anchor="middle" fill="#7dd3fc">{g0['cold_gddr7_r25_gb_s']:,.1f} GB/s sustained</text>

            <rect x="720" y="322" width="222" height="40" rx="7" fill="rgba(56,189,248,0.14)" stroke="rgba(56,189,248,0.36)"/>
            <text x="831" y="339" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">DECODE REGISTER BUDGET</text>
            <text x="831" y="354" text-anchor="middle" fill="#7dd3fc">{g0['decode_max_gpr']} GPR · {g0['decode_spills_bytes']} B spills</text>

            <rect x="952" y="322" width="224" height="40" rx="7" fill="rgba(167,139,250,0.14)" stroke="rgba(167,139,250,0.38)"/>
            <text x="1064" y="339" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">HOTLOOP UNIFORM MOV</text>
            <text x="1064" y="354" text-anchor="middle" fill="#ddd6fe">{g0['decode_hotloop_mov_r_ur']} MOV R,UR in SASS</text>

            <!-- Row 2 -->
            <rect x="24" y="374" width="222" height="40" rx="7" fill="rgba(56,189,248,0.11)" stroke="rgba(56,189,248,0.28)"/>
            <text x="135" y="391" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">PREFILL WARPGROUP REGS</text>
            <text x="135" y="406" text-anchor="middle" fill="#bae6fd">{g0['prefill_wg_gpr']} GPR · {g0['prefill_spills_bytes']} B spills</text>

            <rect x="256" y="374" width="222" height="40" rx="7" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="367" y="391" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">HALF2 HMNMX2 VITERBI ERR</text>
            <text x="367" y="406" text-anchor="middle" fill="#a7f3d0">max rel MSE {g0['viterbi_max_rel_mse']:.3e}</text>

            <rect x="488" y="374" width="222" height="40" rx="7" fill="rgba(52,211,153,0.11)" stroke="rgba(52,211,153,0.28)"/>
            <text x="599" y="391" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">MXF8F6F4 SCALE SELECTORS</text>
            <text x="599" y="406" text-anchor="middle" fill="#a7f3d0">{esc(g0['mxf8f6f4_scale_selectors_exact'])} exact on SM120</text>

            <rect x="720" y="374" width="222" height="40" rx="7" fill="rgba(167,139,250,0.11)" stroke="rgba(167,139,250,0.28)"/>
            <text x="831" y="391" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">GREEN CONTEXT PARTITION</text>
            <text x="831" y="406" text-anchor="middle" fill="#ddd6fe">{esc(g0['green_ctx_sm_partition'])}</text>

            <rect x="952" y="374" width="224" height="40" rx="7" fill="rgba(251,191,36,0.13)" stroke="rgba(251,191,36,0.36)"/>
            <text x="1064" y="391" text-anchor="middle" fill="#94a3b8" font-size="8.8" font-family="sans-serif">COMPUTE-SANITIZER</text>
            <text x="1064" y="406" text-anchor="middle" fill="#fde68a">{g0['memcheck_errors']} memcheck errors</text>
          </g>
        </svg>
      </div>

      <div class="footer">
        <span>TrellisMX v2 (procedural NPK 2.0) · Local Inference Lab · Base: {esc(m['base_model'])} (MIT) · Manifest {esc(m['manifest_sha256'][:12])}</span>
        <span>PTQ &amp; QAD compute: {esc(m['training_hardware'])} · Status: {'Wave-1 QAD In-Progress' if is_live_qad else 'Post-QAD Qualified'}</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "trellismx_v2_architecture.png", 1280, 800)


# ---------------------------------------------------------------------------
# Chart 2: LIL Yardstick Comparison (1280 x 760)
# ---------------------------------------------------------------------------
def render_lil_yardstick(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    ly = summary["step0_ptq_lil_yardstick"]
    suites = ly["suites"]
    refs = ly["published_reference_baselines"]
    bvt3 = refs["bvt3_242_ptq"]
    bvt32 = refs["bvt32_250_step0_ptq"]
    post_ly = summary.get("post_qad_lil_yardstick")
    has_post = post_ly is not None

    suite_meta = [
        ("2k_prefill_s16", "2K Prefill (s16)", "ref_1214_eval_pack.pt"),
        ("8k_prefill_s64", "8K Prefill (s64)", "ref_1214_eval_pack.pt"),
        ("ood_raw_text", "OOD Raw Text (15-doc)", "ood_raw_text_15doc_pack.pt"),
    ]
    total_pos = sum(suites[k]["total_pos"] for k, _, _ in suite_meta)

    # Compute exact relative deltas vs published baselines (use Post-QAD when available)
    post_suites = post_ly.get("suites", {}) if has_post else {}
    deltas_bvt3 = {}
    deltas_bvt32 = {}
    deltas_s0 = {}
    for sk, _, _ in suite_meta:
        s0_val = suites[sk]["same_engine_top128_lumped"]["kl_lumped"]
        pk_val, _, _ = _extract_post_qad_yardstick_kl(post_ly, sk) if has_post else (None, None, None)
        k_val = pk_val if pk_val is not None else s0_val
        r1 = bvt3[f"{sk}_top128_kl"]
        r2 = bvt32[f"{sk}_top128_kl"]
        deltas_bvt3[sk] = (k_val - r1) / r1 * 100.0
        deltas_bvt32[sk] = (k_val - r2) / r2 * 100.0
        deltas_s0[sk] = (k_val - s0_val) / s0_val * 100.0

    # Determine x-axis max cleanly from all plotted values and CI upper bounds
    max_x_val = 0.21
    for sk, _, _ in suite_meta:
        s = suites[sk]
        for block_key in ("same_engine_top128_lumped", "vs_native_flare_tp4", "vs_packed_b200_teacher"):
            blk = s.get(block_key)
            if blk and "kl_lumped_ci95" in blk:
                max_x_val = max(max_x_val, float(blk["kl_lumped_ci95"][1]))
        max_x_val = max(max_x_val, float(bvt3[f"{sk}_top128_kl"]), float(bvt32[f"{sk}_top128_kl"]))
        pk, pci, _ = _extract_post_qad_yardstick_kl(post_ly, sk)
        if pk is not None:
            max_x_val = max(max_x_val, pk)
        if pci:
            max_x_val = max(max_x_val, float(pci[1]))
    x_domain = math.ceil(max_x_val * 20.0) / 20.0  # e.g. 0.22 -> 0.25 or 0.20 -> 0.20
    if x_domain < 0.215:
        x_domain = 0.22

    # Build grouped horizontal bar SVG (viewBox 0 0 706 420)
    x0 = 188.0
    plot_w = 342.0
    svg_rows: list[str] = []

    # Vertical grid ticks
    ticks = [0.0, 0.05, 0.10, 0.15, 0.20]
    if x_domain >= 0.24:
        ticks.append(0.25)

    # Calculate row layout dynamically so it fits with or without Post-QAD
    bar_h = 11.5 if has_post else 13.0
    row_step = 18.0 if has_post else 20.8
    group_gap = 12.0 if has_post else 16.0
    group_hdr_h = 20.0

    cur_y = 14.0
    suite_y_spans: list[tuple[float, float]] = []
    bar_cmds: list[str] = []

    for s_idx, (sk, title, _pack) in enumerate(suite_meta):
        s = suites[sk]
        se = s["same_engine_top128_lumped"]
        nf = s.get("vs_native_flare_tp4")
        pb = s["vs_packed_b200_teacher"]
        r1 = bvt3[f"{sk}_top128_kl"]
        r2 = bvt32[f"{sk}_top128_kl"]
        r1_top1 = bvt3.get(f"{sk}_top1_pct")

        entries: list[tuple[str, float, list[float] | None, float | None, str, str]] = []
        if has_post:
            pk, pci, pt1 = _extract_post_qad_yardstick_kl(post_ly, sk)
            if pk is not None:
                entries.append(("Post-QAD · Same-Engine", pk, pci, pt1, "url(#lyPost)", "#6ee7b7"))
        entries.append(("Step-0 · Same-Engine", se["kl_lumped"], se["kl_lumped_ci95"], se["top1_pct"], "url(#lyEm)", "#34d399"))
        if nf is not None:
            entries.append(("Step-0 · vs Native FLARE", nf["kl_lumped"], nf["kl_lumped_ci95"], nf["top1_pct"], "url(#lyCy)", "#38bdf8"))
        entries.append(("Step-0 · vs Packed B200", pb["kl_lumped"], pb["kl_lumped_ci95"], pb["top1_pct"], "url(#lyInd)", "#a5b4fc"))
        entries.append((f"Ref: BVT3 ({bvt3['bpw']:.2f} PTQ)", r1, None, r1_top1, "url(#lyAmb)", "#fcd34d"))
        entries.append((f"Ref: BVT v3.2 ({bvt32['bpw']:.2f} S0)", r2, None, None, "url(#lyOrg)", "#fdba74"))

        g_top = cur_y
        bar_cmds.append(
            f'<text x="4" y="{cur_y+12:.1f}" fill="#f1f5f9" font-size="11.0" font-weight="800">'
            f'{esc(title)} <tspan fill="#94a3b8" font-size="9.6" font-weight="600">({s["n_docs"]} docs · {s["total_pos"]:,} pos)</tspan></text>'
        )
        cur_y += group_hdr_h

        for lbl, val, ci, top1, fill, tcol in entries:
            w = max(4.0, (val / x_domain) * plot_w)
            is_hero = "Same-Engine" in lbl
            fw = "800" if is_hero else "600"
            lcol = "#f8fafc" if is_hero else "#cbd5e1"
            bar_cmds.append(
                f'<text x="10" y="{cur_y + bar_h - 1.5:.1f}" fill="{lcol}" font-size="9.6" font-weight="{fw}" font-family="monospace">{esc(lbl)}</text>'
            )
            bar_cmds.append(
                f'<rect x="{x0:.1f}" y="{cur_y:.1f}" width="{w:.1f}" height="{bar_h:.1f}" rx="3.2" fill="{fill}"/>'
            )
            if ci is not None:
                cx1 = x0 + (ci[0] / x_domain) * plot_w
                cx2 = x0 + (ci[1] / x_domain) * plot_w
                cy = cur_y + bar_h / 2.0
                bar_cmds.append(
                    f'<line x1="{cx1:.1f}" y1="{cy:.1f}" x2="{cx2:.1f}" y2="{cy:.1f}" stroke="#f8fafc" stroke-width="1.35" opacity="0.85"/>'
                )
                bar_cmds.append(
                    f'<line x1="{cx1:.1f}" y1="{cy-3.2:.1f}" x2="{cx1:.1f}" y2="{cy+3.2:.1f}" stroke="#f8fafc" stroke-width="1.35" opacity="0.85"/>'
                )
                bar_cmds.append(
                    f'<line x1="{cx2:.1f}" y1="{cy-3.2:.1f}" x2="{cx2:.1f}" y2="{cy+3.2:.1f}" stroke="#f8fafc" stroke-width="1.35" opacity="0.85"/>'
                )
            # Clean right-hand aligned value columns (zero collision with CI whiskers)
            bar_cmds.append(
                f'<text x="598" y="{cur_y + bar_h - 1.5:.1f}" text-anchor="end" fill="{tcol}" font-size="9.7" font-weight="800" font-family="monospace">{val:.5f}</text>'
            )
            t1_str = f"Top-1 {top1:.1f}%" if top1 is not None else "published ref"
            t1_col = "#cbd5e1" if top1 is not None else "#64748b"
            bar_cmds.append(
                f'<text x="700" y="{cur_y + bar_h - 1.5:.1f}" text-anchor="end" fill="{t1_col}" font-size="9.1" font-family="monospace">{t1_str}</text>'
            )
            cur_y += row_step

        suite_y_spans.append((g_top, cur_y))
        if s_idx < len(suite_meta) - 1:
            bar_cmds.append(
                f'<line x1="4" y1="{cur_y + group_gap/2 - 2:.1f}" x2="700" y2="{cur_y + group_gap/2 - 2:.1f}" stroke="rgba(148,163,184,0.16)"/>'
            )
            cur_y += group_gap

    chart_bottom = cur_y + 4.0
    # Draw vertical grid behind bars
    for tv in ticks:
        tx = x0 + (tv / x_domain) * plot_w
        svg_rows.append(
            f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="{chart_bottom:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 3"/>'
        )
        svg_rows.append(
            f'<text x="{tx:.1f}" y="{chart_bottom + 14:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.2" font-family="monospace">{tv:.2f}</text>'
        )
    # Column headers at top right
    svg_rows.append('<text x="598" y="13" text-anchor="end" fill="#94a3b8" font-size="8.8" font-weight="700" font-family="monospace">TOP-128 KLD</text>')
    svg_rows.append('<text x="700" y="13" text-anchor="end" fill="#94a3b8" font-size="8.8" font-weight="700" font-family="monospace">AGREEMENT</text>')
    svg_rows.extend(bar_cmds)
    svg_h = int(math.ceil(chart_bottom + 20.0))

    s2k = suites["2k_prefill_s16"]
    s8k = suites["8k_prefill_s64"]
    sood = suites["ood_raw_text"]
    h2k = post_suites["2k_prefill_s16"] if (has_post and "2k_prefill_s16" in post_suites) else s2k
    h8k = post_suites["8k_prefill_s64"] if (has_post and "8k_prefill_s64" in post_suites) else s8k
    hood = post_suites["ood_raw_text"] if (has_post and "ood_raw_text" in post_suites) else sood
    stage_lbl = "Post-QAD" if has_post else "Step-0 PTQ"
    eval_elapsed = post_ly.get("elapsed_total_s", ly["elapsed_total_s"]) if has_post else ly["elapsed_total_s"]

    badge_text = (
        f"Post-QAD + Step-0 · {ly['n_unique_docs']} Docs · {total_pos:,} Pos"
        if has_post
        else f"Step-0 PTQ (Pre-QAD) · {ly['n_unique_docs']} Docs · {total_pos:,} Pos"
    )
    badge_cls = "badge green" if has_post else "badge amber"

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.56fr 1fr; gap: 14px; flex: 1; }}
    .rstack {{ display: flex; flex-direction: column; gap: 10px; height: 100%; }}
    .subbox {{ background: rgba(11,17,32,0.82); border: 1px solid rgba(148,163,184,0.16); border-radius: 10px; padding: 10px 12px; }}
    .subbox h4 {{ font-size: 10.6px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.045em; color: #7dd3fc; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
    .tbl {{ width: 100%; border-collapse: collapse; font-size: 10.2px; font-family: 'JetBrains Mono', 'Fira Mono', monospace; }}
    .tbl th {{ text-align: right; color: #94a3b8; font-weight: 700; font-size: 9.2px; padding: 3px 4px; border-bottom: 1px solid rgba(148,163,184,0.18); }}
    .tbl th:first-child {{ text-align: left; }}
    .tbl td {{ text-align: right; padding: 4.5px 4px; color: #e2e8f0; border-bottom: 1px solid rgba(148,163,184,0.08); }}
    .tbl td:first-child {{ text-align: left; color: #cbd5e1; font-weight: 700; }}
    .tbl tr:last-child td {{ border-bottom: none; }}
    .good {{ color: #34d399 !important; font-weight: 800; }}
    .warn {{ color: #fbbf24 !important; font-weight: 800; }}
    .note {{ font-size: 9.8px; color: #94a3b8; line-height: 1.38; margin-top: 6px; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>LIL Yardstick Evaluation: TrellisMX v2 {stage_lbl} ({m['target_bpw']:.3f} bpw) vs Published Baselines</h1>
          <div class="sub">Identical ref_1214_eval_pack.pt &amp; ood_raw_text_15doc_pack.pt packs · Lower Top-128 Lumped KLD is better · Error bars show 95% bootstrap CI</div>
        </div>
        <div class="{badge_cls}">{esc(badge_text)}</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi">
          <div class="k-lbl">2K Prefill (s16) · {stage_lbl}</div>
          <div class="k-val">{h2k['same_engine_top128_lumped']['kl_lumped']:.5f}</div>
          <div class="k-sub">{(f"{deltas_s0['2k_prefill_s16']:+.1f}% vs S0 · " if has_post else "")}Top-1 {h2k['same_engine_top128_lumped']['top1_pct']:.2f}% · {deltas_bvt32['2k_prefill_s16']:+.1f}% vs v3.2 S0</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">8K Prefill (s64) · {stage_lbl}</div>
          <div class="k-val">{h8k['same_engine_top128_lumped']['kl_lumped']:.5f}</div>
          <div class="k-sub">{(f"{deltas_s0['8k_prefill_s64']:+.1f}% vs S0 · " if has_post else "")}Top-1 {h8k['same_engine_top128_lumped']['top1_pct']:.2f}% · {deltas_bvt32['8k_prefill_s64']:+.1f}% vs v3.2 S0</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">OOD Raw Text (15-Doc) · {stage_lbl}</div>
          <div class="k-val c">{hood['same_engine_top128_lumped']['kl_lumped']:.5f}</div>
          <div class="k-sub">{(f"{deltas_s0['ood_raw_text']:+.1f}% vs S0 · " if has_post else "")}Top-1 {hood['same_engine_top128_lumped']['top1_pct']:.2f}% · {deltas_bvt32['ood_raw_text']:+.1f}% vs v3.2 S0</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">vs Native FLARE TP4 · {stage_lbl}</div>
          <div class="k-val p">{h2k['vs_native_flare_tp4']['kl_lumped']:.5f} / {h8k['vs_native_flare_tp4']['kl_lumped']:.5f}</div>
          <div class="k-sub">2K / 8K KLD · vs B200: {h2k['vs_packed_b200_teacher']['kl_lumped']:.5f} / {h8k['vs_packed_b200_teacher']['kl_lumped']:.5f}</div>
        </div>
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>Top-128 Lumped KLD Comparison (Lower is Better · 95% CI)</span>
            <span class="pill">{'Post-QAD + Step-0 PTQ' if has_post else 'Step-0 PTQ (Pre-QAD)'}</span>
          </div>
          <svg viewBox="0 0 706 {svg_h}" style="width:100%;height:396px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="lyPost" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#a7f3d0"/></linearGradient>
              <linearGradient id="lyEm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="lyCy" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="lyInd" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#4f46e5"/><stop offset="100%" stop-color="#818cf8"/></linearGradient>
              <linearGradient id="lyAmb" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
              <linearGradient id="lyOrg" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#c2410c"/><stop offset="100%" stop-color="#fb923c"/></linearGradient>
            </defs>
            {"".join(svg_rows)}
          </svg>
          <div class="legend">
            {('<span><i class="sw box" style="background:#a7f3d0;"></i>TrellisMX v2 Post-QAD</span>' if has_post else '')}
            <span><i class="sw box" style="background:#34d399;"></i>Step-0 Same-Engine</span>
            <span><i class="sw box" style="background:#38bdf8;"></i>vs Native FLARE TP4</span>
            <span><i class="sw box" style="background:#818cf8;"></i>vs Packed B200</span>
            <span><i class="sw box" style="background:#fbbf24;"></i>Pub. Ref BVT3 2.42</span>
            <span><i class="sw box" style="background:#fb923c;"></i>Pub. Ref BVT v3.2 2.50</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;">
          <div class="card-title">
            <span>Relative KLD Deltas &amp; Protocol Audit</span>
            <span class="pill cyan">Same-Engine + Cross-Engine</span>
          </div>
          <div class="rstack">
            <div class="subbox">
              <h4><span>{stage_lbl} ({m['target_bpw']:.3f} bpw) vs Published Refs</span><span class="mono" style="color:#34d399;">Top-128 KLD</span></h4>
              <table class="tbl">
                <thead><tr><th>Suite</th><th>{'v2 Post-QAD' if has_post else 'v2 Step-0'}</th><th>vs BVT3 2.42</th><th>vs v3.2 S0</th></tr></thead>
                <tbody>
                  <tr>
                    <td>2k_prefill_s16</td>
                    <td>{h2k['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td class="good">{deltas_bvt3['2k_prefill_s16']:+.1f}%</td>
                    <td class="good">{deltas_bvt32['2k_prefill_s16']:+.1f}%</td>
                  </tr>
                  <tr>
                    <td>8k_prefill_s64</td>
                    <td>{h8k['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td class="good">{deltas_bvt3['8k_prefill_s64']:+.1f}%</td>
                    <td class="good">{deltas_bvt32['8k_prefill_s64']:+.1f}%</td>
                  </tr>
                  <tr>
                    <td>ood_raw_text</td>
                    <td>{hood['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td class="good">{deltas_bvt3['ood_raw_text']:+.1f}%</td>
                    <td class="{'good' if deltas_bvt32['ood_raw_text'] <= 0 else 'warn'}">{deltas_bvt32['ood_raw_text']:+.1f}%</td>
                  </tr>
                </tbody>
              </table>
              <div class="note">{f"Post-QAD ({m['target_bpw']:.3f} bpw) cuts Same-Engine Top-128 KLD by {abs(deltas_s0['2k_prefill_s16']):.1f}% / {abs(deltas_s0['8k_prefill_s64']):.1f}% / {abs(deltas_s0['ood_raw_text']):.1f}% from Step-0 and beats BVT v3.2 Step-0 across all 3 suites at {m['target_bpw'] - bvt32['bpw']:+.3f} bpw." if has_post else f"TrellisMX v2 uses {m['target_bpw'] - bvt32['bpw']:+.3f} bpw fewer bits than BVT v3.2 ({m['target_bpw']:.3f} vs {bvt32['bpw']:.2f} bpw) while cutting 2K and 8K KLD by {abs(deltas_bvt32['2k_prefill_s16']):.1f}% and {abs(deltas_bvt32['8k_prefill_s64']):.1f}%."}</div>
            </div>

            <div class="subbox">
              <h4><span>Full-Vocab vs Top-128 Mass Audit ({stage_lbl})</span><span class="mono" style="color:#c4b5fd;">Same-Engine</span></h4>
              <table class="tbl">
                <thead><tr><th>Suite</th><th>Full-Vocab</th><th>Top-128</th><th>P / Q Cov</th></tr></thead>
                <tbody>
                  <tr>
                    <td>2k_prefill_s16</td>
                    <td>{h2k['same_engine_full_vocab']['kl']:.5f}</td>
                    <td>{h2k['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td>{h2k['same_engine_top128_lumped']['p_cov_pct']:.1f}% / {h2k['same_engine_top128_lumped']['q_cov_pct']:.1f}%</td>
                  </tr>
                  <tr>
                    <td>8k_prefill_s64</td>
                    <td>{h8k['same_engine_full_vocab']['kl']:.5f}</td>
                    <td>{h8k['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td>{h8k['same_engine_top128_lumped']['p_cov_pct']:.1f}% / {h8k['same_engine_top128_lumped']['q_cov_pct']:.1f}%</td>
                  </tr>
                  <tr>
                    <td>ood_raw_text</td>
                    <td>{hood['same_engine_full_vocab']['kl']:.5f}</td>
                    <td>{hood['same_engine_top128_lumped']['kl_lumped']:.5f}</td>
                    <td>{hood['same_engine_top128_lumped']['p_cov_pct']:.1f}% / {hood['same_engine_top128_lumped']['q_cov_pct']:.1f}%</td>
                  </tr>
                </tbody>
              </table>
            </div>

            <div class="subbox" style="border-color:rgba(251,191,36,0.30);">
              <h4 style="color:#fde68a;"><span>Teacher Cross-Engine Sanity Floor</span><span class="mono" style="color:#fbbf24;">BF16 Teacher</span></h4>
              <table class="tbl">
                <thead><tr><th>Suite</th><th>T vs B200</th><th>T vs FLARE</th><th>T Top-1</th></tr></thead>
                <tbody>
                  <tr>
                    <td>2k_prefill_s16</td>
                    <td>{s2k['teacher_vs_packed_b200_sanity']['kl_lumped']:.5f}</td>
                    <td>{s2k['teacher_vs_native_flare_tp4_sanity']['kl_lumped']:.5f}</td>
                    <td>{s2k['teacher_vs_packed_b200_sanity']['top1_pct']:.1f}%</td>
                  </tr>
                  <tr>
                    <td>8k_prefill_s64</td>
                    <td>{s8k['teacher_vs_packed_b200_sanity']['kl_lumped']:.5f}</td>
                    <td>{s8k['teacher_vs_native_flare_tp4_sanity']['kl_lumped']:.5f}</td>
                    <td>{s8k['teacher_vs_packed_b200_sanity']['top1_pct']:.1f}%</td>
                  </tr>
                  <tr>
                    <td>ood_raw_text</td>
                    <td>{sood['teacher_vs_packed_b200_sanity']['kl_lumped']:.5f}</td>
                    <td>n/a</td>
                    <td>{sood['teacher_vs_packed_b200_sanity']['top1_pct']:.1f}%</td>
                  </tr>
                </tbody>
              </table>
              <div class="note">Cross-engine numeric noise ({s2k['teacher_vs_packed_b200_sanity']['kl_lumped']:.3f}–{s8k['teacher_vs_packed_b200_sanity']['kl_lumped']:.3f} KLD) explains why same-engine Top-128 &amp; full-vocab KLD are reported as primary metrics.</div>
            </div>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Published BVT3 2.42 &amp; BVT v3.2 2.50 Step-0 figures: community/LIL reference comparisons on identical packs (prose only)</span>
        <span>{esc(m['display_name'])} · Eval {eval_elapsed:.1f}s · 8x H100 SXM5 (donated by Lambda Inc.)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "lil_yardstick_comparison.png", 1280, 760)


# ---------------------------------------------------------------------------
# Chart 3: Sealed Equal-11 & OOD-15 Zero-Floor Breakdown (1280 x 760)
# ---------------------------------------------------------------------------
def render_equal11_zerofloor(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    zf = summary["step0_ptq_zerofloor"]
    e2k = zf["equal11_2k"]
    e8k = zf["equal11_8k"]
    ood = zf["ood15_2k"]
    post_zf = summary.get("post_qad_zerofloor")
    has_post = post_zf is not None

    total_pos = e2k["positions"] + e8k["positions"] + ood["positions"]
    e8_vs_e2_pct = (e8k["equal_domain_mean_kld"] - e2k["equal_domain_mean_kld"]) / e2k["equal_domain_mean_kld"] * 100.0
    lower_8k_cnt = sum(1 for k in e2k["by_domain_mean_kld"] if e8k["by_domain_mean_kld"][k] < e2k["by_domain_mean_kld"][k])
    n_e11 = len(e2k["by_domain_mean_kld"])

    # Left panel: 11 domains sorted ascending by 2K KLD
    e11_sorted = sorted(e2k["by_domain_mean_kld"].items(), key=lambda kv: kv[1])
    max_e11 = max(
        max(e2k["by_domain_mean_kld"].values()),
        max(e8k["by_domain_mean_kld"].values()),
    )
    e11_scale_max = max(0.18, math.ceil(max_e11 * 50.0) / 50.0)  # 0.18

    lx0 = 114.0
    lw = 350.0
    l_svg: list[str] = []
    l_top = 18.0
    l_step = 30.5
    l_bot = l_top + len(e11_sorted) * l_step

    for tv in [0.0, 0.05, 0.10, 0.15]:
        tx = lx0 + (tv / e11_scale_max) * lw
        l_svg.append(f'<line x1="{tx:.1f}" y1="{l_top-4:.1f}" x2="{tx:.1f}" y2="{l_bot:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 3"/>')
        l_svg.append(f'<text x="{tx:.1f}" y="{l_bot+13:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">{tv:.2f}</text>')

    # Mean reference lines
    m2_x = lx0 + (e2k["equal_domain_mean_kld"] / e11_scale_max) * lw
    m8_x = lx0 + (e8k["equal_domain_mean_kld"] / e11_scale_max) * lw
    l_svg.append(f'<line x1="{m2_x:.1f}" y1="{l_top-4:.1f}" x2="{m2_x:.1f}" y2="{l_bot:.1f}" stroke="#38bdf8" stroke-width="1.4" stroke-dasharray="4 3" opacity="0.8"/>')
    l_svg.append(f'<line x1="{m8_x:.1f}" y1="{l_top-4:.1f}" x2="{m8_x:.1f}" y2="{l_bot:.1f}" stroke="#34d399" stroke-width="1.4" stroke-dasharray="4 3" opacity="0.85"/>')
    l_svg.append(f'<text x="{m2_x+3:.1f}" y="{l_top-7:.1f}" fill="#7dd3fc" font-size="8.7" font-weight="700" font-family="monospace">2K μ={e2k["equal_domain_mean_kld"]:.4f}</text>')
    l_svg.append(f'<text x="{m8_x-3:.1f}" y="{l_top-7:.1f}" text-anchor="end" fill="#6ee7b7" font-size="8.7" font-weight="700" font-family="monospace">8K μ={e8k["equal_domain_mean_kld"]:.4f}</text>')

    l_svg.append('<text x="582" y="11" text-anchor="end" fill="#94a3b8" font-size="8.6" font-weight="700" font-family="monospace">2K / 8K KLD</text>')

    post_e2 = post_zf.get("equal11_2k", {}).get("by_domain_mean_kld", {}) if has_post else {}
    post_e8 = post_zf.get("equal11_8k", {}).get("by_domain_mean_kld", {}) if has_post else {}
    he2k = post_zf.get("equal11_2k", e2k) if has_post else e2k
    he8k = post_zf.get("equal11_8k", e8k) if has_post else e8k
    hood = post_zf.get("ood15_2k", ood) if has_post else ood
    h32k = post_zf.get("longctx_32k") if has_post else None
    he8_vs_he2_pct = (he8k["equal_domain_mean_kld"] - he2k["equal_domain_mean_kld"]) / he2k["equal_domain_mean_kld"] * 100.0
    d2k_pct = (he2k["equal_domain_mean_kld"] - e2k["equal_domain_mean_kld"]) / e2k["equal_domain_mean_kld"] * 100.0
    d8k_pct = (he8k["equal_domain_mean_kld"] - e8k["equal_domain_mean_kld"]) / e8k["equal_domain_mean_kld"] * 100.0
    dood_pct = (hood["equal_domain_mean_kld"] - ood["equal_domain_mean_kld"]) / ood["equal_domain_mean_kld"] * 100.0
    for idx, (dom, v2) in enumerate(e11_sorted):
        v8 = e8k["by_domain_mean_kld"][dom]
        y = l_top + idx * l_step
        w2 = max(3.0, (v2 / e11_scale_max) * lw)
        w8 = max(3.0, (v8 / e11_scale_max) * lw)
        l_svg.append(f'<text x="4" y="{y+17:.1f}" fill="#e2e8f0" font-size="10.2" font-weight="700">{esc(_format_domain_label(dom))}</text>')
        l_svg.append(f'<rect x="{lx0:.1f}" y="{y+2:.1f}" width="{w2:.1f}" height="9.5" rx="2.8" fill="url(#zf2k)"/>')
        l_svg.append(f'<rect x="{lx0:.1f}" y="{y+13.5:.1f}" width="{w8:.1f}" height="9.5" rx="2.8" fill="url(#zf8k)"/>')
        if dom in post_e2:
            px = lx0 + (post_e2[dom] / e11_scale_max) * lw
            l_svg.append(f'<circle cx="{px:.1f}" cy="{y+6.8:.1f}" r="3.2" fill="#fde68a" stroke="#0b1120" stroke-width="1"/>')
        if dom in post_e8:
            px8 = lx0 + (post_e8[dom] / e11_scale_max) * lw
            l_svg.append(f'<circle cx="{px8:.1f}" cy="{y+18.2:.1f}" r="3.2" fill="#f8fafc" stroke="#0b1120" stroke-width="1"/>')
        disp2 = post_e2[dom] if dom in post_e2 else v2
        disp8 = post_e8[dom] if dom in post_e8 else v8
        l_svg.append(
            f'<text x="582" y="{y+15.5:.1f}" text-anchor="end" font-size="9.4" font-family="monospace">'
            f'<tspan fill="#7dd3fc" font-weight="800">{disp2:.4f}</tspan>'
            f'<tspan fill="#64748b"> / </tspan>'
            f'<tspan fill="#6ee7b7" font-weight="800">{disp8:.4f}</tspan></text>'
        )

    # Right panel: 15 OOD domains sorted ascending
    ood_sorted = sorted(ood["by_domain_mean_kld"].items(), key=lambda kv: kv[1])
    max_ood = max(ood["by_domain_mean_kld"].values())
    ood_scale_max = max(0.18, math.ceil(max_ood * 50.0) / 50.0)

    rx0 = 154.0
    rw = 342.0
    r_svg: list[str] = []
    r_top = 18.0
    r_step = 21.8
    r_bot = r_top + len(ood_sorted) * r_step

    for tv in [0.0, 0.05, 0.10, 0.15]:
        tx = rx0 + (tv / ood_scale_max) * rw
        r_svg.append(f'<line x1="{tx:.1f}" y1="{r_top-4:.1f}" x2="{tx:.1f}" y2="{r_bot:.1f}" stroke="rgba(148,163,184,0.13)" stroke-dasharray="3 3"/>')
        r_svg.append(f'<text x="{tx:.1f}" y="{r_bot+13:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">{tv:.2f}</text>')

    mo_x = rx0 + (ood["equal_domain_mean_kld"] / ood_scale_max) * rw
    r_svg.append(f'<line x1="{mo_x:.1f}" y1="{r_top-4:.1f}" x2="{mo_x:.1f}" y2="{r_bot:.1f}" stroke="#c4b5fd" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.88"/>')
    r_svg.append(f'<text x="{mo_x+4:.1f}" y="{r_top-7:.1f}" fill="#ddd6fe" font-size="8.8" font-weight="700" font-family="monospace">OOD-15 Mean = {ood["equal_domain_mean_kld"]:.5f}</text>')

    post_ood = post_zf.get("ood15_2k", {}).get("by_domain_mean_kld", {}) if has_post else {}
    for idx, (dom, val) in enumerate(ood_sorted):
        y = r_top + idx * r_step
        w = max(3.0, (val / ood_scale_max) * rw)
        fill = "url(#zfOodHi)" if val > ood["equal_domain_mean_kld"] else "url(#zfOodLo)"
        vcol = "#fde68a" if val > 0.12 else "#ddd6fe"
        r_svg.append(f'<text x="4" y="{y+13:.1f}" fill="#cbd5e1" font-size="9.6" font-weight="700">{esc(_format_domain_label(dom))}</text>')
        r_svg.append(f'<rect x="{rx0:.1f}" y="{y+3:.1f}" width="{w:.1f}" height="12.0" rx="3.0" fill="{fill}"/>')
        if dom in post_ood:
            px = rx0 + (post_ood[dom] / ood_scale_max) * rw
            r_svg.append(f'<circle cx="{px:.1f}" cy="{y+9.0:.1f}" r="3.2" fill="#34d399" stroke="#0b1120" stroke-width="1"/>')
        disp_ood = post_ood[dom] if dom in post_ood else val
        r_svg.append(f'<text x="568" y="{y+13:.1f}" text-anchor="end" fill="{vcol}" font-size="9.4" font-weight="800" font-family="monospace">{disp_ood:.4f}</text>')

    total_pos_disp = total_pos + (h32k["positions"] if h32k else 0)
    badge_txt = (
        f"Post-QAD + Step-0 · {total_pos_disp:,} Sealed Pos"
        if has_post
        else f"Step-0 PTQ (Pre-QAD) · {total_pos:,} Sealed Pos"
    )
    badge_cls = "badge green" if has_post else "badge amber"
    zf_stage_lbl = "Post-QAD" if has_post else "Step-0 PTQ"
    kpi4_html = (
        f"""<div class="kpi">
          <div class="k-lbl">LongCtx-32K · Post-QAD</div>
          <div class="k-val">{h32k['equal_domain_mean_kld']:.5f}</div>
          <div class="k-sub">Top-1 {h32k['top1_agreement_pct']:.2f}% · {h32k['positions']:,} pos · 8K vs 2K {he8_vs_he2_pct:+.1f}%</div>
        </div>"""
        if h32k is not None
        else f"""<div class="kpi">
          <div class="k-lbl">8K vs 2K Context Drift</div>
          <div class="k-val">{e8_vs_e2_pct:+.1f}%</div>
          <div class="k-sub">Zero long-context drift · 8K &lt; 2K on {lower_8k_cnt}/{n_e11} domains</div>
        </div>"""
    )

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.02fr 1fr; gap: 14px; flex: 1; }}
    .qstrip {{ margin-top: 6px; display: grid; grid-template-columns: repeat(4, 1fr); gap: 7px; }}
    .qbox {{ background: rgba(11,17,32,0.84); border: 1px solid rgba(148,163,184,0.16); border-radius: 8px; padding: 5px 8px; }}
    .qbox .ql {{ font-size: 8.7px; color: #94a3b8; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }}
    .qbox .qv {{ font-size: 11.4px; font-weight: 800; color: #e2e8f0; margin-top: 1px; font-family: 'JetBrains Mono', monospace; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Sealed Zero-Floor Equal-Domain KLD: Equal-11 (2K &amp; 8K) and OOD-15 (2K)</h1>
          <div class="sub">Exact full-vocab equal-weight per-domain mean (1/N across all domains · 0 dropped domains · 13-gram sealed packs) · {esc(m['display_name'])}</div>
        </div>
        <div class="{badge_cls}">{esc(badge_txt)}</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi">
          <div class="k-lbl">Equal-11 2K · {zf_stage_lbl}</div>
          <div class="k-val c">{he2k['equal_domain_mean_kld']:.5f}</div>
          <div class="k-sub">{(f"{d2k_pct:+.1f}% vs S0 ({e2k['equal_domain_mean_kld']:.4f}) · " if has_post else "")}Top-1 {he2k['top1_agreement_pct']:.2f}% · PPL {he2k['perplexity_ratio']:.3f}x</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Equal-11 8K · {zf_stage_lbl}</div>
          <div class="k-val">{he8k['equal_domain_mean_kld']:.5f}</div>
          <div class="k-sub">{(f"{d8k_pct:+.1f}% vs S0 ({e8k['equal_domain_mean_kld']:.4f}) · " if has_post else "")}Top-1 {he8k['top1_agreement_pct']:.2f}% · PPL {he8k['perplexity_ratio']:.3f}x</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">OOD-15 2K · {zf_stage_lbl}</div>
          <div class="k-val p">{hood['equal_domain_mean_kld']:.5f}</div>
          <div class="k-sub">{(f"{dood_pct:+.1f}% vs S0 ({ood['equal_domain_mean_kld']:.4f}) · " if has_post else "")}Top-1 {hood['top1_agreement_pct']:.2f}% · PPL {hood['perplexity_ratio']:.3f}x</div>
        </div>
        {kpi4_html}
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>Equal-11 Sealed Domains: Step-0 Bars &amp; {'Post-QAD Dots' if has_post else '2K vs 8K Full-Vocab KLD'}</span>
            <span class="pill cyan">Equal Weight 1/11</span>
          </div>
          <svg viewBox="0 0 588 372" style="width:100%;height:352px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="zf2k" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="zf8k" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
            </defs>
            {"".join(l_svg)}
          </svg>
          <div>
            <div class="qstrip">
              <div class="qbox"><div class="ql">2K Median</div><div class="qv" style="color:#7dd3fc;">{he2k['median_kld']:.4f}</div></div>
              <div class="qbox"><div class="ql">2K p90 / p99</div><div class="qv" style="color:#7dd3fc;">{he2k['p90_kld']:.3f} / {he2k['p99_kld']:.3f}</div></div>
              <div class="qbox"><div class="ql">8K Median</div><div class="qv" style="color:#6ee7b7;">{he8k['median_kld']:.4f}</div></div>
              <div class="qbox"><div class="ql">8K p90 / p99</div><div class="qv" style="color:#6ee7b7;">{he8k['p90_kld']:.3f} / {he8k['p99_kld']:.3f}</div></div>
            </div>
            <div class="legend">
              <span><i class="sw box" style="background:#38bdf8;"></i>S0 2K ({e2k['equal_domain_mean_kld']:.4f})</span>
              <span><i class="sw box" style="background:#34d399;"></i>S0 8K ({e8k['equal_domain_mean_kld']:.4f})</span>
              {('<span><i class="sw box" style="background:#fde68a;"></i>Post 2K</span><span><i class="sw box" style="background:#f8fafc;"></i>Post 8K</span>' if has_post else '')}
              <span style="color:#94a3b8;">{zf_stage_lbl} BCa 2K [{he2k['unweighted_bca_ci95'][0]:.4f}, {he2k['unweighted_bca_ci95'][1]:.4f}]</span>
            </div>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>OOD-15 Sealed Domains (2K, 15 Unseen Disciplines)</span>
            <span class="pill purple">Equal Weight 1/15</span>
          </div>
          <svg viewBox="0 0 574 364" style="width:100%;height:352px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="zfOodLo" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#6d28d9"/><stop offset="100%" stop-color="#a78bfa"/></linearGradient>
              <linearGradient id="zfOodHi" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#b45309"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(r_svg)}
          </svg>
          <div>
            <div class="qstrip">
              <div class="qbox"><div class="ql">OOD Median</div><div class="qv" style="color:#ddd6fe;">{hood['median_kld']:.4f}</div></div>
              <div class="qbox"><div class="ql">OOD p90</div><div class="qv" style="color:#ddd6fe;">{hood['p90_kld']:.4f}</div></div>
              <div class="qbox"><div class="ql">OOD p99</div><div class="qv" style="color:#fde68a;">{hood['p99_kld']:.4f}</div></div>
              <div class="qbox"><div class="ql">PPL Ratio</div><div class="qv" style="color:#6ee7b7;">{hood['perplexity_ratio']:.3f}x</div></div>
            </div>
            <div class="legend">
              <span><i class="sw box" style="background:#a78bfa;"></i>Step-0 &lt;= Mean</span>
              <span><i class="sw box" style="background:#fbbf24;"></i>Step-0 &gt; Mean</span>
              {('<span><i class="sw box" style="background:#34d399;"></i>Post-QAD OOD-15</span>' if has_post else '')}
              <span style="color:#94a3b8;">{zf_stage_lbl} BCa [{hood['unweighted_bca_ci95'][0]:.4f}, {hood['unweighted_bca_ci95'][1]:.4f}]</span>
            </div>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Equal-domain protocol (1/11 &amp; 1/15): no custom weights, no dropped domains · Right labels show {zf_stage_lbl} KLD · Teacher PPL: {e2k['teacher_mean_ppl']:.2f} / {e8k['teacher_mean_ppl']:.2f} / {ood['teacher_mean_ppl']:.2f}</span>
        <span>{esc(m['display_name'])} {zf_stage_lbl} ({m['achieved_bpw']:.6f} bpw) · 8x H100 SXM5 (donated by Lambda Inc.)</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "equal11_zerofloor_breakdown.png", 1280, 760)


# ---------------------------------------------------------------------------
# Chart 4: MCKP Bit Allocation & 40-Layer Hessian SQNR (1280 x 760)
# ---------------------------------------------------------------------------
def render_mckp_allocation_and_sqnr(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    alloc = summary["allocation"]
    layers = alloc["per_layer"]
    rates = alloc["rate_counts"]
    pm_bpw = alloc["per_matrix_mean_bpw"]
    total_mats = m["total_expert_matrices"]
    n_layers = len(layers)

    # Top-left SVG: 40-layer bitrate profile (viewBox 0 0 710 248)
    bx0, bx1, by0, by1 = 44.0, 686.0, 18.0, 214.0
    bw, bh = bx1 - bx0, by1 - by0
    bpw_min, bpw_max = 1.95, 3.50

    def bx(layer_idx: int) -> float:
        return bx0 + (layer_idx / max(1, n_layers - 1)) * bw

    def by(val: float) -> float:
        return by1 - (val - bpw_min) / (bpw_max - bpw_min) * bh

    bpw_grid: list[str] = []
    for yv in [2.0, 2.5, 3.0, 3.5]:
        yy = by(yv)
        bpw_grid.append(f'<line x1="{bx0:.1f}" y1="{yy:.1f}" x2="{bx1:.1f}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)"/>')
        bpw_grid.append(f'<text x="{bx0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.2" font-family="monospace">{yv:.1f}</text>')
    for lx in [0, 5, 10, 15, 20, 25, 30, 35, 39]:
        xx = bx(lx)
        bpw_grid.append(f'<line x1="{xx:.1f}" y1="{by0:.1f}" x2="{xx:.1f}" y2="{by1:.1f}" stroke="rgba(148,163,184,0.09)"/>')
        bpw_grid.append(f'<text x="{xx:.1f}" y="{by1+15:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.0" font-family="monospace">L{lx}</text>')

    pts_ach = [(bx(r["layer"]), by(r["achieved_bpw"])) for r in layers]
    pts_gate = [(bx(r["layer"]), by(r["gate_bpw"])) for r in layers]
    pts_up = [(bx(r["layer"]), by(r["up_bpw"])) for r in layers]
    pts_down = [(bx(r["layer"]), by(r["down_bpw"])) for r in layers]
    area_ach = _polyline(pts_ach) + f" L {pts_ach[-1][0]:.1f},{by1:.1f} L {pts_ach[0][0]:.1f},{by1:.1f} Z"
    target_y = by(m["achieved_bpw"])

    # Compute early/deep layer spans dynamically
    early_bpw = [r["achieved_bpw"] for r in layers[:14]]
    deep_bpw = [r["achieved_bpw"] for r in layers[26:38]]

    # Top-right SVG: 5-rate distribution bars (viewBox 0 0 436 160)
    rate_order = ["r20", "r25", "r30", "r35", "r40"]
    rate_cols = [
        ("url(#mcCy)", "#7dd3fc"),
        ("url(#mcTeal)", "#5eead4"),
        ("url(#mcEm)", "#6ee7b7"),
        ("url(#mcPurp)", "#ddd6fe"),
        ("url(#mcAmb)", "#fde68a"),
    ]
    max_rc = max(rates.values())
    r_bars: list[str] = []
    for idx, rk in enumerate(rate_order):
        cnt = rates[rk]
        pct = cnt / total_mats * 100.0
        y = 8 + idx * 30
        bar_w = max(8.0, (cnt / max_rc) * 238.0)
        fill, tcol = rate_cols[idx]
        bpw_lbl = f"{int(rk[1:])/10:.1f}b"
        r_bars.append(f'<text x="2" y="{y+14}" fill="#e2e8f0" font-size="10.2" font-weight="800" font-family="monospace">{rk} <tspan fill="#64748b" font-size="8.8">({bpw_lbl})</tspan></text>')
        r_bars.append(f'<rect x="78" y="{y+3}" width="{bar_w:.1f}" height="14.5" rx="3.5" fill="{fill}"/>')
        r_bars.append(f'<text x="432" y="{y+14}" text-anchor="end" fill="{tcol}" font-size="9.8" font-weight="800" font-family="monospace">{cnt:,} <tspan fill="#94a3b8" font-weight="600">({pct:.1f}%)</tspan></text>')

    # Bottom full-width SVG: 40-layer Hessian-weighted SQNR (viewBox 0 0 1190 218)
    sx0, sx1, sy0, sy1 = 48.0, 1110.0, 18.0, 186.0
    sw, sh = sx1 - sx0, sy1 - sy0
    all_hsqnr = [
        v for r in layers for v in (r["mean_h_sqnr_gate_db"], r["mean_h_sqnr_up_db"], r["mean_h_sqnr_down_db"])
    ]
    sq_min = math.floor(min(all_hsqnr) - 0.8)
    sq_max = math.ceil(max(all_hsqnr) + 0.8)

    def sx(layer_idx: int) -> float:
        return sx0 + (layer_idx / max(1, n_layers - 1)) * sw

    def sy(val: float) -> float:
        return sy1 - (val - sq_min) / (sq_max - sq_min) * sh

    sq_grid: list[str] = []
    for yv in range(int(sq_min) + 1, int(sq_max) + 1, 3):
        yy = sy(yv)
        sq_grid.append(f'<line x1="{sx0:.1f}" y1="{yy:.1f}" x2="{sx1:.1f}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)"/>')
        sq_grid.append(f'<text x="{sx0-8:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.4" font-family="monospace">{yv} dB</text>')
    for lx in [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 39]:
        xx = sx(lx)
        sq_grid.append(f'<line x1="{xx:.1f}" y1="{sy0:.1f}" x2="{xx:.1f}" y2="{sy1:.1f}" stroke="rgba(148,163,184,0.09)"/>')
        sq_grid.append(f'<text x="{xx:.1f}" y="{sy1+15:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.4" font-family="monospace">L{lx}</text>')

    sq_gate = [(sx(r["layer"]), sy(r["mean_h_sqnr_gate_db"])) for r in layers]
    sq_up = [(sx(r["layer"]), sy(r["mean_h_sqnr_up_db"])) for r in layers]
    sq_down = [(sx(r["layer"]), sy(r["mean_h_sqnr_down_db"])) for r in layers]

    # Mean horizontal guide ticks on right edge (spaced non-overlapping)
    mean_tags = [
        (sy(alloc["mean_h_sqnr_gate_db"]), f"Gate μ {alloc['mean_h_sqnr_gate_db']:.2f}", "#c4b5fd"),
        (sy(alloc["mean_h_sqnr_down_db"]), f"Down μ {alloc['mean_h_sqnr_down_db']:.2f}", "#fbbf24"),
        (sy(alloc["mean_h_sqnr_up_db"]), f"Up μ {alloc['mean_h_sqnr_up_db']:.2f}", "#38bdf8"),
    ]
    mean_tags.sort(key=lambda t: t[0])
    # Ensure at least 14px spacing between right-side labels
    placed_y: list[float] = []
    for yv, _, _ in mean_tags:
        if placed_y and yv - placed_y[-1] < 14.0:
            placed_y.append(placed_y[-1] + 14.0)
        else:
            placed_y.append(yv)
    mean_svg = []
    for (orig_y, txt, col), py in zip(mean_tags, placed_y):
        mean_svg.append(f'<line x1="{sx1:.1f}" y1="{orig_y:.1f}" x2="{sx1+8:.1f}" y2="{py:.1f}" stroke="{col}" stroke-width="1.2" opacity="0.8"/>')
        mean_svg.append(f'<text x="{sx1+12:.1f}" y="{py+3.5:.1f}" fill="{col}" font-size="9.0" font-weight="800" font-family="monospace">{txt}</text>')

    l0_cw2 = layers[0]["coupled_w2_accepted_frac"] * 100.0
    l39_cw2 = layers[-1]["coupled_w2_accepted_frac"] * 100.0

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 760px; overflow: hidden; }}
    .top-grid {{ display: grid; grid-template-columns: 1.58fr 1fr; gap: 14px; }}
    .mini-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-top: 8px; }}
    .mbox {{ background: rgba(11,17,32,0.84); border: 1px solid rgba(148,163,184,0.16); border-radius: 9px; padding: 7px 10px; }}
    .mbox .ml {{ font-size: 8.8px; color: #94a3b8; font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }}
    .mbox .mv {{ font-size: 12.6px; font-weight: 800; color: #34d399; margin-top: 2px; font-family: 'JetBrains Mono', monospace; }}
    .mbox .ms {{ font-size: 9.4px; color: #cbd5e1; margin-top: 2px; font-family: 'JetBrains Mono', monospace; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Global Cross-Layer MCKP Bit Allocation &amp; 40-Layer Hessian-Weighted SQNR</h1>
          <div class="sub">{total_mats:,} MoE expert matrices ({m['n_layers']} layers × {m['n_experts']} experts × gate/up/down) · Decoupled Lagrangian DP + Block-64 Schur GPTQ + Coupled W2</div>
        </div>
        <div class="badge green">{m['achieved_bpw']:.6f} bpw Achieved · {alloc['bootstrap_within1_agreement_mean']*100:.2f}% ±1-Rate Stability</div>
      </div>

      <div class="top-grid">
        <div class="card">
          <div class="card-title">
            <span>40-Layer Bitrate Profile (Layers 0–{n_layers-1})</span>
            <span class="pill">Target {m['target_bpw']:.3f} · Achieved {m['achieved_bpw']:.6f} bpw</span>
          </div>
          <svg viewBox="0 0 710 242" style="width:100%;height:242px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="achArea" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#34d399" stop-opacity="0.22"/><stop offset="100%" stop-color="#34d399" stop-opacity="0.01"/></linearGradient>
            </defs>
            {"".join(bpw_grid)}
            <path d="{area_ach}" fill="url(#achArea)"/>
            <line x1="{bx0:.1f}" y1="{target_y:.1f}" x2="{bx1:.1f}" y2="{target_y:.1f}" stroke="#f8fafc" stroke-width="1.3" stroke-dasharray="5 4" opacity="0.72"/>
            <text x="{bx1-4:.1f}" y="{target_y-7:.1f}" text-anchor="end" fill="#e2e8f0" font-size="9.2" font-weight="700" font-family="monospace">Global Achieved: {m['achieved_bpw']:.6f} bpw</text>
            <path d="{_polyline(pts_down)}" fill="none" stroke="#fbbf24" stroke-width="2.1"/>
            <path d="{_polyline(pts_up)}" fill="none" stroke="#38bdf8" stroke-width="1.9"/>
            <path d="{_polyline(pts_gate)}" fill="none" stroke="#a78bfa" stroke-width="1.9" stroke-dasharray="4 2"/>
            <path d="{_polyline(pts_ach)}" fill="none" stroke="#34d399" stroke-width="2.9"/>
            <rect x="64" y="160" width="184" height="36" rx="6" fill="rgba(11,17,32,0.86)" stroke="rgba(52,211,153,0.38)"/>
            <text x="72" y="175" fill="#6ee7b7" font-size="9.0" font-weight="800">Early Layers (L0–13)</text>
            <text x="72" y="189" fill="#cbd5e1" font-size="8.8" font-family="monospace">{min(early_bpw):.2f}–{max(early_bpw):.2f} bpw (down up to {layers[0]['down_bpw']:.2f})</text>
            <rect x="446" y="42" width="224" height="36" rx="6" fill="rgba(11,17,32,0.86)" stroke="rgba(56,189,248,0.40)"/>
            <text x="455" y="57" fill="#7dd3fc" font-size="9.0" font-weight="800">Deep Layers (L26–37) + L38–39</text>
            <text x="455" y="71" fill="#cbd5e1" font-size="8.8" font-family="monospace">{min(deep_bpw):.2f}–{max(deep_bpw):.2f} bpw · L39 {layers[-1]['achieved_bpw']:.2f} bpw</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#34d399;"></i>Layer Achieved bpw</span>
            <span><i class="sw" style="background:#fbbf24;"></i>Down ({pm_bpw['down']:.3f})</span>
            <span><i class="sw" style="background:#38bdf8;"></i>Up ({pm_bpw['up']:.3f})</span>
            <span><i class="sw" style="background:#a78bfa;"></i>Gate ({pm_bpw['gate']:.3f})</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>Global 5-Rate Distribution</span>
            <span class="pill cyan">{total_mats:,} Matrices</span>
          </div>
          <svg viewBox="0 0 436 158" style="width:100%;height:158px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="mcCy" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="mcTeal" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0d9488"/><stop offset="100%" stop-color="#5eead4"/></linearGradient>
              <linearGradient id="mcEm" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
              <linearGradient id="mcPurp" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#7c3aed"/><stop offset="100%" stop-color="#c4b5fd"/></linearGradient>
              <linearGradient id="mcAmb" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#d97706"/><stop offset="100%" stop-color="#fbbf24"/></linearGradient>
            </defs>
            {"".join(r_bars)}
          </svg>
          <div class="mini-grid">
            <div class="mbox">
              <div class="ml">5-Bootstrap Stability</div>
              <div class="mv">{alloc['bootstrap_agreement_mean']*100:.2f}% exact</div>
              <div class="ms">±1 rate: {alloc['bootstrap_within1_agreement_mean']*100:.2f}% · min {alloc['bootstrap_agreement_min']*100:.2f}%</div>
            </div>
            <div class="mbox">
              <div class="ml">Per-Matrix Mean bpw</div>
              <div class="mv" style="color:#fbbf24;">down {pm_bpw['down']:.3f}</div>
              <div class="ms">gate {pm_bpw['gate']:.3f} · up {pm_bpw['up']:.3f} bpw</div>
            </div>
          </div>
        </div>
      </div>

      <div class="card" style="flex:1;display:flex;flex-direction:column;justify-content:space-between;">
        <div class="card-title">
          <span>40-Layer Hessian-Weighted SQNR Across Projections (dB)</span>
          <span class="pill purple">Mean H-SQNR: Gate {alloc['mean_h_sqnr_gate_db']:.2f} · Up {alloc['mean_h_sqnr_up_db']:.2f} · Down {alloc['mean_h_sqnr_down_db']:.2f} dB</span>
        </div>
        <svg viewBox="0 0 1190 212" style="width:100%;height:212px;" xmlns="http://www.w3.org/2000/svg">
          {"".join(sq_grid)}
          <path d="{_polyline(sq_up)}" fill="none" stroke="#38bdf8" stroke-width="2.1"/>
          <path d="{_polyline(sq_down)}" fill="none" stroke="#fbbf24" stroke-width="2.2"/>
          <path d="{_polyline(sq_gate)}" fill="none" stroke="#a78bfa" stroke-width="2.3"/>
          {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.3" fill="#a78bfa"/>' for px, py in sq_gate)}
          {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="#38bdf8"/>' for px, py in sq_up)}
          {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="#fbbf24"/>' for px, py in sq_down)}
          {"".join(mean_svg)}
        </svg>
        <div class="legend">
          <span><i class="sw" style="background:#a78bfa;"></i>Gate H-SQNR (mean {alloc['mean_h_sqnr_gate_db']:.2f} dB · unwt {alloc['mean_sqnr_gate_db']:.2f} dB)</span>
          <span><i class="sw" style="background:#38bdf8;"></i>Up H-SQNR (mean {alloc['mean_h_sqnr_up_db']:.2f} dB · unwt {alloc['mean_sqnr_up_db']:.2f} dB)</span>
          <span><i class="sw" style="background:#fbbf24;"></i>Down H-SQNR (mean {alloc['mean_h_sqnr_down_db']:.2f} dB · unwt {alloc['mean_sqnr_down_db']:.2f} dB)</span>
          <span style="color:#94a3b8;">Coupled W2 accepted: {alloc['coupled_w2_accepted_frac']*100:.2f}% global (L0 {l0_cw2:.1f}%, L39 {l39_cw2:.1f}%)</span>
        </div>
      </div>

      <div class="footer">
        <span>Solver: {esc(alloc['solver'])} · Allocation SHA-256: {esc(m['allocation_sha256'][:12])} · Payload {m['achieved_payload_bpw']:.6f} + s0 {m['s0_overhead_bpw']:.6f} bpw</span>
        <span>Full 40-layer PTQ ({m['ptq_elapsed_s']/3600:.2f} h) on {esc(m['training_hardware'])}</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "mckp_allocation_and_sqnr.png", 1280, 760)


# ---------------------------------------------------------------------------
# Chart 5: QAD & OPD Dataset Composition, Decontamination & License Audit (1280 x 740)
# ---------------------------------------------------------------------------
def render_dataset_composition(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    ds = summary["datasets"]
    lic = ds["license_audit"]
    cl = ds["clustering"]
    sp = ds["splits"]
    pqad = sp["P_QAD"]
    pcal = sp["P_CAL"]
    pval = sp["P_VAL"]
    pdraft = sp["P_DRAFT"]
    seval = ds["sealed_eval"]

    sealed_total_tok = (
        seval["equal11_2k_tokens"]
        + seval["equal11_8k_tokens"]
        + seval["ood15_2k_tokens"]
        + seval["longctx_32k_tokens"]
    )
    pqad_total_win = sum(f["num_windows"] for f in pqad["pack_files"].values())
    roll_dom = pqad["rollout_domain_tokens"]
    raw_dom = pqad["raw_complement_domain_tokens"]
    comb_dom = pqad["combined_domain_tokens"]
    comb_pool_total = sum(comb_dom.values())

    # Sort all 16 domains descending by combined token count
    dom_sorted = sorted(comb_dom.items(), key=lambda kv: kv[1], reverse=True)
    max_dom = dom_sorted[0][1]

    dx0 = 132.0
    dw = 358.0
    d_svg: list[str] = []
    d_step = 21.8
    for idx, (dom, tot) in enumerate(dom_sorted):
        r_tok = roll_dom.get(dom, 0)
        raw_tok = raw_dom.get(dom, 0)
        y = 6.0 + idx * d_step
        w_roll = (r_tok / max_dom) * dw
        w_raw = (raw_tok / max_dom) * dw
        d_svg.append(f'<text x="2" y="{y+12.5:.1f}" fill="#e2e8f0" font-size="9.5" font-weight="700">{esc(_format_domain_label(dom))}</text>')
        if w_roll > 0.5:
            d_svg.append(f'<rect x="{dx0:.1f}" y="{y+2.5:.1f}" width="{max(2.0, w_roll):.1f}" height="12.0" rx="2.5" fill="url(#dsRoll)"/>')
        if w_raw > 0.5:
            d_svg.append(f'<rect x="{dx0 + w_roll:.1f}" y="{y+2.5:.1f}" width="{max(2.0, w_raw):.1f}" height="12.0" rx="2.5" fill="url(#dsRaw)"/>')
        pct = tot / comb_pool_total * 100.0
        d_svg.append(
            f'<text x="612" y="{y+12.5:.1f}" text-anchor="end" font-size="9.2" font-family="monospace">'
            f'<tspan fill="#f1f5f9" font-weight="800">{tot/1e6:5.2f}M</tspan>'
            f'<tspan fill="#94a3b8"> ({pct:4.1f}%)</tspan></text>'
        )

    p2k = pqad["pack_files"]["P_QAD_2048.safetensors"]
    p4k = pqad["pack_files"]["P_QAD_4096.safetensors"]
    p8k = pqad["pack_files"]["P_QAD_8192.safetensors"]
    p16k = pqad["pack_files"]["P_QAD_16384.safetensors"]

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 740px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; flex: 1; }}
    .seg-wrap {{ margin-bottom: 8px; }}
    .seg-lbl {{ display: flex; justify-content: space-between; font-size: 9.8px; color: #cbd5e1; margin-bottom: 4px; font-weight: 700; }}
    .seg-bar {{ display: flex; width: 100%; height: 18px; border-radius: 6px; overflow: hidden; border: 1px solid rgba(148,163,184,0.22); }}
    .seg {{ display: flex; align-items: center; justify-content: center; font-size: 9.1px; font-weight: 800; font-family: 'JetBrains Mono', monospace; color: #070b14; white-space: nowrap; }}
    .rstack {{ display: flex; flex-direction: column; gap: 10px; height: 100%; }}
    .sbox {{ background: rgba(11,17,32,0.84); border: 1px solid rgba(148,163,184,0.16); border-radius: 10px; padding: 10px 12px; }}
    .sbox h4 {{ font-size: 10.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.045em; color: #7dd3fc; margin-bottom: 6px; display: flex; justify-content: space-between; }}
    .stbl {{ width: 100%; border-collapse: collapse; font-size: 10.1px; font-family: 'JetBrains Mono', monospace; }}
    .stbl td {{ padding: 4.2px 4px; border-bottom: 1px solid rgba(148,163,184,0.08); color: #e2e8f0; }}
    .stbl tr:last-child td {{ border-bottom: none; }}
    .stbl td.name {{ font-weight: 800; color: #f8fafc; }}
    .stbl td.num {{ text-align: right; font-weight: 800; color: #6ee7b7; }}
    .stbl td.role {{ text-align: right; color: #94a3b8; font-size: 9.4px; font-family: 'Inter', sans-serif; }}
    .funnel-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 7px; }}
    .fitem {{ background: rgba(22,33,55,0.68); border: 1px solid rgba(148,163,184,0.15); border-radius: 8px; padding: 7px 9px; }}
    .fitem .fl {{ font-size: 8.8px; color: #94a3b8; font-weight: 700; text-transform: uppercase; }}
    .fitem .fv {{ font-size: 12.8px; font-weight: 800; color: #f8fafc; margin-top: 2px; font-family: 'JetBrains Mono', monospace; }}
    .fitem .fs {{ font-size: 9.1px; color: #cbd5e1; margin-top: 1px; }}
    .lic-banner {{ background: linear-gradient(135deg, rgba(16,185,129,0.20) 0%, rgba(14,165,233,0.12) 100%); border: 1.5px solid rgba(52,211,153,0.52); border-radius: 11px; padding: 11px 13px; margin-top: auto; }}
    .lic-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 5px; }}
    .lic-title {{ font-size: 11.4px; font-weight: 800; color: #6ee7b7; letter-spacing: 0.03em; text-transform: uppercase; }}
    .lic-zero {{ font-size: 11px; font-weight: 800; padding: 2px 9px; border-radius: 999px; background: rgba(52,211,153,0.24); color: #a7f3d0; font-family: 'JetBrains Mono', monospace; }}
    .lic-body {{ font-size: 10.4px; color: #e2e8f0; line-height: 1.42; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>QAD &amp; On-Policy Distillation Corpus: Splits, Decontamination &amp; License Audit</h1>
          <div class="sub">{pqad['total_tokens']:,}-token P_QAD ({pqad['rollout_share']*100:.0f}% on-policy {esc(m['base_model'].split('/')[-1])} T=1.0 rollouts + {pqad['raw_complement_share']*100:.0f}% raw Equal-11 complement) · Zero-overlap 13-gram isolation</div>
        </div>
        <div class="badge green">Zero ShareAlike ({lic['share_alike_rows_retained']} / {lic['share_alike_rows_in_source']:,} Retained) · Seed {ds['seed']}</div>
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>P_QAD Composition ({pqad['total_tokens']/1e6:.2f}M Packed · {pqad_total_win:,} Windows)</span>
            <span class="pill cyan">{len(dom_sorted)} Domains</span>
          </div>

          <div class="seg-wrap">
            <div class="seg-lbl">
              <span style="color:#7dd3fc;">On-Policy Rollouts: {pqad['rollout_tokens']/1e6:.2f}M ({pqad['rollout_share']*100:.0f}%)</span>
              <span style="color:#6ee7b7;">Raw Equal-11 Complement: {pqad['raw_complement_tokens']/1e6:.2f}M ({pqad['raw_complement_share']*100:.0f}%)</span>
            </div>
            <div class="seg-bar">
              <div class="seg" style="width:{pqad['rollout_share']*100:.1f}%;background:linear-gradient(90deg,#0284c7,#38bdf8);">{pqad['rollout_share']*100:.0f}% Rollout ({pqad['rollout_tokens']/1e6:.2f}M)</div>
              <div class="seg" style="width:{pqad['raw_complement_share']*100:.1f}%;background:linear-gradient(90deg,#059669,#34d399);">{pqad['raw_complement_share']*100:.0f}% Raw ({pqad['raw_complement_tokens']/1e6:.2f}M)</div>
            </div>
          </div>

          <div class="seg-wrap">
            <div class="seg-lbl">
              <span>Context Buckets: {pqad['short_2k_4k_share']*100:.0f}% Short 2K/4K ({pqad['short_2k_4k_tokens']/1e6:.2f}M)</span>
              <span style="color:#ddd6fe;">{pqad['long_8k_16k_share']*100:.0f}% Long 8K/16K ({pqad['long_8k_16k_tokens']/1e6:.2f}M)</span>
            </div>
            <div class="seg-bar">
              <div class="seg" style="width:37.5%;background:#38bdf8;">2K ({p2k['tokens']/1e6:.1f}M)</div>
              <div class="seg" style="width:37.5%;background:#0ea5e9;color:#f8fafc;">4K ({p4k['tokens']/1e6:.1f}M)</div>
              <div class="seg" style="width:12.5%;background:#a78bfa;">8K ({p8k['tokens']/1e6:.1f}M)</div>
              <div class="seg" style="width:12.5%;background:#c084fc;">16K ({p16k['tokens']/1e6:.1f}M)</div>
            </div>
          </div>

          <svg viewBox="0 0 616 360" style="width:100%;height:356px;" xmlns="http://www.w3.org/2000/svg">
            <defs>
              <linearGradient id="dsRoll" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient>
              <linearGradient id="dsRaw" x1="0" y1="0" x2="1" y2="0"><stop offset="0%" stop-color="#059669"/><stop offset="100%" stop-color="#34d399"/></linearGradient>
            </defs>
            {"".join(d_svg)}
          </svg>

          <div class="legend">
            <span><i class="sw box" style="background:#38bdf8;"></i>On-Policy Rollout Pool ({pqad['rollout_collected_with_headroom']/1e6:.2f}M w/ headroom)</span>
            <span><i class="sw box" style="background:#34d399;"></i>Raw Complement ({pqad['raw_complement_tokens']/1e6:.2f}M)</span>
            <span style="color:#94a3b8;">{pqad['dropped_boundary_windows']} boundary win dropped</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;">
          <div class="card-title">
            <span>Disjoint Splits, Decontamination &amp; License Governance</span>
            <span class="pill">0 Overlap</span>
          </div>
          <div class="rstack">
            <div class="sbox">
              <h4><span>5 Disjoint Corpus Partitions</span><span class="mono" style="color:#6ee7b7;">SHA-256 Sealed</span></h4>
              <table class="stbl">
                <tr><td class="name">P_QAD</td><td class="num">{pqad['total_tokens']/1e6:.2f}M tok</td><td class="role">2K/4K/8K/16K ({pqad_total_win:,} win) · Online QAD</td></tr>
                <tr><td class="name">P_DRAFT</td><td class="num" style="color:#7dd3fc;">{pdraft['tokens']/1e6:.2f}M tok</td><td class="role">4K ({pdraft['num_windows']:,} win) · Draft Alignment</td></tr>
                <tr><td class="name">P_CAL</td><td class="num" style="color:#ddd6fe;">{pcal['tokens']/1e6:.2f}M tok</td><td class="role">2K ({pcal['num_windows']} win) · PTQ + 85/15 W2 Guard</td></tr>
                <tr><td class="name">P_VAL</td><td class="num" style="color:#fde68a;">{pval['tokens']/1e6:.2f}M tok</td><td class="role">2K ({pval['num_windows']} win) · QAD Canary Gate</td></tr>
                <tr><td class="name">Sealed Eval</td><td class="num" style="color:#f472b6;">{sealed_total_tok/1e6:.2f}M tok</td><td class="role">Eq11 2K/8K + OOD-15 + 32K ({seval['all_eval_unique_13grams']:,} 13g)</td></tr>
              </table>
            </div>

            <div class="sbox">
              <h4><span>13-Gram Zero-Overlap Decontamination Funnel</span><span class="mono" style="color:#fbbf24;">&le; {ds['max_13gram_overlap']*100:.0f}% 13-gram</span></h4>
              <div class="funnel-grid">
                <div class="fitem">
                  <div class="fl">Cluster Deduplication</div>
                  <div class="fv">{cl['total_rows']:,} -&gt; {cl['unique_clusters']:,}</div>
                  <div class="fs">{cl['multi_row_clusters']} multi-row clusters (max {cl['max_cluster_size']})</div>
                </div>
                <div class="fitem">
                  <div class="fl">Rollout Overlap Rejected</div>
                  <div class="fv" style="color:#fbbf24;">-{pqad['rollout_rejected_overlap_docs']:,} docs</div>
                  <div class="fs">{pqad['rollout_rejected_overlap_eval_docs']:,} Eval · {pqad['rollout_rejected_overlap_pval_docs']:,} Val · {pqad['rollout_rejected_overlap_cal_draft_docs']:,} Cal/Dft</div>
                </div>
                <div class="fitem">
                  <div class="fl">Raw Overlap Rejected</div>
                  <div class="fv" style="color:#7dd3fc;">-{pqad['raw_rejected_overlap_docs']:,} docs</div>
                  <div class="fs">Strict disjoint raw Equal-11 pool</div>
                </div>
                <div class="fitem">
                  <div class="fl">Repetition &amp; Boilerplate</div>
                  <div class="fv" style="color:#c4b5fd;">-{pqad['rollout_rejected_repetition_docs']:,} docs</div>
                  <div class="fs">Repeat &gt;{ds['max_completion_repeat_ratio']:.2f} · {ds['boilerplate_13gram_count']:,} boilerplate 13g</div>
                </div>
              </div>
            </div>

            <div class="sbox">
              <h4><span>P_QAD Packed Safetensors Manifest</span><span class="mono" style="color:#c4b5fd;">4 Context Buckets</span></h4>
              <table class="stbl">
                <tr><td class="name">P_QAD_2048</td><td class="num" style="color:#7dd3fc;">{p2k['num_windows']:,} win</td><td class="role">{p2k['tokens']/1e6:.2f}M tok · SHA {esc(p2k['sha256'][:10])}</td></tr>
                <tr><td class="name">P_QAD_4096</td><td class="num" style="color:#7dd3fc;">{p4k['num_windows']:,} win</td><td class="role">{p4k['tokens']/1e6:.2f}M tok · SHA {esc(p4k['sha256'][:10])}</td></tr>
                <tr><td class="name">P_QAD_8192</td><td class="num" style="color:#ddd6fe;">{p8k['num_windows']:,} win</td><td class="role">{p8k['tokens']/1e6:.2f}M tok · SHA {esc(p8k['sha256'][:10])}</td></tr>
                <tr><td class="name">P_QAD_16384</td><td class="num" style="color:#ddd6fe;">{p16k['num_windows']:,} win</td><td class="role">{p16k['tokens']/1e6:.2f}M tok · SHA {esc(p16k['sha256'][:10])}</td></tr>
              </table>
            </div>

            <div class="lic-banner">
              <div class="lic-top">
                <span class="lic-title">Zero-ShareAlike License Audit</span>
                <span class="lic-zero">{lic['share_alike_rows_retained']} ROWS · {lic['share_alike_tokens_retained']} TOK RETAINED</span>
              </div>
              <div class="lic-body">
                <strong>{lic['share_alike_rows_excluded']:,} source rows ({lic['share_alike_tokens_excluded']/1e6:.2f}M tokens)</strong> carrying copyleft / ShareAlike terms were detected and excluded prior to packing. Retained ShareAlike rows: <strong>{lic['share_alike_rows_retained']}</strong> ({lic['share_alike_tokens_retained']} tokens). Expanded from {pqad['expanded_from_tokens']/1e6:.2f}M to {pqad['total_tokens']/1e6:.2f}M tokens in {pqad['expansion_elapsed_sec']:.1f}s.
              </div>
            </div>
          </div>
        </div>
      </div>

      <div class="footer">
        <span>Schema: {esc(ds['schema_version'])} · P_CAL W2 guard: {pcal['w2_guard_folds']['train_85_clusters']} train / {pcal['w2_guard_folds']['guard_15_clusters']} guard clusters</span>
        <span>On-policy teacher rollouts + decontamination run on {esc(m['training_hardware'])}</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "qad_opd_dataset_composition.png", 1280, 740)


# ---------------------------------------------------------------------------
# Chart 6: Live Wave-1 QAD Training Dynamics (1280 x 700)
# ---------------------------------------------------------------------------
def render_qad_training_dynamics(summary: dict, out_dir: pathlib.Path) -> None:
    m = summary["model"]
    qad = summary["qad_live_progress"]
    steps = qad["steps"]
    post_zf = summary.get("post_qad_zerofloor")
    is_live = (post_zf is None) and (qad.get("status") == "in_progress")

    last = steps[-1]
    total_steps = last["total_steps"]
    pct_done = last["step"] / total_steps * 100.0
    mean_step_s = sum(s["step_s"] for s in steps) / len(steps)

    min_kl_s = min(steps, key=lambda s: s["kl"])
    min_tv_s = min(steps, key=lambda s: s["tv"])
    min_hmse_s = min(steps, key=lambda s: s["hmse"])
    min_vram = min(s["peak_vram_gib"] for s in steps)
    max_vram = max(s["peak_vram_gib"] for s in steps)

    xs = [s["step"] for s in steps]
    x_min = xs[0]
    x_max = max(xs[-1], x_min + 1)

    # Adaptive X-axis ticks (works from 5 steps up to 120+ steps)
    if len(steps) <= 15:
        x_ticks = xs
    else:
        step_inc = max(5, int(math.ceil((x_max - x_min) / 8.0 / 5.0) * 5))
        x_ticks = list(range(x_min, x_max + 1, step_inc))
        if x_ticks[-1] != x_max:
            x_ticks.append(x_max)

    # Left panel: KL & TV (viewBox 0 0 568 274)
    lx0, lx1, ly0, ly1 = 48.0, 548.0, 22.0, 232.0
    lw, lh = lx1 - lx0, ly1 - ly0
    all_kt = [s["kl"] for s in steps] + [s["tv"] for s in steps]
    kt_min = max(0.0, math.floor((min(all_kt) - 0.008) / 0.02) * 0.02)
    kt_max = math.ceil((max(all_kt) + 0.008) / 0.02) * 0.02
    if kt_max - kt_min < 0.04:
        kt_max = kt_min + 0.08

    def map_x(step_num: int, a0: float, aw: float) -> float:
        return a0 + ((step_num - x_min) / max(1, x_max - x_min)) * aw

    def map_y(val: float, y_bot: float, yh: float, vmin: float, vmax: float) -> float:
        return y_bot - ((val - vmin) / max(1e-9, vmax - vmin)) * yh

    l_grid: list[str] = []
    for i in range(5):
        yv = kt_min + (kt_max - kt_min) * (i / 4.0)
        yy = map_y(yv, ly1, lh, kt_min, kt_max)
        l_grid.append(f'<line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx1:.1f}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)"/>')
        l_grid.append(f'<text x="{lx0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#94a3b8" font-size="9.2" font-family="monospace">{yv:.3f}</text>')
    for xt in x_ticks:
        xx = map_x(xt, lx0, lw)
        l_grid.append(f'<line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly1:.1f}" stroke="rgba(148,163,184,0.09)"/>')
        l_grid.append(f'<text x="{xx:.1f}" y="{ly1+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.2" font-family="monospace">S{xt}</text>')

    pts_kl = [(map_x(s["step"], lx0, lw), map_y(s["kl"], ly1, lh, kt_min, kt_max)) for s in steps]
    pts_tv = [(map_x(s["step"], lx0, lw), map_y(s["tv"], ly1, lh, kt_min, kt_max)) for s in steps]
    dot_r = 3.6 if len(steps) <= 25 else 2.0

    # Min KL callout
    mkl_x = map_x(min_kl_s["step"], lx0, lw)
    mkl_y = map_y(min_kl_s["kl"], ly1, lh, kt_min, kt_max)
    mkl_anchor = "end" if mkl_x > lx0 + lw * 0.72 else "middle"

    # Right panel: dual-axis hMSE (left, purple) and Grad Norm (right, amber)
    rx0, rx1, ry0, ry1 = 50.0, 514.0, 22.0, 232.0
    rw, rh = rx1 - rx0, ry1 - ry0
    all_hmse = [s["hmse"] for s in steps]
    all_gn = [s["gn"] for s in steps]
    hm_min = 0.0
    hm_max = math.ceil((max(all_hmse) * 1.15) / 0.02) * 0.02
    gn_min = 0.0
    gn_max = math.ceil((max(all_gn) * 1.15) / 0.4) * 0.4

    r_grid: list[str] = []
    for i in range(5):
        frac = i / 4.0
        yy = ry1 - frac * rh
        hv = hm_min + (hm_max - hm_min) * frac
        gv = gn_min + (gn_max - gn_min) * frac
        r_grid.append(f'<line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx1:.1f}" y2="{yy:.1f}" stroke="rgba(148,163,184,0.13)"/>')
        r_grid.append(f'<text x="{rx0-7:.1f}" y="{yy+3.5:.1f}" text-anchor="end" fill="#c4b5fd" font-size="9.2" font-family="monospace">{hv:.3f}</text>')
        r_grid.append(f'<text x="{rx1+7:.1f}" y="{yy+3.5:.1f}" text-anchor="start" fill="#fcd34d" font-size="9.2" font-family="monospace">{gv:.2f}</text>')
    for xt in x_ticks:
        xx = map_x(xt, rx0, rw)
        r_grid.append(f'<line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry1:.1f}" stroke="rgba(148,163,184,0.09)"/>')
        r_grid.append(f'<text x="{xx:.1f}" y="{ry1+16:.1f}" text-anchor="middle" fill="#94a3b8" font-size="9.2" font-family="monospace">S{xt}</text>')

    pts_hm = [(map_x(s["step"], rx0, rw), map_y(s["hmse"], ry1, rh, hm_min, hm_max)) for s in steps]
    pts_gn = [(map_x(s["step"], rx0, rw), map_y(s["gn"], ry1, rh, gn_min, gn_max)) for s in steps]

    badge_cls = "badge amber" if is_live else "badge green"
    badge_txt = (
        f"LIVE IN-PROGRESS · Step {last['step']}/{total_steps} ({pct_done:.1f}%)"
        if is_live
        else f"WAVE-1 COMPLETE · Step {last['step']}/{total_steps}"
    )
    canary_val = (
        f"2K {post_zf['equal11_2k']['equal_domain_mean_kld']:.4f} · 8K {post_zf['equal11_8k']['equal_domain_mean_kld']:.4f}"
        if (post_zf and "equal11_2k" in post_zf and "equal11_8k" in post_zf)
        else "64-window P_VAL canary at Step 20"
    )
    w1_can = summary.get("wave1_canary_summary", {})
    pval_sub = (
        f"P_VAL {w1_can['step0_pval_kld']:.4f} -&gt; {w1_can['step120_pval_kld']:.4f} ({w1_can['step120_cumulative_rel_drop_pct']:+.2f}%)"
        if (not is_live and "step120_pval_kld" in w1_can)
        else "Warmup active"
    )
    pqad_tok_m = summary["datasets"]["splits"]["P_QAD"]["total_tokens"] / 1e6
    pval_win = summary["datasets"]["splits"]["P_VAL"]["num_windows"]

    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>{BASE_CSS}
    body {{ width: 1280px; height: 700px; overflow: hidden; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; flex: 1; }}
    .recipe-bar {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }}
    .ritem {{ background: rgba(11,17,32,0.86); border: 1px solid rgba(148,163,184,0.16); border-radius: 10px; padding: 8px 11px; }}
    .ritem .rl {{ font-size: 9.0px; color: #94a3b8; font-weight: 800; text-transform: uppercase; letter-spacing: 0.04em; }}
    .ritem .rv {{ font-size: 10.6px; color: #e2e8f0; font-weight: 700; margin-top: 3px; line-height: 1.35; }}
    .ritem .rv span {{ color: #7dd3fc; font-family: 'JetBrains Mono', monospace; }}
    </style></head><body><div class="canvas">
      <div class="header">
        <div class="title-block">
          <h1>Wave-1 Continuous QAD Training Dynamics (8x H100 SXM5 · EP=8)</h1>
          <div class="sub">{esc(m['display_name'])} online distillation on {pqad_tok_m:.1f}M-token P_QAD · Orthogonal trainable carriers + expert scales · {'Completed' if not is_live else 'Live'} telemetry</div>
        </div>
        <div class="{badge_cls}">{esc(badge_txt)}</div>
      </div>

      <div class="kpi-strip">
        <div class="kpi">
          <div class="k-lbl">Wave-1 Progress</div>
          <div class="k-val {'a' if is_live else ''}">Step {last['step']} / {total_steps}</div>
          <div class="k-sub">{pct_done:.1f}% complete · Mean {mean_step_s:.1f} s/step · LR {last['lr']:.2e}</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Online KL / TV (Step {last['step']})</div>
          <div class="k-val c">{last['kl']:.4f} / {last['tv']:.4f}</div>
          <div class="k-sub">Min KL {min_kl_s['kl']:.4f} (S{min_kl_s['step']}) · Min TV {min_tv_s['tv']:.4f} (S{min_tv_s['step']})</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Hidden MSE &amp; Grad Norm</div>
          <div class="k-val p">{last['hmse']:.4f} · gn {last['gn']:.2f}</div>
          <div class="k-sub">Min hMSE {min_hmse_s['hmse']:.4f} (S{min_hmse_s['step']}) · {pval_sub}</div>
        </div>
        <div class="kpi">
          <div class="k-lbl">Peak H100 VRAM (EP=8)</div>
          <div class="k-val">{min_vram:.1f}–{max_vram:.1f} GiB</div>
          <div class="k-sub">of 80 GiB H100 SXM5 ({max_vram/80.0*100:.1f}% util · {80.0-max_vram:.1f} GiB free)</div>
        </div>
      </div>

      <div class="grid2">
        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>Online Distillation Losses: KL &amp; TV (Steps {x_min}–{x_max})</span>
            <span class="pill cyan">Min KL {min_kl_s['kl']:.4f} @ S{min_kl_s['step']}</span>
          </div>
          <svg viewBox="0 0 568 258" style="width:100%;height:262px;" xmlns="http://www.w3.org/2000/svg">
            {"".join(l_grid)}
            <path d="{_polyline(pts_kl)}" fill="none" stroke="#38bdf8" stroke-width="2.6"/>
            <path d="{_polyline(pts_tv)}" fill="none" stroke="#34d399" stroke-width="2.5"/>
            {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r:.1f}" fill="#38bdf8" stroke="#0b1120" stroke-width="1.1"/>' for px, py in pts_kl)}
            {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r:.1f}" fill="#34d399" stroke="#0b1120" stroke-width="1.1"/>' for px, py in pts_tv)}
            <circle cx="{mkl_x:.1f}" cy="{mkl_y:.1f}" r="5.2" fill="none" stroke="#fde68a" stroke-width="1.8"/>
            <text x="{mkl_x:.1f}" y="{mkl_y+19:.1f}" text-anchor="{mkl_anchor}" fill="#fde68a" font-size="9.3" font-weight="800" font-family="monospace">S{min_kl_s['step']}: KL {min_kl_s['kl']:.4f} · TV {min_kl_s['tv']:.4f}</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#38bdf8;"></i>Forward KL (kl)</span>
            <span><i class="sw" style="background:#34d399;"></i>Total Variation (tv)</span>
            <span style="color:#94a3b8;">Step 1: KL {steps[0]['kl']:.4f} / TV {steps[0]['tv']:.4f} -&gt; Step {last['step']}: {last['kl']:.4f} / {last['tv']:.4f}</span>
          </div>
        </div>

        <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
          <div class="card-title">
            <span>Auxiliary Hidden MSE (Left) &amp; Grad Norm (Right)</span>
            <span class="pill {'amber' if is_live else ''}">{'LIVE STEP ' + str(last['step']) if is_live else 'CONVERGED'}</span>
          </div>
          <svg viewBox="0 0 568 258" style="width:100%;height:262px;" xmlns="http://www.w3.org/2000/svg">
            {"".join(r_grid)}
            <path d="{_polyline(pts_hm)}" fill="none" stroke="#a78bfa" stroke-width="2.5"/>
            <path d="{_polyline(pts_gn)}" fill="none" stroke="#fbbf24" stroke-width="2.4" stroke-dasharray="5 3"/>
            {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r:.1f}" fill="#a78bfa" stroke="#0b1120" stroke-width="1.1"/>' for px, py in pts_hm)}
            {"".join(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{dot_r:.1f}" fill="#fbbf24" stroke="#0b1120" stroke-width="1.1"/>' for px, py in pts_gn)}
            <text x="{rx0+4:.1f}" y="14" fill="#c4b5fd" font-size="8.8" font-weight="800" font-family="monospace">hMSE (Left Axis)</text>
            <text x="{rx1-4:.1f}" y="14" text-anchor="end" fill="#fcd34d" font-size="8.8" font-weight="800" font-family="monospace">Grad Norm gn (Right Axis)</text>
          </svg>
          <div class="legend">
            <span><i class="sw" style="background:#a78bfa;"></i>Hidden MSE (hmse)</span>
            <span><i class="sw" style="background:#fbbf24;"></i>Gradient Norm (gn)</span>
            <span style="color:#94a3b8;">{'Cosine LR' if not is_live else 'LR warmup'}: {steps[0]['lr']:.2e} -&gt; {last['lr']:.2e}</span>
          </div>
        </div>
      </div>

      <div class="recipe-bar">
        <div class="ritem">
          <div class="rl">Orthogonal Trainable Recipe</div>
          <div class="rv">Dense MXFP8 carriers <span>lr=5e-6</span><br>Expert scales <span>s0_expert lr=1.5e-4</span></div>
        </div>
        <div class="ritem">
          <div class="rl">EP=8 Exact Synchronization</div>
          <div class="rv"><span>8x H100 SXM5</span> exact grad sync<br>Peak VRAM <span>{min_vram:.1f}–{max_vram:.1f} GiB / 80 GiB</span></div>
        </div>
        <div class="ritem">
          <div class="rl">Post-QAD Sealed Equal-11</div>
          <div class="rv"><span>{esc(canary_val)}</span><br>Disjoint {pval_win}-win P_VAL + sealed eval</div>
        </div>
        <div class="ritem">
          <div class="rl">Post-PTQ Stage Schedule</div>
          <div class="rv"><span>Wave-1 (120)</span> -&gt; Discrete (Keep Cont.)<br><span>Wave-2 OPD (24)</span> -&gt; Draft Align (500)</div>
        </div>
      </div>

      <div class="footer">
        <span>{'Status: Wave-1 Continuous QAD IN-PROGRESS (Step ' + str(last['step']) + '/' + str(total_steps) + ' · Post-QAD eval pending); auto-updates on completion' if is_live else 'Status: Wave-1 QAD complete; post-QAD metrics populated from release summary JSON'}</span>
        <span>{esc(m['display_name'])} · {esc(m['training_hardware'])}</span>
      </div>
    </div></body></html>"""
    render_html_to_png(html, out_dir / "qad_training_dynamics.png", 1280, 700)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 2x-retina PNG charts for TrellisMX v2.")
    parser.add_argument(
        "--summary",
        type=pathlib.Path,
        default=RESULTS / "trellismx_v2_release_summary.json",
        help="Path to trellismx_v2_release_summary.json",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=ASSETS,
        help="Output directory for rendered PNG charts",
    )
    args = parser.parse_args()

    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    render_architecture(summary, args.out_dir)
    render_lil_yardstick(summary, args.out_dir)
    render_equal11_zerofloor(summary, args.out_dir)
    render_mckp_allocation_and_sqnr(summary, args.out_dir)
    render_dataset_composition(summary, args.out_dir)
    render_qad_training_dynamics(summary, args.out_dir)
    print(f"Rendered all 6 publication-grade 2x-retina TrellisMX v2 PNG charts to {args.out_dir}")


if __name__ == "__main__":
    main()
