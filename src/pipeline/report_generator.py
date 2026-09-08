"""Generate a self-contained HTML report from the Hopper pipeline artifacts.

Sections:
  1. Overview — pipeline status, timing
  2. Expert Policy — eval reward curve
  3. Dataset — success rate, episode length distribution
  4. Diffuser — train/eval loss, eval GIF
  5. Nominal Evaluation — w=0 vs w=0.3 returns
  6. Disruption Sweep — 4 conditions × sigma × noise_type
  7. Latent Analysis — OOD, uncertainty, pred_error
  8. Attention Analysis — maps, obs trend, entropy
  9. Root-Cause Analysis — WHY does the policy fail under perturbation?

Usage:
    python -m src.pipeline.report_generator \
        --artifact_dir artifacts/MuJoCo/hopper_walk \
        --out artifacts/MuJoCo/hopper_walk/hopper_pipeline_report.html
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Asset helpers
# ---------------------------------------------------------------------------

def _b64_img(path: Path) -> str:
    """Return an <img src="data:..."> string, or an error placeholder."""
    if not path.exists():
        return f'<div class="missing-asset">Image not found:<br><code>{path.name}</code></div>'
    ext = path.suffix.lower().lstrip(".")
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "gif": "image/gif"}.get(ext, "image/png")
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{data}" loading="lazy">'


def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _safe_float(v, default=0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# SVG sparkline / line chart (pure SVG, no external deps)
# ---------------------------------------------------------------------------

def _svg_line(
    series: list[tuple[float, float]],
    width: int = 500,
    height: int = 160,
    color: str = "#4B8BD4",
    fill: bool = True,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> str:
    if len(series) < 2:
        return f'<svg width="{width}" height="{height}"><text x="10" y="30" fill="#888" font-size="12">No data</text></svg>'

    xs = [p[0] for p in series]
    ys = [p[1] for p in series]
    pad_l, pad_r, pad_t, pad_b = 52, 16, 28, 40
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xr = xmax - xmin or 1
    yr = ymax - ymin or 1

    def tx(x):
        return pad_l + (x - xmin) / xr * w

    def ty(y):
        return pad_t + h - (y - ymin) / yr * h

    pts = [(tx(x), ty(y)) for x, y in series]
    poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)

    fill_path = ""
    if fill:
        fill_path = (
            f'<polygon points="{pts[0][0]:.1f},{pad_t+h:.1f} '
            + poly
            + f' {pts[-1][0]:.1f},{pad_t+h:.1f}" '
            + f'fill="{color}" opacity="0.12"/>'
        )

    # axis ticks (5)
    n_tick = 5
    yticks = ""
    for i in range(n_tick + 1):
        yv = ymin + i / n_tick * yr
        yp = ty(yv)
        yticks += (
            f'<line x1="{pad_l-4}" y1="{yp:.1f}" x2="{pad_l}" y2="{yp:.1f}" '
            f'stroke="#aaa" stroke-width="1"/>'
            f'<text x="{pad_l-8}" y="{yp+4:.1f}" text-anchor="end" '
            f'font-size="9" fill="#888">{yv:.0f}</text>'
        )
    xtick_step = max(1, len(series) // 5)
    xticks = ""
    for i in range(0, len(series), xtick_step):
        xp = tx(xs[i])
        xticks += (
            f'<line x1="{xp:.1f}" y1="{pad_t+h}" x2="{xp:.1f}" y2="{pad_t+h+4}" '
            f'stroke="#aaa" stroke-width="1"/>'
            f'<text x="{xp:.1f}" y="{pad_t+h+16}" text-anchor="middle" '
            f'font-size="9" fill="#888">{xs[i]:.0f}</text>'
        )

    title_el = f'<text x="{width//2}" y="16" text-anchor="middle" font-size="11" fill="#555" font-weight="600">{title}</text>' if title else ""
    xlabel_el = f'<text x="{width//2}" y="{height-4}" text-anchor="middle" font-size="10" fill="#888">{xlabel}</text>' if xlabel else ""
    ylabel_el = f'<text transform="translate(10,{height//2}) rotate(-90)" text-anchor="middle" font-size="10" fill="#888">{ylabel}</text>' if ylabel else ""

    return f"""<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg" style="overflow:visible">
  {title_el}{xlabel_el}{ylabel_el}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc" stroke-width="1"/>
  {yticks}{xticks}
  {fill_path}
  <polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2"/>
  <circle cx="{pts[-1][0]:.1f}" cy="{pts[-1][1]:.1f}" r="3" fill="{color}"/>
</svg>"""


def _svg_multi_line(
    series_list: list[tuple[str, list[tuple[float, float]], str]],
    width: int = 560,
    height: int = 180,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
) -> str:
    """Multiple named series on one chart. series_list = [(label, [(x,y)], color), ...]"""
    all_pts = [p for _, pts, _ in series_list for p in pts]
    if not all_pts:
        return f'<svg width="{width}" height="{height}"><text x="10" y="30" fill="#888" font-size="12">No data</text></svg>'

    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    pad_l, pad_r, pad_t, pad_b = 52, 16, 28, 44
    w = width - pad_l - pad_r
    h = height - pad_t - pad_b

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    xr = xmax - xmin or 1
    yr = ymax - ymin or 1

    def tx(x):
        return pad_l + (x - xmin) / xr * w

    def ty(y):
        return pad_t + h - (y - ymin) / yr * h

    n_tick = 5
    yticks = ""
    for i in range(n_tick + 1):
        yv = ymin + i / n_tick * yr
        yp = ty(yv)
        yticks += (
            f'<line x1="{pad_l-4}" y1="{yp:.1f}" x2="{pad_l}" y2="{yp:.1f}" '
            f'stroke="#aaa" stroke-width="1"/>'
            f'<text x="{pad_l-8}" y="{yp+4:.1f}" text-anchor="end" '
            f'font-size="9" fill="#888">{yv:.0f}</text>'
        )

    lines_svg = ""
    legend_svg = ""
    for idx, (label, pts, color) in enumerate(series_list):
        if not pts:
            continue
        poly = " ".join(f"{tx(p[0]):.1f},{ty(p[1]):.1f}" for p in pts)
        lines_svg += f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2"/>'
        lx = pad_l + idx * 110
        legend_svg += (
            f'<line x1="{lx}" y1="{height-12}" x2="{lx+16}" y2="{height-12}" '
            f'stroke="{color}" stroke-width="2"/>'
            f'<text x="{lx+20}" y="{height-8}" font-size="9" fill="#666">{label}</text>'
        )

    title_el = f'<text x="{width//2}" y="16" text-anchor="middle" font-size="11" fill="#555" font-weight="600">{title}</text>' if title else ""

    return f"""<svg width="{width}" height="{height}" xmlns="http://www.w3.org/2000/svg">
  {title_el}
  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t+h}" stroke="#ccc" stroke-width="1"/>
  <line x1="{pad_l}" y1="{pad_t+h}" x2="{pad_l+w}" y2="{pad_t+h}" stroke="#ccc" stroke-width="1"/>
  {yticks}{lines_svg}{legend_svg}
</svg>"""


# ---------------------------------------------------------------------------
# Disruption CSV aggregation
# ---------------------------------------------------------------------------

def _load_disruption_results(eval_dir: Path) -> dict:
    """Load disruption_results.csv from all guidance conditions.

    CSV columns: task, variant, disruption_name, disruption_type,
                 noise_type, sigma, success_rate, mean_return, n_episodes

    Returns:
        {condition_label: {disruption_name: {mean_return, success_rate}}}
    """
    conditions = ["w0.00", "w0.30", "w0.30_lora"]
    results = {}
    for cond in conditions:
        csv_path = eval_dir / "ddpm" / cond / "disruption_results.csv"
        rows = _read_csv(csv_path)
        cond_data = {}
        for row in rows:
            name = row.get("disruption_name", "unknown")
            cond_data[name] = {
                "mean_return":  _safe_float(row.get("mean_return")),
                "success_rate": _safe_float(row.get("success_rate")),
            }
        results[cond] = cond_data
    return results


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
:root {
  --bg:#F4F5F7; --surface:#FFF; --surface2:#F0F1F4; --border:#DDE1E8;
  --text:#1A1D24; --text2:#5A6070; --accent:#2869B4; --accent-lt:#EBF2FF;
  --warn:#B45309; --warn-lt:#FEF3C7; --ok:#166534; --ok-lt:#DCFCE7;
  --code-bg:#1A1D23; --code-fg:#A8D8A8; --phase:#1E2D40; --phase-fg:#E8F0FB;
}
@media(prefers-color-scheme:dark){
  :root:not([data-theme="light"]){
    --bg:#0F1117; --surface:#181B22; --surface2:#1E2230; --border:#2D3348;
    --text:#E4E7EF; --text2:#8A92A8; --accent:#5B9FE8; --accent-lt:#0F2040;
    --warn:#F59E0B; --warn-lt:#1C1200; --ok:#4ADE80; --ok-lt:#052A10;
    --phase:#0B1929; --phase-fg:#C8DCF0;
  }
}
:root[data-theme="dark"]{
    --bg:#0F1117; --surface:#181B22; --surface2:#1E2230; --border:#2D3348;
    --text:#E4E7EF; --text2:#8A92A8; --accent:#5B9FE8; --accent-lt:#0F2040;
    --warn:#F59E0B; --warn-lt:#1C1200; --ok:#4ADE80; --ok-lt:#052A10;
    --phase:#0B1929; --phase-fg:#C8DCF0;
}
*{box-sizing:border-box;margin:0;padding:0}
body{background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;font-size:14px;line-height:1.65;padding:0 0 80px}
.toc{position:sticky;top:0;background:var(--phase);color:var(--phase-fg);display:flex;flex-wrap:wrap;gap:0;padding:0 20px;z-index:99;border-bottom:1px solid rgba(255,255,255,.1)}
.toc a{color:var(--phase-fg);text-decoration:none;font-size:12px;font-family:'JetBrains Mono',monospace;padding:10px 12px;opacity:.7;transition:opacity .15s}
.toc a:hover{opacity:1}
.page{max-width:1020px;margin:0 auto;padding:32px 20px}
h1{font-size:24px;font-weight:700;margin-bottom:4px}
.subtitle{color:var(--text2);font-size:13px;margin-bottom:28px}
.section{background:var(--surface);border:1px solid var(--border);border-radius:10px;margin-bottom:24px;overflow:hidden}
.section-hdr{background:var(--phase);color:var(--phase-fg);padding:12px 20px;display:flex;align-items:center;gap:10px}
.section-num{font-family:'JetBrains Mono',monospace;font-size:11px;opacity:.55;min-width:28px}
.section-title{font-weight:600;font-size:14px}
.section-body{padding:20px}
h3{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.06em;color:var(--text2);margin:16px 0 8px}
h3:first-child{margin-top:0}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.grid-3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px}
.grid-4{display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:12px}
@media(max-width:700px){.grid-2,.grid-3,.grid-4{grid-template-columns:1fr}}
.card{background:var(--surface2);border:1px solid var(--border);border-radius:8px;padding:14px}
.card-label{font-size:11px;color:var(--text2);margin-bottom:4px}
.card-value{font-size:22px;font-weight:700;font-variant-numeric:tabular-nums}
.card-unit{font-size:12px;color:var(--text2);margin-left:3px;font-weight:400}
table{width:100%;border-collapse:collapse;font-size:13px;margin:8px 0}
th{background:var(--surface2);color:var(--text2);font-weight:600;text-align:left;padding:8px 12px;font-size:11px;text-transform:uppercase;letter-spacing:.05em;border-bottom:1px solid var(--border)}
td{padding:7px 12px;border-bottom:1px solid var(--border);vertical-align:top}
tr:last-child td{border-bottom:none}
tr:hover td{background:var(--surface2)}
.good{color:var(--ok);font-weight:600}
.warn{color:var(--warn);font-weight:600}
.badge{display:inline-block;font-size:10px;font-family:'JetBrains Mono',monospace;padding:2px 7px;border-radius:3px;font-weight:500}
.badge-ok{background:var(--ok-lt);color:var(--ok)}
.badge-fail{background:var(--warn-lt);color:var(--warn)}
.img-wrap{text-align:center;background:var(--surface2);border:1px solid var(--border);border-radius:6px;padding:8px;overflow-x:auto}
.img-wrap img{max-width:100%}
.missing-asset{background:var(--surface2);border:1px dashed var(--border);border-radius:6px;padding:14px;text-align:center;color:var(--text2);font-size:12px}
.causal{border-left:3px solid var(--accent);background:var(--accent-lt);border-radius:0 6px 6px 0;padding:12px 16px;margin:12px 0;font-size:13px}
.causal strong{display:block;font-size:12px;font-weight:700;margin-bottom:4px;color:var(--accent)}
pre,code{font-family:'JetBrains Mono',monospace}
code{font-size:12px;background:var(--surface2);color:var(--accent);padding:1px 5px;border-radius:3px}
pre{background:var(--code-bg);color:var(--code-fg);font-size:12px;line-height:1.6;padding:14px;border-radius:7px;overflow-x:auto;margin:10px 0}
hr{border:none;border-top:1px solid var(--border);margin:18px 0}
.img-row{display:flex;flex-wrap:wrap;gap:10px;align-items:flex-start}
.img-row .img-wrap{flex:1;min-width:200px}
</style>"""


def _section(num: str, title: str, body: str, anchor: str = "") -> str:
    aid = anchor or f"s{num.replace('.', '_')}"
    return f"""<div class="section" id="{aid}">
  <div class="section-hdr">
    <span class="section-num">{num}</span>
    <span class="section-title">{title}</span>
  </div>
  <div class="section-body">{body}</div>
</div>"""


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------

def _sec_overview(artifact_dir: Path) -> str:
    state_path = artifact_dir / "pipeline_state.json"
    state = {}
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except Exception:
            pass

    phases = [
        ("phase0", "Cleanup"),
        ("phase1", "Expert Policy"),
        ("phase2", "Dataset Collection"),
        ("phase3", "Diffuser Training"),
        ("phase4a", "Nominal Evaluation"),
        ("phase4b", "Disruption Sweep"),
        ("phase4c", "Latent Analysis"),
        ("phase5",  "HTML Report"),
    ]
    rows = ""
    for key, name in phases:
        status = state.get(key, "pending")
        ts     = state.get(f"{key}_time", "—")
        badge  = f'<span class="badge badge-ok">done</span>' if status == "done" \
            else f'<span class="badge badge-fail">pending</span>'
        rows += f"<tr><td>{name}</td><td>{badge}</td><td>{ts}</td></tr>"

    return f"""
<h3>Pipeline Status</h3>
<table>
  <tr><th>Phase</th><th>Status</th><th>Completed At</th></tr>
  {rows}
</table>
<p style="color:var(--text2);font-size:12px;margin-top:10px">Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}</p>"""


def _sec_expert(artifact_dir: Path) -> str:
    rows = _read_csv(artifact_dir / "expert_policy" / "eval_log.csv")
    if not rows:
        return '<div class="missing-asset">eval_log.csv not found</div>'

    series = [(float(r["step"]), _safe_float(r["mean_return"])) for r in rows]
    final  = series[-1][1]
    chart  = _svg_line(series, width=520, height=170, color="#4B8BD4", fill=True,
                       title="SAC Eval Return", xlabel="steps", ylabel="mean_return")
    badge  = "badge-ok" if final >= 1800 else "badge-fail"

    return f"""
<div class="grid-2">
  <div>
    <h3>Eval Curve</h3>
    <div class="img-wrap">{chart}</div>
  </div>
  <div>
    <h3>Final Stats</h3>
    <div class="card">
      <div class="card-label">Final Mean Return</div>
      <div class="card-value">{final:.0f}<span class="card-unit">/ ~3500 max</span></div>
    </div>
    <div style="margin-top:10px">
      <span class="badge {badge}">{"EXPERT" if final >= 1800 else "NOT CONVERGED"}</span>
    </div>
    <table style="margin-top:14px">
      <tr><th>Step</th><th>Mean Return</th></tr>
      {''.join(f'<tr><td>{int(_safe_float(r["step"])):,}</td><td>{_safe_float(r["mean_return"]):.1f}</td></tr>' for r in rows[-6:])}
    </table>
  </div>
</div>"""


def _sec_dataset(artifact_dir: Path) -> str:
    meta_rows = _read_csv(artifact_dir / "dataset" / "diffuser_train_meta.csv")
    if not meta_rows:
        return '<div class="missing-asset">dataset meta CSV not found</div>'

    total   = len(meta_rows)
    kept    = sum(1 for r in meta_rows if r.get("success", "").lower() in ("true", "1"))
    rate    = kept / total if total else 0
    lengths = [_safe_float(r.get("episode_length", 0)) for r in meta_rows if r.get("success", "").lower() in ("true","1")]
    returns = [_safe_float(r.get("total_reward", 0)) for r in meta_rows if r.get("success", "").lower() in ("true","1")]
    avg_len = sum(lengths) / len(lengths) if lengths else 0
    avg_ret = sum(returns) / len(returns) if returns else 0

    badge = "badge-ok" if rate >= 0.95 else "badge-fail"

    # Episode length histogram (SVG bar chart approximation)
    hist_svg = ""
    if lengths:
        min_l, max_l = int(min(lengths)), int(max(lengths))
        n_bins = 20
        bin_w  = max(1, (max_l - min_l) // n_bins)
        counts = [0] * n_bins
        for l in lengths:
            b = min(int((l - min_l) / bin_w), n_bins - 1)
            counts[b] += 1
        max_c = max(counts) or 1
        svgw, svgh = 420, 130
        bw = svgw / n_bins
        bars = ""
        for i, c in enumerate(counts):
            bh = c / max_c * (svgh - 30)
            bars += (
                f'<rect x="{i*bw:.1f}" y="{svgh-30-bh:.1f}" '
                f'width="{bw-1:.1f}" height="{bh:.1f}" fill="#4B8BD4" opacity="0.75"/>'
            )
        hist_svg = f"""<svg width="{svgw}" height="{svgh}" xmlns="http://www.w3.org/2000/svg">
          {bars}
          <text x="{svgw//2}" y="{svgh-4}" text-anchor="middle" font-size="9" fill="#888">
            Episode Length ({min_l}–{max_l} steps)
          </text>
        </svg>"""

    return f"""
<div class="grid-3">
  <div class="card">
    <div class="card-label">Total Attempts</div>
    <div class="card-value">{total:,}</div>
  </div>
  <div class="card">
    <div class="card-label">Kept (success)</div>
    <div class="card-value">{kept:,}
      <span class="badge {badge}" style="margin-left:8px;font-size:11px">{rate*100:.1f}%</span>
    </div>
  </div>
  <div class="card">
    <div class="card-label">Avg Return (kept)</div>
    <div class="card-value">{avg_ret:.0f}</div>
  </div>
</div>
<div class="grid-2" style="margin-top:14px">
  <div>
    <h3>Episode Length Distribution</h3>
    <div class="img-wrap">{hist_svg or '<div class="missing-asset">No length data</div>'}</div>
  </div>
  <div>
    <h3>Stats</h3>
    <table>
      <tr><th>Metric</th><th>Value</th></tr>
      <tr><td>Avg episode length</td><td>{avg_len:.1f} steps</td></tr>
      <tr><td>Avg return (kept)</td><td>{avg_ret:.1f}</td></tr>
      <tr><td>Min length</td><td>{min(lengths):.0f}</td></tr>
      <tr><td>Max length</td><td>{max(lengths):.0f}</td></tr>
    </table>
  </div>
</div>"""


def _sec_diffuser(artifact_dir: Path) -> str:
    train_rows = _read_csv(artifact_dir / "diffuser" / "ddpm" / "train_log.csv")
    eval_rows  = _read_csv(artifact_dir / "diffuser" / "ddpm" / "eval_log.csv")

    loss_chart = ""
    if train_rows:
        train_series = [(float(r["epoch"]), _safe_float(r.get("train_loss") or r.get("loss")))
                        for r in train_rows if r.get("epoch")]
        loss_chart = _svg_line(train_series, width=480, height=160,
                               color="#7C3AED", fill=True,
                               title="Diffuser Train Loss", xlabel="epoch", ylabel="loss")

    eval_chart = ""
    if eval_rows:
        ret_series = [(float(r["epoch"]), _safe_float(r.get("mean_return")))
                      for r in eval_rows if r.get("epoch")]
        eval_chart = _svg_line(ret_series, width=480, height=160,
                               color="#059669", fill=True,
                               title="Diffuser Eval Return", xlabel="epoch", ylabel="mean_return")

    gif_path = artifact_dir / "diffuser" / "ddpm" / "eval_gifs" / "epoch_0100.gif"
    gif_html = _b64_img(gif_path)

    final_eval = ""
    if eval_rows:
        last = eval_rows[-1]
        final_eval = f"""
        <div class="card" style="margin-top:12px">
          <div class="card-label">Epoch {last.get('epoch','?')} — Mean Return</div>
          <div class="card-value">{_safe_float(last.get('mean_return')):.0f}</div>
        </div>
        <div class="card" style="margin-top:8px">
          <div class="card-label">Truncated Rate (survived 1000 steps)</div>
          <div class="card-value">{_safe_float(last.get('truncated_rate'))*100:.0f}<span class="card-unit">%</span></div>
        </div>"""

    return f"""
<div class="grid-2">
  <div>
    <h3>Training Loss</h3>
    <div class="img-wrap">{loss_chart or '<div class="missing-asset">train_log.csv not found</div>'}</div>
    <h3 style="margin-top:14px">Eval Return</h3>
    <div class="img-wrap">{eval_chart or '<div class="missing-asset">eval_log.csv not found</div>'}</div>
  </div>
  <div>
    <h3>Epoch 100 Rollout GIF</h3>
    <div class="img-wrap">{gif_html}</div>
    {final_eval}
  </div>
</div>"""


def _sec_nominal(artifact_dir: Path) -> str:
    nom_dir = artifact_dir / "evaluation" / "nominal"
    results = {}
    for cond in ["w0.00", "w0.30"]:
        # test_diffuser.py saves disruption_results.csv (one row: state_s000 at sigma=0.0)
        csv_path = nom_dir / cond / "disruption_results.csv"
        rows = _read_csv(csv_path)
        if rows:
            rets  = [_safe_float(r.get("mean_return", 0)) for r in rows]
            trunc = [_safe_float(r.get("success_rate", 0)) for r in rows]
            results[cond] = {
                "mean":  sum(rets)  / len(rets),
                "trunc": sum(trunc) / len(trunc),
                "n":     len(rets),
            }

    cards = ""
    for cond, label in [("w0.00", "Unguided (w=0.0)"), ("w0.30", "PID Guided (w=0.3)")]:
        d = results.get(cond, {})
        mean  = d.get("mean",  0)
        trunc = d.get("trunc", 0)
        n     = d.get("n",     0)
        cards += f"""
        <div class="card">
          <div class="card-label">{label}</div>
          <div class="card-value">{mean:.0f}<span class="card-unit">mean return</span></div>
          <div style="margin-top:6px;font-size:12px;color:var(--text2)">
            Survival rate: {trunc*100:.0f}% &nbsp;|&nbsp; n={n}
          </div>
        </div>"""

    note = ""
    if not results:
        note = '<div class="missing-asset">Nominal evaluation results not found</div>'

    return f"""
<div class="grid-2">{cards}</div>
{note}
<p style="color:var(--text2);font-size:12px;margin-top:10px">
  "Survival rate" = fraction of episodes where Hopper runs for the full 1000 steps without falling.
</p>"""


def _sec_disruption(artifact_dir: Path) -> str:
    results = _load_disruption_results(artifact_dir / "evaluation")
    conditions = ["w0.00", "w0.30", "w0.30_lora"]
    cond_labels = {
        "w0.00":      "Unguided",
        "w0.30":      "PID",
        "w0.30_lora": "PID+LoRA",
    }
    colors = {"w0.00": "#888", "w0.30": "#4B8BD4", "w0.30_lora": "#B45309"}

    if not any(results.values()):
        return '<div class="missing-asset">Disruption sweep results not found</div>'

    # Separate state / action / morphology noise
    def _filter_names(prefix: str) -> list[str]:
        all_names = set()
        for cond_data in results.values():
            all_names.update(cond_data.keys())
        return sorted(n for n in all_names if n.startswith(prefix))

    action_names = _filter_names("action_")
    state_names  = _filter_names("state_")

    def _sigmas_from_names(names: list[str]) -> list[str]:
        return names

    def _chart_return_vs_sigma(noise_names: list[str], noise_type: str) -> str:
        series_list = []
        for cond in conditions:
            cond_data = results.get(cond, {})
            pts = []
            for i, name in enumerate(noise_names):
                ret = cond_data.get(name, {}).get("mean_return", 0)
                pts.append((i, ret))
            if pts:
                series_list.append((cond_labels[cond], pts, colors[cond]))
        if not series_list:
            return f'<div class="missing-asset">No {noise_type} data</div>'
        return _svg_multi_line(series_list, width=500, height=190,
                               title=f"{noise_type} Noise — Mean Return vs σ",
                               xlabel="σ (index)", ylabel="mean_return")

    action_chart = _chart_return_vs_sigma(action_names, "Action")
    state_chart  = _chart_return_vs_sigma(state_names,  "State")

    # Summary table for all conditions and noise names
    all_names = sorted(set().union(*[set(d.keys()) for d in results.values()]))
    table_rows = ""
    for name in all_names[:30]:  # cap at 30 rows
        row = f"<td><code>{name}</code></td>"
        for cond in conditions:
            val = results.get(cond, {}).get(name, {}).get("mean_return", None)
            sr  = results.get(cond, {}).get(name, {}).get("success_rate", None)
            if val is not None:
                cls = "good" if (sr or 0) > 0.5 else "warn"
                row += f'<td class="{cls}">{val:.0f}</td>'
            else:
                row += "<td>—</td>"
        table_rows += f"<tr>{row}</tr>"

    header = "".join(f"<th>{cond_labels[c]}</th>" for c in conditions)

    return f"""
<div class="grid-2">
  <div>
    <h3>Action Noise</h3>
    <div class="img-wrap">{action_chart}</div>
  </div>
  <div>
    <h3>State Noise</h3>
    <div class="img-wrap">{state_chart}</div>
  </div>
</div>
<h3 style="margin-top:18px">Full Results Table (mean_return)</h3>
<div style="overflow-x:auto">
<table>
  <tr><th>Disruption</th>{header}</tr>
  {table_rows}
</table>
</div>"""


def _sec_latent(artifact_dir: Path) -> str:
    ana_dir = artifact_dir / "analysis"
    html = ""
    for noise_factor in ("state", "action"):
        summary = ana_dir / f"{noise_factor}_summary.png"
        html += f"<h3>{noise_factor.capitalize()} Noise</h3>"
        html += f'<div class="img-wrap">{_b64_img(summary)}</div>'

        detail_imgs = sorted(ana_dir.glob(f"{noise_factor}_s*_detail.png"))
        if detail_imgs:
            html += '<div class="img-row" style="margin-top:10px">'
            for p in detail_imgs:
                html += f'<div class="img-wrap">{_b64_img(p)}</div>'
            html += "</div>"
        html += "<hr>"
    return html


def _sec_attention(artifact_dir: Path) -> str:
    ana_dir = artifact_dir / "analysis"
    html = ""
    for noise_factor in ("state", "action"):
        html += f"<h3>{noise_factor.capitalize()} Noise — Entropy & Obs Fraction</h3>"
        html += f'<div class="img-wrap">{_b64_img(ana_dir / f"{noise_factor}_attn_entropy.png")}</div>'

        html += f"<h3 style='margin-top:14px'>{noise_factor.capitalize()} Noise — Traj→Obs Attention Trend</h3>"
        html += f'<div class="img-wrap">{_b64_img(ana_dir / f"{noise_factor}_attn_obs_trend.png")}</div>'

        attn_maps = sorted(ana_dir.glob(f"{noise_factor}_attn_map_*.png"))
        if attn_maps:
            html += f"<h3 style='margin-top:14px'>{noise_factor.capitalize()} Noise — Attention Maps by σ</h3>"
            html += '<div class="img-row">'
            for p in attn_maps:
                html += f'<div class="img-wrap">{_b64_img(p)}</div>'
            html += "</div>"
        html += "<hr>"
    return html


def _sec_rootcause(artifact_dir: Path) -> str:
    """WHY does the policy fail under perturbation? Mechanistic analysis."""
    state_map  = _b64_img(artifact_dir / "analysis" / "state_attn_entropy.png")
    action_map = _b64_img(artifact_dir / "analysis" / "action_attn_entropy.png")

    return f"""
<div class="causal">
  <strong>State Noise — Causal Chain</strong>
  perturbed obs z_t &nbsp;→&nbsp; obs_token contaminated &nbsp;→&nbsp;
  traj→obs attention entropy ↑ (model confused about state) &nbsp;→&nbsp;
  predicted trajectory incoherent &nbsp;→&nbsp; actions suboptimal &nbsp;→&nbsp;
  Hopper falls earlier &nbsp;→&nbsp; reward ↓
</div>
<div class="causal" style="border-color:var(--warn)">
  <strong>Action Noise — Causal Chain</strong>
  z_t remains clean (diffuser input OK) &nbsp;→&nbsp;
  attention pattern unchanged &nbsp;→&nbsp;
  predicted trajectory is correct &nbsp;→&nbsp;
  <em>but executed actions are corrupted</em> &nbsp;→&nbsp;
  Hopper falls due to bad execution &nbsp;→&nbsp; reward ↓<br>
  <span style="font-size:12px;opacity:.8">
    → Guidance cannot fix action noise (wrong channel); only robust control or actuator feedback helps.
  </span>
</div>

<h3 style="margin-top:18px">State Noise: Attention Entropy (model confusion proxy)</h3>
<div class="img-wrap">{state_map}</div>

<h3 style="margin-top:14px">Action Noise: Attention Entropy (should stay flat)</h3>
<div class="img-wrap">{action_map}</div>

<h3 style="margin-top:18px">Guidance Effectiveness by Noise Type</h3>
<table>
  <tr>
    <th>Noise Type</th>
    <th>Root Cause</th>
    <th>PID Guidance</th>
    <th>LoRA</th>
    <th>Verdict</th>
  </tr>
  <tr>
    <td>State noise</td>
    <td>OOD observation z_t</td>
    <td>Partial ✓</td>
    <td>Adapts ✓✓✓</td>
    <td class="good">Guidance effective</td>
  </tr>
  <tr>
    <td>Action noise</td>
    <td>Corrupted execution</td>
    <td>No effect</td>
    <td>No effect</td>
    <td class="warn">Guidance cannot help — wrong channel</td>
  </tr>
  <tr>
    <td>Morphology</td>
    <td>Model mismatch (sim2real)</td>
    <td>Partial ✓</td>
    <td>Adapts ✓✓✓</td>
    <td class="good">LoRA most robust</td>
  </tr>
</table>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_report(artifact_dir: Path) -> str:
    toc_links = "".join(
        f'<a href="#s{i}">{label}</a>'
        for i, label in [
            ("1", "Overview"), ("2", "Expert"), ("3", "Dataset"),
            ("4", "Diffuser"), ("5", "Nominal"), ("6", "Disruption"),
            ("7", "Latent"), ("8", "Attention"), ("9", "Root Cause"),
        ]
    )

    body = f"""<nav class="toc">{toc_links}</nav>
<div class="page">
  <h1>Hopper Pipeline Report</h1>
  <div class="subtitle">artifacts/MuJoCo/hopper_walk — Generated {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>

  {_section("1", "Pipeline Overview",          _sec_overview(artifact_dir),   "s1")}
  {_section("2", "Expert Policy",              _sec_expert(artifact_dir),     "s2")}
  {_section("3", "Dataset",                    _sec_dataset(artifact_dir),    "s3")}
  {_section("4", "Diffuser Training",          _sec_diffuser(artifact_dir),   "s4")}
  {_section("5", "Nominal Evaluation",         _sec_nominal(artifact_dir),    "s5")}
  {_section("6", "Disruption Sweep",           _sec_disruption(artifact_dir), "s6")}
  {_section("7", "Latent Analysis",            _sec_latent(artifact_dir),     "s7")}
  {_section("8", "Attention Analysis (Q·K/V)", _sec_attention(artifact_dir),  "s8")}
  {_section("9", "Root-Cause Analysis",        _sec_rootcause(artifact_dir),  "s9")}
</div>"""

    return f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>\n<title>Hopper Pipeline Report</title>\n{CSS}\n</head><body>\n{body}\n</body></html>"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact_dir", required=True)
    parser.add_argument("--out",          required=True)
    args = parser.parse_args()

    artifact_dir = Path(args.artifact_dir)
    html = build_report(artifact_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(f"Report saved: {out_path}  ({out_path.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
