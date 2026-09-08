"""Shadow Manipulate Pen — Kinematic vs Euclidean comparison pipeline.

Phases
------
  Phase 0  Cleanup (optional, --skip_cleanup)
  Phase 1  Expert policy training (TQC + dense, shared by both variants)
  Phase 2a Kinematic dataset collection  (shadow_manipulate_pen_kin, 45-dim SO(3))
  Phase 2b Euclidean dataset collection  (shadow_manipulate_pen_euc, 31-dim flat)
  Phase 3a JointTokenDiffuser training   (kinematic, --model_type joint_token)
  Phase 3b TrajectoryDiffuser training   (euclidean, --model_type trajectory)
  Phase 4  Perturbed evaluation (no guidance, w=0.0, both variants)
  Phase 5  Latent / attention analysis   (PCA, Q/K/V heatmaps)
  Phase 6  Guidance ablation sweep       (G0..G5 for euc, G0..G5+M1/M2 for kin)

Progress is persisted in progress.json; use --resume to skip completed phases.

Usage
-----
    python -m src.pipeline.shadow_pen_pipeline
    python -m src.pipeline.shadow_pen_pipeline --resume
    python -m src.pipeline.shadow_pen_pipeline --start_phase 3a
    python -m src.pipeline.shadow_pen_pipeline --skip_cleanup
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

PYTHON = str(Path(sys.executable))
REPO_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Artifact layout — follows ArtifactPaths conventions (spec.paths.*)
# ---------------------------------------------------------------------------

# Pipeline-level anchor: progress, logs, report, analysis, ablation
BASE_DIR     = REPO_ROOT / "artifacts" / "Shadow" / "shadow_manipulate_pen"

# Expert: spec("shadow_manipulate_pen").paths.expert_policy_dir
EXPERT_DIR   = BASE_DIR / "expert_policy"

# Per-variant datasets: spec("shadow_manipulate_pen_kin").paths.dataset_dir, etc.
_ARTS = REPO_ROOT / "artifacts" / "Shadow"
DATASET_KIN  = _ARTS / "shadow_manipulate_pen_kin"  / "dataset"
DATASET_EUC  = _ARTS / "shadow_manipulate_pen_euc"  / "dataset"

# Per-variant diffuser: spec.paths.diffuser_dir / "ddpm" (default variant)
DIFFUSER_KIN = _ARTS / "shadow_manipulate_pen_kin"  / "diffuser" / "ddpm"
DIFFUSER_EUC = _ARTS / "shadow_manipulate_pen_euc"  / "diffuser" / "ddpm"

EVAL_DIR     = BASE_DIR / "eval_perturbed"
ANALYSIS_DIR = BASE_DIR / "analysis"
ABLATION_DIR = BASE_DIR / "guidance_ablation"

TASK_KIN = "shadow_manipulate_pen_kin"
TASK_EUC = "shadow_manipulate_pen_euc"
TASK_ENV = "shadow_manipulate_pen"   # base task — expert training, env_id

# Progress file — JSON mapping phase_key -> {status, ts, metrics}
PROGRESS_FILE = BASE_DIR / "progress.json"

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_log_fh = None


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if _log_fh is not None:
        _log_fh.write(line + "\n")
        _log_fh.flush()


def _section(title: str) -> None:
    bar = "=" * 64
    _log(f"\n{bar}\n  {title}\n{bar}")


# ---------------------------------------------------------------------------
# Progress persistence
# ---------------------------------------------------------------------------

def _load_progress() -> dict:
    if PROGRESS_FILE.exists():
        try:
            return json.loads(PROGRESS_FILE.read_text())
        except Exception:
            pass
    return {}


def _save_progress(state: dict) -> None:
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROGRESS_FILE.write_text(json.dumps(state, indent=2))


def _phase_done(state: dict, key: str) -> bool:
    return state.get(key, {}).get("status") == "done"


def _mark(state: dict, key: str, status: str, metrics: dict | None = None) -> None:
    state[key] = {
        "status": status,
        "ts": datetime.now().isoformat(),
        "metrics": metrics or {},
    }
    _save_progress(state)
    _write_report(state)


# ---------------------------------------------------------------------------
# HTML report generator
# ---------------------------------------------------------------------------

_REPORT_TEMPLATE = Path(__file__).parent / "report.html"
_REPORT_OUTPUT   = BASE_DIR / "report.html"

def _write_report(state: dict) -> None:
    """Embed current progress.json state into report.html and write to artifacts dir."""
    if not _REPORT_TEMPLATE.exists():
        return
    try:
        html = _REPORT_TEMPLATE.read_text(encoding="utf-8")

        # Build ablation_results from state
        ab_kin: dict = {}
        ab_euc: dict = {}
        for key, val in state.items():
            if key.startswith("ablation_kin_"):
                cond = key[len("ablation_kin_"):]
                ab_kin[cond] = val.get("metrics", {})
            elif key.startswith("ablation_euc_"):
                cond = key[len("ablation_euc_"):]
                ab_euc[cond] = val.get("metrics", {})

        phases_state = {
            k: v for k, v in state.items()
            if not k.startswith("ablation_")
        }

        state_js = json.dumps({
            "updated_at": datetime.now().isoformat(),
            "phases": phases_state,
            "ablation_results": {"kin": ab_kin, "euc": ab_euc},
        }, indent=2)

        # Replace the PIPELINE_STATE object in the template
        import re
        html = re.sub(
            r"const PIPELINE_STATE = \{.*?\};",
            f"const PIPELINE_STATE = {state_js};",
            html, flags=re.DOTALL, count=1,
        )
        _REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        _REPORT_OUTPUT.write_text(html, encoding="utf-8")
    except Exception as exc:
        _log(f"  [WARN] report update failed: {exc}")


# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------

def _run(cmd: list[str], log_path: Path, phase: str) -> int:
    _log(f"  CMD: {' '.join(str(c) for c in cmd)}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n{'='*64}\n  {phase}  [{datetime.now().isoformat()}]\n{'='*64}\n")
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=str(REPO_ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        proc.wait()
    return proc.returncode


# ---------------------------------------------------------------------------
# Phase 0 — Cleanup
# ---------------------------------------------------------------------------

def phase_cleanup() -> None:
    import shutil
    _section("Phase 0 — Cleanup")
    keep = {"expert_policy", "pipeline.md", "pipeline.log", "progress.json"}
    for item in BASE_DIR.iterdir():
        if item.name not in keep:
            try:
                if item.is_dir():
                    shutil.rmtree(item)
                    _log(f"  Removed dir  {item.name}/")
                else:
                    item.unlink()
                    _log(f"  Removed file {item.name}")
            except Exception as e:
                _log(f"  [WARN] Could not remove {item.name}: {e}")
    _log("  Cleanup done.")


# ---------------------------------------------------------------------------
# Phase 1 — Expert policy (shared, TQC + dense reward)
# ---------------------------------------------------------------------------

def phase_expert(state: dict, log: Path, args) -> bool:
    _section("Phase 1 — Expert Policy (TQC + dense, 1M steps)")

    if _phase_done(state, "expert") and not args.force:
        _log("  [SKIP] Expert already done (--resume).")
        return True

    EXPERT_DIR.mkdir(parents=True, exist_ok=True)
    _mark(state, "expert", "running")

    # train_expert saves to spec.paths.expert_policy_dir automatically;
    # there is NO --output_dir flag — the dir is determined by --task.
    cmd = [
        PYTHON, "-u", "-m", "src.expert_policy.train_expert",
        "--task",            TASK_ENV,
        "--algo",            "tqc",
        "--reward_type",     "dense",
        "--total_timesteps", "1000000",
        "--buffer_size",     "1000000",
        "--batch_size",      "256",
        "--warmup_steps",    "10000",
        "--gradient_steps",  "2",
        "--eval_freq",       "20000",
        "--eval_episodes",   "50",
        "--save_freq",       "200000",
        "--save_gif",
        "--gif_save_freq",   "100000",
        "--early_stop_patience", "0",
        "--seed",            "0",
    ]
    rc = _run(cmd, log, "Phase1_Expert")
    if rc != 0:
        _mark(state, "expert", "failed")
        _log(f"  [FAIL] Expert training exited {rc}")
        return False

    metrics = _read_expert_metrics(EXPERT_DIR)
    _mark(state, "expert", "done", metrics)
    _log(f"  [DONE] Expert: success_rate={metrics.get('success_rate', '?')}")
    return True


def _read_expert_metrics(expert_dir: Path) -> dict:
    import csv
    csv_path = expert_dir / "eval_log.csv"
    if not csv_path.exists():
        return {}
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return {}
    last = rows[-1]
    return {
        "success_rate": float(last.get("success_rate", 0)),
        "mean_return":  float(last.get("mean_return", 0)),
        "steps":        int(last.get("step", 0)),
    }


# ---------------------------------------------------------------------------
# Phases 2a / 2b — Dataset collection
# ---------------------------------------------------------------------------

def _expert_ckpt() -> Path:
    """Return best available expert checkpoint from EXPERT_DIR."""
    # train_expert saves best.pt when a new high-score is reached,
    # and <algo>_<steps>.pt for periodic checkpoints.
    for name in ("best.pt", "tqc_1000000.pt", "sac_her_final.pt", "sac_best.pt"):
        p = EXPERT_DIR / name
        if p.exists():
            return p
    # fallback: most recent .pt in the dir
    pts = sorted(EXPERT_DIR.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    if pts:
        return pts[0]
    raise FileNotFoundError(f"No expert checkpoint found in {EXPERT_DIR}")


def phase_collect(state: dict, log: Path, args, variant: str) -> bool:
    """variant: 'kin' or 'euc'."""
    phase_key = f"collect_{variant}"
    _section(f"Phase 2{'a' if variant == 'kin' else 'b'} — Dataset Collection ({variant})")

    if _phase_done(state, phase_key) and not args.force:
        _log(f"  [SKIP] {phase_key} already done.")
        return True

    task = TASK_KIN if variant == "kin" else TASK_EUC
    out_dir = DATASET_KIN if variant == "kin" else DATASET_EUC
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = _expert_ckpt()
    _mark(state, phase_key, "running")

    # collect_diffuser_dataset saves to spec.paths.dataset_h5 by default
    # (artifacts/Shadow/shadow_manipulate_pen_{kin|euc}/dataset/diffuser_train.h5).
    # No --output needed; --algo must match the policy class in the checkpoint.
    cmd = [
        PYTHON, "-u", "-m", "src.data_collection.collect_diffuser_dataset",
        "--task",              task,
        "--algo",              "tqc",
        "--expert_checkpoint", str(ckpt),
        "--episodes",          "20000",   # attempt up to 20K to collect 2K successes
    ]
    rc = _run(cmd, log, f"Phase2_{variant}_Collect")
    if rc != 0:
        _mark(state, phase_key, "failed")
        return False

    h5 = DATASET_KIN / "diffuser_train.h5" if variant == "kin" else DATASET_EUC / "diffuser_train.h5"
    metrics = _read_dataset_metrics(h5)
    _mark(state, phase_key, "done", metrics)
    _log(f"  [DONE] collect_{variant}: {metrics.get('n_success','?')} success episodes")
    return True


def _read_dataset_metrics(h5_path: Path) -> dict:
    import csv
    csv_path = Path(str(h5_path).replace(".h5", "_meta.csv"))
    if not csv_path.exists():
        return {}
    total = kept = 0
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            total += 1
            if row.get("success", "").lower() in ("true", "1"):
                kept += 1
    return {"n_total": total, "n_success": kept}


# ---------------------------------------------------------------------------
# Phases 3a / 3b — Diffuser training
# ---------------------------------------------------------------------------

def phase_diffuser(state: dict, log: Path, args, variant: str) -> bool:
    """variant: 'kin' or 'euc'."""
    phase_key = f"diffuser_{variant}"
    label = f"Phase 3{'a' if variant == 'kin' else 'b'} — Diffuser ({variant})"
    _section(label)

    if _phase_done(state, phase_key) and not args.force:
        _log(f"  [SKIP] {phase_key} already done.")
        return True

    task       = TASK_KIN if variant == "kin" else TASK_EUC
    dataset    = DATASET_KIN if variant == "kin" else DATASET_EUC
    out_dir    = DIFFUSER_KIN if variant == "kin" else DIFFUSER_EUC
    model_type = "joint_token" if variant == "kin" else "trajectory"
    out_dir.mkdir(parents=True, exist_ok=True)

    h5 = dataset / "diffuser_train.h5"
    if not h5.exists():
        _log(f"  [FAIL] Dataset H5 not found: {h5}")
        _mark(state, phase_key, "failed")
        return False

    _mark(state, phase_key, "running")

    # --output_dir overrides the default spec.paths.diffuser_dir/ddpm path so
    # the checkpoint lands at DIFFUSER_KIN/best.pt as the pipeline expects.
    # Note: --prediction_type does NOT exist in train_diffuser.py.
    cmd = [
        PYTHON, "-u", "-m", "src.diffuser.train_diffuser",
        "--task",           task,
        "--dataset",        str(h5),
        "--output_dir",     str(out_dir),
        "--model_type",     model_type,
        "--variant",        "ddpm",
        "--horizon",        "8",
        "--num_epochs",     "300",
        "--save_freq",      "50",
        "--eval_freq",      "25",
        "--eval_episodes",  "20",
        "--eval_ddpm_steps","50",
        "--max_windows_per_epoch", "500000",
    ]
    rc = _run(cmd, log, f"Phase3_{variant}_Diffuser")
    if rc != 0:
        _mark(state, phase_key, "failed")
        return False

    metrics = _read_diffuser_metrics(out_dir)
    _mark(state, phase_key, "done", metrics)
    _log(f"  [DONE] diffuser_{variant}: best_val={metrics.get('best_val_loss','?')}")
    return True


def _read_diffuser_metrics(diffuser_dir: Path) -> dict:
    import csv
    csv_path = diffuser_dir / "train_log.csv"
    if not csv_path.exists():
        return {}
    rows = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return {}
    best_val = min(float(r.get("val_loss", 999)) for r in rows)
    last = rows[-1]
    return {
        "best_val_loss":  best_val,
        "final_val_loss": float(last.get("val_loss", 0)),
        "epochs":         int(last.get("epoch", 0)),
    }


# ---------------------------------------------------------------------------
# Phase 4 — Perturbed evaluation (no guidance)
# ---------------------------------------------------------------------------

def phase_eval_perturbed(state: dict, log: Path, args, variant: str) -> bool:
    phase_key = f"eval_perturbed_{variant}"
    _section(f"Phase 4 — Perturbed Eval (no guidance, {variant})")

    if _phase_done(state, phase_key) and not args.force:
        _log(f"  [SKIP] {phase_key} already done.")
        return True

    task    = TASK_KIN if variant == "kin" else TASK_EUC
    diff_dir = DIFFUSER_KIN if variant == "kin" else DIFFUSER_EUC
    out_dir  = EVAL_DIR / f"{variant}_no_guidance"
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = diff_dir / "best.pt"
    if not ckpt.exists():
        _log(f"  [FAIL] Diffuser checkpoint not found: {ckpt}")
        _mark(state, phase_key, "failed")
        return False

    _mark(state, phase_key, "running")

    # eval_diffuser.py is a clean-env baseline (no disruption, no guidance).
    # Correct flags: --out_dir (not --output_dir), --episodes (not --n_episodes),
    #                --ddim_steps (not --num_inference_steps). No --disruption/--w.
    cmd = [
        PYTHON, "-u", "-m", "src.diffuser.eval_diffuser",
        "--task",       task,
        "--checkpoint", str(ckpt),
        "--out_dir",    str(out_dir),
        "--episodes",   "100",
        "--ddim_steps", "50",
        "--save_gif",
        "--seed",       "0",
    ]
    rc = _run(cmd, log, f"Phase4_{variant}_PerturbedEval")
    if rc != 0:
        _mark(state, phase_key, "failed")
        return False

    metrics = _read_eval_metrics(out_dir)
    _mark(state, phase_key, "done", metrics)
    _log(f"  [DONE] perturbed_eval_{variant}: "
         f"nominal={metrics.get('nominal_success','?')} "
         f"perturbed={metrics.get('perturbed_success','?')}")
    return True


def _read_eval_metrics(eval_dir: Path) -> dict:
    import csv
    summary = eval_dir / "summary.csv"
    if not summary.exists():
        return {}
    rows = []
    with open(summary) as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if len(rows) >= 2:
        return {
            "nominal_success":   float(rows[0].get("success_rate", 0)),
            "perturbed_success": float(rows[1].get("success_rate", 0)),
            "success_drop":      float(rows[0].get("success_rate", 0)) - float(rows[1].get("success_rate", 0)),
        }
    return {}


# ---------------------------------------------------------------------------
# Phase 5 — Latent / Attention analysis
# ---------------------------------------------------------------------------

def phase_analysis(state: dict, log: Path, args) -> bool:
    _section("Phase 5 — Latent / Attention Analysis")

    if _phase_done(state, "analysis") and not args.force:
        _log("  [SKIP] analysis already done.")
        return True

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    _mark(state, "analysis", "running")

    ckpt_kin = DIFFUSER_KIN / "best.pt"
    ckpt_euc = DIFFUSER_EUC / "best.pt"
    h5_kin   = DATASET_KIN / "diffuser_train.h5"
    h5_euc   = DATASET_EUC / "diffuser_train.h5"

    ok = True
    for variant, ckpt in [("kin", ckpt_kin), ("euc", ckpt_euc)]:
        if not ckpt.exists():
            _log(f"  [WARN] {variant} checkpoint missing, skip analysis")
            continue
        # --dataset is now optional (PCA uses σ=0 rollout as reference, not HDF5 z_t)
        cmd = [
            PYTHON, "-u", "-m", "src.analysis.latent_diagnostics",
            "--task",         TASK_KIN if variant == "kin" else TASK_EUC,
            "--checkpoint",   str(ckpt),
            "--noise_factor", "state",
            "--sigmas",       "0.0", "0.05", "0.10", "0.20", "0.40",
            "--episodes",     "10",
            "--out_dir",      str(ANALYSIS_DIR / f"{variant}_latent"),
        ]
        rc = _run(cmd, log, f"Phase5_{variant}_Latent")
        if rc != 0:
            _log(f"  [WARN] latent_diagnostics {variant} failed (rc={rc})")
            ok = False

    _mark(state, "analysis", "done" if ok else "partial")
    return True


# ---------------------------------------------------------------------------
# Phase 6 — Guidance ablation
# ---------------------------------------------------------------------------

# Euclidean ablation conditions
EUC_CONDITIONS = [
    ("G0_none",      {"error_mode": "none",      "w": "0.0"}),
    ("G1_pid_flat",  {"error_mode": "euclidean",  "w": "0.3"}),
    ("G2_lora",      {"correction_method": "lora","w": "0.0"}),
    ("G3_proj",      {"z_proj_steps": "3",        "w": "0.0"}),
    ("G4_lora_pid",  {"correction_method": "lora","error_mode": "euclidean", "w": "0.3"}),
    ("G5_proj_pid",  {"z_proj_steps": "3",        "error_mode": "euclidean", "w": "0.3"}),
]

# Kinematic ablation conditions
KIN_CONDITIONS = [
    ("G0_none",         {"error_mode": "none",     "w": "0.0"}),
    ("G1M1_pid_logmap", {"error_mode": "manifold", "rotation_method": "log_map_push_forward", "w": "0.3"}),
    ("G1M2_pid_energy", {"error_mode": "manifold", "rotation_method": "scalar_energy_autodiff", "w": "0.3"}),
    ("G2_lora",         {"correction_method": "lora", "w": "0.0"}),
    ("G3_proj",         {"z_proj_steps": "3",      "w": "0.0"}),
    ("G4_lora_pid",     {"correction_method": "lora", "error_mode": "manifold",
                         "rotation_method": "log_map_push_forward", "w": "0.3"}),
    ("G5_proj_pid",     {"z_proj_steps": "3",      "error_mode": "manifold",
                         "rotation_method": "log_map_push_forward", "w": "0.3"}),
]


def _ablation_cmd_kin(ckpt: Path, out_dir: Path) -> list[str]:
    """Kinematic rotation guidance ablation — uses eval_rotation_guidance_ablation.py."""
    return [
        PYTHON, "-u", "-m", "src.evaluation.eval_rotation_guidance_ablation",
        "--task",        TASK_KIN,
        "--checkpoint",  str(ckpt),
        "--output_dir",  str(out_dir),
        "--n_episodes",  "100",
        "--n_sigmas",    "4",
    ]


def _ablation_cmd_euc_g0(task: str, ckpt: Path, out_dir: Path) -> list[str]:
    """Euclidean G0 (no guidance) — uses eval_diffuser.py (clean eval)."""
    return [
        PYTHON, "-u", "-m", "src.diffuser.eval_diffuser",
        "--task",       task,
        "--checkpoint", str(ckpt),
        "--out_dir",    str(out_dir),
        "--episodes",   "100",
        "--ddim_steps", "50",
        "--save_gif",
        "--seed",       "0",
    ]


def phase_ablation(state: dict, log: Path, args, variant: str) -> bool:
    task  = TASK_KIN if variant == "kin" else TASK_EUC
    ckpt  = (DIFFUSER_KIN if variant == "kin" else DIFFUSER_EUC) / "best.pt"

    if not ckpt.exists():
        _log(f"  [SKIP] {variant} ablation: no checkpoint at {ckpt}")
        return False

    all_ok = True

    if variant == "kin":
        # KIN: single call to eval_rotation_guidance_ablation.py covers NONE/M1/M2
        _section("Phase 6 — Ablation KIN (NONE / M1 log-map / M2 energy)")
        phase_key = "ablation_kin_rotation"
        if _phase_done(state, phase_key) and not args.force:
            _log(f"  [SKIP] {phase_key}")
            return True
        out_dir = ABLATION_DIR / "kin"
        out_dir.mkdir(parents=True, exist_ok=True)
        _mark(state, phase_key, "running")
        rc = _run(_ablation_cmd_kin(ckpt, out_dir), log, "Phase6_kin_rotation")
        if rc != 0:
            _mark(state, phase_key, "failed"); all_ok = False
        else:
            _mark(state, phase_key, "done")
            _log("  [DONE] kin rotation guidance ablation")

    else:
        # EUC: G0 baseline via eval_diffuser; G1-G5 require eval_guided.py (TODO)
        conditions = EUC_CONDITIONS
        for cond_name, params in conditions:
            _section(f"Phase 6 — Ablation EUC / {cond_name}")
            phase_key = f"ablation_euc_{cond_name}"
            if _phase_done(state, phase_key) and not args.force:
                _log(f"  [SKIP] {phase_key}")
                continue
            out_dir = ABLATION_DIR / "euc" / cond_name
            out_dir.mkdir(parents=True, exist_ok=True)
            _mark(state, phase_key, "running")

            if cond_name == "G0_none":
                cmd = _ablation_cmd_euc_g0(task, ckpt, out_dir)
                rc  = _run(cmd, log, f"Phase6_euc_{cond_name}")
            else:
                # G1-G5 require guided sampler + disruption — eval_guided.py (not yet written)
                _log(f"  [TODO] {cond_name} needs eval_guided.py — skipping for now")
                _mark(state, phase_key, "skipped")
                continue

            if rc != 0:
                _mark(state, phase_key, "failed"); all_ok = False
            else:
                metrics = _read_eval_metrics(out_dir)
                _mark(state, phase_key, "done", metrics)
                _log(f"  [DONE] {cond_name}: success={metrics.get('nominal_success','?')}")

    return all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

PHASE_ORDER = [
    "cleanup", "expert",
    "collect_kin", "collect_euc",
    "diffuser_kin", "diffuser_euc",
    "eval_perturbed_kin", "eval_perturbed_euc",
    "analysis",
    "ablation_kin", "ablation_euc",
]


def _phase_idx(name: str) -> int:
    mapping = {
        "0": 0, "1": 1,
        "2a": 2, "2b": 3,
        "3a": 4, "3b": 5,
        "4": 6,
        "5": 8,
        "6": 9,
        "cleanup": 0, "expert": 1,
        "collect_kin": 2, "collect_euc": 3,
        "diffuser_kin": 4, "diffuser_euc": 5,
        "eval_perturbed_kin": 6, "eval_perturbed_euc": 7,
        "analysis": 8,
        "ablation_kin": 9, "ablation_euc": 10,
    }
    return mapping.get(name, 0)


def main() -> None:
    global _log_fh

    parser = argparse.ArgumentParser(description="Shadow Pen Kin/Euc comparison pipeline")
    parser.add_argument("--resume",       action="store_true",
                        help="Skip phases already marked done in progress.json")
    parser.add_argument("--force",        action="store_true",
                        help="Re-run phases even if marked done")
    parser.add_argument("--skip_cleanup", action="store_true",
                        help="Do not wipe artifact subdirectories on start")
    parser.add_argument("--start_phase",  default="",
                        help="Skip all phases before this one (e.g. 3a, diffuser_kin)")
    args = parser.parse_args()

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    log_path = BASE_DIR / "pipeline.log"
    _log_fh = open(log_path, "a", encoding="utf-8")

    try:
        _log(f"\n{'#'*64}")
        _log(f"  Shadow Pen Pipeline  [{datetime.now().isoformat()}]")
        _log(f"{'#'*64}\n")

        state = _load_progress() if args.resume else {}
        start_idx = _phase_idx(args.start_phase) if args.start_phase else 0

        # Phase 0 — cleanup
        if start_idx <= 0 and not args.skip_cleanup and not args.resume:
            phase_cleanup()

        # Phase 1 — expert
        if start_idx <= 1:
            ok = phase_expert(state, log_path, args)
            if not ok:
                _log("[ABORT] Expert training failed.")
                return

        # Phase 2a/2b — collect
        if start_idx <= 2:
            ok = phase_collect(state, log_path, args, "kin")
            if not ok:
                _log("[ABORT] Kinematic collection failed.")
                return
        if start_idx <= 3:
            ok = phase_collect(state, log_path, args, "euc")
            if not ok:
                _log("[ABORT] Euclidean collection failed.")
                return

        # Phase 3a/3b — diffuser
        if start_idx <= 4:
            ok = phase_diffuser(state, log_path, args, "kin")
            if not ok:
                _log("[ABORT] Kinematic diffuser training failed.")
                return
        if start_idx <= 5:
            ok = phase_diffuser(state, log_path, args, "euc")
            if not ok:
                _log("[ABORT] Euclidean diffuser training failed.")
                return

        # Phase 4 — perturbed eval
        if start_idx <= 6:
            phase_eval_perturbed(state, log_path, args, "kin")
        if start_idx <= 7:
            phase_eval_perturbed(state, log_path, args, "euc")

        # Phase 5 — analysis
        if start_idx <= 8:
            phase_analysis(state, log_path, args)

        # Phase 6 — ablation
        if start_idx <= 9:
            phase_ablation(state, log_path, args, "kin")
        if start_idx <= 10:
            phase_ablation(state, log_path, args, "euc")

        _log("\n" + "#" * 64)
        _log("  Pipeline complete.")
        _log("#" * 64)

    finally:
        if _log_fh:
            _log_fh.close()


if __name__ == "__main__":
    main()
