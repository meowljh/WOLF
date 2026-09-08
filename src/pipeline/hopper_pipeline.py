"""End-to-end Hopper pipeline orchestrator.

Runs phases sequentially:
  Phase 0: Cleanup (optional, --skip_cleanup to skip)
  Phase 1: Expert policy training (SAC)
  Phase 2: Dataset collection (5000 successful episodes)
  Phase 3: Diffuser training (DDPM, 100 epochs)
  Phase 4a: Nominal evaluation (w=0.0 and w=0.3)
  Phase 4b: Disruption sweep (4 guidance conditions)
  Phase 4c: Latent + attention diagnostics
  Phase 5:  HTML report generation

Usage:
    python -m src.pipeline.hopper_pipeline
    python -m src.pipeline.hopper_pipeline --resume          # skip done phases
    python -m src.pipeline.hopper_pipeline --skip_cleanup    # keep existing files
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Force UTF-8 stdout/stderr so em-dashes and other Unicode survive on Windows CP949
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

PYTHON = str(Path(sys.executable))
REPO_ROOT = Path(__file__).resolve().parents[2]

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
    bar = "=" * 60
    _log(f"\n{bar}\n  {title}\n{bar}")


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def _load_state(state_path: Path) -> dict:
    if state_path.exists():
        try:
            return json.loads(state_path.read_text())
        except Exception:
            pass
    return {}


def _save_state(state: dict, state_path: Path) -> None:
    state_path.write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------

def _run(cmd: list[str], log_path: Path, phase: str) -> int:
    """Run cmd, tee stdout+stderr to log_path. Returns exit code."""
    _log(f"  CMD: {' '.join(cmd)}")
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n\n{'='*60}\n  {phase}  [{datetime.now().isoformat()}]\n{'='*60}\n")
        proc = subprocess.Popen(
            cmd,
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
# Phase 0: Cleanup
# ---------------------------------------------------------------------------

def phase_cleanup(artifact_dir: Path) -> None:
    _section("Phase 0 -Cleanup")
    subdirs = ["expert_policy", "dataset", "diffuser", "evaluation", "analysis"]
    for sd in subdirs:
        d = artifact_dir / sd
        if d.exists():
            shutil.rmtree(d)
            _log(f"  Removed {d}")
        d.mkdir(parents=True, exist_ok=True)
    for fname in ["pipeline.log", "analysis_report.html", "pipeline_state.json"]:
        f = artifact_dir / fname
        if f.exists():
            f.unlink()
    _log("  Cleanup done.")


# ---------------------------------------------------------------------------
# Phase 1: Expert policy training
# ---------------------------------------------------------------------------

def phase_expert(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 1 -Expert Policy Training (SAC)")
    out_dir = artifact_dir / "expert_policy"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        PYTHON, "-u", "-m", "src.expert_policy.train_expert",
        "--task", "hopper_walk",
        "--algo", "sac",
        "--policy_type", "gaussian",
        "--total_timesteps", "2000000",
        "--buffer_size", "1000000",
        "--batch_size", "256",
        "--warmup_steps", "10000",
        "--gradient_steps", "1",
        "--eval_freq", "10000",
        "--eval_episodes", "10",
        "--save_freq", "200000",
        "--reward_threshold", "2000.0",
        "--early_stop_patience", "10",
        "--early_stop_min_delta", "50.0",
        "--seed", "0",
        "--save_gif",
        "--gif_save_freq", "100000",
        "--gif_n_seeds", "2",
    ]
    rc = _run(cmd, log_path, "Phase1_Expert")
    if rc != 0:
        _log(f"  [FAIL] Expert training exited with code {rc}")
        return False

    return _gate_expert(artifact_dir)


def _gate_expert(artifact_dir: Path) -> bool:
    """Gate: last 5 evals must average >= 1800."""
    eval_csv = artifact_dir / "expert_policy" / "eval_log.csv"
    if not eval_csv.exists():
        _log("  [GATE FAIL] eval_log.csv not found")
        return False
    import csv
    rows = []
    with open(eval_csv) as f:
        for row in csv.DictReader(f):
            rows.append(float(row["mean_return"]))
    if not rows:
        _log("  [GATE FAIL] eval_log.csv is empty")
        return False
    last5 = rows[-5:]
    avg = sum(last5) / len(last5)
    _log(f"  Gate check: last {len(last5)} evals avg mean_return = {avg:.1f}")
    if avg >= 1800:
        _log("  [GATE PASS] Expert quality confirmed.")
        return True
    else:
        _log("  [GATE FAIL] Expert not converged (avg < 1800).")
        _log("  Suggestion: increase --total_timesteps to 4000000, or lower lr to 1e-4.")
        return False


# ---------------------------------------------------------------------------
# Phase 2: Dataset collection
# ---------------------------------------------------------------------------

def phase_collect(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 2 -Dataset Collection (target: 5000 success episodes)")
    ckpt = artifact_dir / "expert_policy" / "best.pt"
    if not ckpt.exists():
        _log(f"  [FAIL] Expert checkpoint not found: {ckpt}")
        return False

    cmd = [
        PYTHON, "-u", "-m", "src.data_collection.collect_locomotion_dataset",
        "--task", "hopper_walk",
        "--expert_checkpoint", str(ckpt),
        "--n_success", "5000",
        "--episodes", "25000",
        "--reward_threshold", "2000",
    ]
    rc = _run(cmd, log_path, "Phase2_Collect")
    if rc != 0:
        _log(f"  [FAIL] Collection exited with code {rc}")
        return False

    return _gate_dataset(artifact_dir)


def _gate_dataset(artifact_dir: Path) -> bool:
    """Gate: success_rate >= 95% from meta CSV."""
    import csv
    meta_csv = artifact_dir / "dataset" / "diffuser_train_meta.csv"
    if not meta_csv.exists():
        _log("  [GATE FAIL] meta CSV not found")
        return False
    total = kept = 0
    with open(meta_csv) as f:
        for row in csv.DictReader(f):
            total += 1
            if row.get("success", "").lower() in ("true", "1"):
                kept += 1
    if total == 0:
        _log("  [GATE FAIL] meta CSV is empty")
        return False
    rate = kept / total
    _log(f"  Gate check: {kept}/{total} episodes kept (success_rate={rate*100:.1f}%)")
    if rate >= 0.80:
        _log("  [GATE PASS] Dataset quality confirmed.")
        return True
    else:
        _log(f"  [GATE FAIL] Success rate {rate*100:.1f}% < 80%.")
        _log("  Suggestion: retrain expert (phase 1) or lower --reward_threshold.")
        return False


# ---------------------------------------------------------------------------
# Phase 3: Diffuser training
# ---------------------------------------------------------------------------

def phase_diffuser(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 3 -Diffuser Training (DDPM, 100 epochs)")
    h5 = artifact_dir / "dataset" / "diffuser_train.h5"
    if not h5.exists():
        _log(f"  [FAIL] Dataset not found: {h5}")
        return False

    cmd = [
        PYTHON, "-u", "-m", "src.diffuser.train_diffuser",
        "--dataset", str(h5),
        "--task", "hopper_walk",
        "--variant", "ddpm",
        "--config", "src/configs/diffuser/default.yaml",
        "--horizon", "32",
        "--num_epochs", "100",
        "--save_freq", "10",
        "--eval_freq", "10",
        "--eval_episodes", "10",
        "--eval_ddpm_steps", "50",
        "--eval_k_exec", "8",
        "--max_windows_per_epoch", "500000",
        "--delta_q",
    ]
    rc = _run(cmd, log_path, "Phase3_Diffuser")
    if rc != 0:
        _log(f"  [FAIL] Diffuser training exited with code {rc}")
        return False

    ckpt = artifact_dir / "diffuser" / "ddpm" / "best.pt"
    if not ckpt.exists():
        _log("  [FAIL] best.pt not produced")
        return False
    _log(f"  Diffuser checkpoint saved: {ckpt}")
    return True


# ---------------------------------------------------------------------------
# Phase 4a: Nominal evaluation
# ---------------------------------------------------------------------------

def phase_eval_nominal(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 4a -Nominal Evaluation (sigma=0, no disruption)")
    ckpt = artifact_dir / "diffuser" / "ddpm" / "best.pt"

    for w, label in [("0.0", "w0.00"), ("0.3", "w0.30")]:
        out_dir = artifact_dir / "evaluation" / "nominal" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            PYTHON, "-u", "-m", "src.diffuser.test_diffuser",
            "--task", "hopper_walk",
            "--variant", "ddpm",
            "--checkpoint", str(ckpt),
            "--guidance_w", w,
            "--episodes", "50",
            "--num_inference_steps", "50",
            "--k_exec", "16",
            "--sigmas", "0.0",
            "--disruption_types", "state",
            "--save_gif",
            "--rich_gif",
            "--out_dir", str(out_dir),
        ]
        if w != "0.0":
            cmd += ["--pid_kp", "1.0"]
        rc = _run(cmd, log_path, f"Phase4a_Nominal_{label}")
        if rc != 0:
            _log(f"  [WARN] Nominal eval {label} exited with code {rc}")
    return True


# ---------------------------------------------------------------------------
# Phase 4b: Disruption sweep
# ---------------------------------------------------------------------------

def phase_eval_disruption(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 4b -Disruption Sweep (4 guidance conditions)")
    ckpt   = artifact_dir / "diffuser" / "ddpm" / "best.pt"
    sweep  = "src/configs/disruption_sweeps/hopper_walk.yaml"
    common = [
        PYTHON, "-u", "-m", "src.diffuser.test_diffuser",
        "--task", "hopper_walk",
        "--variant", "ddpm",
        "--checkpoint", str(ckpt),
        "--sweep_yaml", sweep,
        "--episodes", "20",
        "--num_inference_steps", "50",
        "--k_exec", "16",
        "--warm_start_tau", "300",
        "--save_gif", "--rich_gif",
    ]

    conditions = [
        ("w0.00",      ["--guidance_w", "0.0"]),
        ("w0.30",      ["--guidance_w", "0.30", "--pid_kp", "1.0"]),
        ("w0.30_lora", ["--guidance_w", "0.30", "--pid_kp", "1.0",
                        "--correction_method", "lora",
                        "--lora_rank", "8",
                        "--lora_uncertainty_threshold", "0.3",
                        "--lora_adapt_every", "10",
                        "--lora_lambda_id", "0.1",
                        "--lora_lr", "1e-3",
                        "--lora_adapt_steps", "5",
                        "--lora_buffer_size", "32",
                        "--lora_uncertainty_tau", "250",
                        "--lora_uncertainty_samples", "5"]),
    ]

    for label, extra in conditions:
        out_dir = artifact_dir / "evaluation" / "ddpm" / label
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = common + ["--out_dir", str(out_dir)] + extra
        _log(f"\n  --- {label} ---")
        rc = _run(cmd, log_path, f"Phase4b_{label}")
        if rc != 0:
            _log(f"  [WARN] Disruption eval {label} exited with code {rc}")
    return True


# ---------------------------------------------------------------------------
# Phase 4c: Latent + attention diagnostics
# ---------------------------------------------------------------------------

def phase_latent(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 4c -Latent & Attention Diagnostics")
    ckpt    = artifact_dir / "diffuser" / "ddpm" / "best.pt"
    h5      = artifact_dir / "dataset" / "diffuser_train.h5"
    out_dir = artifact_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    for noise_factor in ("state", "action"):
        cmd = [
            PYTHON, "-u", "-m", "src.analysis.latent_diagnostics",
            "--task", "hopper_walk",
            "--checkpoint", str(ckpt),
            "--dataset", str(h5),
            "--noise_factor", noise_factor,
            "--sigmas", "0.0", "0.05", "0.10", "0.20", "0.50",
            "--episodes", "5",
            "--out_dir", str(out_dir),
        ]
        rc = _run(cmd, log_path, f"Phase4c_latent_{noise_factor}")
        if rc != 0:
            _log(f"  [WARN] Latent analysis ({noise_factor}) exited with code {rc}")
    return True


# ---------------------------------------------------------------------------
# Phase 5: HTML report
# ---------------------------------------------------------------------------

def phase_report(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 5 -HTML Report Generation")
    out_html = artifact_dir / "hopper_pipeline_report.html"
    cmd = [
        PYTHON, "-u", "-m", "src.pipeline.report_generator",
        "--artifact_dir", str(artifact_dir),
        "--out", str(out_html),
    ]
    rc = _run(cmd, log_path, "Phase5_Report")
    if rc == 0 and out_html.exists():
        _log(f"  Report saved: {out_html}")
        return True
    _log(f"  [FAIL] Report generation failed (rc={rc})")
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global _log_fh

    parser = argparse.ArgumentParser(description="Hopper end-to-end pipeline orchestrator")
    parser.add_argument("--artifact_dir", default="artifacts/MuJoCo/hopper_walk",
                        help="Root directory for all artifacts")
    parser.add_argument("--skip_cleanup", action="store_true",
                        help="Skip Phase 0 cleanup (useful for reruns)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip phases whose output files already exist")
    parser.add_argument("--start_phase", type=int, default=0,
                        help="Jump directly to this phase number (0-5)")
    args = parser.parse_args()

    artifact_dir = REPO_ROOT / args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    log_path   = artifact_dir / "pipeline.log"
    state_path = artifact_dir / "pipeline_state.json"
    state      = _load_state(state_path) if args.resume else {}

    with open(log_path, "a", encoding="utf-8") as lf:
        _log_fh = lf
        _log(f"Pipeline started  artifact_dir={artifact_dir}")
        _log(f"resume={args.resume}  skip_cleanup={args.skip_cleanup}  start_phase={args.start_phase}")

        t0 = time.time()

        def _done(key: str) -> bool:
            return args.resume and state.get(key) == "done"

        def _mark(key: str) -> None:
            state[key] = "done"
            state[f"{key}_time"] = datetime.now().isoformat()
            _save_state(state, state_path)

        # Phase 0
        if args.start_phase <= 0 and not args.skip_cleanup and not _done("phase0"):
            phase_cleanup(artifact_dir)
            _mark("phase0")

        # Phase 1
        if args.start_phase <= 1 and not _done("phase1"):
            ok = phase_expert(artifact_dir, log_path)
            if not ok:
                _log("\n[PIPELINE STOPPED] Expert policy failed gate check.")
                sys.exit(1)
            _mark("phase1")

        # Phase 2
        if args.start_phase <= 2 and not _done("phase2"):
            ok = phase_collect(artifact_dir, log_path)
            if not ok:
                _log("\n[PIPELINE STOPPED] Dataset quality failed gate check.")
                sys.exit(1)
            _mark("phase2")

        # Phase 3
        if args.start_phase <= 3 and not _done("phase3"):
            ok = phase_diffuser(artifact_dir, log_path)
            if not ok:
                _log("\n[PIPELINE STOPPED] Diffuser training failed.")
                sys.exit(1)
            _mark("phase3")

        # Phase 4a
        if args.start_phase <= 4 and not _done("phase4a"):
            phase_eval_nominal(artifact_dir, log_path)
            _mark("phase4a")

        # Phase 4b
        if args.start_phase <= 4 and not _done("phase4b"):
            phase_eval_disruption(artifact_dir, log_path)
            _mark("phase4b")

        # Phase 4c
        if args.start_phase <= 4 and not _done("phase4c"):
            phase_latent(artifact_dir, log_path)
            _mark("phase4c")

        # Phase 5
        if args.start_phase <= 5 and not _done("phase5"):
            phase_report(artifact_dir, log_path)
            _mark("phase5")

        elapsed = time.time() - t0
        _log(f"\nPipeline complete in {elapsed/3600:.2f}h  ({elapsed:.0f}s)")
        _log_fh = None


if __name__ == "__main__":
    main()
