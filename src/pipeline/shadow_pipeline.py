"""End-to-end Shadow Hand ManipulateBlock pipeline orchestrator.

Runs phases sequentially:
  Phase 0: Cleanup (optional, --skip_cleanup to skip)
  Phase 1: Expert policy training (TQC + dense reward)
  Phase 2: Dataset collection (2000 successful episodes)
  Phase 3: Diffuser training — three variants in sequence:
             3a: ddpm        (Euclidean baseline)
             3b: igso3       (SO(3) diffusion, IGSO(3) noise)
             3c: flow_matching (Riemannian FM on S³)
  Phase 4a: Nominal evaluation (all 3 variants, w=0.0 and w=0.3)
  Phase 4b: Disruption sweep (rotation/action/dynamics perturbation)
  Phase 4c: Latent & attention diagnostics
  Phase 5:  HTML report generation

Research goal:
  Compare ddpm vs igso3 vs flow_matching under state/rotation perturbation.
  Hypothesis: SO(3)-aware variants are more robust to quaternion noise.

Usage:
    python -m src.pipeline.shadow_pipeline
    python -m src.pipeline.shadow_pipeline --resume
    python -m src.pipeline.shadow_pipeline --start_phase 3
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

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf8"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() not in ("utf-8", "utf8"):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

PYTHON = str(Path(sys.executable))
REPO_ROOT = Path(__file__).resolve().parents[2]

TASK = "shadow_manipulate_block"
VARIANTS = ("ddpm", "igso3", "flow_matching")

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
    _section("Phase 0 - Cleanup")
    subdirs = ["expert_policy", "dataset", "diffuser", "evaluation", "analysis"]
    for sd in subdirs:
        d = artifact_dir / sd
        if d.exists():
            shutil.rmtree(d)
            _log(f"  Removed {d}")
        d.mkdir(parents=True, exist_ok=True)
    for fname in ["pipeline.log", "shadow_pipeline_report.html", "pipeline_state.json"]:
        f = artifact_dir / fname
        if f.exists():
            f.unlink()
    _log("  Cleanup done.")


# ---------------------------------------------------------------------------
# Phase 1: Expert policy training (TQC + dense)
# ---------------------------------------------------------------------------

def phase_expert(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 1 - Expert Policy Training (TQC + dense, 5M steps)")
    out_dir = artifact_dir / "expert_policy"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        PYTHON, "-u", "-m", "src.expert_policy.train_expert",
        "--task", TASK,
        "--algo", "tqc",
        "--reward_type", "dense",      # dense: -rotation_distance per step
        "--total_timesteps", "5000000",
        "--buffer_size", "1000000",
        "--batch_size", "256",
        "--warmup_steps", "10000",
        "--gradient_steps", "2",       # TQC benefits from extra updates
        "--eval_freq", "20000",
        "--eval_episodes", "20",
        "--save_freq", "500000",
        "--early_stop_patience", "0",  # let it run full 5M (dexterous task)
        "--seed", "0",
    ]
    rc = _run(cmd, log_path, "Phase1_Expert")
    if rc != 0:
        _log(f"  [FAIL] Expert training exited with code {rc}")
        return False

    return _gate_expert(artifact_dir)


def _gate_expert(artifact_dir: Path) -> bool:
    """Gate: last 5 evals must have success_rate >= 0.15 (dexterous task)."""
    import csv
    eval_csv = artifact_dir / "expert_policy" / "eval_log.csv"
    if not eval_csv.exists():
        _log("  [GATE FAIL] eval_log.csv not found")
        return False
    rows = []
    with open(eval_csv) as f:
        for row in csv.DictReader(f):
            rows.append(float(row["success_rate"]))
    if not rows:
        _log("  [GATE FAIL] eval_log.csv is empty")
        return False
    last5 = rows[-5:]
    avg = sum(last5) / len(last5)
    _log(f"  Gate check: last {len(last5)} evals avg success_rate = {avg:.3f}")
    if avg >= 0.15:
        _log("  [GATE PASS] Expert quality confirmed.")
        return True
    else:
        _log(f"  [GATE FAIL] success_rate {avg:.3f} < 0.15")
        _log("  Shadow manipulation is hard; expected >= 0.15 after 5M steps.")
        return False


# ---------------------------------------------------------------------------
# Phase 2: Dataset collection
# ---------------------------------------------------------------------------

def phase_collect(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 2 - Dataset Collection (target: 2000 success episodes)")
    ckpt = artifact_dir / "expert_policy" / "best.pt"
    if not ckpt.exists():
        _log(f"  [FAIL] Expert checkpoint not found: {ckpt}")
        return False

    cmd = [
        PYTHON, "-u", "-m", "src.data_collection.collect_diffuser_dataset",
        "--task", TASK,
        "--algo", "tqc",
        "--expert_checkpoint", str(ckpt),
        "--episodes", "30000",         # attempt up to 30K to get 2K successes
    ]
    rc = _run(cmd, log_path, "Phase2_Collect")
    if rc != 0:
        _log(f"  [FAIL] Collection exited with code {rc}")
        return False

    return _gate_dataset(artifact_dir)


def _gate_dataset(artifact_dir: Path) -> bool:
    """Gate: at least 1000 success episodes collected."""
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
    _log(f"  Gate check: {kept}/{total} episodes kept")
    if kept >= 1000:
        _log(f"  [GATE PASS] {kept} success episodes collected.")
        return True
    else:
        _log(f"  [GATE FAIL] Only {kept} successes < 1000 minimum.")
        _log("  Retrain expert policy (phase 1) for higher success rate.")
        return False


# ---------------------------------------------------------------------------
# Phase 3: Diffuser training (three variants)
# ---------------------------------------------------------------------------

def phase_diffuser(
    artifact_dir: Path, log_path: Path,
    variants: tuple[str, ...] = VARIANTS,
) -> bool:
    """Train diffuser variants: ddpm, igso3, flow_matching."""
    _section(f"Phase 3 - Diffuser Training ({' / '.join(variants)})")
    h5 = artifact_dir / "dataset" / "diffuser_train.h5"
    if not h5.exists():
        _log(f"  [FAIL] Dataset not found: {h5}")
        return False

    all_ok = True
    for variant in variants:
        _log(f"\n  --- Training variant: {variant} ---")
        ok = _train_one_variant(artifact_dir, log_path, h5, variant)
        if not ok:
            _log(f"  [WARN] Variant {variant} training failed — continuing with others.")
            all_ok = False

    return all_ok


def _train_one_variant(
    artifact_dir: Path, log_path: Path, h5: Path, variant: str
) -> bool:
    cmd = [
        PYTHON, "-u", "-m", "src.diffuser.train_diffuser",
        "--dataset", str(h5),
        "--task", TASK,
        "--variant", variant,
        "--config", "src/configs/diffuser/default.yaml",
        "--horizon", "32",
        "--num_epochs", "100",
        "--save_freq", "20",
        "--eval_freq", "20",
        "--eval_episodes", "10",
        "--eval_ddpm_steps", "50",
        "--eval_k_exec", "8",
        "--max_windows_per_epoch", "500000",
    ]
    rc = _run(cmd, log_path, f"Phase3_{variant}")
    ckpt = artifact_dir / "diffuser" / variant / "best.pt"
    if rc != 0 or not ckpt.exists():
        return False
    _log(f"  Checkpoint: {ckpt}")
    return True


# ---------------------------------------------------------------------------
# Phase 4a: Nominal evaluation (all variants)
# ---------------------------------------------------------------------------

def phase_eval_nominal(
    artifact_dir: Path, log_path: Path,
    variants: tuple[str, ...] = VARIANTS,
) -> bool:
    _section("Phase 4a - Nominal Evaluation (w=0.0 and w=0.3, all variants)")

    for variant in variants:
        ckpt = artifact_dir / "diffuser" / variant / "best.pt"
        if not ckpt.exists():
            _log(f"  [SKIP] {variant}: checkpoint not found")
            continue

        for w, label in [("0.0", "w0.00"), ("0.3", "w0.30")]:
            out_dir = artifact_dir / "evaluation" / "nominal" / variant / label
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                PYTHON, "-u", "-m", "src.diffuser.test_diffuser",
                "--task", TASK,
                "--variant", variant,
                "--checkpoint", str(ckpt),
                "--guidance_w", w,
                "--episodes", "30",
                "--num_inference_steps", "50",
                "--k_exec", "8",
                "--sigmas", "0.0",
                "--disruption_types", "state",
                "--save_gif",
                "--out_dir", str(out_dir),
            ]
            if w != "0.0":
                cmd += ["--pid_kp", "1.0"]
            rc = _run(cmd, log_path, f"Phase4a_{variant}_{label}")
            if rc != 0:
                _log(f"  [WARN] Nominal eval {variant}/{label} failed (rc={rc})")

    return True


# ---------------------------------------------------------------------------
# Phase 4b: Disruption sweep (all variants)
# ---------------------------------------------------------------------------

def phase_eval_disruption(
    artifact_dir: Path, log_path: Path,
    variants: tuple[str, ...] = VARIANTS,
) -> bool:
    _section("Phase 4b - Disruption Sweep (rotation / action / dynamics perturbation)")
    sweep_yaml = "src/configs/disruption_sweeps/shadow_manipulate_block.yaml"

    guidance_conditions = [
        ("w0.00", ["--guidance_w", "0.0"]),
        ("w0.30", ["--guidance_w", "0.30", "--pid_kp", "1.0"]),
    ]

    for variant in variants:
        ckpt = artifact_dir / "diffuser" / variant / "best.pt"
        if not ckpt.exists():
            _log(f"  [SKIP] {variant}: checkpoint not found")
            continue

        _log(f"\n  === Disruption sweep: {variant} ===")
        for label, guidance_args in guidance_conditions:
            out_dir = artifact_dir / "evaluation" / "disruption" / variant / label
            out_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                PYTHON, "-u", "-m", "src.diffuser.test_diffuser",
                "--task", TASK,
                "--variant", variant,
                "--checkpoint", str(ckpt),
                "--sweep_yaml", sweep_yaml,
                "--episodes", "20",
                "--num_inference_steps", "50",
                "--k_exec", "8",
                "--save_gif",
                "--out_dir", str(out_dir),
            ] + guidance_args
            rc = _run(cmd, log_path, f"Phase4b_{variant}_{label}")
            if rc != 0:
                _log(f"  [WARN] Disruption eval {variant}/{label} failed (rc={rc})")

    return True


# ---------------------------------------------------------------------------
# Phase 4c: Latent & attention diagnostics
# ---------------------------------------------------------------------------

def phase_latent(
    artifact_dir: Path, log_path: Path,
    variants: tuple[str, ...] = VARIANTS,
) -> bool:
    _section("Phase 4c - Latent & Attention Diagnostics")
    h5 = artifact_dir / "dataset" / "diffuser_train.h5"
    out_dir = artifact_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    for variant in variants:
        ckpt = artifact_dir / "diffuser" / variant / "best.pt"
        if not ckpt.exists():
            _log(f"  [SKIP] {variant}: checkpoint not found")
            continue

        for noise_factor in ("state", "action"):
            cmd = [
                PYTHON, "-u", "-m", "src.analysis.latent_diagnostics",
                "--task", TASK,
                "--checkpoint", str(ckpt),
                "--dataset", str(h5),
                "--noise_factor", noise_factor,
                "--sigmas", "0.0", "0.05", "0.10", "0.20", "0.50",
                "--episodes", "5",
                "--out_dir", str(out_dir / variant),
            ]
            rc = _run(cmd, log_path, f"Phase4c_{variant}_{noise_factor}")
            if rc != 0:
                _log(f"  [WARN] Latent diagnostics {variant}/{noise_factor} failed (rc={rc})")

    return True


# ---------------------------------------------------------------------------
# Phase 5: HTML report
# ---------------------------------------------------------------------------

def phase_report(artifact_dir: Path, log_path: Path) -> bool:
    _section("Phase 5 - HTML Report Generation")
    out_html = artifact_dir / "shadow_pipeline_report.html"
    cmd = [
        PYTHON, "-u", "-m", "src.pipeline.report_generator",
        "--artifact_dir", str(artifact_dir),
        "--out", str(out_html),
        "--task", TASK,
    ]
    rc = _run(cmd, log_path, "Phase5_Report")
    if rc == 0 and out_html.exists():
        _log(f"  Report saved: {out_html}")
        return True
    _log(f"  [WARN] Report generation failed (rc={rc}) — check report_generator for shadow support")
    return False


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    global _log_fh

    parser = argparse.ArgumentParser(
        description="Shadow Hand ManipulateBlock end-to-end pipeline"
    )
    parser.add_argument(
        "--artifact_dir",
        default="artifacts/Shadow/shadow_manipulate_block",
        help="Root directory for all artifacts",
    )
    parser.add_argument("--skip_cleanup", action="store_true",
                        help="Skip Phase 0 cleanup")
    parser.add_argument("--resume", action="store_true",
                        help="Skip phases whose output files already exist")
    parser.add_argument("--start_phase", type=int, default=0,
                        help="Jump directly to this phase (0-5)")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS),
                        choices=list(VARIANTS),
                        help="Which diffuser variants to train/evaluate")
    args = parser.parse_args()

    artifact_dir = REPO_ROOT / args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    log_path = artifact_dir / "pipeline.log"
    state_path = artifact_dir / "pipeline_state.json"
    state = _load_state(state_path) if args.resume else {}

    with open(log_path, "a", encoding="utf-8") as lf:
        _log_fh = lf
        _log(f"Shadow pipeline started  artifact_dir={artifact_dir}")
        _log(f"task={TASK}  variants={VARIANTS}")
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

        variants = tuple(args.variants)

        # Phase 3
        if args.start_phase <= 3 and not _done("phase3"):
            ok = phase_diffuser(artifact_dir, log_path, variants)
            if not ok:
                _log("\n[WARN] Some diffuser variants failed — continuing to evaluation.")
            _mark("phase3")

        # Phase 4a
        if args.start_phase <= 4 and not _done("phase4a"):
            phase_eval_nominal(artifact_dir, log_path, variants)
            _mark("phase4a")

        # Phase 4b
        if args.start_phase <= 4 and not _done("phase4b"):
            phase_eval_disruption(artifact_dir, log_path, variants)
            _mark("phase4b")

        # Phase 4c
        if args.start_phase <= 4 and not _done("phase4c"):
            phase_latent(artifact_dir, log_path, variants)
            _mark("phase4c")

        # Phase 5
        if args.start_phase <= 5 and not _done("phase5"):
            phase_report(artifact_dir, log_path)
            _mark("phase5")

        elapsed = time.time() - t0
        _log(f"\nPipeline complete in {elapsed/3600:.1f} hours.")
        _log(f"Artifacts: {artifact_dir}")
        _log("Next: python -m src.pipeline.shadow_pipeline --resume to re-run failed phases.")


if __name__ == "__main__":
    main()
