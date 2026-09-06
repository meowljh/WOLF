# src/ Structure

Maps onto the final methodology in the top-level `README.md`: a single Diffuser-style
model, trained only on clean trajectories, corrected at test time by classical
PID feedback injected into its guided reverse SDE. Two task families run in parallel —
Fetch (GoalEnv, primary validation) and MuJoCo Locomotion (flat obs, non-goal-conditioned).

| Path | README section | Status |
|---|---|---|
| `envs/nominal_env.py` | 1 (Scope), 3.2 | implemented |
| `envs/robust_env.py`, `envs/disruption_specs.py` | 4 ("Evaluation Only"), 8 | implemented |
| `expert_policy/train_sac_her.py` | 4 ("Collection: ... SAC+HER") | implemented (SB3 wiring) |
| `expert_policy/train_sac_locomotion.py` | 4 (Locomotion expert policy) | implemented (no HER, return-based eval) |
| `data_collection/collect_diffuser_dataset.py`, `writer.py` | 4 | implemented |
| `data_collection/collect_locomotion_dataset.py` | 4 (Locomotion collection) | implemented (reward_threshold filter) |
| `diffuser/modules/trajectory_diffusion.py` | 3.1 | skeleton |
| `diffuser/modules/noise_schedule.py` | 2 (SDE background) | implemented |
| `diffuser/train_diffuser.py` | 5 | skeleton |
| `correction/pid.py` | 3.2 (PID law) | implemented |
| `correction/guided_sampler.py` | 3.2 (Discrete, Implementable Form) | skeleton (ancestral loop body) |
| `correction/controller.py` | 3.3 | skeleton (`_encode`) |
| `correction/rotation_guidance.py` | Appendix A (Method 1 & 2) | **inactive extension** — not imported by anything; no Fetch or Locomotion task needs it |
| `evaluation/eval_rotation_guidance_ablation.py` | Appendix A ("Method Ablation") | **inactive extension** — 3-way comparison, ready but nothing to run it on yet |
| `tuning/ziegler_nichols.py` | 6 (Stage 1) | skeleton (`relay_feedback_tune`) |
| `tuning/validation_sweep.py` | 6 (Stage 2) | skeleton |
| `evaluation/eval_*.py` | 8.1-8.6 | skeleton |
| `configs/disruption_sweeps/fetch_*.yaml` | 4, 6 | Fetch evaluation sweep configs |
| `configs/disruption_sweeps/hopper_walk.yaml` | 4, 6 | Hopper: action/state noise + morphology (HopperTransfer-v5) |
| `configs/disruption_sweeps/half_cheetah.yaml` | 4, 6 | HalfCheetah: action/state noise |
| `configs/disruption_sweeps/walker_walk.yaml` | 4, 6 | Walker2d: action/state noise + morphology (Walker2dTransfer-v5) |
| `configs/disruption_sweeps/ant_walk.yaml` | 4, 6 | Ant: action/state noise + gravity/wind (AntTransfer-v5) |
| `tools/` | (not part of the method) | pre-existing MuJoCo XML/render utilities |

## What "skeleton" vs "implemented" means

"Implemented" = runnable as written (config loading, HDF5 I/O, PID accumulator math,
SB3 wiring, the noise schedule's closed-form beta/alpha_bar). "Skeleton" = signatures,
types, and docstrings cross-referencing the exact README section, body raises
`NotImplementedError` — reserved for pieces with real design freedom (network
architecture, the ancestral sampling loop's exact tensor bookkeeping, auto-tuning's
relay-feedback experiment).

## Suggested implementation order

### Fetch path (primary validation)

1. `expert_policy/train_sac_her.py` — run as-is (off-the-shelf SB3+HER) to get a
   converged policy per task. No blockers, can start immediately.
2. `data_collection/collect_diffuser_dataset.py` — run once (1) is done, per task.
3. `diffuser/modules/trajectory_diffusion.py` + `train_diffuser.py` — the one network
   in the whole project. Nothing downstream is testable without it.
4. `correction/guided_sampler.py`'s ancestral loop + `controller.py`'s `_encode` —
   needs (3).
5. `tuning/` — needs (4) to have something to tune.
6. `evaluation/` — needs (5) (tuned gains) for anything beyond 8.1.

### Locomotion path (parallel, non-goal-conditioned)

1. `expert_policy/train_sac_locomotion.py` — SAC without HER; flat obs; runs in
   parallel with the Fetch path. Use `scripts/<task>/train.sh`.
2. `data_collection/collect_locomotion_dataset.py` — filter by reward_threshold instead
   of is_success. Use `scripts/<task>/collect.sh`.
3. `diffuser/train_diffuser.py` — same network, z = flat obs, horizon=32. Use
   `scripts/<task>/train_diffuser.sh`.
4. `evaluation/` — disruption sweep with locomotion YAMLs. Use
   `scripts/<task>/test_diffuser.sh <guidance_w>`.

## Key structural facts carried over from the README (do not re-derive)

- $q = (\text{grip\_pos} \in \mathbb{R}^3, \text{gripper\_state} \in \mathbb{R}^2)$,
  action $\in \mathbb{R}^4$ — verified against
  `Gymnasium-Robotics/gymnasium_robotics/envs/fetch/fetch_env.py` (README Section 3.1
  / 7). No `SO(3)`/quaternion error handling is needed for this scope — gripper
  orientation is fixed and never commanded.
- The diffuser dataset must be successful-episodes-only (or success-conditioned) —
  see `data_collection/collect_diffuser_dataset.py`'s docstring and README Section 4,
  point 3.
- PID gains are per-dimension diagonal matrices, default mode `PD` (no integral term
  by default) — see `correction/pid.py` and README Section 3.2.
- **Env id versions differ by which package is doing the `.make()`, verified live:**
  plain `gymnasium_robotics` (`envs/nominal_env.py`, training path) only has `-v4`
  (`-v3` is deprecated there); `robust_gymnasium`'s own registry (`envs/robust_env.py`,
  evaluation path) only has `-v1`/`-v3` (no `-v4` at all). Both return the same
  10-/25-dim `observation` layout (verified live), so `obs_to_q`/`obs_to_z` work
  unchanged either way, but a sweep YAML's `env_name` must use `-v3`, never `-v4`, or
  `RobustEnv` fails to construct.
- `robust_gymnasium`'s Fetch envs return a **flat observation array**, not a Dict
  like `gymnasium_robotics` — and don't include the goal in it at all (only on
  `env.unwrapped.goal`). `envs/robust_env.py::RobustEnv._normalize_obs` converts this
  to the same `{"observation", "achieved_goal", "desired_goal"}` shape
  `nominal_env.py` produces, so nothing downstream needs to special-case it — but if
  `RobustEnv` is ever bypassed and `robust_gymnasium` is called directly, expect a
  flat array back, not a dict.
- Installing `robust_gymnasium` must NOT use its own `requirements.txt` (broad,
  fragile — see `requirements.in`'s comment for the verified working install command
  instead: `PYTHONUTF8=1 pip install -e ./Robust-Gymnasium --no-deps` +
  `pip install openai`).
- Nothing in `expert_policy/`, `diffuser/`, or `correction/` ever imports
  `robust_gymnasium` — only `envs/robust_env.py` and `evaluation/` do.
- `correction/rotation_guidance.py` is a deliberately unimported stub (README Appendix
  A). Wire it in only if a future task's `q` gains a genuine `SO(3)`/quaternion
  dimension — don't import it "just in case."
- Locomotion `q` is Euclidean-only (qpos joints), so Mode A ≡ Mode B for these tasks;
  no SO(3) handling is needed anywhere in the guidance pipeline.
- Locomotion uses `sac_final.pt` / `sac_best.pt` (return-based) rather than
  `sac_her_final.pt` / `sac_best.pt` (success-rate-based) that Fetch uses. Both name
  the best checkpoint `sac_best.pt`; only the final checkpoint naming differs.
- `HopperTransfer-v5` and `Walker2dTransfer-v5` accept `torso_len`/`foot_len` kwargs;
  `AntTransfer-v5` accepts `gravity`/`wind`. These are passed via
  `DisruptionSpec.make_kwargs` in the sweep YAMLs.
