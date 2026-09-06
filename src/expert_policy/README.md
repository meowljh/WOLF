# Expert Policy Training (`src/expert_policy`)

WOLF diffuser의 offline dataset을 수집하기 위한 전문가 정책 학습 모듈. 두 가지 경로:

- **GoalEnv (Fetch, Shadow Hand)**: `train_sac_her.py` — SAC+HER, success_rate 기반 eval
- **Locomotion (Hopper, HalfCheetah, Walker2d, Ant)**: `train_sac_locomotion.py` — SAC without HER, mean_return 기반 eval

---

## 1. 아키텍처 개요

### GoalEnv path (Fetch, Shadow Hand, Adroit)

```
train_sac_her.py
  ├── SACAgent          (sac/agent.py)      — twin-Q, auto alpha
  │     ├── GaussianPolicy  (networks.py)   — Fetch 전용
  │     └── GMMPolicy       (networks.py)   — Shadow Hand / Franka Kitchen 전용
  ├── HERReplayBuffer   (sac/her_replay_buffer.py)  — GoalEnv용
  └── ReplayBuffer      (sac/replay_buffer.py)      — Adroit용 (non-GoalEnv)
```

### Locomotion path (Hopper, HalfCheetah, Walker2d, Ant)

```
train_sac_locomotion.py
  ├── SACAgent          (sac/agent.py)      — same twin-Q, auto alpha
  │     └── GaussianPolicy  (networks.py)   — locomotion: unimodal gait
  └── ReplayBuffer      (sac/replay_buffer.py)      — flat obs, no HER
```

**HER이 없는 이유:** locomotion은 GoalEnv가 아니다. obs는 (qpos, qvel) flat array이며 goal 개념이 없다. 에피소드 품질은 success flag 대신 cumulative return(≥ reward_threshold)으로 판단한다. SAC은 표준 replay buffer로 학습한다.

### Soft Actor-Critic (SAC)

- **Twin Q-network**: Q₁, Q₂ → min 값을 target으로 사용해 Q-value 과추정 방지
- **Auto entropy tuning**: `log α`를 learnable parameter로 두고 target entropy = -action_dim 기준으로 자동 조정
- **Soft target update**: Q_target ← (1-τ) Q_target + τ Q, 매 gradient step마다 실행
- **Gradient clipping**: Q-network와 policy 각각 `clip_grad_norm_(..., max_norm=10.0)` 적용. dense reward + HER 조합에서 relabeling된 transition들이 다양한 보상 값을 가져 Q-target 분산이 커지는 문제를 방지한다.

### HER (Hindsight Experience Replay)

GoalEnv (goal, achieved_goal, observation 구조)에서 희소 보상 문제를 해결한다.

- **strategy**: `future` — 같은 에피소드에서 미래에 실제로 달성한 상태를 새로운 goal로 재표지
- **n_sampled_goals**: 실패 transition 1개당 HER로 추가 생성하는 goal 수. 기본 8개

```
실제 transition:  (s, a, r=-1, s', g_real)   → failed
HER relabeling:   (s, a, r=0,  s', g=s')     → "if goal were s', we succeeded!"
                  (s, a, r=0,  s', g=s'')    → (n_sampled_goals 개)
```

결과적으로 replay buffer에서 성공 example 비율이 크게 증가 → sparse reward에서도 Q-function이 수렴한다.

---

## 2. Policy 선택: Gaussian vs GMM

### Gaussian Policy

단일 대각 Gaussian: `π(a|s) = N(μ(s), σ²(s))`

```
obs → trunk → mean_head → μ(s) ∈ ℝ^D
           → log_std_head → σ(s) ∈ ℝ^D
a = tanh(μ + σ·ε),  ε ~ N(0, I)
```

Reparameterization trick으로 a에서 μ, σ까지 전체 gradient가 흐른다.

### GMM Policy (Gumbel-Softmax Straight-Through)

K개 component의 혼합: `π(a|s) = Σ_k w_k N(μ_k(s), σ_k²(s))`

```
obs → trunk → logits_head → π ∈ ℝ^K  (mixing weights)
           → mean_head   → μ ∈ ℝ^{K×D}
           → log_std_head → σ ∈ ℝ^{K×D}
```

**핵심 문제 — mode collapse**: `Categorical.sample()`는 non-differentiable → 선택된 component k만 Q-value gradient를 받고 나머지 K-1개는 entropy gradient만 받아 점차 동결(freeze).

**해결 — Gumbel-Softmax Straight-Through**:

```python
w = F.gumbel_softmax(logits, tau=τ, hard=True)  # (B, K)
# forward:  hard one-hot (discrete 선택)
# backward: soft Gumbel relaxation → ALL K components에 gradient 흐름
mean_k = (w.unsqueeze(-1) * means).sum(1)   # (B, D)
std_k  = (w.unsqueeze(-1) * stds).sum(1)    # (B, D)
```

온도 τ annealing: 학습 초기 τ=1.0 (soft, gradient 잘 흐름) → 말기 τ=0.3 (hard, 선명한 mode 선택).

### Task별 선택 기준

| Task 유형 | Policy | 이유 |
|-----------|--------|------|
| Fetch ×4  | **Gaussian** | unimodal task — 동일 state에서 동등하게 좋은 "전혀 다른 행동"이 없음 |
| Shadow Hand ×4 | **GMM** | 여러 파지 전략이 공존 (손가락 배치 방향 등) |
| Franka Kitchen | **GMM** | 여러 작업 순서가 동등하게 유효 |
| Adroit ×4 | **Gaussian** | 단일 tool-use 전략 |

---

## 3. 학습 설정 (Task별)

### FetchReach

```bash
bash scripts/fetch_reach/train.sh
# policy: gaussian, total_timesteps: 500K
# early_stop_min_success_rate: 0.95
```

상태: **완료** (100% success rate 달성). 재학습 불필요.

---

### FetchPush

```bash
bash scripts/fetch_push/train.sh
# policy: gaussian, total_timesteps: 1M
# n_sampled_goals: 8, gradient_steps: 2
# early_stop_patience: 5, early_stop_min_delta: 0.01
# early_stop_min_success_rate: 0.95
```

**주의**: early_stop은 success_rate ≥ 0.95 도달 후 5회 연속 개선 없을 때만 트리거. `sac_best.pt`는 항상 peak checkpoint 저장.

---

### FetchSlide

```bash
bash scripts/fetch_slide/train.sh
# policy: gaussian, reward_type: dense, total_timesteps: 1.5M
# early_stop_min_success_rate: 0.70
```

**Sparse reward가 실패하는 이유**: 마찰 없는 테이블에서 무작위 행동이 puck에 닿을 확률이 매우 낮다. HER은 "puck이 초기 위치에 있음 = goal 달성"인 degenerate 예제만 생성 → Q-function이 trivially 수렴, 실제 task 학습 불가.

**Dense reward**로 연속 거리 신호를 제공하면 gradient가 안정적으로 흐른다. `is_success`는 여전히 sparse distance-based 기준으로 계산 → success_rate은 올바른 지표.

**주의 — Q-network 불안정 패턴**: dense reward + n_sampled_goals=8 조합에서 transition 1개가 HER로 8개로 복제되며 각각 서로 다른 보상 값(-0.05 ~ -1.5)을 가진다. Gradient clipping 없이는 Q-network가 초기 100K steps에서 개선되다가 이후 발산하는 U-shaped 회귀가 발생한다. `agent.py`에 `clip_grad_norm_(..., 10.0)` 추가로 해결.

---

### FetchPickAndPlace

```bash
bash scripts/fetch_pick_and_place/train.sh
# policy: gaussian, reward_type: dense, total_timesteps: 2M
# n_sampled_goals: 8, gradient_steps: 2
# early_stop_min_success_rate: 0.80
```

**Dense reward가 필요한 이유**: sparse reward에서 HER은 블록이 실제로 도달한 위치(바닥)만을 goal로 재표지한다. 결과적으로 agent는 블록을 들어올리지 않고 바닥에서 미는 동작만 학습하며 success_rate이 0에서 벗어나지 못한다. Dense reward(`-dist(object, goal)`)로 접근+들어올리기 전 구간에도 연속 gradient를 제공해야 grasping이 학습된다.

**0.80 threshold**: grasp consistency 확보. 70% policy는 동일 state에서 잡기/못잡기가 혼재 → diffuser training dataset 품질 저하.

---

## 3.5 Locomotion Tasks (train_sac_locomotion.py)

GoalEnv와 달리 locomotion task는 success flag가 없다. 에피소드 품질은 cumulative return으로 판단하며, eval 지표도 mean_return이다. HER 없이 표준 ReplayBuffer를 사용하며, 모든 task에서 GaussianPolicy(unimodal gait).

### Hopper

```bash
bash scripts/hopper_walk/train.sh
# policy: gaussian, total_timesteps: 2M
# early_stop_min_delta: 50.0, early_stop_patience: 10
# Expected: mean_return >= 2500 by 1.5M steps
```

가장 단순한 locomotion task. 단족 점프 기반. 건강 체크 실패 시 에피소드 즉시 종료.

---

### HalfCheetah

```bash
bash scripts/half_cheetah/train.sh
# policy: gaussian, total_timesteps: 2M
# early_stop_min_delta: 100.0, early_stop_patience: 10
# Expected: mean_return >= 6000 by 1.5M steps
```

에피소드 종료 없음(unhealthy 체크 없음), 1000 step fixed. dense forward-velocity reward가 안정적이라 SAC이 빠르게 수렴한다. morphology Transfer variant가 없으므로 교란 sweep은 action/state noise만.

---

### Walker2d

```bash
bash scripts/walker_walk/train.sh
# policy: gaussian, total_timesteps: 3M
# early_stop_min_delta: 50.0, early_stop_patience: 10
# Expected: mean_return >= 3000 by 2M steps
```

양족 보행. Hopper보다 어렵지만 Ant보다 쉽다. 넘어지면 에피소드 종료. morphology sweep: Walker2dTransfer-v5 (`torso_len`, `foot_len`).

---

### Ant

```bash
bash scripts/ant_walk/train.sh
# policy: gaussian, total_timesteps: 3M
# early_stop_min_delta: 100.0, early_stop_patience: 10
# Expected: mean_return >= 4000 by 3M steps
```

4족 보행. 가장 높은 obs/action 차원. action noise에는 가장 강하지만 gravity/wind에 가장 민감. morphology sweep: AntTransfer-v5 (`gravity`, `wind`).

---

### Locomotion Early Stop 주의사항

locomotion의 `early_stop_min_delta`는 return 단위(HER의 success_rate 0~1이 아님).
기본값: Hopper/Walker2d = 50.0, HalfCheetah/Ant = 100.0. reward scale 차이 때문에 task별로 다르게 설정된다.

```
--early_stop_patience 10   # 10회 연속 delta 미달시 종료
--early_stop_min_delta 50  # 직전 best 대비 최소 50 향상 없으면 카운트
```

---

## 4. Best Checkpoint 저장

두 trainer 모두 매 eval 시 최고 checkpoint를 별도로 관리한다. **데이터 수집에는 항상 `sac_best.pt`를 사용한다.**

| 파일 | Trainer | 기준 | 용도 |
|------|---------|------|------|
| `sac_best.pt` | 공통 | 최고 success_rate (HER) 또는 최고 mean_return (locomotion) | **데이터 수집용** |
| `sac_her_final.pt` | `train_sac_her.py` only | 학습 종료 시점 | 참고용 (degraded 가능) |
| `sac_final.pt` | `train_sac_locomotion.py` only | 학습 종료 시점 | 참고용 (degraded 가능) |

**final checkpoint 이름이 다른 이유:** `TaskPaths.expert_policy_checkpoint` property는 HER 경로용으로 `sac_her_final.pt`를 반환한다. locomotion trainer는 이 property 대신 `os.path.join(spec.paths.expert_policy_dir, "sac_final.pt")`를 직접 사용한다. collect 스크립트는 항상 `sac_best.pt`를 명시적으로 지정하므로 이 차이는 실제 수집 흐름에 영향 없음.

```
artifacts/<task>/expert_policy/
  sac_best.pt          ← 데이터 수집용 (두 경로 공통)
  sac_her_final.pt     ← Fetch/GoalEnv 종료 체크포인트
  sac_final.pt         ← locomotion 종료 체크포인트
  sac_100000.pt        ← 중간 저장
  sac_200000.pt
  eval_log.csv         ← (step, mean_return, elapsed_s) 전체 기록  [locomotion]
                       ← (step, success_rate, mean_return) 전체 기록 [HER]
  eval_gifs/           ← locomotion: GIF saved at save_freq intervals (default 200K)
  gifs/                ← HER: GIF saved at save_freq intervals
```

---

## 5. 데이터 수집 전략: Stochastic vs Deterministic

### 다른 연구들의 접근

Diffusion policy 연구들은 데이터 소스에 따라 이 문제가 다르게 나타난다.

| 연구 | 데이터 소스 | stochasticity 이슈 |
|------|------------|-------------------|
| Diffusion Policy (Chi et al., 2023) | 인간 시연 | 해당 없음 — 인간 demo는 stochastic/deterministic 구분 자체가 없음 |
| ACT (Zhao et al., 2023) | 인간 시연 | 해당 없음 |
| Diffuser (Janner et al., 2022) | D4RL offline dataset | expert level은 수렴된 policy rollout, 명시적 논의 없음 |
| RL expert policy 수집 | RL policy | **대부분 명시적으로 다루지 않음** |

인간 시연 기반 연구들은 이 문제가 애초에 없고, RL policy로 수집하는 연구들도 stochastic vs deterministic을 명시적으로 논하는 경우는 드물다. 이건 우리가 FetchReach 학습 과정에서 **직접 실험으로 발견한 문제**다.

이론적 근거는 명확하다: diffuser는 demonstration의 **행동 분포**를 학습한다. Policy의 exploration noise는 "같은 state에서 왜 다른 action을 했는가"를 설명하지 못하는 무의미한 variance다. 이 noise는 모델이 줄일 수 없는 irreducible error로 남는다.

Stochastic 수집이 의미 있는 경우는 **진짜 multi-modal task** — 동일한 state에서 전략적으로 다른 행동이 동등하게 valid한 경우(Shadow Hand의 여러 파지 방식 등)에 한정된다.

### 우리가 발견한 문제

이 프로젝트에서 Fetch task를 stochastic 수집으로 학습했을 때:

| Task | Dataset success rate | Diffuser loss floor | 원인 |
|------|---------------------|---------------------|------|
| FetchReach | 100% | **0.147** (높음) | SAC entropy 높음 — 단순 task라 policy가 성공하면서도 action noise를 유지 |
| FetchPickAndPlace | 95.4% | **0.081** (낮음) | 정밀 조작 필요 → policy entropy 자연히 낮아짐 |

FetchReach의 역설: 더 쉬운 task인데 loss floor가 더 높다. SAC의 entropy regularization `J(π) = E[r] + α·H(π)` 때문에, 단순 task는 충분히 수렴했음에도 α가 높으면 굳이 stochastic하게 행동한다. 이 noise가 diffuser 학습에서 irreducible error로 남아 loss를 높이고 inference에서 jitter를 만든다.

### Task별 권장 수집 방식

| Task | 권장 방식 | 이유 |
|------|----------|------|
| FetchReach | **Deterministic** | 단일 경로, SAC entropy waste |
| FetchPush | **Deterministic** | 단일 push 방향 |
| FetchSlide | **Deterministic** | 수렴된 policy는 지배적인 single strategy로 수렴 |
| FetchPickAndPlace | **Deterministic** | grasp→lift→place 순서 고정, unimodal |
| Shadow Hand | **Stochastic (GMM)** | 진짜 multi-modal — 손가락 배치 전략이 여러 개 동등 |
| Franka Kitchen | **Stochastic (GMM)** | 작업 순서가 여러 개 동등하게 valid |

### Deterministic 데이터 수집

`collect_deterministic.sh` 스크립트가 각 task별로 준비되어 있다:

```bash
bash scripts/fetch_reach/collect_deterministic.sh
# → artifacts/fetch_reach/dataset/diffuser_train_deterministic.h5
```

Stochastic 대비 기대 효과:
- Loss floor 대폭 감소 (FetchReach: 0.147 → ~0.05 예상)
- Inference trajectory jitter 해소
- 동일 z 입력에 대한 일관된 trajectory 생성

---

## 6. 학습 실행 순서

fetch_slide가 가장 오래 걸리므로 먼저 시작한다:

```bash
# 1. Slide (dense reward, gradient clipping, ~1.5M steps)
bash scripts/fetch_slide/train.sh

# 2. Push (threshold 0.95, ~500-800K steps)
bash scripts/fetch_push/train.sh

# 3. PickAndPlace (dense reward, gradient clipping, threshold 0.80, ~1-1.5M steps)
bash scripts/fetch_pick_and_place/train.sh

# 4. 데이터 수집 (각 task별 sac_best.pt 사용)
python -m src.data.collect_diffuser_dataset --task fetch_reach
python -m src.data.collect_diffuser_dataset --task fetch_push
python -m src.data.collect_diffuser_dataset --task fetch_slide
python -m src.data.collect_diffuser_dataset --task fetch_pick_and_place
```

> **재시작 시 주의**: `agent.py` 코드 변경 사항은 새로 실행된 프로세스에만 적용된다. 기존 실행 중인 프로세스를 종료하고 재시작해야 gradient clipping이 적용된다.

---

## 7. 수정 이력

### 2026-09-01 — FetchSlide / FetchPickAndPlace success rate 0 고착 문제 수정

**증상**: FetchSlide와 FetchPickAndPlace 모두 success_rate이 0에서 벗어나지 않음.

**원인 및 수정**:

| 파일 | 수정 내용 | 원인 |
|------|-----------|------|
| `sac/agent.py` | Q-network와 policy 업데이트에 `clip_grad_norm_(..., 10.0)` 추가 | dense reward + HER(n=8) 조합에서 Q-target 분산 급등 → Q-network 발산 (U-shaped mean_return 회귀) |
| `scripts/fetch_pick_and_place/train.sh` | `--reward_type dense` 추가 | sparse reward에서 HER이 바닥 위치만 goal로 재표지 → grasping 학습 불가 |

**FetchSlide 관찰된 패턴** (수정 전 `eval_log.csv` 기준):
- 100K steps: mean_return -17.78 (최선)
- 510K steps: mean_return -31.36 (최악, 발산)
- 이후 부분 회복 — gradient clipping 부재가 원인

**FetchPickAndPlace 관찰된 패턴** (수정 전):
- success_rate 0.00 ~ 0.15 사이에서 진동, 전혀 개선되지 않음
- sparse reward로 인해 agent가 블록을 바닥에서 미는 동작만 학습

---

## 8. 추가 args 레퍼런스

```
--reward_type {sparse,dense}          default: sparse
    gym.make에 전달되는 reward 방식. FetchSlide는 dense 필수.

--gumbel_tau_start FLOAT              default: 1.0
--gumbel_tau_end FLOAT                default: 0.3
    GMM policy 온도 annealing 범위. Gaussian에서는 무시됨.

--early_stop_patience INT             default: 5
--early_stop_min_delta FLOAT          default: 0.01
--early_stop_min_success_rate FLOAT   default: 0.75
    threshold 미만이면 early stop 비활성. 이 값 이상 도달 후 patience 회 동안
    (best + min_delta) 미만이면 종료.
```
