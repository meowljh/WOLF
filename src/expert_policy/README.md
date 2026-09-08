# Expert Policy Training (`src/expert_policy`)

WOLF diffuser의 offline dataset을 수집하기 위한 전문가 정책 학습 모듈.

**통합 스크립트**: `train_expert.py` — `--algo` 플래그 하나로 모든 알고리즘을 지원한다.

```bash
python -m src.expert_policy.train_expert \
    --task shadow_reach \
    --algo ddpg \
    --reward_type sparse \
    --total_timesteps 2000000
```

---

## 1. 알고리즘 선택 (Task별)

| Task | 알고리즘 | 이유 |
|------|---------|------|
| fetch_reach, fetch_push | **DDPG+HER+sparse** | Plappert 2018 원저 설정. 단순 GoalEnv |
| fetch_pick_and_place, fetch_slide | **TQC+HER+sparse** | 분포적 Q-function으로 과추정 감소. 복잡한 manipulation |
| shadow_reach | **DDPG+HER+sparse** | GoalEnv, dense reward + HER 충돌 방지 |
| shadow_manipulate_* | **DDPG+HER+sparse** | 20-DoF 고차원, sparse가 HER과 일관된 Bellman target 생성 |
| franka_kitchen | **SAC** | 다중 태스크 GoalEnv, entropy regularization 유용 |
| adroit_pen/door/hammer/relocate | **DAPG** | 인간 demo 25개 + BC pretraining이 필수. pure RL은 0% |

> **왜 SAC을 버렸나**: GoalEnv+HER에서 dense reward를 쓰면 HER이 목표를 교체할 때 Bellman target이 일관성을 잃는다. GMM policy의 Gumbel-Softmax 온도 annealing은 non-stationary gradient landscape를 만든다. 두 문제가 결합해 shadow_reach 학습이 2M steps에서도 성공률 0%에 머물렀다.

---

## 2. 아키텍처 개요

### GoalEnv path (Fetch, Shadow, Franka)

```
train_expert.py  --algo ddpg/tqc/sac
  ├── DDPGAgent         (ddpg/agent.py)
  │     ├── DeterministicPolicy  (ddpg/networks.py)  — tanh MLP
  │     └── QNetwork             (sac/networks.py)   — twin Q (재사용)
  ├── TQCAgent          (tqc/agent.py)
  │     ├── GaussianPolicy       (sac/networks.py)   — SAC actor (재사용)
  │     └── QuantileCritic       (tqc/networks.py)   — n_critics=2, n_quantiles=25
  ├── SACAgent          (sac/agent.py)               — franka_kitchen 전용
  └── HERReplayBuffer   (sac/her_replay_buffer.py)   — GoalEnv 공통
```

### Non-GoalEnv path (Adroit)

```
train_expert.py  --algo dapg
  ├── DAPGAgent         (dapg/agent.py)
  │     ├── SACAgent (내부, GaussianPolicy)  — RL fine-tuning
  │     └── demo_buffer : ReplayBuffer       — D4RL 인간 demo
  └── ReplayBuffer      (sac/replay_buffer.py)
```

### Locomotion path (별도 스크립트)

```
train_sac_locomotion.py
  ├── SACAgent + GaussianPolicy
  └── ReplayBuffer  (HER 없음)
```

---

## 3. 알고리즘 상세

### DDPG (TD3-style)

결정론적 actor, exploration은 Gaussian noise:

```
actor(s) → a = tanh(MLP(s))
select_action(s, explore=True): a + N(0, σ)
```

**TD3 개선점** (순수 DDPG 대비):
- **Twin critics**: 두 Q-function 중 min 사용 → 과추정 방지
- **Target policy smoothing**: 다음 행동에 clipped noise 추가 → target Q 분산 감소
- **Delayed actor update**: critic을 2 step마다 1번 actor 업데이트 (`policy_delay=2`)

```python
# Critic: y = r + γ * min(Q1_t, Q2_t)(s', clip(actor_t(s') + ε, -1, 1))
# Actor:  J = -Q1(s, actor(s)).mean()  (every policy_delay steps)
```

### TQC (Truncated Quantile Critics)

SAC actor + 분포적 Q-function:

```
critic(s, a) → (B, n_critics, n_quantiles)  # 각 critic이 n개 분위수 예측
```

- **top_quantiles_to_drop=2 per critic**: 상위 분위수(낙관적 추정) 제거 → 보수적 Bellman target
- **Quantile Huber loss**: τ-가중 비대칭 L1+L2 손실

```
drop top-2 per critic: 2×25 → 2×23 = 46 target quantiles
loss: ρ_τ(δ) = |τ - 1(δ<0)| * L_Huber(δ)
```

### DAPG (Demo Augmented Policy Gradient, 단순화 버전)

Rajeswaran 2017 원저(NPG 기반)를 RLfD 방식으로 구현:

**Phase 1 — BC Pretraining** (`--bc_steps 50000`):
```
loss = -log π(a_demo | s_demo)  # GaussianPolicy log-likelihood
optimizer: Adam lr=1e-3, 50K steps
```

**Phase 2 — SAC + Demo Replay**:
D4RL 인간 demo (~5000 transitions)를 replay buffer에 prefill → RL 탐색 데이터와 자연스럽게 혼합.

**D4RL Demo 자동 다운로드**: 최초 실행 시 RAIL Berkeley에서 HDF5 다운로드, `artifacts/demos/<task>.hdf5`에 캐시.

```bash
# 다운로드 위치
artifacts/demos/adroit_pen.hdf5      # ~5000 transitions
artifacts/demos/adroit_door.hdf5
artifacts/demos/adroit_hammer.hdf5
artifacts/demos/adroit_relocate.hdf5
```

### SAC (Soft Actor-Critic)

- **Twin Q-network**: Q₁, Q₂ min → 과추정 방지
- **Auto entropy tuning**: log α 최적화, target = -action_dim
- **정책**: GaussianPolicy (franka_kitchen 현재 설정)
- **GoalEnv + dense reward 금지**: HER 목표 교체 시 Bellman target 불일치

### HER (Hindsight Experience Replay)

GoalEnv (Fetch, Shadow, Franka)에서 sparse reward 문제 해결.

```
실제 transition:  (s, a, r=-1, s', g_real)   → failed
HER relabeling:   (s, a, r=0,  s', g=s'')    → "미래에 실제 달성한 위치를 goal로"
                  (n_sampled_goals개, future strategy)
```

**sparse reward가 필수인 이유**: dense reward를 쓰면 HER이 목표를 g → g'로 교체할 때 `r = f(s', g')` 재계산이 일관되어야 한다. dense reward는 원래 목표 g 기준으로 설계되어 있어 g'로 교체 시 보상 신호가 오염된다.

---

## 4. 체크포인트

```
artifacts/<task>/expert_policy/
  best.pt            ← 최고 success_rate 시점 (데이터 수집용)
  sac_her_final.pt   ← 학습 종료 시점 (참고용, degraded 가능)
  <algo>_<step>.pt   ← 중간 저장 (ddpg_200000.pt 등)
  eval_log.csv       ← (step, success_rate, mean_return, elapsed_s)
  eval_gifs/         ← 평가 GIF
```

**데이터 수집에는 항상 `best.pt` 사용**.

---

## 5. 학습 설정 (Task별)

### Fetch 계열

| Task | 알고리즘 | Steps | 예상 성공률 |
|------|---------|-------|------------|
| fetch_reach | DDPG | 500K | ≥ 0.95 by 200K |
| fetch_push | DDPG | 1M | ≥ 0.90 by 800K |
| fetch_pick_and_place | TQC | 2M | ≥ 0.75 by 2M |
| fetch_slide | TQC | 3M | ≥ 0.65 by 3M |

```bash
bash scripts/Fetch/fetch_reach/train.sh
bash scripts/Fetch/fetch_push/train.sh
bash scripts/Fetch/fetch_pick_and_place/train.sh
bash scripts/Fetch/fetch_slide/train.sh
```

### Shadow Hand 계열

| Task | 알고리즘 | Steps |
|------|---------|-------|
| shadow_reach | DDPG | 2M |
| shadow_manipulate_block/egg/pen | DDPG | 5M |

```bash
bash scripts/Shadow/shadow_reach/train.sh
bash scripts/Shadow/shadow_manipulate_block/train.sh
```

### Franka Kitchen

```bash
bash scripts/Franka/franka_kitchen/train.sh
# SAC, gaussian policy, 4M steps
```

### Adroit 계열

```bash
bash scripts/Adroit/adroit_pen/train.sh
# DAPG: bc_steps=50000 → SAC fine-tuning, 1M steps total
# 최초 실행 시 D4RL demo 자동 다운로드 (~수 MB)
```

---

## 6. 데이터 수집 전략

### 결정론적 vs 확률론적

| Task | 권장 방식 | 이유 |
|------|----------|------|
| fetch_reach, fetch_push | **Deterministic** | DDPG는 기본적으로 deterministic — noise 없는 수집 |
| fetch_pick_and_place, fetch_slide | **Deterministic** | 단일 unimodal strategy |
| shadow_manipulate_* | **Stochastic** 가능 | 여러 파지 전략이 동등하게 valid |
| adroit_* | **Deterministic** | BC로 초기화된 policy, 단일 demo 전략 |

DDPG/TQC 수집: `select_action(obs, deterministic=True)`.

### FetchSlide 주의 — Sparse vs Dense

TQC로 전환 후 sparse reward를 시도한다. TQC의 보수적 분위수 추정이 exploration 문제를 완화한다. Dense reward가 필요할 경우 `--reward_type dense` 추가.

---

## 7. CLI 레퍼런스

```bash
python -m src.expert_policy.train_expert --help

필수:
  --task {fetch_reach,...}     태스크 키
  --algo {sac,ddpg,tqc,dapg}  알고리즘 (default: sac)

공통:
  --total_timesteps INT        default: 1_000_000
  --buffer_size INT            default: 1_000_000
  --batch_size INT             default: 256
  --warmup_steps INT           default: 1_000
  --gradient_steps INT         default: 1
  --lr FLOAT                   default: 3e-4
  --gamma FLOAT                default: 0.99
  --tau FLOAT                  default: 0.005
  --reward_type {sparse,dense} default: sparse

HER (GoalEnv):
  --n_sampled_goals INT        default: 4
  --her_strategy {future,final} default: future

DDPG/TD3:
  --noise_sigma FLOAT          탐색 noise std (default: 0.1)
  --noise_clip FLOAT           target policy noise clip (default: 0.5)
  --policy_delay INT           actor 업데이트 간격 (default: 2)

TQC:
  --tqc_n_critics INT          default: 2
  --tqc_n_quantiles INT        default: 25
  --tqc_top_quantiles_to_drop INT  per critic (default: 2)

DAPG:
  --bc_steps INT               BC pretraining steps (default: 50_000; 0=skip)
  --bc_lr FLOAT                BC learning rate (default: 1e-3)

SAC 전용:
  --policy_type {gaussian,gmm} default: gaussian
  --n_components INT           GMM 컴포넌트 수 (default: 4)

Early stop:
  --early_stop_patience INT    default: 5
  --early_stop_min_delta FLOAT default: 0.02
  --early_stop_min_success_rate FLOAT default: 0.0

GIF:
  --save_gif                   eval GIF 저장
  --gif_save_freq INT          GIF 저장 간격 (default: save_freq)
  --gif_n_seeds INT            GIF당 seed 수 (default: 3)
```

---

## 8. Locomotion Tasks (별도 스크립트)

GoalEnv가 아닌 locomotion task (Hopper, HalfCheetah, Walker2d, Ant)는 `train_sac_locomotion.py` 사용. success flag 없이 cumulative return으로 평가.

```bash
bash scripts/MuJoCo/hopper_walk/train.sh    # SAC, 2M steps, target ≥ 2500
bash scripts/MuJoCo/half_cheetah/train.sh   # SAC, 2M steps, target ≥ 6000
bash scripts/MuJoCo/walker_walk/train.sh    # SAC, 3M steps, target ≥ 3000
bash scripts/MuJoCo/ant_walk/train.sh       # SAC, 3M steps, target ≥ 4000
```

`--early_stop_min_delta`는 return 단위 (success_rate 0~1이 아님):
- Hopper/Walker2d: 50.0
- HalfCheetah/Ant: 100.0

---

## 9. 수정 이력

### 2026-09-07 — SAC → DDPG/TQC/DAPG 전환

**동기**: shadow_reach SAC+HER+GMM이 2M steps에서 성공률 0% 고착.

**근본 원인 3가지**:
1. Dense reward + GoalEnv HER: HER이 목표 g → g'로 교체할 때 `r = f(s', g')` 재계산이 원래 dense reward 설계와 불일치 → 오염된 Bellman target
2. GMM + Gumbel-Softmax temperature annealing: τ=1.0 → 0.3 감소로 non-stationary gradient landscape 생성 → 학습 불안정
3. gradient_steps=5 (이전): 제한된 replay buffer에서 Q-overestimation bootstrapping 증폭

**해결**:
- `train_sac_her.py` → `train_expert.py` (통합, `--algo` 플래그)
- Fetch/Shadow → DDPG + HER + **sparse reward** (Plappert 2018 원저 설정 적용)
- Fetch pick/slide → TQC + HER + sparse (분포적 비평가로 과추정 억제)
- Adroit → DAPG (D4RL 인간 demo 25개 + BC pretraining — pure RL은 0%)
- 모든 task: gradient_steps=1

### 2026-09-01 — FetchSlide / FetchPickAndPlace success_rate 0 고착 수정

| 파일 | 수정 | 원인 |
|------|------|------|
| `sac/agent.py` | `clip_grad_norm_(..., 10.0)` 추가 | Dense+HER(n=8) 조합에서 Q-target 분산 급등 → Q-network 발산 |
| `fetch_pick_and_place/train.sh` | `--reward_type dense` | Sparse + HER가 바닥 위치만 goal 재표지 → grasping 불가 |
