# Denoising-Time PID Correction (`src/correction`)

WOLF의 핵심 메커니즘: Diffusion의 reverse SDE에 PID 제어를 연결하여, 학습된 prior 없이 test-time에 real sensor 피드백으로 trajectory를 보정한다.

---

## 1. 배경: DDPM의 reverse SDE

### 1.1 Forward process (noising)

시간 τ = 0 … T에 걸쳐 clean sample x₀에 점진적으로 노이즈를 추가한다.

```
q(x_τ | x₀) = N( √ᾱ_τ · x₀,  (1-ᾱ_τ)·I )

x_τ = √ᾱ_τ · x₀  +  σ_τ · ε,    ε ~ N(0, I)

σ_τ = √(1-ᾱ_τ)
ᾱ_τ = ∏_{s=1}^{τ} (1 - β_s)   ← 누적 noise schedule
```

τ가 클수록 ᾱ_τ → 0, 즉 완전한 노이즈.  
**τ=0: 깨끗한 trajectory. τ=T-1: 순수 Gaussian 노이즈.**

---

### 1.2 Reverse process (denoising, DDPM)

훈련된 noise predictor ε_θ(x_τ, τ, z)로 x_τ에서 x_{τ-1}로 역방향 이동:

```
x_{τ-1} = (1/√α_τ) · [x_τ - (1-α_τ)/√(1-ᾱ_τ) · ε_θ]  +  √β_τ · ξ,    ξ ~ N(0,I)
```

z는 현재 observation (adaLN 조건). τ: T → 0 방향으로 반복하면 x₀ ~ p_θ(x₀ | z) 가 얻어진다.

---

### 1.3 Tweedie formula

denoising 중간 단계에서 "지금 x_τ를 기준으로 최종 clean sample은 무엇인가"를 추정:

```
x̂₀(τ) = (x_τ - σ_τ · ε_θ) / √ᾱ_τ
```

이 추정치 x̂₀(τ)는 τ → 0에 따라 실제 x₀로 수렴한다.  
τ가 클 때 (denoising 초반): x_τ가 대부분 노이즈이므로 x̂₀(τ)는 불안정.  
τ가 작을 때 (denoising 후반): x_τ가 거의 깨끗하므로 x̂₀(τ)가 신뢰할 수 있음.

WOLF는 매 denoising step에서 Tweedie를 통해 policy가 "어디로 가려는지"를 엿보고 PID 보정을 계산한다.

**ε에서 c를 빼면 x̂₀에 어떤 영향?**

```
ε̃ = ε_θ - c  →  x̂₀_guided = x̂₀_orig + (σ_τ²/√ᾱ_τ) · c
                            = x̂₀_orig + ((1-ᾱ_τ)/√ᾱ_τ) · c
```

ε을 빼면 x̂₀가 증가한다. 부호 규칙: **correction이 양수이면 예측 state가 그 방향으로 당겨진다.**

---

## 2. 두-레벨 Cascade 제어 구조

### 2.1 고전 Cascade PID와의 대응

산업용 모터 제어의 cascade 구조와 동일하다:

```
모터 cascade 제어:

  위치 제어 (outer, 느림)  →  속도 목표 u*  →  속도 제어 (inner, 빠름)  →  전류/토크  →  모터
       ↑ 위치 센서                                    ↑ 속도 센서
```

- Outer loop: "현재 위치가 얼마나 틀렸는가"를 보고 속도 목표를 결정
- Inner loop: outer가 정한 속도 목표를 실제로 달성하는 책임

WOLF 구조:

```
  Control-time PID (outer, env step마다)  →  u*  →  Denoising-time PID (inner, τ step마다)
       ↑ q_real_t (센서)                                   ↑ corr_τ (Tweedie)
```

- Outer loop: sensor 피드백으로 "trajectory를 얼마나 수정해야 하는가(u*)" 결정
- Inner loop: denoising 과정이 실제로 u*만큼 trajectory를 수정하도록 집행

---

### 2.2 전체 데이터 흐름

```
Control frequency (real time, t: 0, 1, 2, ...)
  ┌─────────────────────────────────────────────────────────────────┐
  │  q_real_t  = 실제 센서 읽기                                      │
  │  q̂_prev   = 직전 planning에서 diffuser가 예측한 현재 state       │
  │                                                                  │
  │  e(t)   = q̂_prev - q_real_t      ← 예측 오차 (goal 오차 ✗)     │
  │  u*(t)  = Kp·e + Ki·Σe + Kd·Δe  ← "이만큼 수정 명령"           │
  └─────────────────────────┬───────────────────────────────────────┘
                            │ u* 를 내부 루프로 전달
  ┌─────────────────────────▼───────────────────────────────────────┐
  │  Denoising loop  (τ: T → 0, 한 control step당 1회 실행)         │
  │                                                                  │
  │  매 τ마다:                                                       │
  │    x̂₀(τ)  = Tweedie(x_τ, ε_θ)                                  │
  │    corr_τ = x̂₀(τ) - q_ref    ← 모델이 자연스럽게 이미 하는 correction│
  │    ê_τ    = u*(t) - corr_τ    ← 아직 남은 residual              │
  │    û_τ    = ê_τ + κ_i·Î + κ_d·(ê_τ - ê_{τ+1})                  │
  │    ε̃_θ    = ε_θ - σ_τ·w·Γ⊙PushFwd(q_ref, û_τ)                 │
  └─────────────────────────────────────────────────────────────────┘
```

---

## 3. Control-time PID (outer loop)

**`pid.py` → `controller.py`의 `act()` 내부**

매 환경 step t마다:

### 3.1 오차 e(t) — goal 오차가 아님

```
e(t) = q̂_prev  −  q_real(t)
       ────────    ──────────
       직전 planning이   현재 실제
       예측한 현재 state  센서 읽기
```

**e(t)는 task goal에서 얼마나 먼지가 아니다.** diffuser가 "지금쯤 여기 있을 것"이라고 예측했는데 실제로는 다른 곳에 있다는 _모델 예측 오차_다. 이 오차가 곧 "trajectory plan을 얼마나 수정해야 하는가"의 신호가 된다.

```
u*(t) = Kp · e(t)
       + Ki · Σ_{s≤t} e(s) · Δt
       + Kd · (e(t) - e(t-1)) / Δt
```

Kp, Ki, Kd는 `(lie_dim,)` 벡터 (diagonal gain matrix). 학습하지 않음.

### 3.2 각 term의 역할

| Term | 역할 | 언제 추가 |
|------|------|----------|
| **Kp** | e(t) 크기에 비례한 correction. 주 조절 노브. 실효 크기 = `Kp · guidance_w · σ_τ` | 항상 1.0. `guidance_w` 로 전체 강도 조절 |
| **Ki** | 누적 drift 보정. e(t)가 매 step마다 같은 방향으로 쌓일 때 | disruption이 클 때(큰 σ) P-only guidance가 효과 없으면 추가 |
| **Kd** | e(t)의 변화율에 반응. 연속된 env step 간 오차가 oscillation하면 damping | e(t) 부호가 step마다 교번하는 경우 추가 |

**Kp와 guidance_w의 관계:** 두 값은 곱셈 관계로 interchangeable하다. Kp=1.0으로 고정하고 `guidance_w`만 변화시키는 것이 실험 설계상 깔끔하다.

---

## 4. Denoising-time PID (inner loop)

**`guided_sampler.py`의 `guided_sample()`**

같은 control step t 안에서 τ: T → 0으로 denoising하는 동안, 매 τ마다:

### 4.1 Tweedie로 현재 예측 확인

```
x̂₀(τ) = (x_τ - σ_τ · ε_θ(x_τ, τ, z)) / √ᾱ_τ
```

첫 번째 horizon step의 q 부분을 꺼내 q̂_τ ∈ ℝ^ambient_dim으로 사용.

### 4.2 이미 내재된 correction 계산 (이중 counting 방지)

```
corr_τ = Log_M( q̂_τ,  q_ref )    ∈ ℝ^lie_dim
```

q_ref는 직전 control step의 diffuser 예측값.

**corr_τ의 의미:** 모델이 guidance 없이도 자연스럽게 q_ref 대비 이미 가고 있는 방향의 크기. τ=999(초반)에서는 Tweedie가 불안정하므로 corr_τ도 noisy하다. τ→0에서 신뢰 가능해진다.

### 4.3 Residual error

```
ê_τ = u*(t) - corr_τ
```

"outer loop가 원하는 correction" − "모델이 자연스럽게 이미 하고 있는 correction" = 아직 채워지지 않은 잔여량.

- ê_τ = 0: 모델이 정확히 원하는 만큼 수정 중 → guidance 불필요
- ê_τ > 0: 모델이 부족하게 수정 → guidance 추가
- ê_τ < 0: 모델이 과도하게 수정 → guidance로 되돌림

이 설계가 **이중 counting을 방지**한다. 모델이 이미 correction하고 있는 만큼은 guidance를 주지 않는다.

### 4.4 Denoising PID (κ_p = 1 암묵적)

```
û_τ = ê_τ  +  κ_i · Î_τ  +  κ_d · (ê_τ - ê_{τ+1})
      ─────   ───────────   ─────────────────────────
      P term     I term              D term
```

**κ_p = 1이 hardcode된 이유:** 최종 guidance 크기는 `σ_τ · w · κ_p · ê_τ`다. κ_p와 w는 곱셈 관계로 완전히 interchangeable하므로, κ_p=1.0으로 고정하고 outer `guidance_w`(= w)로만 전체 강도를 제어하는 것이 파라미터 중복 없이 깔끔하다.

| Term | 역할 | 언제 추가 |
|------|------|----------|
| `ê_τ` | **P term**: 잔여 correction에 비례한 추진 | 항상 작동 |
| `κ_i · Î_τ` | **I term**: denoising 전 구간에서 ê_τ > 0이 지속될 때 누적 push | `guidance_w > 0`인데 guided/unguided success_rate 차이가 작을 때 |
| `κ_d · (ê_τ - ê_{τ+1})` | **D term**: ê_τ의 τ 간 변화율에 반응하여 overshoot 방지 | τ 초반 Tweedie 불안정으로 ê_τ가 진동하는 경우 (고급 사용) |

### 4.5 D term 직관

```
D_τ = κ_d · (ê_τ - ê_{τ+1})
    = κ_d · (corr_{τ+1} - corr_τ)
```

τ가 감소할수록 (τ+1 → τ) denoising이 진행된다. Tweedie 예측이 올바르게 수렴하는 경우:

- `corr_τ > corr_{τ+1}` (더 denoised된 예측이 correction을 더 많이 내재)
- `D_τ < 0` → û_τ 감소 → **damping: 충분히 수렴 중이니 더 강하게 밀 필요 없음**

발산하는 경우 (corr_τ 줄어들면):

- `D_τ > 0` → û_τ 증가 → **extra push: 예측이 목표에서 멀어지고 있음을 감지**

### 4.6 Push-forward 및 ε 수정

û_τ ∈ ℝ^lie_dim을 ε_θ가 동작하는 ambient space로 변환:

```
u_ambient(τ) = PushFwd( q_ref,  û_τ )    ∈ ℝ^ambient_dim
```

Horizon decay Γ_h = γ^h를 곱해 가까운 미래 step에 더 강한 guidance를 준다:

```
ε̃_θ = ε_θ  -  σ_τ · w · Γ ⊙ u_ambient(τ)
```

이 ε̃_θ로 DDPM reverse step을 수행한다. w는 guidance 강도 hyperparameter.

---

## 5. Manifold-aware error computation

**All-Euclidean tasks** (Fetch, 모든 Locomotion) — 모든 state component가 ℝⁿ이므로 단순 뺄셈 `q̂ - q_real`만 사용. SO(3) 관련 코드는 전혀 실행되지 않는다.

**SO(3) component를 포함하는 task** (Shadow Hand object orientation, Franka Kitchen kettle)에서는 quaternion 공간의 덧셈이 정의되지 않는다.

### 5.1 SO(3) Log map (Mode B, default)

```
e^R(t) = log_SO(3)( R_q̂ · R_q_real^T )    ∈ ℝ³
```

- `R_q̂`: 예측 quaternion에서 변환된 3×3 rotation matrix
- 결과: ℝ³ axis-angle vector (회전 방향 + 크기)
- 크기: rotation error의 geodesic distance (단위: radian)

### 5.2 Push-forward (SO(3))

PID 출력 u_lie ∈ ℝ³를 ambient quaternion 공간 ℝ⁴로 변환:

```
δq = ½ · q_ref ⊗ (0, u_lie)
```

quaternion kinematics 항등식 `q̇ = ½ q ⊗ ω`에서 유도. δq를 ε_θ에서 빼면 해당 angular velocity 방향으로 quaternion이 당겨진다.

### 5.3 StateManifold: product manifold

실제 state는 여러 component의 product로 구성된다:

```
FetchReach:    EuclideanComponent(5)
               → lie_dim = 5,  ambient_dim = 5

Shadow Hand:   EuclideanComponent(27)  ← joints(24) + obj_pos(3)
             + SO3Component(4)         ← obj rotation
               → lie_dim = 30,  ambient_dim = 31
```

`manifold.compute_error()` / `manifold.push_forward()`는 각 component를 순서대로 처리해 결과를 concatenate한다.

---

## 6. Error Modes (ablation 설계)

| Mode | 이름 | error 계산 | correction 적용 방식 |
|------|------|-----------|---------------------|
| 0 | NONE | — | 순수 diffuser (기준선) |
| A | EUCLIDEAN | flat `q̂ - q` (SO(3)도 xyz diff) | score guidance |
| **B** | **MANIFOLD** | **SO(3) Log map** | **score guidance** |
| C | ACTION | SO(3) Log map | action space 직접 correction |
| D | COMBINED | SO(3) Log map | score guidance + action correction |

**Default: Mode B (MANIFOLD).**

Mode A vs B 비교가 "SO(3) Log map의 실질적 기여"를 고립시킨다. **Fetch와 Locomotion은 all-Euclidean이므로 A ≡ B.** Shadow Hand (object orientation) / Franka Kitchen (kettle quat)에서만 A ≠ B.

---

## 7. Action-space residual correction (Mode C/D)

`action_correction.py`

```
Δa     = k_{p,a} · Q · e(t)
a_exec = a_diffuser + Δa
```

Q ∈ ℝ^(action_dim × lie_dim): task별 projection matrix. (e.g., Fetch는 grip error + object error를 dx/dy/dz에 50:50 blend.)

k_{p,a}는 작게 유지 (default 0.1) — diffuser가 이미 주된 trajectory plan을 제공하고, 이 term은 반응적인 residual만 담당한다.

---

## 8. 파일 구조

```
src/correction/
  manifold.py          — StateManifold, SO3Component, EuclideanComponent
  pid.py               — PIDController, PIDGains
  guided_sampler.py    — guided_sample(): denoising-time PID loop
  controller.py        — TestTimeController: 매 env step에서 act() 호출
  action_correction.py — ActionCorrector: action-space residual
  error_modes.py       — ErrorMode enum (NONE/EUCLIDEAN/MANIFOLD/ACTION/COMBINED)
  rotation_guidance.py — SO(3) ablation registry (Method 1/2/none)
```

---

## 9. Hyperparameter 요약

### Outer loop (control-time PID, env step마다)

| 파라미터 | 설명 | 기본값 | 언제 조정 |
|---------|------|--------|----------|
| `guidance_w` | 전체 guidance 강도. 실질적인 주 조절 노브 | 0.0 (비활성) | 0.3 → 0.5 순서로 sweep |
| `Kp` | e(t) 비례 gain. `guidance_w`와 interchangeable하므로 1.0 고정 | 1.0 | 고정 |
| `Ki` | 누적 drift 보정 | 0.0 | 큰 disruption(σ≥0.2)에서 P-only guidance 효과 없을 때 |
| `Kd` | e(t) 변화율 damping | 0.0 | e(t)가 env step 간 oscillation할 때 |
| `integral_clamp` | Ki anti-windup | 1.0 | Ki 사용 시 함께 조정 |
| `gamma` | horizon decay 기저 γ^h | 0.99 | task별 튜닝 |

### Inner loop (denoising-time PID, τ step마다)

| 파라미터 | 설명 | 기본값 | 언제 조정 |
|---------|------|--------|----------|
| `κ_p` | ê_τ 비례 gain. hardcode=1.0. `guidance_w`와 interchangeable | 1.0 (고정) | 변경 불가 |
| `ki_d` | ê_τ 누적 보정 | 0.0 | guided/unguided 성능 차이가 기대보다 작을 때 |
| `kd_d` | ê_τ 변화율 damping | 0.0 | τ 초반 Tweedie 불안정으로 guidance가 불규칙할 때 |
| `integral_clamp_d` | ki_d anti-windup | 1.0 | ki_d 사용 시 함께 조정 |

---

## 10. Goal-conditioned task에서 Guidance가 유효한 이유

### 10.1 Bayesian posterior 관점

Diffuser가 학습한 분포 p_θ(τ)는 **성공 궤적들의 prior**다.  
테스트 시점에 goal g가 주어지면 우리가 원하는 것은 **goal-conditioned posterior**:

```
p(τ | g)  ∝  p_θ(τ)  ·  p(g | τ)
```

- **p_θ(τ)**: 학습된 diffuser prior. 성공 에피소드에서 수집한 (q, a) 궤적들의 분포.  
- **p(g | τ)**: likelihood. 궤적 τ를 따랐을 때 goal g가 달성될 확률.

Score function을 취하면:

```
∇_τ log p(τ | g)  =  ∇_τ log p_θ(τ)  +  ∇_τ log p(g | τ)
                      ──────────────────   ────────────────────
                      diffuser score        guidance term
```

첫 번째 항 = ε_θ (diffuser denoising). 두 번째 항 = WOLF guidance. **두 항이 자연스럽게 더해지는 구조**다.

---

### 10.2 Guidance term의 구체적 형태

Goal likelihood를 Gaussian으로 근사하면:

```
p(g | τ)  ≈  exp( -||q_achieved(τ) - g||² / 2σ_g² )
```

이때:

```
∇_τ log p(g | τ)  =  -(q_achieved - g) / σ_g²
```

이것이 "object position을 goal 방향으로 당기는" guidance의 이론적 기반이다.

**WOLF에서의 구현:** 위 항을 직접 쓰지 않고, plan-consistency error `e(t) = q̂_prev - q_real`로 근사한다.  
이는 diffuser가 goal g에 조건화된 궤적을 예측했다는 전제 하에 동치에 가깝다.  
(q̂_prev는 g를 향한 예측 궤적의 현재 위치 → `q̂_prev - q_real ≈ -(q_achieved - g_intermediate)`)

---

### 10.3 Prior의 질이 Guidance 효과를 결정한다

Goal-conditioned task에서 diffuser prior p_θ(τ)는 **이미 goal을 향하는 성공 궤적**들로만 학습되었다.  
따라서 prior 자체가 goal-reaching 방향으로 편향되어 있고, guidance는 이 편향을 **현재 goal에 맞게 미세 조정**한다.

```
Prior 홀로:      p_θ(τ)                  ← 과거 평균 goal들의 방향
Guidance 추가:   p_θ(τ) · p(g_cur | τ)  ← 현재 goal g_cur로 조정
```

반면 Locomotion task(hopper_walk 등)에서는 goal이 암묵적("최대한 멀리 달리기")이다.  
명시적 goal g가 없으므로 likelihood 항 p(g|τ)를 계산할 수 없고, guidance의 역할이 **disruption 보정**으로 제한된다.  
→ **Goal-conditioned task가 guidance 효과를 검증하기 더 명확한 실험 환경**이다.

---

### 10.4 HER과의 시너지

HER(Hindsight Experience Replay)는 실패 에피소드를 **사후에 다른 goal로 재레이블**하여 학습 신호를 풍부하게 한다.  
이는 diffuser dataset에도 동일한 직관이 적용된다:

- 성공 에피소드 → 실제 goal g에 대한 (q, a) 궤적
- 실패 에피소드의 일부 → 다른 goal g'에 대한 성공 궤적으로 재해석 가능

HER-trained expert는 goal space를 골고루 커버하는 궤적을 생성하므로,  
diffuser의 prior p_θ(τ)가 특정 goal에 과적합 없이 goal-conditioned distribution을 포괄적으로 학습한다.

---

### 10.5 Plan-consistency vs Goal-direct guidance

| 방식 | Error 정의 | 장점 | 단점 |
|------|-----------|------|------|
| **Plan-consistency** (WOLF default) | `e = q̂_prev - q_real` | physics constraint 자동 반영; diffuser plan을 믿음 | goal error와 간접적 연결 |
| **Goal-direct** | `e = desired_goal - achieved_goal` | goal error 직접 최소화 | 물리적으로 불가능한 경로도 무조건 push |

Plan-consistency가 더 안정적인 이유:  
q̂_prev는 diffuser가 **현재 상태에서 물리적으로 실현 가능한 다음 위치**로 예측한 값이다.  
이 예측은 학습 중에 성공 궤적 전체의 물리적 제약을 내재화했다.  
반면 `desired_goal - achieved_goal`은 "목표 방향으로 직접 이동"을 강제하지만,  
장애물이나 관절 한계 같은 제약을 무시하기 때문에 denoising loop에서 diverge할 수 있다.

**Fetch / RoboSuite에서 두 방식이 수렴하는 조건:**  
`q`가 `obj_pos`를 포함하고, diffuser plan이 goal을 향하도록 수렴했을 때,  
`q̂_prev[obj_pos] ≈ goal_intermediate(t)` 이므로 두 error는 실질적으로 같아진다.

---

### 10.6 RoboSuite Lift 구체 예시

```
reset():
  cube_pos_init = [0.02, 0.05, 0.82]     ← table 위 큐브 초기 위치
  desired_goal  = [0.02, 0.05, 1.07]     ← 0.25m 위 (randomly sampled)

t=0, denoising:
  z = [obs(30), desired_goal(3)]          ← diffuser에 goal 조건 전달
  x̂₀ = Tweedie(x_τ, ε_θ(x_τ, τ, z))    ← predicted clean trajectory
  q̂₀[23:26] ≈ [0.02, 0.05, 1.05]        ← 큐브를 들어올리는 방향으로 예측

  e(t) = q̂_prev - q_real                 ← plan-consistency error
       ≈ [0, 0, 0.23]                    ← 아직 0.23m 더 올려야 함

  guidance → x̂₀ + w·e → 큐브를 목표 높이로 당김
```

Goal이 명시적이므로 guidance의 방향과 크기 모두 **task progress와 직접 연결된다.**  
이것이 locomotion 대비 Fetch/RoboSuite에서 guidance 효과가 더 분명하게 나타나는 이유다.
