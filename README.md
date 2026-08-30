# 🐺 WOLF: World-model for On-demand Language-conditioned Fault Dynamics using Diffusion Transformers for Robotic Arm Simulation
<img src="wolf.png" width="250" height="250"/>

## 1. Research Overview
- 목표: Diffusion Transformer 기반의 월드 모델에 Hyper-LoRA를 통합하여, 텍스트 프롬프트로 로봇의 물리적 동역학 (예: 관절 강성, 질량, 마찰 계수 등)을 정밀하게 조작하고 제어하는 연구. 이를 통해 로봇 팔의 결함 진단 및 고장 내성 정책 업데이트에 기여하는 것을 목표로 함.

- 핵심 기여:

    1. Hyper-LoRA를 활용한 언어 조건부 동역학 조작 메커니즘 제안.

    2. 월드 모델의 잠재 공간에서 물리 파라미터를 disentangle하고 텍스트와 의미론적으로 정렬하는 방법론 제시.

    3. 다양한 물리적 결함 상황을 시뮬레이션하고 제어할 수 있는 가상 환경 구축 및 데이터셋 생성 전략.

- 배경 (Background)
    1. 월드 모델: 복잡한 환경의 동역학을 학습하여 미래를 예측하고 계획을 세우는 데 활용되는 모델.

    2. Diffusion Transformer (DiT): Diffusion Model과 Transformer의 결합으로, 시계열 데이터의 장기적인 동역학을 효과적으로 모델링하는 데 강점.

    3. LoRA (Low-Rank Adaptation): 대규모 모델의 특정 레이어에 작은 가중치 행렬을 주입하여 효율적인 미세 조정을 가능하게 하는 기법. Hyper-LoRA는 이를 확장하여 외부 조건을 통해 LoRA 가중치를 동적으로 생성.

    4. Disentangled Representation Learning: 데이터의 근본적인 생성 요인들을 잠재 공간의 독립적인 차원으로 분리하여 표현하는 학습.

## 2. 방법론 (Methodology)
- 월드 모델 아키텍처
    1. Diffusion Transformer (DiT) 기반:

        인코더: 관측값 및 행동 시퀀스를 잠재 상태 시퀀스로 변환 (ViT 스타일 패치 임베딩, 1D CNN+MLP). adaLN으로 노이즈 스텝, 행동 정보 조건부 주입.

        전이 모델 (DiT): 노이즈가 추가된 잠재 상태, 시간 스텝, 행동을 입력받아 원래 노이즈를 예측. Hyper-LoRA가 이 Transformer 블록에 가중치(ΔW)를 주입하여 동역학 조작.

        디코더: 잠재 상태 시퀀스로부터 원본 관측값을 재구성 (MLP, CNN).

    2. Hyper-LoRA 통합
        Hyper-LoRA 네트워크가 텍스트 프롬프트를 입력받아 DiT의 전이 모델 내 Transformer 블록의 어텐션/MLP 레이어에 주입될 ΔW 가중치 쌍을 생성. adaLN을 통해 Hyper-LoRA의 조건부 정보도 효과적으로 주입.

## 3. 데이터 수집 및 관리
- 데이터 소스:

    1. 온라인 RL 학습 기반: Gymnasium의 locomotion (Ant, Hopper 등) 및 로봇 팔/핸드 (Fetch, Hand) 태스크에서 SAC, PPO, TD3 등 RL 알고리즘으로 정책 학습. 수렴 시점의 정책이나 학습 중 체크포인트 정책을 활용해 데이터 수집 (suboptimal policy).

    2. 무작위 액션 실행: 상태-행동 공간의 넓은 탐색을 위한 무작위 행동 데이터 수집.

    3. 공개 오프라인 데이터셋: MuJoCo 관련 공개 데이터셋을 추가 활용하여 데이터 부족 보충 및 다양성 증대.

- 수집량: 각 물리 파라미터 설정마다 수백만~수천만 환경 스텝의 정책 학습, 전체적으로 수천만~수억 환경 스텝의 데이터 수집 목표. 단일 파라미터 변화 데이터 우선, 이후 다중 조합 확장.

- 효율화: 병렬 시뮬레이션 (VecEnv, Ray RLLib, Isaac Gym/Sim), HDF5/Zarr를 통한 효율적 데이터 저장, 메타데이터 관리, DVC를 통한 데이터셋 버전 관리.

## 4. 손실 함수
- Denoising Loss (L2): Diffusion Model의 핵심 손실.

- 재구성 손실 (L2): 잠재 상태로부터 원본 관측값 재구성 정확도 측정.

- Disentanglement Loss: 잠재 변수 간 상호 정보량 최소화 (예: β-VAE의 KLD 항 조절)하여 통계적 독립성 확보.

- Auxiliary Loss (물리 파라미터 예측): 잠재 상태의 특정 차원에서 실제 물리 파라미터 값을 예측하고 Ground Truth와 비교하는 L1/L2 손실로 잠재 공간과 물리 파라미터의 명시적 정렬 유도.

- 텍스트-잠재 공간 Contrastive Loss: CLIP과 유사하게 텍스트 임베딩과 물리 파라미터 관련 잠재 표현 간의 의미론적 정렬을 대조 학습으로 강화.

## 5. 단계적 학습 전략
- 1단계: 월드 모델 사전 학습: 정상/단일 파라미터 데이터로 DiT의 기본적인 동역학 및 잠재 공간 disentanglement 학습. Hyper-LoRA는 비활성화 또는 초기 상태 유지.

- 2단계: Hyper-LoRA 미세 조정: 다양한 물리 파라미터 변화 데이터와 텍스트 프롬프트를 활용하여 Hyper-LoRA가 텍스트 조건부 동역학 변화를 학습. Auxiliary Loss를 추가하여 텍스트-물리 정렬 강화.

## 6. 잠재 공간 Disentanglement 및 텍스트-잠재 공간 정렬 전략
- 물리 파라미터 예측 헤드: 잠재 상태의 특정 차원에 MLP를 붙여 실제 물리량을 예측, L1/L2 손실로 학습.

- 정보 이론적 Disentanglement Loss: 잠재 변수의 통계적 독립성을 강화하여 공간적 분리 촉진.

- 텍스트-잠재 공간 Contrastive Learning: 텍스트 임베딩과 물리 관련 잠재 표현을 동일 공간에 매핑하고 InfoNCE Loss로 정렬.

- Hyper-LoRA 조건부 학습: 텍스트가 잠재 동역학을 직접 제어하는 수학적 연결을 구축.

## 7. 평가 (Evaluation)
- 절대적인 복원 및 예측 오차:

    1. 재구성 오차: 원본 관측값과 재구성된 관측값 간의 MAE/MSE.

    2. 예측 오차: 미래 K 스텝 관측값 예측과 실제 관측값 간의 MAE/MSE. Cho A Kim, Jong U Baek (2026)의 연구처럼 정밀한 로봇 제어에서 시뮬레이션 모델의 정확성은 기본 중의 기본이야.

- 잠재 공간 조작 (Latent Space Manipulation/Steering):

    1. 월드 모델의 잠재 공간에서 특정 물리 파라미터에 해당하는 잠재 차원을 직접 조작.

    2. 조작된 잠재 상태로 생성된 로봇 궤적(raw observation)과 실제 시뮬레이션에서 동일한 물리 파라미터를 변경했을 때 얻은 Ground Truth 궤적을 정량적(MAE/MSE) 및 정성적(시각화)으로 비교하여 Hyper-LoRA의 제어 정확도 및 disentanglement 검증.

- 일반화 능력 (Generalization Capability):

    학습 데이터에서 보지 못했던 새로운 물리 파라미터 값 (보간/외삽)이나 새로운 태스크에 대한 동역학 예측 및 잠재 공간 조작의 정확도 평가.

- 강건성 (Robustness):

    관측값/행동 입력에 노이즈 추가, 외부 교란 상황에서 월드 모델 예측의 안정성 측정.

- PCA 분석 (Latent Space PCA Analysis):

    다양한 물리 파라미터 조건에서 얻은 잠재 상태 벡터에 PCA를 적용하여 주성분과 물리 파라미터 간의 상관관계를 분석, disentanglement 정도를 시각적으로 파악.

## 8. 예상 결과 및 의의 (Expected Results & Significance)
- 텍스트를 통해 로봇의 물리적 특성을 직관적으로 조작하고 시뮬레이션할 수 있는 새로운 패러다임 제시.

- 로봇 시스템의 고장 진단 및 결함 상황에 대한 고장 내성 정책 개발에 기여.

- 월드 모델, Diffusion Transformer, 표현 학습, 언어 조건부 제어 분야에 새로운 연구 방향 제시.