# Physics-Conditioned Offline Data Collection Pipeline

이 디렉토리는 로봇의 하드웨어 결함 및 물리적 환경 변화(중력, 마찰계수, 질량 등)를 모사하여, 강건한 World Model 및 Policy 학습을 위한 **대규모 오프라인 강화학습(Offline RL) 데이터셋**을 수집하는 파이프라인입니다. 

수집된 데이터는 잠재 공간 분리(Latent Disentanglement) 및 텍스트 조건부 동역학(Text-Conditioned Dynamics) 예측 모델 학습에 활용됩니다.

## 📂 Directory Structure

* **`configs/`**
  * 물리 파라미터 결함 시나리오(예: 마찰계수 50% 감소, 모터 토크 제한)를 정의하는 YAML 설정 파일들이 위치합니다.
* **`physics_wrapper.py`**
  * Gymnasium MuJoCo 환경의 내부 물리 파라미터를 에피소드 단위로 조작하고, Ground Truth 물리 상태를 추적하는 커스텀 Wrapper 모듈입니다.
* **`train_expert.py`**
  * 기준이 되는 물리 환경에서 로봇을 제어하는 전문가 정책(Expert Policy, 주로 SAC 기반)을 훈련하고 가중치(Checkpoint)를 저장합니다.
* **`collect_offline_data.py`**
  * 전문가 정책과 무작위 행동(OOD 탐색용)을 혼합하여 시뮬레이션을 롤아웃합니다. 
  * 메모리 병목 현상을 방지하기 위해 생성된 궤적을 **HDF5 포맷**으로 청크(Chunk) 단위로 디스크에 이어쓰기(Append) 합니다.

---

## 🚀 Quick Start

### 1. 전문가 정책(Expert Policy) 학습
정상적인 물리 파라미터 환경에서 기준이 되는 에이전트를 먼저 훈련합니다.
```bash
python train_expert.py --env HalfCheetah-v4 --timesteps 500000 --output_dir ./checkpoints