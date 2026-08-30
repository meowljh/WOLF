import argparse
import os
import yaml
import h5py
import numpy as np
import gymnasium as gym
from stable_baselines3 import SAC
from envs.wrapper import PhysicsControlWrapper

def append_to_h5(h5_file, data_buffer):
    """메모리 버퍼의 데이터를 HDF5 파일의 끝에 이어쓰기(Append) 합니다."""
    for key, data in data_buffer.items():
        dataset = h5_file[key]
        current_size = dataset.shape[0]
        new_data_size = len(data)
        
        # 데이터셋 크기 확장
        dataset.resize((current_size + new_data_size,) + dataset.shape[1:])
        dataset[current_size:current_size + new_data_size] = data

def collect_data(env_name, model_path, h5_file_path, physics_config, n_episodes, random_ratio=0.2):
    base_env = gym.make(env_name)
    env = PhysicsControlWrapper(base_env, physics_config=physics_config)
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Please train the expert first.")
    
    # 학습된 Expert 모델 로드
    model = SAC.load(model_path)
    
    obs_dim = env.observation_space.shape
    act_dim = env.action_space.shape
    
    os.makedirs(os.path.dirname(h5_file_path), exist_ok=True)
    
    # HDF5 파일 열기 (Append 모드 'a')
    with h5py.File(h5_file_path, 'a') as f:
        # 파일에 데이터셋이 없으면(최초 실행 시) 구조 초기화
        if 'observations' not in f:
            f.create_dataset('observations', shape=(0, *obs_dim), maxshape=(None, *obs_dim), dtype=np.float32, chunks=True)
            f.create_dataset('actions', shape=(0, *act_dim), maxshape=(None, *act_dim), dtype=np.float32, chunks=True)
            f.create_dataset('next_observations', shape=(0, *obs_dim), maxshape=(None, *obs_dim), dtype=np.float32, chunks=True)
            f.create_dataset('rewards', shape=(0,), maxshape=(None,), dtype=np.float32, chunks=True)
            f.create_dataset('terminals', shape=(0,), maxshape=(None,), dtype=bool, chunks=True)
            f.create_dataset('physics_params', shape=(0, 3), maxshape=(None, 3), dtype=np.float32, chunks=True) 

        print(f"Collecting data with physics config: {physics_config}")
        
        for ep in range(n_episodes):
            buffer = {k: [] for k in ['observations', 'actions', 'next_observations', 'rewards', 'terminals', 'physics_params']}
            
            obs, info = env.reset()
            current_physics = info.get('current_physics', {})
            # Wrapper에 값이 없으면 기본값으로 대체
            physics_vector = [
                current_physics.get('gravity_z', -9.81),
                current_physics.get('friction_multiplier', 1.0),
                current_physics.get('mass_multiplier', 1.0)
            ]
            
            done = False
            truncated = False
            
            while not (done or truncated):
                # Exploration을 위해 일정 비율로 무작위 행동 선택
                if np.random.rand() < random_ratio:
                    action = env.action_space.sample()
                else:
                    action, _ = model.predict(obs, deterministic=False)
                    
                next_obs, reward, done, truncated, _ = env.step(action)
                
                buffer['observations'].append(obs)
                buffer['actions'].append(action)
                buffer['next_observations'].append(next_obs)
                buffer['rewards'].append(reward)
                buffer['terminals'].append(done or truncated)
                buffer['physics_params'].append(physics_vector)
                
                obs = next_obs
                
            # 에피소드 종료 시 HDF5 파일에 청크 단위로 기록하고 메모리 해제
            append_to_h5(f, buffer)
            
            if (ep + 1) % 10 == 0:
                print(f"Collected {ep + 1}/{n_episodes} episodes...")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah-v4")
    # 모델 경로는 train_expert.py의 기본 저장 이름 포맷에 맞춤
    parser.add_argument("--model_path", type=str, default="./checkpoints/expert_HalfCheetah-v4_default.zip")
    parser.add_argument("--h5_path", type=str, default="./datasets/offline_dataset.h5")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--config", type=str, default=None, help="Path to physics config yaml file")
    
    args = parser.parse_args()
    
    # 1. YAML 파일에서 물리 설정 불러오기
    physics_config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            physics_config = yaml.safe_load(f)
        print(f"Loaded physics config from {args.config}")
    else:
        print("No config provided or file not found. Using default physics.")
        
    collect_data(args.env, args.model_path, args.h5_path, physics_config, args.episodes)