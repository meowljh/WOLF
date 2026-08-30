import argparse
import gymnasium as gym
import os
import yaml
from stable_baselines3 import SAC
from envs.wrapper import PhysicsControlWrapper

def train_expert(env_name, total_timesteps, output_dir, config_path=None):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. YAML 파일에서 물리 설정 불러오기
    physics_config = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            physics_config = yaml.safe_load(f)
        print(f"[{env_name}] Loaded physics config from {config_path}")
    else:
        print(f"[{env_name}] No config provided or file not found. Using default physics.")
        
    # 2. 환경 및 Wrapper 적용
    base_env = gym.make(env_name)
    env = PhysicsControlWrapper(base_env, physics_config=physics_config) 
    
    print(f"[{env_name}] Starting Expert Policy Training...")
    
    # 3. 모델 훈련
    model = SAC("MlpPolicy", env, verbose=1)
    model.learn(total_timesteps=total_timesteps)
    
    # 4. 설정 파일명에 맞춰서 모델 저장 (예: expert_HalfCheetah-v4_low_friction.zip)
    config_name = os.path.basename(config_path).split('.')[0] if config_path else "default"
    model_path = os.path.join(output_dir, f"expert_{env_name}_{config_name}")
    model.save(model_path)
    print(f"Expert model saved to {model_path}.zip")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="HalfCheetah-v4")
    parser.add_argument("--timesteps", type=int, default=500000)
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    parser.add_argument("--config", type=str, default=None, help="Path to physics config yaml file")
    args = parser.parse_args()
    
    train_expert(args.env, args.timesteps, args.output_dir, args.config)