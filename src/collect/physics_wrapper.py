import gymnasium as gym
import numpy as np
"""PhysicsRandomizationWrapper
매 episode가 reset 될때 지정된 범위 내에서 physics parameter을 변경하거나,
사용자가 입력한 physics parameter 주입을 하기 위한 Wrapper.
아직은 locomotion task 4개를 위한 gravity, friction, mass 조절만 됨
"""

class PhysicsControlWrapper(gym.Wrapper):
    def __init__(self, env, physics_config=None):
        super().__init__(env)
        self.physics_config = physics_config or {}
        
        model = self.env.unwrapped.model
        
        # 1. 원본 물리 파라미터 백업 (누적 곱셈 방지)
        self.orig_gravity = np.copy(model.opt.gravity)
        self.orig_friction = np.copy(model.geom_friction)
        self.orig_body_mass = np.copy(model.body_mass)
        
        # MuJoCo 3.x 버전 기준 DOF(Degrees of Freedom) 및 Actuator 속성 백업
        self.orig_dof_damping = np.copy(model.dof_damping) if hasattr(model, 'dof_damping') else None
        self.orig_ctrlrange = np.copy(model.actuator_ctrlrange) if hasattr(model, 'actuator_ctrlrange') else None
        
        self.current_physics_applied = {}

    def reset(self, **kwargs):
        self._apply_physics_config()
        obs, info = self.env.reset(**kwargs)
        info['current_physics'] = self.current_physics_applied
        return obs, info

    def _apply_physics_config(self):
        model = self.env.unwrapped.model
        self.current_physics_applied = self.physics_config.copy()
        
        # 1. 중력 조작 (Z축)
        if 'gravity_z' in self.physics_config:
            model.opt.gravity[2] = self.physics_config['gravity_z']
            
        # 2. 바닥 마찰계수 조작
        if 'friction_multiplier' in self.physics_config:
            mult = self.physics_config['friction_multiplier']
            model.geom_friction[:, 0] = self.orig_friction[:, 0] * mult
            
        # 3. 질량 및 관성 모멘트 조작 (body_mass)
        if 'mass_multiplier' in self.physics_config:
            mult = self.physics_config['mass_multiplier']
            model.body_mass[:] = self.orig_body_mass * mult
            
        # 4. 관절 댐핑/점성 조작 (Joint Damping)
        if 'damping_multiplier' in self.physics_config and self.orig_dof_damping is not None:
            mult = self.physics_config['damping_multiplier']
            model.dof_damping[:] = self.orig_dof_damping * mult
            
        # 5. 모터 토크 제한 (Motor Torque Limits)
        if 'torque_limit_multiplier' in self.physics_config and self.orig_ctrlrange is not None:
            mult = self.physics_config['torque_limit_multiplier']
            # ctrlrange는 [min, max] 형태이므로 대칭적으로 제한 줌
            model.actuator_ctrlrange[:, 0] = self.orig_ctrlrange[:, 0] * mult
            model.actuator_ctrlrange[:, 1] = self.orig_ctrlrange[:, 1] * mult
            
        # 6. 관절 강성 (Stiffness) 및 백래시(Backlash)의 경우 
        # 상위 관절 XML 구조나 런타임 제어기 레벨에서 주입이 필요하므로, 
        # 추후 커스텀 제어 훅(Hook)을 위해 info 및 config 상태로만 우선 안전하게 보존합니다.