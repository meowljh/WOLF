import os
ROOT = os.path.dirname(os.path.abspath(__file__)).replace('\\', '/')
BASE = os.path.dirname(os.path.dirname(ROOT)).replace('\\', '/')

model_path_dict = {
    #
    "spot" : f"{BASE}/spot_mujoco/mujoco_menagerie/boston_dynamics_spot/scene.xml",

    # locomotion #
    "ant" : f"{BASE}/Gymnasium/gymnasium/envs/mujoco/assets/ant.xml",
    "hopper": f"{BASE}/Gymnasium/gymnasium/envs/mujoco/assets/hopper.xml",
    "half_cheetah": f"{BASE}/Gymnasium/gymnasium/envs/mujoco/assets/half_cheetah.xml",
    "walker2d_v5": f"{BASE}/Gymnasium/gymnasium/envs/mujoco/assets/walker2d_v5.xml",


    # gymnaisum-robotics - fetch #
    # ex1: gripper 파지력 50% 감소
    # ex2: 어께 관절 마찰계수 2배 증가
    # ex3: 물체 무게 3배 증가
    "fetch_pap" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/fetch/pick_and_place.xml",
    "fetch_push" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/fetch/push.xml",
    "reach" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/fetch/reach.xml",
    "slide" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/fetch/slide.xml",

    # gymnasium-robotics - adroit_hand #
    # ex1: 검지 손가락 두번째 관절 구동기 frozen
    # ex2: 센서 측정 지연
    "hand_reach" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/hand/reach.xml",
    "hand_block" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/hand/manipulate_block.xml",
    "hand_egg" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/hand/manipulate_egg.xml",
    "hand_pen" : f"{BASE}/Gymnasium-Robotics/gymnasium_robotics/envs/assets/hand/manipulate_pen.xml",


    

}
