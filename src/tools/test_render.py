import mujoco
import mujoco.viewer
import os, sys
import argparse

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(ROOT)
sys.path.append(ROOT);sys.path.append(BASE)
from get_enums import print_all_feats, print_all_params
from xml_dict import model_path_dict
parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--render", action="store_true")

args = parser.parse_args()



# 1. Spot 모델 경로 설정 (경로가 다를 경우 수정 필요)

model_path = model_path_dict[args.model]

print_all_params(xml_path=model_path)

try:
    # 2. 모델 및 데이터 로드
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    print(f"{args.model} 모델 로드 성공! 뷰어를 띄웁니다. (창을 닫으면 프로그램이 종료됩니다)")

    # 3. MuJoCo 인터랙티브 뷰어 실행
    # launch() 함수는 창을 닫을 때까지 시뮬레이션을 계속 실행합니다.
    if args.render:
        mujoco.viewer.launch(model, data)



except FileNotFoundError:
    print(f"오류: '{model_path}' 파일을 찾을 수 없습니다.")
    print("mujoco_menagerie 폴더가 현재 스크립트와 같은 위치에 있는지 확인해주세요.")