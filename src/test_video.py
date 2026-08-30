import mujoco
import numpy as np
from PIL import Image
from xml_dict import model_path_dict

import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, type=str)
args = parser.parse_args()


# 1. 모델 및 데이터 로드 (Ant 모델 사용)
model_path = model_path_dict[args.model]
model = mujoco.MjModel.from_xml_path(model_path)
data = mujoco.MjData(model)

# 2. 렌더러(Renderer) 생성 (해상도 설정: 640x480)
# 백그라운드에서 이미지를 생성하는 역할을 합니다.
renderer = mujoco.Renderer(model, height=480, width=640)

# 물리 엔진 초기화 및 1스텝 진행
mujoco.mj_resetData(model, data)
mujoco.mj_step(model, data)

# 3. 씬(Scene) 업데이트
# camera 속성에 카메라 이름이나 인덱스를 넣습니다.
# -1을 넣으면 기본 자유 카메라(Free camera) 시점을 사용합니다.
renderer.update_scene(data, camera=-1)

# 4. RGB 이미지 렌더링 및 저장
rgb_image = renderer.render()  # 반환값: (480, 640, 3) 형태의 numpy 배열 (uint8)

# Numpy 배열을 이미지 파일로 저장
Image.fromarray(rgb_image).save("mujoco_rgb_test.png")
print("✅ RGB 이미지가 'mujoco_rgb_test.png'로 저장되었습니다.")

# ==========================================
# (보너스) Depth(깊이) 맵 추출하기
# ==========================================
renderer.enable_depth_rendering()
renderer.update_scene(data, camera=-1)
depth_image = renderer.render()  # 반환값: (480, 640, 1) 형태의 numpy 배열 (float32)

# Depth 값은 실수형(float)이므로 이미지로 보려면 0~255 범위로 정규화가 필요합니다.
depth_normalized = np.clip((depth_image - depth_image.min()) / (depth_image.max() - depth_image.min()) * 255, 0, 255).astype(np.uint8)
Image.fromarray(depth_normalized, mode='L').save("mujoco_depth_test.png")
print("✅ Depth 이미지가 'mujoco_depth_test.png'로 저장되었습니다.")