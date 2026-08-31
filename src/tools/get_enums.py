import mujoco

import mujoco
import numpy as np

def print_all_params(xml_path):
    model = mujoco.MjModel.from_xml_path(xml_path)

    # 1. model 객체의 모든 속성(변수 및 함수) 가져오기
    # (단, 언더바 '_' 로 시작하는 내부 시스템 변수는 제외)
    all_attributes = [attr for attr in dir(model) if not attr.startswith('_')]

    # 2. 함수(메서드)는 제외하고, 데이터 배열(Numpy Array 등)만 필터링하기
    physical_parameters = []
    for attr in all_attributes:
        # 해당 속성의 실제 값 가져오기
        value = getattr(model, attr)
        # 호출 가능한 함수(callable)가 아니면 데이터 파라미터로 취급
        if not callable(value):
            physical_parameters.append(attr)

    print(f"✅ 조작 가능한 총 {len(physical_parameters)}개의 물리 파라미터가 발견되었습니다.\n")

    # 3. 알파벳 순으로 정렬하여 보기 좋게 출력
    physical_parameters.sort()

    # 카테고리별로 대략 묶어서 출력해보기 (예: body_, geom_, jnt_, dof_)
    categories = ['body', 'geom', 'jnt', 'dof', 'actuator', 'opt']

    for category in categories:
        print(f"--- [{category.upper()} 관련 파라미터] ---")
        category_params = [p for p in physical_parameters if p.startswith(category)]
        for param in category_params:
            # 데이터의 형태(Shape)도 함께 출력하면 이해하기 쉽습니다.
            val = getattr(model, param)
            shape_info = f"Shape: {val.shape}" if isinstance(val, np.ndarray) else f"Type: {type(val).__name__}"
            print(f"  {param:<20} | {shape_info}")
        print()

def print_all_feats(xml_path):
    model = mujoco.MjModel.from_xml_path(xml_path)

    # 1. Body (로봇의 몸체 파트들) 리스트업
    # model.nbody는 모델에 존재하는 전체 body의 개수입니다.
    body_names = [model.body(i).name for i in range(model.nbody)]
    print(f"✅ Body 이름들 ({model.nbody}개):")
    print(body_names)
    print("-" * 50)

    # 2. Joint (관절) 리스트업
    joint_names = [model.joint(i).name for i in range(model.njnt)]
    print(f"✅ Joint 이름들 ({model.njnt}개):")
    print(joint_names)
    print("-" * 50)

    # 3. Geom (시각적/물리적 충돌 형태) 리스트업
    geom_names = [model.geom(i).name for i in range(model.ngeom)]
    print(f"✅ Geom 이름들 ({model.ngeom}개):")
    print(geom_names)
    print("-" * 50)

    # 4. Actuator (모터/구동기) 리스트업
    # 주의: Actuator의 개수는 model.nu 입니다.
    actuator_names = [model.actuator(i).name for i in range(model.nu)]
    print(f"✅ Actuator 이름들 ({model.nu}개):")
    print(actuator_names)
    print("-" * 50)

    # 5. Sensor (센서) 리스트업
    sensor_names = [model.sensor(i).name for i in range(model.nsensor)]
    print(f"✅ Sensor 이름들 ({model.nsensor}개):")
    print(sensor_names)