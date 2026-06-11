# 설치 및 실행 순서

이 프로젝트는 ROS 2 없이 Python과 MuJoCo만으로 ROBOTIS AI Worker FFW-SH5 모델을 불러오고, 슬라이더 및 키보드 기반 teleoperation을 실험하기 위한 연구용 프로토타입입니다.

## 1. 프로젝트 폴더로 이동

```bash
cd /Users/jhyeong687/Documents/projects/ffw_sh5_mujoco_teleop
```

## 2. Python 가상환경 생성

macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## 3. ROBOTIS MuJoCo 모델 저장소 클론

```bash
cd /Users/jhyeong687/Documents/projects
git clone https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie.git
cd ffw_sh5_mujoco_teleop
```

## 4. Lab scene 설치

책상과 조작 오브젝트가 들어간 scene을 ROBOTIS 모델 폴더 안으로 복사합니다.

```bash
cp scenes/scene_ffw_sh5_lab.xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

## 5. FFW-SH5 XML 후보 찾기

```bash
python scripts/find_model_files.py --repo ../robotis_mujoco_menagerie
```

가장 점수가 높은 `scene.xml` 또는 관련 XML을 골라 다음 단계에서 사용합니다.

## 6. 모델 검사

```bash
python scripts/inspect_model.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

출력된 end-effector body 후보와 gripper actuator 후보를 확인하세요. IK가 불안정하면 `configs/teleop_config.yaml`의 `controllable_joints`에 사용할 관절 이름만 넣으면 됩니다.

## 7. 실행

```bash
python scripts/run_viewer.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
python scripts/gui_slider_teleop.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
python scripts/keyboard_ik_teleop.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml --ee-body hx5_r_base
```
