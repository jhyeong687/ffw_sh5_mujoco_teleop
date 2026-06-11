# ffw_sh5_mujoco_teleop

`ffw_sh5_mujoco_teleop`은 RILAB prospective students demo video의 “AI Worker FFW-SH5 Teleoperation” 데모에서 보이는 핵심 아이디어를 MuJoCo 기반으로 재현하기 위한 Python 연구 프로토타입입니다.

목표는 ROBOTIS AI Worker FFW-SH5 MuJoCo 모델을 불러오고, 시뮬레이션에서 슬라이더 UI, 키보드 joint control, Cartesian IK teleoperation, 상태 모니터링, trajectory 기록 및 replay까지 가능한 최소 실험 환경을 만드는 것입니다. 이 첫 버전은 ROS 2를 사용하지 않고 pure Python + MuJoCo로만 구성했습니다.

## 주요 기능

- MuJoCo XML 모델 자동 탐색 및 점수화
- 모델 body, joint, actuator, camera, keyframe introspection
- MuJoCo viewer 실행 및 keyframe 기반 초기화
- actuator-level 키보드 teleoperation
- DearPyGui 기반 왼쪽 제어 패널 스타일 slider teleoperation
- gripper/finger/hand actuator 자동 후보 탐지
- end-effector body 후보 탐지 및 실시간 pose 모니터링
- damped least-squares Jacobian IK
- teleoperation episode `.npz` 저장 및 replay
- pose 저장 및 로드: `data/saved_poses.json`

## 시뮬레이션 미리보기

![FFW-SH5 lab scene overview](docs/images/simulation_overview.png)

![Table objects closeup](docs/images/table_objects_closeup.png)

![Robot full scene](docs/images/robot_full_scene.png)

## 설치

macOS/Linux:

```bash
cd /Users/jhyeong687/Documents/projects/ffw_sh5_mujoco_teleop
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows:

```bat
cd path\to\ffw_sh5_mujoco_teleop
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## ROBOTIS 모델 저장소 클론

```bash
cd /Users/jhyeong687/Documents/projects
git clone https://github.com/ROBOTIS-GIT/robotis_mujoco_menagerie.git
cd ffw_sh5_mujoco_teleop
```

## Lab scene 설치

책상, 컵, 큐브, 실린더, 집 모양 오브젝트가 포함된 scene 파일은 이 프로젝트의 `scenes/scene_ffw_sh5_lab.xml`에 들어 있습니다. MuJoCo mesh 상대경로 때문에 이 파일을 ROBOTIS 모델 폴더 안으로 복사해서 실행합니다.

```bash
cp scenes/scene_ffw_sh5_lab.xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

## FFW-SH5 모델 XML 찾기

```bash
python scripts/find_model_files.py --repo ../robotis_mujoco_menagerie
```

이 스크립트는 `ffw`, `sh5`, `ai_worker`, `ai-worker`, `aiworker`, `scene`, `model`, `robot` 같은 키워드를 기준으로 XML 후보를 점수화합니다. 정확한 XML 경로를 하드코딩하지 않습니다.

## 추천 XML 경로

책상과 조작 오브젝트가 포함된 lab scene:

```bash
../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

ROBOTIS 원본 기본 scene:

```bash
../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5.xml
```

## 모델 검사

```bash
python scripts/inspect_model.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

출력 내용:

- body, joint, DoF, actuator, geom, camera, keyframe 개수
- body/joint/actuator/geom/camera/keyframe 이름 목록
- end-effector body 후보
- gripper/finger/hand actuator 후보
- actuated hinge/slide joint 후보

예시로 출력되는 `Try: --ee-body ...` 값을 IK teleop에서 사용하면 됩니다.

## 기본 viewer 실행

```bash
python scripts/run_viewer.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

가능하면 `home`, `init`, `default`, `stand` 이름의 keyframe으로 초기화하고, 없으면 첫 keyframe 또는 기본 reset을 사용합니다.

## 키보드 joint teleop

```bash
python scripts/joint_keyboard_teleop.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

키:

- `[` / `]`: 이전/다음 actuator 선택
- `-` / `=`: 선택 actuator target 감소/증가
- `R`: reset
- `P`: pause/resume
- `S`: 현재 pose 저장
- `Esc`: 종료

## 비디오 스타일 GUI slider teleop

```bash
python scripts/gui_slider_teleop.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml
```

DearPyGui 제어창과 MuJoCo viewer 창을 분리해서 실행합니다. 제어 패널에는 다음 섹션이 있습니다.

- Simulation Controls
- End-Effector Monitor
- Gripper / Hand Controls
- Actuator Sliders
- Joint Position Monitor
- Logging Status

슬라이더는 actuator target을 직접 바꾸고, gripper 버튼은 이름 키워드로 감지된 손/손가락 actuator에 open/close 값을 적용합니다. 저장 pose는 `data/saved_poses.json`, recording episode는 `data/episode_*.npz`에 저장됩니다.

## 키보드 Cartesian IK teleop

```bash
python scripts/keyboard_ik_teleop.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml --ee-body hx5_r_base
```

키:

- `W/S`: x 방향 이동
- `A/D`: y 방향 이동
- `Q/E`: z 방향 이동
- `J/L`: yaw
- `I/K`: pitch
- `U/O`: roll
- `Z/X`: gripper open/close
- `R`: reset
- `P`: pause
- `C`: contact display 토글용 상태값
- `B`: recording 시작
- `N`: recording 저장
- `Esc`: 종료

IK가 불안정하면 `configs/teleop_config.yaml`의 `controllable_joints`에 arm joint 이름만 명시하세요.

## 기록 및 replay

```bash
python scripts/collect_demo.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml --ee-body hx5_r_base
python scripts/replay_demo.py --xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml --episode data/episode_YYYYMMDD_HHMMSS.npz
```

저장되는 주요 키:

- `time`
- `qpos`
- `qvel`
- `ctrl`
- `ee_pos`
- `ee_quat`
- `target_ee_pos`
- `target_ee_quat`
- `contact_count`
- `actions`
- `object_pos`
- `object_quat`

## 문제 해결

`model XML not found`: ROBOTIS 모델 저장소를 clone했는지 확인하고 `find_model_files.py`로 후보를 다시 찾으세요.

`asset path errors`: MuJoCo XML은 mesh와 texture를 상대 경로로 참조합니다. lab scene은 `cp scenes/scene_ffw_sh5_lab.xml ../robotis_mujoco_menagerie/robotis_ffw/scene_ffw_sh5_lab.xml`로 ROBOTIS `robotis_ffw` 폴더 안에 복사한 뒤 실행하세요.

`sliders do not move robot`: 모델 actuator가 position actuator가 아닐 수 있습니다. `inspect_model.py`에서 actuator와 관련 joint를 확인하세요.

`actuator ctrlrange issues`: ctrlrange가 없으면 관련 joint range 또는 `[-1, 1]` fallback을 사용합니다. 필요하면 XML이나 controller 범위를 확인하세요.

`IK unstable`: floating base나 손가락 joint가 IK에 포함되면 불안정할 수 있습니다. `controllable_joints`에 arm joint만 넣으세요.

`wrong end-effector body`: `inspect_model.py`에서 wrist, hand, palm, gripper 후보를 보고 `--ee-body`를 명시하세요.

`too many joints`: GUI slider filter를 사용하거나 config에서 gripper/IK 대상 joint를 제한하세요.

`floating base ignored`: 첫 구현은 actuated hinge/slide joint 중심입니다. free joint는 IK 제어 대상에서 제외합니다.

`gripper detection failed`: `configs/teleop_config.yaml`의 `gripper.actuator_names`에 actuator 이름을 직접 넣으세요.

## 현재 한계

- 원본 RILAB 내부 시스템의 완전한 복제는 아닙니다.
- ROS 2 통합은 아직 없습니다.
- IK는 모델 구조에 따라 `controllable_joints` 수동 지정이 필요할 수 있습니다.
- GUI와 MuJoCo viewer는 기본적으로 두 개 창으로 실행됩니다.
- actuator 타입이 torque/velocity 기반이면 slider 값이 기대한 joint position처럼 동작하지 않을 수 있습니다.

## 향후 작업

- 단일 창 embedded viewer
- collision-aware teleoperation
- dual-arm coordinated teleoperation
- VR controller input
- hand tracking input
- imitation learning from demonstrations
- LeRobot-style dataset export
