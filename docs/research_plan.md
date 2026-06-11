# Simulation-based Teleoperation System for Robot Manipulation using ROBOTIS AI Worker FFW-SH5

## 1. Motivation

이 프로젝트는 사람이 시뮬레이션 안에서 로봇을 직접 조작하면서 manipulation behavior를 생성하는 teleoperation 시스템의 핵심 아이디어를 재현하는 것을 목표로 한다. MuJoCo 기반 환경에서 ROBOTIS AI Worker FFW-SH5 모델을 불러오고, GUI slider와 keyboard command를 통해 joint-level 및 Cartesian-level 제어를 수행한다.

## 2. Connection to Robot Research

이 시스템은 teleoperation, robot manipulation, human-in-the-loop control, robot data collection, imitation learning, physical-world interaction 연구와 연결된다. 사람이 만든 조작 trajectory는 정책 학습, task 성공률 분석, gripper 동작 분석, sim-to-real 연구의 초기 데이터로 활용할 수 있다.

## 3. System Overview

```text
Human input
-> GUI slider / keyboard command
-> joint or Cartesian command
-> IK/controller
-> MuJoCo simulation
-> state monitoring
-> trajectory logging
```

## 4. Technical Components

- MuJoCo model loading
- model introspection
- video-style slider UI
- gripper/finger control
- Jacobian-based IK
- state monitoring
- trajectory logging
- replay

## 5. Evaluation Tasks

- reaching
- pushing
- grasping
- pick-and-place
- demonstration recording

## 6. Metrics

- task success rate
- end-effector position error
- task completion time
- trajectory smoothness
- contact count
- grasp success
- number of successful demonstrations

## 7. Future Extensions

- collision-aware command filtering
- dual-arm teleoperation
- VR controller
- hand tracking
- imitation learning
- dataset export

