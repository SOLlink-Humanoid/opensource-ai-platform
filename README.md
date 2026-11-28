# Open Source AI Platform

로봇 헤드 카메라를 **한 번만** 폴링하고, YOLO11 / OpenVLA / LeRobot / Task Planner가 같은 프레임 캐시를 읽는 4탭 모니터링 UI입니다.

`g2-controller/task_planner/web`의 `camera_service`, YOLO, OpenVLA, ROS 런타임을 재사용합니다.

## 코드 레이아웃

| 경로 | 역할 |
|------|------|
| `backend/app.py`, `__main__.py` | FastAPI 진입·라우팅 |
| `backend/platform/` | `config.yaml`, 설정·스키마, GPU lock, venv/pydeps |
| `backend/openvla/` | OpenVLA 로드·추론·라이브 워커·지시 히스토리 |
| `backend/planner/` | Task Planner REST |
| `backend/lerobot/` | LeRobot 탭: policy 실행 (bwr-lerobot), action chunk bridge |
| `backend/yolo/` | YOLO 메타·targets JSON |
| `web/config.py` | 카메라/YOLO/OpenVLA 공통 env 설정 |
| `web/camera/` | 공유 헤드 카메라 허브 |
| `web/openvla/` | OpenVLA 엔진·이미지·action 파서 |
| `web/yolo/` | YOLO detection 워커 |
| `web/planner/` | phases/poses 스토어 |
| `web/runtime/` | GDK·ROS 관절 런타임 |
| `shared/joint_names.py` | 관절 이름·그룹 (backend/web 공용) |

실행은 프로젝트 루트에서 `./start.sh` 또는 `python -m backend` (`PYTHONPATH`에 루트 포함).

**어디서나 터미널 명령** (`g2_bridge`의 `bridge-start` / `bridge-stop` 과 동일):

```bash
cd opensource-ai-platform && ./install.sh && source ~/.bashrc
```

이후: `platform-start` · `platform-start-bg` · `platform-stop` · `platform-logs` · `platform-status`

## Configuration (`config.yaml`)

Mac 테스트 vs 로봇 현장은 **`opensource-ai-platform/config.yaml`** 의 `mode` 로 고릅니다.

| `mode` | 설명 |
|--------|------|
| `mac_dev` | Mac 웹캠 + 로컬 YOLO/OpenVLA + mock 관절 추종 |
| `robot` | GDK 카메라 + ROS2 (Agibot G2) |
| `mock` | 합성 데이터만 (UI 개발) |

템플릿: `config.example.yaml` · 다른 경로는 `OAP_CONFIG=/path/to.yaml` 또는 `python -m backend --config …`

환경 변수는 **config보다 우선**합니다 (스크립트/쉘에서 덮어쓰기 가능).

### GPU

| mode | OpenVLA / YOLO |
|------|----------------|
| `mac_dev` | Apple **MPS** (내장 GPU), venv의 PyTorch |
| `robot` | **CUDA** + `task_planner` pydeps (`start_web.sh`와 동일) |

`config.yaml` → `openvla.device` / `yolo.device`, 로봇 전용은 `robot.openvla_device` 로 덮어쓸 수 있습니다.

## 실행

### Mac 테스트 벤치 (로봇 없음, 권장)

Mac 내장/외장 웹캠 + 워크스페이스 로컬 모델 + **OpenVLA 목표를 따라가는 mock 관절**:

- YOLO: `AI models/box (479장)/best.pt`
- OpenVLA: `models/OpenVLA/vN/model` (추론은 항상 가장 높은 `vN` 자동 선택, 현재 v2). 학습 서버에서 가중치만 받은 `vN`은 시작 시 `*_prismatic.py` 복사·`auto_map` 패치가 자동 적용됩니다. 수동: `python3 scripts/patch_openvla_offline.py`.
- LeRobot ACT: 아직 없음 (UI에 placeholder)

`config.yaml` 에 `mode: mac_dev` 인 상태에서:

```bash
cd opensource-ai-platform
./start_dev.sh    # 또는 ./start.sh (config.yaml 읽음)
```

브라우저 `http://127.0.0.1:8095` → **Test Bench** 탭에서 연결 프로필과 mock 관절을 확인할 수 있습니다.

Python 3.10+와 `torch`, `transformers`, `ultralytics`, `opencv-python` 등이 필요합니다 (로컬 Mac venv 권장).

### 로봇 현장

```bash
./start.sh
```

### 전부 합성 mock (모델/카메라 없이 UI만)

```bash
./start.sh --mock
```

브라우저: `http://localhost:8095` (기본 포트, `OAP_PORT`로 변경 가능)

## LeRobot 정책 실행 (속도)

UI **LeRobot** 탭은 `models/LeRobot/*` 체크포인트를 나열하고, 공통 배포 설정  
`lerobot_runtime/agibot_g2_act.json` 과 병합해  
`lerobot_runtime` 의 `general_policy_action_generator_agibot_g2.py` 를 실행합니다.  
robot config: `lerobot_runtime/deployment/configs/robot/agibot_g2_opensource_ai.json`  
(GDK 추종 **1/3**, policy `publish_hz` / `inference_hz` 추가 적용).

덮어쓰기: `config.yaml` → `lerobot.runtime_root`, `lerobot.models_dir`,  
`OAP_LEROBOT_ROBOT_CONFIG`.

## LeRobot 연동

LeRobot 프로세스가 주기적으로 JSON을 갱신하면 UI에 action chunk와 타임스탬프가 표시됩니다.

```bash
export LEROBOT_STATE_FILE=/tmp/lerobot_live.json
```

파일 형식:

```json
{
  "timestamp": 1730000000.123,
  "action_chunk": [[0.1, 0.2], [0.11, 0.21]]
}
```

`--mock` 모드에서는 파일 없이도 합성 chunk가 갱신됩니다.

## OpenVLA 라이브 추론

백그라운드 워커가 공유 헤드 카메라 프레임으로 주기 추론합니다.

- `OAP_OPENVLA_INSTRUCTION` — 자연어 명령 (기본: `pick up the box`)
- `OAP_OPENVLA_INTERVAL_SEC` — 최소 추론 간격 (기본 `1.0`)

## 환경 변수 (요약)

| 변수 | 설명 |
|------|------|
| `OAP_PORT` | HTTP 포트 (기본 8095) |
| `OAP_HOST` | 바인드 주소 |
| `TASK_PLANNER_MOCK` / `--mock` | 로봇 없이 UI |
| `YOLO_*`, `OPENVLA_*` | task_planner와 동일 |
| `LEROBOT_STATE_FILE` | LeRobot JSON 상태 파일 |

자세한 OpenVLA/YOLO/ROS 설정은 `g2-controller/task_planner/start_web.sh` 주석을 참고하세요.
