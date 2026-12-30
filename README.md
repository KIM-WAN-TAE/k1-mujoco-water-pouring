**한국어** · [English](README.en.md)　 /　[전체 프로젝트](https://github.com/KIM-WAN-TAE?tab=repositories)　 /　[CI](https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring/actions/workflows/checks.yml)

# K1 · MuJoCo 양손 물 따르기

## 언제 사용하나요?

K1이 양손으로 병을 열고 물을 따른 뒤 뚜껑을 다시 잠그는 동작을 MuJoCo에서 학습합니다. 컵에 물이 잘 들어갔더라도 뚜껑을 비스듬히 끼웠다면 어느 단계에서 실패했는지 따로 확인합니다.

> **예시** · 좌우가 뒤바뀐 두 배치에서 각각 80 mL와 70 mL를 받았다면 둘 다 학습 세트에서 제외합니다. 두 시범이 모두 75–85 mL에 들어와야 한 쌍으로 남습니다.

## 핵심 기능과 동작 원리

| 기능별 코드 | 처리 방식과 결과 |
| --- | --- |
| [시범 선별](validation/dataset.py#L13-L74) | 좌우 한 쌍씩 48개 배치를 확보합니다. 96개는 선별한 시범 수이며 학습 정책의 성공 횟수가 아닙니다. |
| [학습 비교](policy/pipeline.py#L64-L221) | 시범 동작을 따라 하도록 초기 정책을 만든 뒤 같은 가중치에서 PPO와 시범을 추가로 활용하는 DAPG를 시작합니다. |
| [재체결 평가](policy/common/rewards.py#L8-L34) | 병과 뚜껑의 중심 오차, 축 기울기와 접촉을 함께 평가합니다. 헛도는 경우에는 점수를 깎습니다. |

**주요 기여** · 좌우 데이터 균형을 맞추고 뚜껑 체결 보상을 설계했습니다. 아래 메타데이터 검사만으로 시범 선별 기준을 재현할 수 있습니다.

[아키텍처](#시스템-아키텍처) · [빠른 실행](#빠른-실행) · [시뮬레이션](#시뮬레이션) · [실행하기](#실행하기) · [학습과 검증](#학습과-검증) · [프로젝트 구조](#프로젝트-구조)

<a name="system-architecture"></a>

## 시스템 아키텍처

**한국어** · [English](README.en.md#system-architecture)

좌우 시범이 모두 75–85 mL를 충족한 48쌍으로 행동 복제 모델을 학습하고, **같은 가중치에서 PPO와 DAPG를 시작**합니다. 시범 96개는 학습 자료입니다. 공개된 독립 평가 기록은 1건이므로 두 정책의 성공률을 비교하기에는 부족합니다.

[![K1 · MuJoCo · 같은 초기 정책에서 PPO와 DAPG 비교](docs/architecture/system.ko.svg)](docs/architecture/system.ko.svg)

<details>
<summary>단계별 동작 설명</summary>

1. **좌우 시범 선별** · 한 배치를 좌우로 바꿔 두 번 시연합니다. 양쪽 기록이 모두 있고 각각 컵에 75–85 mL가 들어와야 한 쌍으로 채택합니다. 48쌍이므로 시범은 96개입니다.
2. **공통 출발점 만들기** · 시범에서 관측과 조작을 짝지어 행동 복제 모델을 학습합니다. 이 가중치를 PPO와 DAPG 양쪽에 똑같이 복사합니다.
3. **정책 개선** · PPO는 보상을 이용하되 한 번에 정책이 크게 바뀌지 않도록 합니다. DAPG는 시범을 따라 하는 항도 유지합니다. 뚜껑을 닫을 때는 축 정렬과 접촉까지 평가합니다.
4. **평가 분리** · 개발용 배치에서 체크포인트를 고르고 따로 남겨 둔 배치에서 재생합니다. 공개된 독립 평가 기록은 예정된 240건 중 1건이므로 전체 성공률을 추정할 수 없습니다.

</details>

<details>
<summary>세부 처리 흐름 보기 · Mermaid</summary>

```mermaid
flowchart TB
    A(["Left-hand demonstration · 100 Hz control · 25 Hz observations"])
    B(["Mirrored right-hand demonstration · 100 Hz control · 25 Hz observations"])
    C{"validation.dataset · Matching IDs and both pours within 75–85 mL?"}
    D[("48 mirrored pairs · 96 teacher episodes")]
    E(["Exclude layout · Missing partner or out of range"])
    F["Behavior cloning · Learn from demonstrations · 288 inputs"]
    G["PPO · Limit the size of each policy update"]
    H["DAPG · Use demonstrations during updates"]
    I{"Checkpoint selection · Compare both policies on development cases"}
    J(["Held-out evaluation · Published record covers 1 of 240 cases"])
    classDef source fill:#f3f7fb,stroke:#96b9de,color:#18324e,stroke-width:2px
    class A,B,D source
    classDef operation fill:#e0eaf5,stroke:#709fd2,color:#18324e,stroke-width:2px
    class F,G,H operation
    classDef decision fill:#bdd3ea,stroke:#3c7bbe,color:#162d46,stroke-width:2px
    class C,E,I decision
    classDef result fill:#22466d,stroke:#22466d,color:#ffffff,stroke-width:2px
    class J result
    A -->|"left ID"| C
    B -->|"right ID"| C
    C -->|"accept pair"| D
    C -->|"reject"| E
    D -->|"training split"| F
    F -->|"initialize"| G
    F -->|"initialize"| H
    G -->|"rollouts"| I
    H -->|"rollouts"| I
    I -->|"selected policy"| J
```

</details>

<details>
<summary>관련 소스와 인터페이스</summary>

| 구성 요소 | 입력 | 처리와 출력 |
| --- | --- | --- |
| [데이터 검사](validation/dataset.py) | 시범 목록과 메타데이터 | 중복 ID, 좌우 쌍, 물의 양을 확인합니다. |
| [학습 절차](policy/pipeline.py) | 시범과 실험 설정 | 같은 초기 정책에서 두 방법을 비교합니다. |
| [평가 기록](docs/validation_evidence/evaluation.json) | 독립 실행 결과 | 공개된 1건과 시범 96개의 용도를 구분합니다. |

[`dataset.py`](validation/dataset.py) · [`pipeline.py`](policy/pipeline.py) · [`evaluation.json`](docs/validation_evidence/evaluation.json) · [`rewards.py`](policy/common/rewards.py)

</details>

## 빠른 실행

<details>
<summary>이 브랜치 내려받기</summary>

```bash
git clone --branch main --single-branch https://github.com/KIM-WAN-TAE/k1-mujoco-water-pouring.git
cd k1-mujoco-water-pouring
```

</details>

**Python 3.12** · 저장소 루트에서 실행합니다.

```bash
python3 -m validation.dataset --metadata-only
```

96개 시범과 좌우 48쌍이 일치하면 `status`가 `PASS`입니다. 원본 파일과 해시는 이 모드에서 검사하지 않습니다.

### 실제 구동 조건과 순서

아래 설치 지침에 따라 `./setup.sh --full`을 실행하고 `./run.sh view --headless --output outputs/scene.png`로 장면을 확인합니다. 원본 에피소드를 갖춘 다음 재생과 학습을 진행합니다.

## 시범 재생 화면

![K1 로봇이 MuJoCo 환경에서 물병을 기울여 컵에 물을 따르는 장면](docs/media/simulation_overview.png)

<div align="center">
<sub>실제 MuJoCo 시범 명령을 재생해 렌더링한 장면입니다.</sub>
</div>

## 시뮬레이션

물병과 뚜껑을 양손으로 조작하고, 컵에 물을 따른 뒤 병을 다시 닫는 작업을 다룹니다. 시각·관절·촉각 관측을 사용하는 기본 제어와 residual MLP를 연결하고, 같은 조건에서 PPO와 DAPG를 학습·비교합니다.

[![MuJoCo 물 따르기 시범 영상 — 클릭하면 MP4 열기](docs/media/water_pouring_demo.gif)](docs/media/water_pouring_demo.mp4)

**[▶ MP4 영상 보기](docs/media/water_pouring_demo.mp4)** · 실제 시간 배속 · 무음<br>
위 미리보기는 `left_0004` teacher 시범의 재생입니다. 학습된 정책의 독립 평가 성공률을 나타내지 않습니다. 렌더링 출처와 재생 결과는 [시각자료 기록](docs/media/provenance.json)에 보존합니다.

| 시뮬레이션 | 시범 데이터 | 학습 파이프라인 |
| :--- | :--- | :--- |
| K1 로봇 · 양손 조작 | 좌 48 + 우 48 에피소드 | BC → PPO / DAPG |
| 물병 · 뚜껑 · 종이컵 | 좌우 대칭 배치 48쌍 | 288차원 입력 MLP |
| 목표 80 mL | 채택 범위 75–85 mL | 개발 집합 선택 → 독립 평가 |

## 공개 데이터로 검증하기

Python 3.12 표준 라이브러리로 [시범 목록](data/water_pouring_96/index.csv), [메타데이터](data/water_pouring_96/manifest.json), 학습 분할을 대조합니다. GPU나 MuJoCo 설치가 필요 없습니다.

```bash
# 아래 보상 함수와 GAE 테스트에는 NumPy가 필요합니다
python3 -m pip install numpy
python3 -m unittest discover -s tests -v
```

| 채택한 시범 | 제어 명령 | 관측 프레임 | 컵에 담긴 양 |
| ---: | ---: | ---: | ---: |
| 48쌍 · 96개 | 278,028 | 69,548 | 평균 81.59 mL · 범위 75.34–84.83 mL |

좌우 중 한쪽만 성공한 배치를 그대로 넣으면 정책이 학습하는 장면 분포가 달라집니다. [수집 기록](data/water_pouring_96/provenance/source_progress.json)에서 161회 시도 중 양손 조건을 모두 충족한 48쌍을 골랐습니다. 검사기는 중복 ID, 한쪽이 빠진 쌍, 부피 기준 이탈과 파일 간 불일치를 검출합니다. 원본 배열의 무결성은 전체 실행본에서 별도로 확인합니다.

**학습 코드 읽기** · [보상과 GAE](policy/common/rewards.py) → [PPO](policy/ppo/train.py) / [DAPG 자연경사](policy/dapg/natural_gradient.py) → [업데이트 검사 결과](docs/validation_evidence/updates.json)

업데이트 검사는 실제 시범과 합성 rollout을 사용합니다. [공개 평가 기록](docs/validation_evidence/evaluation.json)은 독립 평가 240건 중 1건의 실행 확인에 한정되므로 전체 성공률은 제시하지 않습니다.

## 실행하기

> **GitHub 소스본과 전체 실행본은 포함 파일이 다릅니다.**<br>
> 이 저장소에는 코드·장면 자산·보정값·체크포인트·데이터 메타데이터가 들어 있습니다. 실행 패키지, 원본 시범과 실행 결과는 별도이며, 다운로드 배포는 아직 설정되지 않았습니다. 아래 명령은 해당 파일을 복원한 **전체 인수인계 폴더**에서 실행합니다.

실행 환경: **Ubuntu 24.04 · Linux x86_64 · Python 3.12 · NVIDIA 그래픽 드라이버**. 창을 열려면 데스크톱 디스플레이가 필요합니다.

```bash
# 프로젝트 루트에서 실행
./setup.sh --full
./open_mujoco.sh --play
```

**SPACE** 재생·일시정지 · **마우스** 시점 조절 · **ESC** 창 닫기

```bash
# 오른손 시범 재생
./open_mujoco.sh --episode right_2000 --play

# 화면 없는 서버에서 장면 저장
./run.sh view --headless --output outputs/scene.png
```

<details>
<summary><strong>전체 실행본에 필요한 별도 파일</strong></summary>

전체 인수인계본에서 다음 폴더를 같은 상대경로로 복원합니다. GitHub 체크아웃만으로 전체 시범 재생·데이터 검증·학습을 실행할 수는 없습니다.

| 경로 | 내용 |
| :--- | :--- |
| `environment/site-packages/` | 포함된 Python 실행 패키지 |
| `environment/lib/` | 필요한 네이티브 라이브러리 |
| `data/water_pouring_96/episodes/` | 96개 원본 시범과 에피소드별 기록 |
| `artifacts/audit/fix/half_cup/data/` | 학습에서 읽는 원본 시범 복사본 |

`outputs/`도 Git에서 제외합니다. 기존 `outputs/current/`·`outputs/baseline/` 스냅샷을 사용하는 명령에는 전체 인수인계본의 해당 결과가 필요합니다. 새 결과는 `outputs/` 아래에 생성합니다.

</details>

## 학습과 검증

```bash
# 원본 96개 SHA-256 검사와 양손 대표 시범 재생
./run.sh check --hash
./run.sh replay left_0004 right_2000

# 새 teacher 시도 수집 및 재생 검증: 첫 좌우 대칭 배치
./run.sh collect --workers 1 --limit 2

# BC 초기화 → PPO / DAPG 학습 → 개발 집합 선택 → 독립 평가
./run.sh train --workers 4

# 포함된 PPO 체크포인트의 부분 실행 확인
./run.sh evaluate --algorithm ppo \
  --checkpoint artifacts/audit/fix/half_angle/ppo_00.pt \
  --workers 1 --limit 2

# 실제 시범 label을 이용한 PPO / DAPG 수치 업데이트 검사
./run.sh python -m validation.updates --warm
```

`--limit`을 지정한 평가는 실행 확인용 부분집합입니다. 전체 정책 성능은 독립 평가 전체 결과로 판단합니다. 수집은 기존 채택 배치 설정의 재현이며, 시범은 사람이 원격 조작한 데이터가 아닌 **MuJoCo teacher 시범**입니다.

## 프로젝트 구조

| 경로 | 역할 |
| :--- | :--- |
| [`simulation/`](simulation/) | MuJoCo 장면·로봇·물체 자산, 환경·IK, 뷰어 |
| [`policy/common/`](policy/common/) | 288차원 MLP, reward, GAE |
| [`policy/ppo/`](policy/ppo/) | PPO 업데이트 |
| [`policy/dapg/`](policy/dapg/) | DAPG, Fisher/CG, KL 제한 |
| [`policy/pipeline.py`](policy/pipeline.py) | BC·rollout·학습·모델 선택·평가 순서 |
| [`data/generation/`](data/generation/) | teacher 수집, replay 채택, label·각도 보정 생성 |
| [`data/`](data/) | 데이터 명세·목록·좌우 변환·로더 |
| [`runtime/k1/`](runtime/k1/) | 관측·접촉·물 모델과 내부 제어 모듈 |
| [`validation/`](validation/) | 데이터·리플레이·평가·업데이트·실행본 검사 |

## 문서와 재현 기록

- [전체 인수인계·실행 안내](docs/HANDOFF.md)
- [데이터 명세와 로더](data/)
- [기술 보고서와 설명 자료](docs/technical_report/)
- [배치·도달 범위 시각화](docs/position_report/)
- [인수인계 검증 기록](docs/handoff_validation.json)
- [로봇·장면·물체 자산 출처](docs/asset_sources.json)

`MANIFEST.sha256`은 별도 실행 패키지와 원본 데이터를 포함한 **전체 인수인계본**의 무결성 목록입니다. 전체 파일을 복원한 뒤 `sha256sum -c MANIFEST.sha256`으로 확인합니다. 각 자산의 라이선스와 출처는 해당 폴더의 문서를 따릅니다.
