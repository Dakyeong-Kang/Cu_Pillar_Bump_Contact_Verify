# Cu pillar bump 전/후 분석 Agent

Cu pillar bump의 contact 전·후 이미지 2장을 받아 **측정 → 자체 검증 → 전후 비교 → 원인 추정 → 리포트 작성**까지
수행하는 AI Agent입니다. 삼성 DS B-track Agent 트랙 과제용입니다.

```
사용자 요청          전/후 이미지 2장
    ↓
LLM이 필요한 행동 판단   어떤 Tool을 어떤 설정으로 부를지, 다시 잴지, 무엇이 원인 후보인지
    ↓
Tool 실행            이 PC에서 OpenCV로 이미지 처리
    ↓
실제 실행 결과        측정값 · 검증 결과 · 비교 통계
    ↓
업무 결과물          원인 해석 리포트 (report.html)
```

LLM은 **판단만** 하고 실제 측정·검증·리포트 생성은 Tool이 합니다. 리포트의 표와 이미지는 LLM이 쓴 글이 아니라
Tool이 낸 측정값으로 만듭니다. LLM이 쓰는 것은 요약, 원인 후보, 추가 검사 제안뿐입니다.

## 실행

Python 3.11 이상과 아래 패키지가 필요합니다.

```powershell
pip install -r requirements.txt        # numpy, opencv-python, scipy
Copy-Item .env.example .env            # 처음 한 번. OPENAI_API_KEY= 뒤에 키를 넣는다
python samples/make_samples.py         # 예제 이미지 만들기 (이미 있으면 생략)
.\run.bat                              # http://127.0.0.1:8780/
```

명령줄로도 돌릴 수 있습니다.

```powershell
python run_cli.py --sample A_same_site
python run_cli.py 전이미지.png 후이미지.png
python run_cli.py 전.png 후.png --request "두 사진은 서로 다른 위치입니다"
python tests/smoke.py                  # LLM 없이 Tool만 검증 (키·비용 없음)
```

결과는 `runs/<시각>/`에 남습니다.

| 파일 | 내용 |
|---|---|
| `report.html` | 리포트. 파일 하나로 열린다 (이미지 포함) |
| `annotated_before.png` · `annotated_after.png` | 이상 위치를 표시한 이미지 |
| `measurements.csv` | bump별 측정값 |
| `result.json` | 입력 판정 · 측정 · 검증 · 비교 · 해석 전체 |
| `trace.json` | LLM이 부른 Tool과 돌려받은 값 (실행 기록) |
| `overlay_<전후>_<시도>.png` | 측정 시도별 분할 결과 |

## Agent가 하는 일

| 단계 | Tool | 하는 일 |
|---|---|---|
| 이미지 입력 확인 | `check_images` | 파일명으로 전/후 구분. 배율·촬영 각도·대비 확인. 비교할 수 없으면 `재촬영 필요` |
| 측정 | `measure_bumps` | bump 분할 후 높이, 폭, 돔 형상, bump간 높이 편차 계산 |
| 자체 검증 | `verify_measurements` | 분할 실패·비정상 값 탐지. 다른 설정으로 재측정 권장. 그래도 남으면 `사람 확인 필요` |
| 전후 매칭 | `compare_bumps` | 같은 위치면 bump끼리 1:1 매칭. 아니면 평균과 분포로 비교 |
| 원인 해석 | `read_guide` | `guides/cause_guide.md`를 읽고 측정값에 맞는 원인 후보를 추정으로 제시 |
| 리포트 작성 | `write_report` | 비교표, 이상 위치 표시 이미지, 요약, 추가 검사 제안 |
| 재촬영 요청 | `request_reshoot` | 입력 판정이 나쁠 때 요청서 작성 |

### LLM이 건너뛰어도 지켜지는 것

순서는 LLM이 정하지만, 다음은 Tool이 강제합니다.

- 입력 판정이 `재촬영 필요`·`확인 불가`면 측정 Tool이 실행을 거절한다.
- 검증을 건너뛰어도 비교 단계에서 검증이 한 번 돈다. 풀리지 않은 의심은 자동으로 `사람 확인 필요`가 되고 통계에서 빠진다.
- 재측정은 이미지당 2회까지다 (`config.MAX_REMEASURE`).
- 리포트의 원인 칸에는 항상 "추정"이 붙고, "확정이 아니다"라는 안내가 실린다.

## 입력 이미지

**전제**: bump 한 줄을 옆에서 본 측면(profile) 이미지. 위쪽이 배경, 아래쪽이 기판이고 bump와 배경의 밝기가 구분되어야 합니다.
top view나 여러 줄이 겹쳐 보이는 기울인 사진은 지원하지 않습니다.

파일명으로 전/후와 촬영 조건을 읽습니다.

```
lot12_siteA_before_x400_t90.png
lot12_siteA_after_x400_t90.png
```

| 항목 | 표기 | 비고 |
|---|---|---|
| 전/후 | `before` `pre` `bf` `전` / `after` `post` `af` `후` | 필수 |
| 배율 | `x400` `400x` `x1p5k` `mag400` | 배율 또는 스케일 중 하나 필수 |
| 스케일 | `0p2umpx` `200nmpx` | um/px. 소수점은 `p` |
| 각도 | `t90` `tilt60` `60deg` | 필수. 0°=위에서 본 것, 90°=완전 측면 |
| 위치 | `siteA` `pos3` `die12` `loc2` | 선택. 전/후가 다르면 분포 비교로 간다 |

파일명에 넣을 수 없으면 이미지와 같은 이름의 `.json`(사이드카)을 옆에 둡니다. 사이드카가 파일명보다 우선합니다.

```json
{"role": "before", "magnification": 400, "tilt_deg": 90, "um_per_px": 0.198, "site": "siteA",
 "crop": [0, 0, 1600, 820]}
```

`crop`은 SEM 정보 띠(data bar)처럼 분석에서 뺄 부분이 있을 때 `[x0, y0, x1, y1]`로 적습니다.

### 비교 가능 판정 (`config.COMPARE_RULES`)

| 조건 | 판정 |
|---|---|
| 배율 비 ≤ 1.05, 각도 차 ≤ 2° | 비교 가능 |
| 배율 비 ≤ 2.0 또는 각도 차 ≤ 10° | 보정 후 비교 가능 (um 환산, 1/sin 보정. 경고 표시) |
| 그보다 크게 다름, 각도 < 45°, 대비 부족 | 재촬영 필요 |
| 배율·각도를 알 수 없음, 전/후 구분 불가 | 확인 불가 (정보 보완 요청) |

## 측정 방법

1. 이진화로 전경(bump·기판)을 얻는다. 맨 위 띠의 밝기로 bump가 밝은지 어두운지 자동 판단.
2. 열마다 위에서 처음 만나는 전경 픽셀을 이은 **스카이라인**을 구한다.
3. bump 사이 구간의 스카이라인이 기판 표면이다. 직선으로 맞춘 것이 **기준선**.
4. 기준선에서 스카이라인까지가 그 열의 높이. 솟은 구간 하나가 bump 하나.

| 지표 | 뜻 |
|---|---|
| `height` | 기준선에서 꼭대기까지 |
| `body_width` | 높이 15~50% 구간의 폭 중앙값 (Cu pillar 몸통) |
| `cap_width` | 높이 50% 위쪽의 최대 폭 (solder cap) |
| `dome_height` | 꼭대기에서, 윤곽 폭이 몸통 폭의 90%가 되는 높이까지. 눌려 평평하면 0에 가깝다 |
| `flat_top_ratio` | 꼭대기에서 높이 4% 안에 드는 구간 폭 / 몸통 폭. 평평할수록 크다 |
| `apex_offset` | 꼭대기 중심이 몸통 중심에서 벗어난 정도 / 몸통 폭 |
| `area` | 측면 실루엣 넓이. 높이가 줄었는데 넓이가 그대로면 "눌려 퍼짐", 같이 줄면 "소재 손실" 쪽 |
| bump간 높이 편차 | 높이의 최대−최소, 표준편차 |

합성 예제에서 높이 오차는 정답 대비 +0.2~0.4µm(1px 남짓)로 전/후에 같은 방향으로 붙습니다.

### 자체 검증

| 의심 | 처리 |
|---|---|
| 폭이 다른 bump의 1.6배 이상 (병합) · 0.6배 이하 · 윤곽이 거침 | 설정을 바꿔 재측정. 남으면 사람 확인 필요 |
| bump 간격 불규칙 · 기준선 불안정 · bump를 못 찾음 | 재측정 (`flatten` 등). 남으면 사람 확인 필요 |
| 전/후 측정값이 contact로 설명되지 않을 만큼 다름 | 분할 실패로 보고 재측정 |
| 높이 이상치 | 다른 설정으로 다시 재서 같은 값(±2%)이면 **재현됨 = 실제 형상**. 달라지면 측정 불안정 → 사람 확인 필요 |

## 원인 해석

`guides/cause_guide.md`에 측정 패턴별 원인 후보와 추가 검사 항목이 적혀 있습니다. Agent는 이것을 읽고 측정값에 맞는
후보를 고릅니다. **이 파일은 담당자가 자기 공정 경험에 맞게 고쳐 쓰는 것이 전제입니다.** 지금 내용은 일반적인 예시입니다.

이상 판정 기준(`config.ANOMALY_RULES`)도 예시값입니다. 실제 spec으로 바꿔 쓰세요.

## 예제 세트

`samples/make_samples.py`가 만드는 **합성 이미지**입니다 (실제 장비 이미지가 아님).

| 세트 | 상황 | Agent의 경로 |
|---|---|---|
| `A_same_site` | 같은 위치. 전체 소폭 눌림, #5 크게 눌림, #3 cap 쏠림 | 1:1 매칭 → #3·#5 이상 위치 |
| `B_diff_site` | 서로 다른 위치 | 평균·분포 비교 |
| `C_mismatch` | 배율 x400/x1000, 각도 90°/60° | 측정 없이 재촬영 요청 |
| `D_hard_image` | 후 이미지에 밝기 기울기 + bridge | 재측정(`flatten`) → 병합 bump는 사람 확인 필요 |

## 데이터가 나가는 범위

- **이미지 픽셀은 PC 밖으로 나가지 않습니다.** 분할·측정은 전부 로컬 OpenCV입니다.
- OpenAI API로 가는 것: 파일명, 측정 수치, 검증·비교 결과, `guides/` 문서 내용. 서버에 대화를 남기지 않도록 `store: false`로 호출합니다.
- 실제 공정 이미지로 쓰기 전에, 파일명(lot·site)과 측정 수치를 외부 API로 보내도 되는지 사내 보안 규정을 확인하세요.
- `.env`의 키 값은 화면·로그·오류 메시지에 쓰지 않습니다.

## 한계

- 측면 2D 윤곽만 봅니다. 화면 깊이 방향의 변형, top view의 probe mark는 보지 못합니다.
- 각도가 90°가 아니면 세로 길이를 1/sin(각도)로 보정할 뿐입니다. 돔 형상 지표는 오차가 늘어납니다.
- 배율만 있고 um/px가 없으면 `config.HFW_UM_AT_1X`(배율 1배에서 가로 127mm 가정)로 환산합니다. 장비 값과 다르면
  절대값(µm)은 틀어지고 전/후 상대 비교만 유지됩니다. 장비 값으로 바꾸거나 파일명·사이드카에 um/px를 적으세요.
- 실제 SEM 이미지(edge 밝아짐, charging, 거친 표면)에서는 이진화 설정을 조정해야 할 수 있습니다. 실제 이미지로 검증하지 않았습니다.
- 원인 해석은 추정입니다. 확정은 리포트의 추가 검사로 합니다.

## 폴더

```
app.py                  로컬 웹 서버 · /api/*
run_cli.py              명령줄 실행
run.bat                 웹 앱 실행

agent/config.py         모델 · 포트 · 판정 기준값
agent/llm.py            OpenAI Responses API 호출 (표준 라이브러리 urllib)
agent/runner.py         Agent 루프 · 시스템 프롬프트. 결정은 LLM, 실행은 이 파일
agent/tools.py          LLM이 부르는 Tool 7개 · 자체 검증 · 안전장치
agent/imaging.py        메타데이터 · 분할 · 측정 · 표시 이미지 (OpenCV)
agent/matching.py       전후 매칭 · 변화량 · 분포 비교 · 이상 판정
agent/report.py         리포트 HTML · CSV · JSON

guides/cause_guide.md   원인 해석 가이드 (담당자가 고쳐 쓴다)
samples/                합성 예제와 생성 스크립트
tests/smoke.py          LLM 없이 Tool 경로 검증
static/                 화면 (index.html · app.js · style.css)
runs/                   실행 결과 (실행 중 생김)
```

## 모델

`gpt-5.6-luna`, `reasoning.effort = low`. `agent/config.py`에서 바꿉니다.
예제 한 세트에 LLM 호출 8~11회, 4~6만 토큰, 20~40초 정도 듭니다.
