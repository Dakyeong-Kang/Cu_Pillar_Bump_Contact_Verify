# -*- coding: utf-8 -*-
"""앱 전역 설정과 경로, 판정 기준값.

.env에서 OPENAI_API_KEY를 읽는다. 키 값은 화면·로그·오류 메시지 어디에도 쓰지 않는다.

아래 판정 기준값(COMPARE_RULES, ANOMALY_RULES)은 예시다. 실제 공정 spec에 맞게 고쳐 쓴다.
"""

import os

# ── 경로 ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SAMPLES_DIR = os.path.join(ROOT, "samples")          # 합성 예제 이미지 (samples/make_samples.py)
GUIDES_DIR = os.path.join(ROOT, "guides")            # 원인 해석 가이드. Agent가 read_guide로 읽는다
RUNS_DIR = os.path.join(ROOT, "runs")                # 실행마다 runs/<시각>/ 에 결과를 남긴다
STATIC_DIR = os.path.join(ROOT, "static")

# ── OpenAI ────────────────────────────────────────────────────────────
GEN_MODEL = "gpt-5.6-luna"
REASONING_EFFORT = "low"                 # 원인 해석에 추론을 조금 쓴다. "none"이면 더 빠르다
TEMPERATURE = 0.0                        # REASONING_EFFORT가 "none"일 때만 보낸다
MAX_TOOL_STEPS = 18                      # 한 요청에서 LLM을 부르는 최대 횟수

# ── 서버 ──────────────────────────────────────────────────────────────
HOST = "127.0.0.1"
PORT = 8780

# ── 스케일 ────────────────────────────────────────────────────────────
# 파일명·사이드카에 um/px가 없고 배율만 있을 때 쓰는 환산 기준.
# "배율 1배에서 이미지 가로 전체가 몇 um인가" — 장비마다 다르다. 127mm는 흔한 SEM 기준 폭이다.
# 값이 틀려도 전/후 상대 비교는 유지되지만 절대값(um)은 틀어진다. 장비 값으로 바꿔 쓴다.
HFW_UM_AT_1X = 127000.0

# ── 입력 비교 가능 판정 ───────────────────────────────────────────────
COMPARE_RULES = {
    "mag_ratio_ok": 1.05,        # 배율 비가 이 이하면 그대로 비교
    "mag_ratio_max": 2.0,        # 이 이하면 스케일 환산 후 비교(경고), 넘으면 재촬영
    "tilt_diff_ok": 2.0,         # 각도 차(°)가 이 이하면 그대로 비교
    "tilt_diff_max": 10.0,       # 이 이하면 sin 보정 후 비교(경고), 넘으면 재촬영
    "tilt_min": 45.0,            # 이보다 누운 각도(top view 쪽)면 높이를 잴 수 없다
    "contrast_min": 30.0,        # 밝기 p99-p1. 이보다 낮으면 재촬영
    "sharpness_ratio_min": 0.25, # 두 이미지 선명도 비가 이보다 작으면 경고
    "min_bump_height_px": 25,    # bump 높이가 이 픽셀 수보다 작으면 해상도 부족
}

# ── 자체 검증 ─────────────────────────────────────────────────────────
MAX_REMEASURE = 2                # 이미지당 재측정 횟수. 넘어도 의심이 남으면 "사람 확인 필요"
STABLE_TOL_PCT = 2.0             # 다른 설정으로 다시 쟀을 때 높이 차가 이 이하면 "재현됨"

# ── 전후 이상 판정 (예시 기준 — 공정 spec으로 교체) ───────────────────
ANOMALY_RULES = {
    "height_drop_pct": 8.0,      # 높이 감소율이 이 이상이면 "높이 감소 과다"
    "height_rise_pct": 5.0,      # 높이 증가율이 이 이상이면 "높이 증가"
    "cap_widen_pct": 8.0,        # cap 폭 증가율이 이 이상이면 "폭 증가(퍼짐)"
    "flat_top_increase": 0.25,   # 평탄 비율 증가가 이 이상이면 "돔 평탄화"
    "apex_offset": 0.15,         # 후 이미지 apex 치우침(폭 대비)이 이 이상이면 "apex 쏠림"
    "apex_offset_change": 0.10,  #   …이면서 전 대비 변화가 이 이상일 때만
    "area_drop_pct": 10.0,       # 단면적 감소율이 이 이상이면 "단면적 감소"
    "robust_z": 3.5,             # 다른 bump 대비 변화량 이상치 기준
    "trend_r2": 0.6,             # 위치에 따른 변화량 기울기를 "경향 있음"으로 볼 R²
}


def load_env():
    """앱 폴더의 .env를 읽어 os.environ에 넣는다 (이미 있는 값은 유지)."""
    path = os.path.join(ROOT, ".env")
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def api_key():
    """OPENAI_API_KEY를 반환한다. 없으면 예외. 값은 절대 밖으로 내보내지 않는다."""
    load_env()
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("NO_API_KEY")
    return key
