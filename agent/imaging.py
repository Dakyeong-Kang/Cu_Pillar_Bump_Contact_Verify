# -*- coding: utf-8 -*-
"""이미지 읽기 · 메타데이터 · 분할 · 측정 · 표시 이미지.

여기 있는 함수는 전부 PC 안에서만 돈다. 이미지 픽셀은 LLM으로 보내지 않는다.

전제하는 이미지
  · bump 한 줄을 옆에서 본 측면(profile) 이미지. 위쪽이 배경, 아래쪽이 기판이다.
  · bump와 배경의 밝기가 구분된다 (어느 쪽이 밝아도 된다).

측정 원리 — "스카이라인"
  1. 이진화로 전경(bump·기판)을 얻는다.
  2. 열마다 위에서 처음 만나는 전경 픽셀의 높이를 잇는다 (스카이라인).
  3. bump 사이 구간의 스카이라인이 기판 표면이다. 직선으로 맞춘 것이 기준선(baseline).
  4. 기준선에서 스카이라인까지의 거리가 그 열의 높이다. 높이가 솟은 구간 하나가 bump 하나.
"""

import json
import math
import os
import re

import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import medfilt

from . import config

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

DEFAULT_PARAMS = {
    "threshold": "otsu",        # otsu | triangle | flatten(가로 밝기 기울기 보정 후 otsu)
    "threshold_offset": 0,      # +면 전경을 더 엄격하게(좁게), -면 더 넓게
    "blur": 5,                  # 가우시안 블러 커널(px). 노이즈가 많으면 키운다
    "close": 5,                 # 닫힘 연산 커널(px). 윤곽이 끊기면 키우고, 붙으면 줄인다
    "polarity": "auto",         # auto | bright(bump가 밝다) | dark(bump가 어둡다)
}

# bump 단위 의심 표시. measure=분할·측정 문제, outlier=값이 다른 bump와 다름
FLAG_TEXT = {
    "border": "화면 경계에 걸림 (통계에서 제외)",
    "merged": "폭이 다른 bump의 1.6배 이상 — 붙어서 분할됐거나 실제 bridge",
    "narrow": "폭이 다른 bump의 0.6배 이하 — 일부만 분할됨",
    "ragged": "윤곽이 거칠다 — 노이즈로 경계가 불안정",
    "top_clipped": "bump 상단이 화면 밖으로 잘림",
    "height_outlier": "높이가 다른 bump와 크게 다름",
}
MEASURE_FLAGS = ("merged", "narrow", "ragged", "top_clipped")

IMAGE_FLAG_TEXT = {
    "threshold_fail": "이진화 실패 — 전경 비율이 비정상",
    "no_bumps": "bump를 찾지 못함",
    "few_bumps": "유효한 bump가 2개 미만",
    "pitch_irregular": "bump 간격이 불규칙 — 누락·병합 분할 또는 실제 배열 차이",
    "baseline_unstable": "기준선(기판 표면)이 불안정",
    "low_resolution": "bump가 너무 작게 찍힘 — 해상도 부족",
}
FATAL_IMAGE_FLAGS = ("threshold_fail", "no_bumps", "few_bumps")


# ── 읽기 ──────────────────────────────────────────────────────────────

def imread_gray(path):
    """그레이스케일로 읽는다. 한글 경로도 읽히도록 np.fromfile을 거친다."""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("이미지를 읽지 못했습니다: %s" % os.path.basename(path))
    return img


def imwrite(path, img):
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("이미지를 쓰지 못했습니다.")
    buf.tofile(path)


# ── 메타데이터 ────────────────────────────────────────────────────────

_BEFORE = {"before", "pre", "bf", "전", "접촉전", "contact전"}
_AFTER = {"after", "post", "af", "후", "접촉후", "contact후"}
_SEP = r"(?:^|(?<=[_\-\s.()\[\]]))"
_END = r"(?=$|[_\-\s.()\[\]])"


def _num(text):
    return float(text.replace("p", "."))


def parse_filename(name):
    """파일명에서 전/후, 배율, 각도, 스케일, 위치를 읽는다.

    예) lot12_siteA_before_x400_t90.png
      전/후  : before|pre|bf|전  /  after|post|af|후
      배율   : x400, 400x, x1p5k, mag400
      각도   : t90, tilt60, 60deg   (0°=위에서 본 것, 90°=완전 측면)
      스케일 : 0p2umpx, 200nmpx     (um/px. 소수점은 p로 쓴다)
      위치   : siteA, pos3, die12, loc2
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    low = stem.lower()
    tokens = [t for t in re.split(r"[_\-\s.()\[\]]+", low) if t]
    meta = {"role": None, "magnification": None, "tilt_deg": None,
            "um_per_px": None, "site": None}

    for t in tokens:
        if t in _BEFORE:
            meta["role"] = "before"
        elif t in _AFTER:
            meta["role"] = "after"
    if meta["role"] is None:
        if "before" in low:
            meta["role"] = "before"
        elif "after" in low:
            meta["role"] = "after"

    m = (re.search(_SEP + r"(?:x|mag)(\d+(?:p\d+)?)(k?)" + _END, low)
         or re.search(_SEP + r"(\d+(?:p\d+)?)(k?)x" + _END, low))
    if m:
        meta["magnification"] = _num(m.group(1)) * (1000 if m.group(2) else 1)

    m = (re.search(_SEP + r"(?:t|tilt)(\d+(?:p\d+)?)" + _END, low)
         or re.search(_SEP + r"(\d+(?:p\d+)?)deg" + _END, low))
    if m:
        meta["tilt_deg"] = _num(m.group(1))

    m = re.search(_SEP + r"(\d+(?:p\d+)?)(um|nm)(?:px|pp|perpx)" + _END, low)
    if m:
        meta["um_per_px"] = _num(m.group(1)) * (0.001 if m.group(2) == "nm" else 1.0)

    m = re.search(_SEP + r"(site|pos|loc|die|point)([a-z0-9]+)" + _END, low)
    if m:
        meta["site"] = m.group(1) + m.group(2)
    return meta


def read_meta(path):
    """파일명 + 사이드카(<이미지이름>.json)에서 메타데이터를 모은다. 사이드카가 우선한다.

    사이드카 키: role, magnification, tilt_deg, um_per_px, site, crop([x0, y0, x1, y1])
    crop은 SEM 정보 띠(data bar)처럼 분석에서 뺄 부분이 있을 때 쓴다.
    """
    meta = parse_filename(path)
    meta["source"] = {k: "파일명" for k, v in meta.items() if v is not None}
    meta["crop"] = None
    side = os.path.splitext(path)[0] + ".json"
    if os.path.isfile(side):
        try:
            with open(side, "r", encoding="utf-8-sig") as f:
                extra = json.load(f)
        except (OSError, ValueError):
            extra = {}
        if isinstance(extra, dict):
            for key in ("role", "magnification", "tilt_deg", "um_per_px", "site", "crop"):
                if extra.get(key) is not None:
                    meta[key] = extra[key]
                    meta["source"][key] = "사이드카"
    return meta


def resolve_scale(meta, width_px):
    """um/px를 정한다. 반환 (값 또는 None, 출처 설명)."""
    if meta.get("um_per_px"):
        return float(meta["um_per_px"]), meta["source"].get("um_per_px", "입력")
    mag = meta.get("magnification")
    if mag and config.HFW_UM_AT_1X:
        return config.HFW_UM_AT_1X / float(mag) / float(width_px), "배율 환산(가로 %gmm@1x 가정)" % (
            config.HFW_UM_AT_1X / 1000.0)
    return None, "없음"


def quality(gray):
    """이미지 품질 지표. 대비(p99-p1)와 선명도(라플라시안 분산)."""
    p1, p99 = np.percentile(gray, [1, 99])
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_64F)
    return {"contrast": round(float(p99 - p1), 1),
            "sharpness": round(float(lap.var()), 1)}


# ── 분할 ──────────────────────────────────────────────────────────────

def _flatten_horizontal(g):
    """맨 위 띠(배경만 있는 구간)에서 가로 방향 밝기 기울기를 추정해 뺀다."""
    h, w = g.shape
    band = g[: max(6, h // 16), :].astype(np.float64)
    col = np.median(band, axis=0)
    x = np.arange(w, dtype=np.float64)
    coef = np.polyfit(x, col, 2)
    trend = np.polyval(coef, x)
    out = g.astype(np.float64) - trend[None, :] + float(trend.mean())
    return np.clip(out, 0, 255).astype(np.uint8)


def segment(gray, params):
    """전경 마스크(bump·기판 = True)를 만든다. 반환 (mask, 정보)."""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    h, w = gray.shape
    k = max(1, int(p["blur"])) | 1
    g = cv2.GaussianBlur(gray, (k, k), 0) if k > 1 else gray.copy()
    if p["threshold"] == "flatten":
        g = _flatten_horizontal(g)

    flag = cv2.THRESH_TRIANGLE if p["threshold"] == "triangle" else cv2.THRESH_OTSU
    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + flag)
    background = float(np.median(g[: max(6, h // 16), :]))
    polarity = p["polarity"]
    if polarity not in ("bright", "dark"):
        polarity = "bright" if background < t else "dark"
    offset = float(p["threshold_offset"])
    mask = (g > t + offset) if polarity == "bright" else (g < t - offset)

    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    c = max(1, int(p["close"]))
    if c > 1:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((c, c), np.uint8))
    mask = ndimage.binary_fill_holes(mask.astype(bool))

    # 작은 조각(노이즈)을 버린다
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    min_area = max(30, int(0.0004 * h * w))
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    mask = keep[labels]
    return mask, {"threshold_value": round(float(t + (offset if polarity == "bright" else -offset)), 1),
                  "polarity": polarity}


# ── 측정 ──────────────────────────────────────────────────────────────

def _robust_line(x, y):
    """이상점을 빼 가며 직선을 맞춘다. 반환 (기울기, 절편, 잔차 중앙값)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0:
        return 0.0, 0.0, 0.0
    slope, icpt = 0.0, float(np.median(y))
    keep = np.ones(len(x), dtype=bool)
    for _ in range(4):
        if keep.sum() < 2 or np.ptp(x[keep]) < 1:
            break
        slope, icpt = np.polyfit(x[keep], y[keep], 1)
        res = y - (slope * x + icpt)
        mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
        new = np.abs(res) <= max(2.0, 2.5 * mad)
        if new.sum() < 2 or np.array_equal(new, keep):
            break
        keep = new
    res = np.abs(y[keep] - (slope * x[keep] + icpt))
    return float(slope), float(icpt), float(np.median(res)) if len(res) else 0.0


def _runs(flags):
    """True가 이어지는 구간들. [(시작, 끝)] (끝 포함)."""
    idx = np.flatnonzero(np.diff(np.concatenate(([0], flags.astype(np.int8), [0]))))
    return [(int(a), int(b) - 1) for a, b in zip(idx[::2], idx[1::2])]


def _round(v, n=2):
    return None if v is None else round(float(v), n)


def measure(gray, um_per_px=None, tilt_deg=None, params=None):
    """이미지 한 장의 bump를 찾아 잰다.

    반환 dict
      bumps        : bump별 측정값 (아래 _measure_bump 참고). 왼쪽부터 id 1, 2, 3 …
      image_flags  : 이미지 단위 의심 코드
      summary      : 유효 bump의 통계
      _internal    : 표시 이미지용 배열 (JSON으로 내보내지 않는다)
    세로 길이는 tilt_deg가 있으면 1/sin(tilt)로 보정한다 (90°=측면이면 보정 없음).
    """
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    h, w = gray.shape
    mask, seg_info = segment(gray, p)

    s = float(um_per_px) if um_per_px else 1.0
    tilt_factor = 1.0
    if tilt_deg:
        tilt_factor = 1.0 / max(0.2, math.sin(math.radians(float(tilt_deg))))
    vs = s * tilt_factor                       # 세로 환산 계수

    out = {"params": p, "segment": seg_info, "unit": "um" if um_per_px else "px",
           "um_per_px": _round(um_per_px, 5) if um_per_px else None,
           "tilt_factor": round(tilt_factor, 4),
           "bumps": [], "image_flags": [], "notes": [], "summary": {},
           "_internal": {"mask": mask, "base": None, "hprof": None}}

    fg = float(mask.mean())
    out["segment"]["foreground_pct"] = round(100 * fg, 1)
    if fg < 0.005 or fg > 0.9:
        out["image_flags"].append("threshold_fail")
        return out

    any_fg = mask.any(axis=0)
    top = np.where(any_fg, mask.argmax(axis=0), h).astype(np.float64)
    lo, hi = np.percentile(top, [1, 99])       # lo=가장 높은 곳(bump 꼭대기), hi=가장 낮은 곳
    min_h = max(8.0, 0.02 * h)
    if hi - lo < min_h:
        out["image_flags"].append("no_bumps")
        return out

    xs = np.arange(w, dtype=np.float64)
    gap = top > (lo + hi) / 2.0
    base_level = float(np.median(top[gap]))
    if base_level >= h - 1:
        # 기판이 전경으로 잡히지 않았다. bump 아래 끝을 이어 기준선으로 쓴다.
        bottom = np.where(any_fg, h - mask[::-1].argmax(axis=0), h).astype(np.float64)
        cols = any_fg & ~gap
        slope, icpt, resid = _robust_line(xs[cols], bottom[cols])
        out["notes"].append("기판이 분할되지 않아 bump 아래 끝을 기준선으로 사용")
    else:
        tol = max(3.0, 0.08 * (base_level - lo))
        cols = np.abs(top - base_level) <= tol
        slope, icpt, resid = _robust_line(xs[cols], top[cols])
    base = slope * xs + icpt
    cosphi = 1.0 / math.sqrt(1.0 + slope * slope)
    if resid > 3.0:
        out["image_flags"].append("baseline_unstable")

    raw = np.clip((base - top) * cosphi, 0, None)
    raw[~any_fg] = 0.0
    hprof = medfilt(raw, 5)
    out["_internal"].update({"base": base, "hprof": hprof})
    out["baseline_tilt_deg"] = round(math.degrees(math.atan(slope)), 2)

    above = hprof > min_h
    if not above.any():
        out["image_flags"].append("no_bumps")
        return out
    href = float(np.percentile(hprof[above], 90))
    t1 = max(min_h, 0.3 * href)
    t0 = max(2.0, 0.06 * href)

    runs = _runs(hprof > t1)
    merged = []
    for a, b in runs:                          # 3px 이하로 끊긴 구간은 하나로 본다
        if merged and a - merged[-1][1] <= 3:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    runs = [(a, b) for a, b in merged if b - a + 1 >= 6]

    spans = []
    for i, (a, b) in enumerate(runs):          # 발치(foot)까지 넓힌다. 이웃과의 중간은 넘지 않는다
        left = (runs[i - 1][1] + a) // 2 + 1 if i > 0 else 0
        right = (b + runs[i + 1][0]) // 2 if i + 1 < len(runs) else w - 1
        while a > left and hprof[a - 1] > t0:
            a -= 1
        while b < right and hprof[b + 1] > t0:
            b += 1
        spans.append((a, b))

    bumps = []
    for i, (a, b) in enumerate(spans):
        bump = _measure_bump(mask, hprof, raw, base, a, b, cosphi, s, vs)
        bump["id"] = i + 1
        if a <= 1 or b >= w - 2:
            bump["flags"].append("border")
        if bump["_y_top"] <= 1:
            bump["flags"].append("top_clipped")
        bumps.append(bump)

    _flag_bumps(bumps)
    out["bumps"] = bumps

    valid = [b for b in bumps if "border" not in b["flags"]]
    if len(valid) < 2:
        out["image_flags"].append("few_bumps")
    if valid:
        med_h_px = float(np.median([b["_h_px"] for b in valid]))
        if med_h_px < config.COMPARE_RULES["min_bump_height_px"]:
            out["image_flags"].append("low_resolution")
    if len(valid) >= 3:
        cx = np.array([b["cx_px"] for b in valid])
        gaps = np.diff(cx)
        med = float(np.median(gaps))
        bad = np.flatnonzero(np.abs(gaps - med) > 0.3 * med)
        if len(bad):
            out["image_flags"].append("pitch_irregular")
            out["notes"].append("간격 불규칙: " + ", ".join(
                "#%d~#%d 사이 %.1f%s (중앙값 %.1f)" % (valid[j]["id"], valid[j + 1]["id"],
                                                    gaps[j] * s, out["unit"], med * s)
                for j in bad[:4]))
        out["pitch"] = _round(med * s)

    out["summary"] = summarize(valid)
    return out


def _measure_bump(mask, hprof, raw, base, a, b, cosphi, s, vs):
    """bump 하나를 잰다. a~b는 이 bump가 차지하는 열 범위.

    height          기준선에서 꼭대기까지
    body_width      높이 15~50% 구간의 폭 중앙값 (Cu pillar 몸통)
    cap_width       높이 50% 위쪽의 최대 폭 (solder cap)
    dome_height     꼭대기에서, 윤곽 폭이 몸통 폭의 90%가 되는 높이까지의 거리.
                    둥근 돔이면 크고, 눌려 평평하면 0에 가깝다
    flat_top_ratio  꼭대기에서 높이의 4% 안에 드는 구간의 폭 / 몸통 폭. 평평할수록 크다
    apex_offset     꼭대기 중심이 몸통 중심에서 벗어난 정도 / 몸통 폭 (+는 오른쪽)
    top_tilt_deg    꼭대기 중앙부의 기울기
    area            측면 실루엣 넓이
    """
    h = mask.shape[0]
    seg = hprof[a:b + 1]
    h_px = float(seg.max())
    y_base = float(base[(a + b) // 2])
    y_top = y_base - h_px / cosphi

    fracs = np.linspace(0.05, 0.97, 47)
    widths = np.zeros(len(fracs))
    centers = np.full(len(fracs), np.nan)
    for i, f in enumerate(fracs):
        y = int(round(y_base - f * h_px / cosphi))
        if 0 <= y < h:
            idx = np.flatnonzero(mask[y, a:b + 1])
            if len(idx):
                widths[i] = len(idx)
                centers[i] = idx.mean() + a
    body = (fracs >= 0.15) & (fracs <= 0.5)
    body_w = float(np.median(widths[body]))
    cap_w = float(widths[fracs >= 0.5].max())
    cx = float(np.nanmedian(centers[body])) if np.isfinite(centers[body]).any() else (a + b) / 2.0
    ref_w = max(body_w, 1.0)

    delta = max(2.0, 0.04 * h_px)
    apex_cols = np.flatnonzero(seg >= h_px - delta)
    flat_ratio = len(apex_cols) / ref_w
    apex_x = float(apex_cols.mean()) + a
    apex_off = (apex_x - cx) / ref_w

    k = int(math.ceil(0.9 * ref_w))
    srt = np.sort(seg)[::-1]
    dome_px = h_px - float(srt[min(k, len(srt)) - 1])

    half = max(3, int(0.25 * ref_w))
    c0, c1 = max(a, int(cx) - half), min(b, int(cx) + half)
    tilt = 0.0
    if c1 - c0 >= 4:
        tilt = math.degrees(math.atan(np.polyfit(np.arange(c0, c1 + 1), hprof[c0:c1 + 1], 1)[0]))

    ragged = float(np.mean(np.abs(raw[a:b + 1] - seg)))
    flags = []
    if ragged > max(1.5, 0.02 * h_px):
        flags.append("ragged")

    return {
        "id": 0,
        "x": _round(cx * s),                      # 가로 위치 (이미지 왼쪽 끝 기준)
        "height": _round(h_px * vs),
        "body_width": _round(body_w * s),
        "cap_width": _round(cap_w * s),
        "dome_height": _round(dome_px * vs),
        "flat_top_ratio": _round(flat_ratio, 3),
        "apex_offset": _round(apex_off, 3),
        "top_tilt_deg": _round(tilt, 1),
        "area": _round(float(seg.sum()) * s * vs, 1),
        "flags": flags,
        "cx_px": _round(cx, 1),
        "_h_px": h_px, "_w_px": body_w, "_x0": int(a), "_x1": int(b),
        "_y_top": float(y_top), "_y_base": y_base, "_apex_x": apex_x,
    }


def _flag_bumps(bumps):
    """다른 bump와 견주어 의심 표시를 붙인다."""
    ref = [b for b in bumps if "border" not in b["flags"]]
    if len(ref) < 3:
        return
    med_w = float(np.median([b["_w_px"] for b in ref]))
    med_span = float(np.median([b["_x1"] - b["_x0"] for b in ref]))
    heights = np.array([b["_h_px"] for b in ref])
    med_h = float(np.median(heights))
    mad = 1.4826 * float(np.median(np.abs(heights - med_h)))
    for b in bumps:
        if "border" in b["flags"]:
            continue
        span = b["_x1"] - b["_x0"]
        if b["_w_px"] > 1.6 * med_w or span > 1.7 * med_span:
            b["flags"].append("merged")
        elif b["_w_px"] < 0.6 * med_w:
            b["flags"].append("narrow")
        dev = abs(b["_h_px"] - med_h)
        if len(ref) >= 4 and dev > max(3.5 * mad, 0.03 * med_h, 3.0):
            b["flags"].append("height_outlier")


METRICS = ("height", "body_width", "cap_width", "dome_height", "flat_top_ratio",
           "apex_offset", "area")


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": _round(v.mean(), 3),
            "std": _round(v.std(ddof=1), 3) if len(v) > 1 else 0.0,
            "min": _round(v.min(), 3), "max": _round(v.max(), 3),
            "range": _round(v.max() - v.min(), 3)}


def summarize(bumps):
    """bump 목록의 지표별 통계. height의 range·std가 bump간 높이 편차다."""
    return {m: stats([b[m] for b in bumps]) for m in METRICS} if bumps else {}


def public_bump(b):
    """LLM·리포트로 내보낼 값만 남긴다 (밑줄로 시작하는 내부 값 제외)."""
    return {k: v for k, v in b.items() if not k.startswith("_")}


# ── 표시 이미지 ───────────────────────────────────────────────────────

# BGR. 상태색은 색만으로 구분하지 않도록 항상 글자 라벨과 함께 쓴다.
COLOR = {
    "ok": (60, 170, 60),
    "anomaly": (40, 40, 220),
    "check": (0, 150, 255),
    "excluded": (150, 150, 150),
    "baseline": (220, 180, 0),
}


def draw_overlay(gray, result, marks=None):
    """측정 결과를 이미지에 그린다.

    marks : {bump id: {"kind": "ok|anomaly|check|excluded", "label": "글자"}}
            없으면 의심 표시가 있는 bump를 check로 그린다.
    """
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = gray.shape
    scale = max(0.5, w / 1600.0)
    thick = max(1, int(round(2 * scale)))
    base = result["_internal"].get("base")
    if base is not None:
        cv2.line(img, (0, int(round(base[0]))), (w - 1, int(round(base[-1]))),
                 COLOR["baseline"], thick, cv2.LINE_AA)
    for b in result["bumps"]:
        mark = marks.get(b["id"]) if marks is not None else None
        if mark is None:
            if marks is not None:
                mark = {"kind": "ok", "label": ""}
            elif "border" in b["flags"]:
                mark = {"kind": "excluded", "label": ""}
            elif b["flags"]:
                mark = {"kind": "check", "label": "?"}
            else:
                mark = {"kind": "ok", "label": ""}
        color = COLOR[mark["kind"]]
        x0, x1 = b["_x0"], b["_x1"]
        y0, y1 = int(round(b["_y_top"])), int(round(b["_y_base"]))
        heavy = thick + 1 if mark["kind"] in ("anomaly", "check") else thick
        cv2.rectangle(img, (x0, y0), (x1, y1), color, heavy, cv2.LINE_AA)
        ax = int(round(b["_apex_x"]))
        cv2.drawMarker(img, (ax, y0), color, cv2.MARKER_TRIANGLE_DOWN,
                       int(10 * scale), thick, cv2.LINE_AA)
        text = "#%d" % b["id"] + ((" " + mark["label"]) if mark.get("label") else "")
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.6 * scale
        (tw, th), _ = cv2.getTextSize(text, font, fs, thick)
        tx = int(min(max(2, (x0 + x1) / 2 - tw / 2), w - tw - 2))
        ty = max(th + 6, y0 - int(10 * scale))
        cv2.rectangle(img, (tx - 3, ty - th - 4), (tx + tw + 3, ty + 4), (20, 20, 20), -1)
        cv2.putText(img, text, (tx, ty), font, fs, color, thick, cv2.LINE_AA)
    return img
