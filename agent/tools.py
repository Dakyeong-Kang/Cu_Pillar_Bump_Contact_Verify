# -*- coding: utf-8 -*-
"""Agent가 쓰는 도구.

LLM은 어떤 도구를 어떤 인자로 부를지만 정한다. 실제 일은 여기서 한다.
한 번의 분석(이미지 2장)이 Session 하나다. 측정값은 Session에 쌓이고,
리포트의 표와 이미지는 LLM이 쓴 글이 아니라 Session에 쌓인 값으로 만든다.

안전장치 (LLM이 순서를 건너뛰어도 지켜지는 것)
  · 입력 판정이 "재촬영 필요/확인 불가"면 측정 도구는 실행을 거절한다.
  · 의심이 풀리지 않은 bump는 비교 단계에서 자동으로 "사람 확인 필요"가 되고 통계에서 빠진다.
  · 리포트의 원인에는 항상 "추정"이 붙는다.
"""

import json
import os

import numpy as np

from . import config, imaging, matching, report

VERDICT_OK = "비교 가능"
VERDICT_ADJ = "보정 후 비교 가능"
VERDICT_RESHOOT = "재촬영 필요"
VERDICT_UNKNOWN = "확인 불가"


class Session:
    def __init__(self, files, run_dir, request=""):
        self.files = list(files)
        self.run_dir = run_dir
        self.request = request
        self.images = {}            # role → {path, name, meta, gray, scale, scale_source, quality}
        self.verdict = None         # check_images 결과
        self.attempts = {"before": [], "after": []}
        self.adopted = {"before": None, "after": None}
        self.verification = {}      # role → 마지막 검증 결과
        self.comparison = None
        self.report_path = None
        self.report_kind = None     # "report" | "reshoot"
        os.makedirs(run_dir, exist_ok=True)

    # 편의
    def result(self, role):
        idx = self.adopted.get(role)
        return None if idx is None else self.attempts[role][idx]


def _err(text, **extra):
    out = {"오류": text}
    out.update(extra)
    return out


# ── 1. 이미지 입력 확인 ───────────────────────────────────────────────

def check_images(session, _args):
    rules = config.COMPARE_RULES
    reasons, warnings = [], []
    info = {}

    files = [f for f in session.files if os.path.splitext(f)[1].lower() in imaging.IMAGE_EXTS]
    if len(files) != 2:
        session.verdict = {"판정": VERDICT_UNKNOWN,
                           "사유": ["이미지가 %d장입니다. 전/후 2장이 필요합니다." % len(files)],
                           "경고": [], "이미지": {}}
        return session.verdict

    roles = {}
    for path in files:
        meta = imaging.read_meta(path)
        roles.setdefault(meta["role"], []).append((path, meta))
    if set(roles) != {"before", "after"} or any(len(v) != 1 for v in roles.values()):
        session.verdict = {
            "판정": VERDICT_UNKNOWN,
            "사유": ["파일명으로 전/후를 구분할 수 없습니다. 파일명에 before/after(또는 pre/post, 전/후)를 "
                   "넣어 주세요."],
            "경고": [], "이미지": {"파일": [os.path.basename(f) for f in files]}}
        return session.verdict

    for role in ("before", "after"):
        path, meta = roles[role][0]
        try:
            gray = imaging.imread_gray(path)
        except ValueError as exc:
            session.verdict = {"판정": VERDICT_UNKNOWN, "사유": [str(exc)], "경고": [], "이미지": {}}
            return session.verdict
        crop = meta.get("crop")
        if isinstance(crop, (list, tuple)) and len(crop) == 4:
            x0, y0, x1, y1 = [int(v) for v in crop]
            gray = gray[max(0, y0):y1, max(0, x0):x1]
        scale, source = imaging.resolve_scale(meta, gray.shape[1])
        q = imaging.quality(gray)
        session.images[role] = {"path": path, "name": os.path.basename(path), "meta": meta,
                                "gray": gray, "scale": scale, "scale_source": source, "quality": q}
        info[role] = {"파일": os.path.basename(path), "크기(px)": "%dx%d" % (gray.shape[1], gray.shape[0]),
                      "배율": meta["magnification"], "각도(°)": meta["tilt_deg"],
                      "위치": meta["site"], "um/px": round(scale, 5) if scale else None,
                      "스케일 출처": source, "대비": q["contrast"], "선명도": q["sharpness"]}

    b, a = session.images["before"], session.images["after"]
    unknown = False

    # 배율
    mb, ma = b["meta"]["magnification"], a["meta"]["magnification"]
    if b["scale"] and a["scale"]:
        ratio = max(b["scale"], a["scale"]) / min(b["scale"], a["scale"])
        if ratio > rules["mag_ratio_max"]:
            reasons.append("배율(스케일)이 %.2f배 차이 납니다 (전 %s / 후 %s). 같은 배율로 다시 촬영해 주세요."
                           % (ratio, _mag(mb, b["scale"]), _mag(ma, a["scale"])))
        elif ratio > rules["mag_ratio_ok"]:
            warnings.append("배율이 %.2f배 다릅니다. um 단위로 환산해 비교하지만 해상도 차이로 오차가 늘 수 있습니다."
                            % ratio)
    else:
        unknown = True
        reasons.append("배율(또는 um/px)을 알 수 없습니다. 파일명에 x400 같은 배율 표기를 넣거나 "
                       "사이드카 json에 um_per_px를 적어 주세요.")

    # 촬영 각도
    tb, ta = b["meta"]["tilt_deg"], a["meta"]["tilt_deg"]
    if tb is None or ta is None:
        unknown = True
        reasons.append("촬영 각도를 알 수 없습니다. 파일명에 t90(측면), t60 같은 각도 표기를 넣어 주세요.")
    else:
        if min(tb, ta) < rules["tilt_min"]:
            reasons.append("촬영 각도가 %g°로 너무 누워 있어 높이를 잴 수 없습니다. %g° 이상으로 촬영해 주세요."
                           % (min(tb, ta), rules["tilt_min"]))
        diff = abs(tb - ta)
        if diff > rules["tilt_diff_max"]:
            reasons.append("촬영 각도가 %g° 차이 납니다 (전 %g° / 후 %g°). 같은 각도로 다시 촬영해 주세요."
                           % (diff, tb, ta))
        elif diff > rules["tilt_diff_ok"]:
            warnings.append("촬영 각도가 %g° 다릅니다. sin 보정으로 환산하지만 돔 형상 지표는 오차가 늘 수 있습니다."
                            % diff)
        if min(tb, ta) < 89.0 and not reasons:
            warnings.append("측면(90°)이 아닌 각도입니다. 세로 길이를 1/sin(각도)로 보정합니다.")

    # 품질
    for role, im in (("전", b), ("후", a)):
        if im["quality"]["contrast"] < rules["contrast_min"]:
            reasons.append("%s 이미지의 대비가 너무 낮습니다 (%.0f). 다시 촬영해 주세요."
                           % (role, im["quality"]["contrast"]))
    sb, sa = b["quality"]["sharpness"], a["quality"]["sharpness"]
    if min(sb, sa) / max(sb, sa, 1e-6) < rules["sharpness_ratio_min"]:
        warnings.append("두 이미지의 선명도 차이가 큽니다 (전 %.0f / 후 %.0f). 초점이 맞지 않은 쪽은 "
                        "윤곽 측정 오차가 클 수 있습니다." % (sb, sa))

    if b["meta"]["site"] and a["meta"]["site"] and b["meta"]["site"] != a["meta"]["site"]:
        warnings.append("파일명의 위치가 다릅니다 (%s / %s). 1:1 매칭 대신 평균·분포로 비교하게 됩니다."
                        % (b["meta"]["site"], a["meta"]["site"]))

    if reasons:
        verdict = VERDICT_UNKNOWN if unknown and len(reasons) == sum(
            1 for r in reasons if "알 수 없습니다" in r) else VERDICT_RESHOOT
    else:
        verdict = VERDICT_ADJ if any("환산" in w or "보정" in w for w in warnings) else VERDICT_OK
    session.verdict = {"판정": verdict, "사유": reasons, "경고": warnings, "이미지": info}
    out = dict(session.verdict)
    out["다음 단계"] = ("measure_bumps로 before와 after를 각각 측정한다."
                    if verdict in (VERDICT_OK, VERDICT_ADJ)
                    else "측정하지 말고 request_reshoot으로 요청서를 만든다.")
    return out


def _mag(mag, scale):
    return ("x%g" % mag) if mag else ("%.4f um/px" % scale)


def _guard_measurable(session):
    if session.verdict is None:
        return _err("먼저 check_images로 입력을 확인해야 합니다.")
    if session.verdict["판정"] not in (VERDICT_OK, VERDICT_ADJ):
        return _err("입력 판정이 '%s'입니다. 측정하지 않습니다. request_reshoot으로 요청서를 만드세요."
                    % session.verdict["판정"])
    return None


# ── 2. 측정 ───────────────────────────────────────────────────────────

def _score(result):
    """시도끼리 견주는 점수. 클수록 좋다."""
    fatal = any(f in imaging.FATAL_IMAGE_FLAGS for f in result["image_flags"])
    valid = [b for b in result["bumps"] if "border" not in b["flags"]]
    bad = [b for b in valid if any(f in imaging.MEASURE_FLAGS for f in b["flags"])]
    return (0 if fatal else 1, len(valid) - len(bad), -len(bad), -len(result["image_flags"]))


def measure_bumps(session, args):
    blocked = _guard_measurable(session)
    if blocked:
        return blocked
    role = args.get("image")
    if role not in ("before", "after"):
        return _err("image는 before 또는 after여야 합니다.")
    attempts = session.attempts[role]
    if len(attempts) >= 1 + config.MAX_REMEASURE:
        return _err("이 이미지는 이미 %d번 측정했습니다 (재측정 한도 %d회). 남은 의심은 "
                    "'사람 확인 필요'로 넘기고 compare_bumps로 진행하세요."
                    % (len(attempts), config.MAX_REMEASURE))

    params = dict(imaging.DEFAULT_PARAMS)
    if args.get("threshold") in ("otsu", "triangle", "flatten"):
        params["threshold"] = args["threshold"]
    if args.get("polarity") in ("auto", "bright", "dark"):
        params["polarity"] = args["polarity"]
    for key, lo, hi in (("threshold_offset", -60, 60), ("blur", 1, 31), ("close", 1, 31)):
        if args.get(key) is not None:
            try:
                params[key] = int(min(hi, max(lo, float(args[key]))))
            except (TypeError, ValueError):
                return _err("%s는 숫자여야 합니다." % key)
    if any(a["params"] == params for a in attempts):
        return _err("같은 설정으로 이미 측정했습니다. 다른 설정을 쓰세요.", 설정=params)

    im = session.images[role]
    res = imaging.measure(im["gray"], im["scale"], im["meta"]["tilt_deg"], params)
    attempts.append(res)
    n = len(attempts)
    prev = session.adopted[role]
    if prev is None or _score(res) > _score(attempts[prev]):
        session.adopted[role] = n - 1
    adopted = session.adopted[role] + 1
    session.comparison = None                       # 측정이 바뀌면 비교를 다시 해야 한다
    imaging.imwrite(os.path.join(session.run_dir, "overlay_%s_%d.png" % (role, n)),
                    imaging.draw_overlay(im["gray"], res))

    valid = [b for b in res["bumps"] if "border" not in b["flags"]]
    out = {
        "이미지": role, "시도": n, "설정": params, "단위": res["unit"],
        "bump 수": len(res["bumps"]), "유효 bump 수": len(valid),
        "이미지 의심": [imaging.IMAGE_FLAG_TEXT[f] for f in res["image_flags"]],
        "메모": res["notes"],
        "bump": [imaging.public_bump(b) for b in res["bumps"]],
        "높이 통계": (res["summary"] or {}).get("height"),
        "채택": ("이번 시도(%d)를 채택" % n) if adopted == n
                else ("시도 %d를 유지 (이번 시도가 더 낫지 않음)" % adopted),
    }
    if res.get("pitch"):
        out["pitch"] = res["pitch"]
    return out


# ── 3. 자체 검증 ──────────────────────────────────────────────────────

def _find_same(bump, other):
    """다른 시도에서 같은 자리의 bump를 찾는다."""
    tol = 0.3 * max(bump["_w_px"], 1.0)
    best = None
    for o in other["bumps"]:
        d = abs(o["cx_px"] - bump["cx_px"])
        if d <= tol and (best is None or d < best[0]):
            best = (d, o)
    return best[1] if best else None


def _issues(session, role):
    """채택한 측정에 남은 의심을 모은다. 각 항목 {대상, 코드, 내용, 상태}."""
    attempts = session.attempts[role]
    idx = session.adopted[role]
    res = attempts[idx]
    others = [a for i, a in enumerate(attempts) if i != idx
              and not any(f in imaging.FATAL_IMAGE_FLAGS for f in a["image_flags"])]
    items = []
    has_merged = any("merged" in b["flags"] for b in res["bumps"])

    for f in res["image_flags"]:
        if f == "pitch_irregular" and has_merged:
            continue                                   # 병합된 bump가 이미 설명한다
        items.append({"대상": "이미지", "코드": f, "내용": imaging.IMAGE_FLAG_TEXT[f], "상태": "미해결"})

    for b in res["bumps"]:
        if "border" in b["flags"]:
            continue
        for f in b["flags"]:
            if f in imaging.MEASURE_FLAGS:
                items.append({"대상": "#%d" % b["id"], "id": b["id"], "코드": f,
                              "내용": imaging.FLAG_TEXT[f], "상태": "미해결"})
            elif f == "height_outlier":
                same = [(_find_same(b, o), o) for o in others]
                same = [s for s, _ in same if s is not None
                        and not any(x in imaging.MEASURE_FLAGS for x in s["flags"])]
                if not same:
                    items.append({"대상": "#%d" % b["id"], "id": b["id"], "코드": f,
                                  "내용": "높이 %.2f — 다른 bump와 크게 다르다. 다른 설정으로 재측정해 "
                                        "재현되는지 확인 필요" % b["height"], "상태": "미해결"})
                    continue
                diffs = [abs(s["height"] - b["height"]) / max(b["height"], 1e-6) * 100 for s in same]
                if max(diffs) <= config.STABLE_TOL_PCT:
                    items.append({"대상": "#%d" % b["id"], "id": b["id"], "코드": f,
                                  "내용": "높이 %.2f — 다른 설정에서도 같은 값(차이 %.1f%%). 측정 오류가 아니라 "
                                        "실제 형상으로 본다" % (b["height"], max(diffs)), "상태": "재현됨"})
                else:
                    items.append({"대상": "#%d" % b["id"], "id": b["id"], "코드": "unstable",
                                  "내용": "높이 %.2f — 설정에 따라 값이 %.1f%% 달라진다. 측정 불안정"
                                        % (b["height"], max(diffs)), "상태": "미해결"})
    return items


def _cross_check(session):
    """전/후 측정이 서로 터무니없이 다르면 분할 실패를 의심한다. 반환 {role: 내용}."""
    rb, ra = session.result("before"), session.result("after")
    if not rb or not ra:
        return {}
    hb = (rb["summary"] or {}).get("height")
    ha = (ra["summary"] or {}).get("height")
    wb = (rb["summary"] or {}).get("body_width")
    wa = (ra["summary"] or {}).get("body_width")
    if not (hb and ha and wb and wa):
        return {}

    def med(res, key):
        return float(np.median([b[key] for b in res["bumps"] if "border" not in b["flags"]]))

    dh = abs(med(ra, "height") - med(rb, "height")) / med(rb, "height")
    dw = abs(med(ra, "body_width") - med(rb, "body_width")) / med(rb, "body_width")
    if dh <= 0.2 and dw <= 0.2:
        return {}
    # 의심이 더 많은 쪽(같으면 bump가 적은 쪽)을 문제로 본다
    def badness(res):
        return (len(res["image_flags"]), -len(res["bumps"]))
    role = "after" if badness(ra) >= badness(rb) else "before"
    return {role: "전/후 측정값이 크게 다르다 (높이 중앙값 %.0f%%, 폭 중앙값 %.0f%% 차이). "
                  "contact로 생길 수 있는 변화보다 크므로 분할 실패를 의심" % (100 * dh, 100 * dw)}


def _recommend(session, role, codes):
    attempts = session.attempts[role]
    tried = [a["params"] for a in attempts]
    base = dict(session.result(role)["params"])
    cands = []
    if codes & {"threshold_fail", "no_bumps", "few_bumps", "pitch_irregular",
                "baseline_unstable", "cross_mismatch"}:
        cands.append({"threshold": "flatten"})
    if "merged" in codes:
        cands.append({"threshold_offset": 15, "close": 3})
    if "ragged" in codes or "unstable" in codes:
        cands.append({"blur": 9})
    if "narrow" in codes:
        cands.append({"threshold_offset": -15, "close": 9})
    if "height_outlier" in codes:
        cands.append({"threshold": "triangle" if base["threshold"] != "triangle" else "otsu"})
    cands += [{"threshold": "flatten"}, {"blur": 9, "close": 9}, {"threshold": "triangle"},
              {"threshold_offset": 10}]
    for c in cands:
        full = dict(base)
        full.update(c)
        if full not in tried:
            return {k: v for k, v in full.items() if v != imaging.DEFAULT_PARAMS[k]} or {"threshold": "otsu"}
    return None


def run_verification(session):
    """검증을 실행하고 Session에 남긴다. 반환 {role: {...}}."""
    cross = _cross_check(session)
    out = {}
    for role in ("before", "after"):
        if session.result(role) is None:
            continue
        items = _issues(session, role)
        if role in cross:
            items.insert(0, {"대상": "이미지", "코드": "cross_mismatch", "내용": cross[role], "상태": "미해결"})
        open_items = [i for i in items if i["상태"] == "미해결"]
        used = len(session.attempts[role]) - 1
        left = config.MAX_REMEASURE - used
        if not open_items:
            status = "통과"
        elif left > 0:
            status = "재측정 권장"
        else:
            status = "사람 확인 필요"
        entry = {"상태": status, "측정 횟수": used + 1, "남은 재측정": max(0, left),
                 "채택 시도": session.adopted[role] + 1, "항목": items}
        if status == "재측정 권장":
            rec = _recommend(session, role, {i["코드"] for i in open_items})
            if rec:
                entry["권장 설정"] = rec
            else:
                entry["상태"] = "사람 확인 필요"
        out[role] = entry
    session.verification = out
    return out


def verify_measurements(session, _args):
    blocked = _guard_measurable(session)
    if blocked:
        return blocked
    if session.result("before") is None or session.result("after") is None:
        return _err("before와 after를 모두 측정한 뒤 검증합니다.")
    out = run_verification(session)
    public = {}
    for role, entry in out.items():
        e = dict(entry)
        e["항목"] = [{k: v for k, v in i.items() if k != "id"} for i in entry["항목"]]
        public[role] = e
    todo = [r for r, e in out.items() if e["상태"] == "재측정 권장"]
    public["다음 단계"] = (
        "%s를 권장 설정으로 measure_bumps 다시 호출한 뒤 verify_measurements를 다시 실행한다." % ", ".join(todo)
        if todo else "compare_bumps로 진행한다. '사람 확인 필요' 항목은 자동으로 통계에서 빠지고 리포트에 표시된다.")
    return public


def check_ids(session, role):
    """지금 '사람 확인 필요'인 bump id와 이미지 단위 사유."""
    entry = session.verification.get(role) or {}
    ids, image_notes = set(), []
    for i in entry.get("항목", []):
        if i["상태"] != "미해결":
            continue
        if "id" in i:
            ids.add(i["id"])
        else:
            image_notes.append(i["내용"])
    return ids, image_notes


# ── 4. 전후 매칭·비교 ─────────────────────────────────────────────────

def compare_bumps(session, args):
    blocked = _guard_measurable(session)
    if blocked:
        return blocked
    rb, ra = session.result("before"), session.result("after")
    if rb is None or ra is None:
        return _err("before와 after를 모두 측정한 뒤 비교합니다.")
    run_verification(session)                         # 건너뛰었어도 여기서 반드시 한 번 돈다
    for role, res in (("before", rb), ("after", ra)):
        if any(f in imaging.FATAL_IMAGE_FLAGS for f in res["image_flags"]):
            left = config.MAX_REMEASURE - (len(session.attempts[role]) - 1)
            if left > 0:
                return _err("%s 이미지 측정이 실패 상태입니다. 다른 설정으로 measure_bumps를 다시 호출하세요."
                            % role, 권장_설정=session.verification[role].get("권장 설정"))
    cb, notes_b = check_ids(session, "before")
    ca, notes_a = check_ids(session, "after")
    mode = args.get("mode") if args.get("mode") in ("auto", "paired", "distribution") else "auto"
    cmp_ = matching.compare(rb["bumps"], ra["bumps"],
                            site_before=session.images["before"]["meta"]["site"],
                            site_after=session.images["after"]["meta"]["site"],
                            mode=mode, check_before=cb, check_after=ca)
    cmp_["unit"] = rb["unit"]
    cmp_["image_notes"] = {"before": notes_b, "after": notes_a}
    session.comparison = cmp_

    out = {"비교 방식": {"paired": "1:1 매칭", "distribution": "평균·분포 비교", "none": "비교 불가"}[cmp_["mode"]],
           "방식 선택 이유": cmp_["mode_reason"], "단위": cmp_["unit"],
           "정합": cmp_.get("alignment"),
           "사람 확인 필요": {"before bump": sorted(cb), "after bump": sorted(ca),
                         "before 이미지": notes_b, "after 이미지": notes_a},
           "화면 경계로 제외": cmp_["excluded_border"],
           "bump간 높이 편차": cmp_.get("coplanarity")}
    if cmp_["mode"] == "paired":
        out["짝"] = [{k: v for k, v in r.items()
                     if k in ("before_id", "after_id", "x", "height_before", "height_after", "d_height",
                              "d_height_pct", "d_cap_width_pct", "dome_before", "dome_after",
                              "d_flat_top", "apex_after", "d_area_pct", "check")}
                    | {"이상": [matching.ANOMALY_TEXT[a] for a in r["anomalies"]]}
                    for r in cmp_["pairs"]]
        out["짝 없음"] = cmp_["unmatched"]
        out["변화량 통계"] = cmp_["delta_stats"]
        out["위치에 따른 높이 변화 기울기"] = cmp_["trend_d_height"]
    elif cmp_["mode"] == "distribution":
        out["지표별 분포"] = cmp_["distribution"]
        out["후 이미지 bump"] = cmp_["after_bumps"]
    out["이상 위치"] = cmp_.get("anomalies", [])
    out["판정 기준"] = config.ANOMALY_RULES
    out["다음 단계"] = "read_guide로 원인 해석 가이드를 읽고 write_report로 리포트를 만든다."
    return out


# ── 5. 원인 해석 가이드 ───────────────────────────────────────────────

def read_guide(session, args):
    name = os.path.basename((args.get("name") or "cause_guide").strip()) or "cause_guide"
    if not name.endswith(".md"):
        name += ".md"
    path = os.path.join(config.GUIDES_DIR, name)
    if not os.path.isfile(path):
        have = sorted(f[:-3] for f in os.listdir(config.GUIDES_DIR) if f.endswith(".md")) \
            if os.path.isdir(config.GUIDES_DIR) else []
        return _err("그런 가이드는 없습니다.", 있는_가이드=have)
    with open(path, "r", encoding="utf-8") as f:
        return {"가이드": name, "내용": f.read()}


# ── 6. 리포트 ─────────────────────────────────────────────────────────

def write_report(session, args):
    blocked = _guard_measurable(session)
    if blocked:
        return blocked
    if session.comparison is None:
        return _err("먼저 compare_bumps로 전후 비교를 해야 합니다.")
    summary = (args.get("summary") or "").strip()
    if not summary:
        return _err("summary(요약)가 비어 있습니다.")
    causes = []
    for c in args.get("causes") or []:
        if isinstance(c, dict) and (c.get("cause") or "").strip():
            causes.append({"cause": c["cause"].strip(),
                           "targets": (c.get("targets") or "").strip(),
                           "evidence": (c.get("evidence") or "").strip(),
                           "counter": (c.get("counter_evidence") or "").strip(),
                           "confidence": c.get("confidence") if c.get("confidence") in ("낮음", "중간", "높음")
                           else "낮음"})
    inspections = [str(x).strip() for x in (args.get("next_inspections") or []) if str(x).strip()]
    path = report.build(session, summary, causes, inspections, (args.get("limitations") or "").strip())
    session.report_path = path
    session.report_kind = "report"
    return {"리포트": path, "원인 후보 수": len(causes), "추가 검사 제안 수": len(inspections),
            "안내": "리포트를 만들었습니다. 사용자에게 핵심 요약과 리포트 경로를 알려 주세요."}


def request_reshoot(session, args):
    if session.verdict is None:
        return _err("먼저 check_images로 입력을 확인해야 합니다.")
    if session.verdict["판정"] in (VERDICT_OK, VERDICT_ADJ) and not args.get("force"):
        return _err("입력 판정이 '%s'입니다. 재촬영 요청 대상이 아닙니다." % session.verdict["판정"])
    guidance = [str(x).strip() for x in (args.get("guidance") or []) if str(x).strip()]
    path = report.build_reshoot(session, (args.get("message") or "").strip(), guidance)
    session.report_path = path
    session.report_kind = "reshoot"
    return {"요청서": path, "안내": "재촬영 요청서를 만들었습니다. 사용자에게 사유와 요청서 경로를 알려 주세요."}


# ── 도구 선언 ─────────────────────────────────────────────────────────

_BUMP_FIELDS = (
    "bump 필드: height(높이), body_width(Cu pillar 몸통 폭), cap_width(solder cap 최대 폭), "
    "dome_height(돔 높이. 눌려 평평하면 0에 가깝다), flat_top_ratio(꼭대기 평탄 구간/몸통 폭. 평평할수록 크다), "
    "apex_offset(꼭대기가 중심에서 벗어난 정도/몸통 폭), top_tilt_deg(꼭대기 기울기), area(측면 실루엣 넓이), "
    "flags(의심 표시)")

TOOLS = [
    {
        "name": "check_images",
        "description": "입력 이미지 2장을 확인한다. 파일명으로 전/후를 구분하고, 배율·촬영 각도·대비를 읽어 "
                       "두 장을 비교할 수 있는지 판정한다. 판정은 '비교 가능', '보정 후 비교 가능', "
                       "'재촬영 필요', '확인 불가' 중 하나다. 분석을 시작할 때 가장 먼저 호출한다.",
        "parameters": {"type": "object", "properties": {}},
        "fn": check_images,
    },
    {
        "name": "measure_bumps",
        "description": "이미지 한 장에서 bump를 분할하고 높이·폭·돔 형상을 잰다. 처음에는 image만 주고 "
                       "기본 설정으로 잰다. 재측정할 때만 설정을 바꾼다. " + _BUMP_FIELDS,
        "parameters": {
            "type": "object",
            "properties": {
                "image": {"type": "string", "enum": ["before", "after"]},
                "threshold": {"type": "string", "enum": ["otsu", "triangle", "flatten"],
                              "description": "이진화 방식. flatten은 가로 밝기 기울기를 보정한 뒤 otsu를 쓴다 "
                                             "(한쪽이 밝아 bump를 못 찾을 때)."},
                "threshold_offset": {"type": "integer",
                                     "description": "임계값 이동. +면 전경을 좁게(붙은 bump 분리), -면 넓게(끊긴 bump 연결)."},
                "blur": {"type": "integer", "description": "블러 커널(px). 기본 5. 윤곽이 거칠면 9 정도로 키운다."},
                "close": {"type": "integer", "description": "닫힘 커널(px). 기본 5. 붙으면 줄이고 끊기면 키운다."},
                "polarity": {"type": "string", "enum": ["auto", "bright", "dark"]},
            },
            "required": ["image"],
        },
        "fn": measure_bumps,
    },
    {
        "name": "verify_measurements",
        "description": "측정 결과를 자체 검증한다. 분할 실패(병합·일부만 분할·거친 윤곽·간격 불규칙)와 비정상 "
                       "측정값(이상치, 전/후 불일치)을 찾아 이미지별로 '통과', '재측정 권장'(권장 설정 포함), "
                       "'사람 확인 필요'를 돌려준다. 높이 이상치는 다른 설정으로 다시 쟀을 때 같은 값이 나오면 "
                       "'재현됨'(실제 형상)으로 바뀐다. before와 after를 모두 측정한 뒤, 그리고 재측정한 뒤마다 호출한다.",
        "parameters": {"type": "object", "properties": {}},
        "fn": verify_measurements,
    },
    {
        "name": "compare_bumps",
        "description": "전/후 bump를 비교한다. 같은 위치를 찍은 사진이면 bump를 1:1로 짝지어 변화량을 내고, "
                       "아니면 평균과 분포로 비교한다. bump간 높이 편차, 이상 위치, 위치에 따른 변화 경향도 낸다. "
                       "검증이 끝난 뒤 호출한다.",
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {"type": "string", "enum": ["auto", "paired", "distribution"],
                         "description": "기본 auto. 사용자가 같은 위치인지 아닌지 직접 말했을 때만 지정한다."},
            },
        },
        "fn": compare_bumps,
    },
    {
        "name": "read_guide",
        "description": "원인 해석 가이드를 읽는다. 측정 패턴별 원인 후보와 추가 검사 항목이 적혀 있다. "
                       "원인을 해석하기 전에 cause_guide를 읽는다.",
        "parameters": {"type": "object",
                       "properties": {"name": {"type": "string", "description": "가이드 이름. 기본 cause_guide"}}},
        "fn": read_guide,
    },
    {
        "name": "write_report",
        "description": "분석 리포트(HTML)를 만든다. 비교표, 이상 위치를 표시한 이미지, 판정 기준은 도구가 "
                       "측정값으로 직접 만든다. 요약, 원인 후보, 추가 검사 제안만 인자로 준다. "
                       "원인은 확정이 아닌 추정으로 실린다.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string",
                            "description": "핵심 요약 3~6문장. 무엇이 얼마나 변했는지 수치와 함께."},
                "causes": {
                    "type": "array",
                    "description": "원인 후보. 가능성이 높은 순서. 뒷받침할 측정값이 없으면 빈 배열.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "cause": {"type": "string", "description": "원인 후보 (단정하지 않는 표현)"},
                            "targets": {"type": "string", "description": "해당 bump. 예: '#5' 또는 '전체'"},
                            "evidence": {"type": "string", "description": "근거 측정값 (도구가 돌려준 수치)"},
                            "counter_evidence": {"type": "string", "description": "맞지 않는 측정값이나 한계"},
                            "confidence": {"type": "string", "enum": ["낮음", "중간", "높음"]},
                        },
                        "required": ["cause", "targets", "evidence", "confidence"],
                    },
                },
                "next_inspections": {"type": "array", "items": {"type": "string"},
                                     "description": "추가 검사 제안. 무엇을 확인하면 어떤 원인이 갈리는지."},
                "limitations": {"type": "string", "description": "이 분석의 한계 (선택)"},
            },
            "required": ["summary", "causes", "next_inspections"],
        },
        "fn": write_report,
    },
    {
        "name": "request_reshoot",
        "description": "재촬영(또는 정보 보완) 요청서를 만든다. check_images 판정이 '재촬영 필요' 또는 "
                       "'확인 불가'일 때만 쓴다. 판정 사유는 도구가 요청서에 직접 싣는다.",
        "parameters": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "요청 요지 1~2문장"},
                "guidance": {"type": "array", "items": {"type": "string"},
                             "description": "다시 촬영할 때 맞춰야 할 조건"},
            },
            "required": ["message", "guidance"],
        },
        "fn": request_reshoot,
    },
]


def declarations():
    return [{"name": t["name"], "description": t["description"], "parameters": t["parameters"]}
            for t in TOOLS]


def call(session, name, args):
    for t in TOOLS:
        if t["name"] == name:
            return t["fn"](session, args)
    return _err("그런 이름의 도구는 없습니다.")


def dumps(value):
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)
