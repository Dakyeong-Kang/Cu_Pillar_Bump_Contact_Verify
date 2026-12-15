# -*- coding: utf-8 -*-
"""전후 매칭과 비교.

같은 위치를 찍은 두 장이면 bump를 1:1로 짝지어 변화량을 낸다 (paired).
같은 위치가 아니면 짝짓지 않고 평균과 분포로 비교한다 (distribution).
"""

import math

import numpy as np
from scipy import stats as sstats

from . import config, imaging

ANOMALY_TEXT = {
    "height_drop": "높이 감소 과다",
    "height_rise": "높이 증가",
    "cap_widen": "cap 폭 증가(퍼짐)",
    "flattened": "돔 평탄화",
    "apex_shift": "apex 쏠림",
    "area_drop": "단면적 감소",
    "delta_outlier": "변화량이 다른 bump와 다름",
    "dist_outlier": "후 이미지 안에서 높이가 다른 bump와 동떨어짐",
}


def _usable(bumps):
    return [b for b in bumps if "border" not in b["flags"]]


def _pitch(bumps):
    xs = sorted(b["x"] for b in bumps)
    if len(xs) < 2:
        return None
    return float(np.median(np.diff(xs)))


def _assign(xb, xa, shift, tol):
    """전 이미지 위치에 shift를 더해 후 이미지에서 가장 가까운 bump와 1:1로 잇는다."""
    cand = []
    for i, x in enumerate(xb):
        for j, y in enumerate(xa):
            d = abs(x + shift - y)
            if d <= tol:
                cand.append((d, i, j))
    cand.sort()
    used_b, used_a, pairs = set(), set(), []
    for d, i, j in cand:
        if i in used_b or j in used_a:
            continue
        used_b.add(i)
        used_a.add(j)
        pairs.append((i, j, d))
    return pairs


def align(before, after):
    """화면 이동량을 찾아 짝을 만든다. 반환 (pairs[(i, j)], shift, 허용 오차)."""
    xb = [b["x"] for b in before]
    xa = [b["x"] for b in after]
    pitch = _pitch(before) or _pitch(after)
    width = float(np.median([b["body_width"] for b in before + after]))
    tol = 0.3 * pitch if pitch else width
    best = (0, 0.0, 0.0, [])                   # (짝 수, -|shift|, shift, pairs)
    for x in xb:
        for y in xa:
            shift = y - x
            pairs = _assign(xb, xa, shift, tol)
            key = (len(pairs), -abs(shift))
            if key > best[:2]:
                best = (len(pairs), -abs(shift), shift, pairs)
    pairs = best[3]
    shift = best[2]
    if pairs:                                  # 짝의 중앙값으로 이동량을 다듬고 다시 잇는다
        shift = float(np.median([xa[j] - xb[i] for i, j, _ in pairs]))
        pairs = _assign(xb, xa, shift, tol)
    return sorted((i, j) for i, j, _ in pairs), shift, tol


def _pct(new, old):
    return None if not old else round(100.0 * (new - old) / old, 2)


def _trend(xs, ys):
    """위치에 따른 기울기. 반환 {slope_per_100, r2} — 가로 100단위당 변화."""
    if len(xs) < 4:
        return None
    r = sstats.linregress(xs, ys)
    return {"slope_per_100": round(float(r.slope) * 100.0, 3), "r2": round(float(r.rvalue ** 2), 3)}


def compare(before_bumps, after_bumps, site_before=None, site_after=None, mode="auto",
            check_before=(), check_after=()):
    """전/후 bump를 비교한다.

    check_before / check_after : "사람 확인 필요" bump id. 표에는 남기되 통계·이상 판정에서 뺀다.
    """
    rules = config.ANOMALY_RULES
    before = _usable(before_bumps)
    after = _usable(after_bumps)
    out = {"mode": None, "mode_reason": "", "n_before": len(before), "n_after": len(after),
           "excluded_border": {"before": [b["id"] for b in before_bumps if "border" in b["flags"]],
                               "after": [b["id"] for b in after_bumps if "border" in b["flags"]]},
           "check": {"before": sorted(check_before), "after": sorted(check_after)}}
    if not before or not after:
        out["mode"] = "none"
        out["mode_reason"] = "한쪽 이미지에 쓸 수 있는 bump가 없다"
        return out

    pairs, shift, tol = align(before, after)
    ratio = len(pairs) / float(max(len(before), len(after)))
    pitch = _pitch(before) or _pitch(after)
    out["alignment"] = {"matched": len(pairs), "match_ratio": round(ratio, 2),
                        "shift": round(shift, 2), "tolerance": round(tol, 2)}

    if mode == "paired":
        chosen, reason = "paired", "요청에 따라 1:1 매칭"
    elif mode == "distribution":
        chosen, reason = "distribution", "요청에 따라 분포 비교"
    elif site_before and site_after and site_before != site_after:
        chosen, reason = "distribution", "파일명의 위치가 다르다 (%s / %s)" % (site_before, site_after)
    elif ratio < 0.7:
        chosen, reason = "distribution", "위치 정합률이 낮다 (%.0f%%) — 같은 위치로 보기 어렵다" % (100 * ratio)
    elif site_before and site_after:
        chosen, reason = "paired", "파일명의 위치가 같고(%s) 위치 정합률 %.0f%%" % (site_before, 100 * ratio)
    elif pitch and abs(shift) > 0.5 * pitch:
        chosen, reason = "distribution", "위치 표기가 없고 화면 이동량이 pitch의 절반을 넘는다"
    else:
        chosen, reason = "paired", "위치 표기는 없지만 배열이 겹친다 (정합률 %.0f%%) — 같은 위치로 추정" % (100 * ratio)
    if chosen == "paired" and len(pairs) < 2:
        chosen, reason = "distribution", "짝지어진 bump가 2개 미만"
    out["mode"] = chosen
    out["mode_reason"] = reason

    ok_b = [b for b in before if b["id"] not in check_before]
    ok_a = [b for b in after if b["id"] not in check_after]
    out["before_stats"] = imaging.summarize(ok_b)
    out["after_stats"] = imaging.summarize(ok_a)

    if chosen == "paired":
        _paired(out, before, after, pairs, set(check_before), set(check_after), rules)
    else:
        _distribution(out, ok_b, ok_a, rules)
    return out


def _paired(out, before, after, pairs, check_b, check_a, rules):
    rows = []
    for i, j in pairs:
        b, a = before[i], after[j]
        rows.append({
            "before_id": b["id"], "after_id": a["id"], "x": b["x"],
            "height_before": b["height"], "height_after": a["height"],
            "d_height": round(a["height"] - b["height"], 2),
            "d_height_pct": _pct(a["height"], b["height"]),
            "d_body_width": round(a["body_width"] - b["body_width"], 2),
            "cap_width_before": b["cap_width"], "cap_width_after": a["cap_width"],
            "d_cap_width_pct": _pct(a["cap_width"], b["cap_width"]),
            "dome_before": b["dome_height"], "dome_after": a["dome_height"],
            "flat_before": b["flat_top_ratio"], "flat_after": a["flat_top_ratio"],
            "d_flat_top": round(a["flat_top_ratio"] - b["flat_top_ratio"], 3),
            "apex_after": a["apex_offset"],
            "d_apex": round(a["apex_offset"] - b["apex_offset"], 3),
            "d_area_pct": _pct(a["area"], b["area"]),
            "check": b["id"] in check_b or a["id"] in check_a,
            "anomalies": [],
        })
    matched_b = {before[i]["id"] for i, _ in pairs}
    matched_a = {after[j]["id"] for _, j in pairs}
    out["unmatched"] = {"before": [b["id"] for b in before if b["id"] not in matched_b],
                        "after": [a["id"] for a in after if a["id"] not in matched_a]}

    good = [r for r in rows if not r["check"]]
    dh = np.array([r["d_height"] for r in good], dtype=np.float64)
    med = float(np.median(dh)) if len(dh) else 0.0
    mad = 1.4826 * float(np.median(np.abs(dh - med))) if len(dh) else 0.0
    ref_h = float(np.median([r["height_before"] for r in good])) if good else 1.0
    for r in good:
        an = r["anomalies"]
        if r["d_height_pct"] is not None and r["d_height_pct"] <= -rules["height_drop_pct"]:
            an.append("height_drop")
        if r["d_height_pct"] is not None and r["d_height_pct"] >= rules["height_rise_pct"]:
            an.append("height_rise")
        if r["d_cap_width_pct"] is not None and r["d_cap_width_pct"] >= rules["cap_widen_pct"]:
            an.append("cap_widen")
        if r["d_flat_top"] >= rules["flat_top_increase"]:
            an.append("flattened")
        if abs(r["apex_after"]) >= rules["apex_offset"] and abs(r["d_apex"]) >= rules["apex_offset_change"]:
            an.append("apex_shift")
        if r["d_area_pct"] is not None and r["d_area_pct"] <= -rules["area_drop_pct"]:
            an.append("area_drop")
        if (len(good) >= 4 and not an
                and abs(r["d_height"] - med) > max(rules["robust_z"] * mad, 0.02 * ref_h)):
            an.append("delta_outlier")
    out["pairs"] = rows

    def col(key):
        return [r[key] for r in good if r[key] is not None]

    out["delta_stats"] = {k: imaging.stats(col(k)) for k in
                          ("d_height", "d_height_pct", "d_cap_width_pct", "d_flat_top", "d_area_pct")}
    hb = [r["height_before"] for r in good]
    ha = [r["height_after"] for r in good]
    out["coplanarity"] = {            # bump간 높이 편차 (짝지어진 정상 bump 기준)
        "before": {"range": _r(np.ptp(hb)), "std": _r(np.std(hb, ddof=1))} if len(hb) > 1 else None,
        "after": {"range": _r(np.ptp(ha)), "std": _r(np.std(ha, ddof=1))} if len(ha) > 1 else None,
    }
    out["trend_d_height"] = _trend([r["x"] for r in good], [r["d_height"] for r in good])
    if out["trend_d_height"]:
        out["trend_d_height"]["significant"] = out["trend_d_height"]["r2"] >= rules["trend_r2"]
    out["anomalies"] = [{"before_id": r["before_id"], "after_id": r["after_id"],
                         "types": [ANOMALY_TEXT[a] for a in r["anomalies"]]}
                        for r in rows if r["anomalies"]]


def _r(v):
    return round(float(v), 3)


def _distribution(out, before, after, rules):
    table = {}
    for m in imaging.METRICS:
        vb = [b[m] for b in before]
        va = [a[m] for a in after]
        row = {"before": imaging.stats(vb), "after": imaging.stats(va)}
        if vb and va:
            mb, ma = float(np.mean(vb)), float(np.mean(va))
            row["d_mean"] = round(ma - mb, 3)
            row["d_mean_pct"] = _pct(ma, mb) if m not in ("apex_offset",) else None
            if len(vb) >= 3 and len(va) >= 3 and (np.std(vb) > 0 or np.std(va) > 0):
                p = float(sstats.ttest_ind(va, vb, equal_var=False).pvalue)
                row["welch_p"] = None if math.isnan(p) else round(p, 4)
        table[m] = row
    out["distribution"] = table
    hb = out["before_stats"].get("height") if out["before_stats"] else None
    ha = out["after_stats"].get("height") if out["after_stats"] else None
    out["coplanarity"] = {
        "before": {"range": hb["range"], "std": hb["std"]} if hb else None,
        "after": {"range": ha["range"], "std": ha["std"]} if ha else None,
    }
    # 집단 전체의 이동은 위 표가 말한다. 이상 위치는 후 이미지 안에서 혼자 동떨어진 bump만 꼽는다.
    anomalies = []
    if len(after) >= 4 and hb:
        heights = np.array([a["height"] for a in after], dtype=np.float64)
        med = float(np.median(heights))
        mad = 1.4826 * float(np.median(np.abs(heights - med)))
        for a in after:
            if abs(a["height"] - med) > max(rules["robust_z"] * mad, 0.03 * med):
                anomalies.append({"after_id": a["id"], "types": [ANOMALY_TEXT["dist_outlier"]],
                                  "height": a["height"], "vs_after_median_pct": _pct(a["height"], med),
                                  "vs_before_mean_pct": _pct(a["height"], hb["mean"])})
    out["anomalies"] = anomalies
    out["after_bumps"] = [{"id": a["id"], "height": a["height"], "cap_width": a["cap_width"],
                           "flat_top_ratio": a["flat_top_ratio"], "apex_offset": a["apex_offset"]}
                          for a in after]
