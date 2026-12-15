# -*- coding: utf-8 -*-
"""리포트(HTML) 생성.

표·이미지·판정 기준은 Session에 쌓인 측정값으로 만든다. LLM이 쓴 글은
요약, 원인 후보, 추가 검사 제안, 한계뿐이고 전부 escape해서 싣는다.
결과물은 파일 하나(report.html)로 열리도록 이미지를 안에 넣는다.
"""

import base64
import csv
import datetime
import html
import json
import math
import os

import cv2

from . import config, imaging, matching

esc = html.escape


def _fmt(v, n=2, signed=False):
    if v is None:
        return "–"
    return ("%+.*f" if signed else "%.*f") % (n, v)


def _unit(u):
    return "µm" if u == "um" else "px"


def _b64(img, quality=88):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ── 표시 ──────────────────────────────────────────────────────────────

def _marks(session):
    """리포트용 표시. 반환 (before marks, after marks)."""
    cmp_ = session.comparison
    rb, ra = session.result("before"), session.result("after")
    mb, ma = {}, {}
    for res, marks in ((rb, mb), (ra, ma)):
        for b in res["bumps"]:
            if "border" in b["flags"]:
                marks[b["id"]] = {"kind": "excluded", "label": "EXCL"}
    for i in cmp_["check"]["before"]:
        mb[i] = {"kind": "check", "label": "CHECK"}
    for i in cmp_["check"]["after"]:
        ma[i] = {"kind": "check", "label": "CHECK"}
    u = "um" if cmp_["unit"] == "um" else "px"
    if cmp_["mode"] == "paired":
        for r in cmp_["pairs"]:
            if r["anomalies"]:
                mb.setdefault(r["before_id"], {"kind": "anomaly", "label": ""})
                ma.setdefault(r["after_id"], {"kind": "anomaly", "label": "%+.1f%s" % (r["d_height"], u)})
        for i in cmp_["unmatched"]["before"]:
            mb.setdefault(i, {"kind": "check", "label": "NO PAIR"})
        for i in cmp_["unmatched"]["after"]:
            ma.setdefault(i, {"kind": "check", "label": "NO PAIR"})
    elif cmp_["mode"] == "distribution":
        for an in cmp_["anomalies"]:
            ma.setdefault(an["after_id"], {"kind": "anomaly", "label": "%+.0f%%" % an["vs_before_mean_pct"]})
    return mb, ma


# ── 차트 ──────────────────────────────────────────────────────────────

def _ticks(lo, hi, target=5):
    """보기 좋은 눈금."""
    raw = max(hi - lo, 1e-6) / target
    mag = 10 ** math.floor(math.log10(raw))
    step = min((1, 2, 2.5, 5, 10), key=lambda m: abs(m * mag - raw)) * mag
    v = step * math.floor(lo / step)
    ticks = [round(v, 6)]
    while ticks[-1] < hi:                      # 데이터가 양 끝 눈금 안에 들어오게 한다
        v += step
        ticks.append(round(v, 6))
    if len(ticks) < 2:
        ticks.append(round(v + step, 6))
    return ticks


def _dumbbell(cmp_, unit):
    """bump별 전→후 높이 (dumbbell). 한 색의 두 단계: 옅음=전, 짙음=후."""
    rows = cmp_["pairs"]
    if not rows:
        return ""
    vals = [r["height_before"] for r in rows] + [r["height_after"] for r in rows]
    ticks = _ticks(min(vals), max(vals))
    lo, hi = ticks[0], ticks[-1]
    w, h = 760, 280
    ml, mr, mt, mb = 52, 20, 18, 46
    pw, ph = w - ml - mr, h - mt - mb
    n = len(rows)
    step = pw / float(n)

    def y(v):
        return mt + ph * (1 - (v - lo) / (hi - lo))

    parts = ['<svg class="chart" viewBox="0 0 %d %d" role="img" aria-label="bump별 전후 높이">' % (w, h)]
    for t in ticks:
        parts.append('<line class="grid" x1="%d" x2="%d" y1="%.1f" y2="%.1f"/>' % (ml, w - mr, y(t), y(t)))
        parts.append('<text class="tick" x="%d" y="%.1f" text-anchor="end">%g</text>' % (ml - 8, y(t) + 4, t))
    parts.append('<text class="axis-title" x="%d" y="%d">높이 (%s)</text>' % (ml, mt - 5, unit))
    for i, r in enumerate(rows):
        x = ml + step * (i + 0.5)
        yb, ya = y(r["height_before"]), y(r["height_after"])
        state = "확인 필요" if r["check"] else ("이상" if r["anomalies"] else "")
        tip = "#%d → #%d|전 %s %s|후 %s %s|변화 %s %s (%s%%)%s" % (
            r["before_id"], r["after_id"], _fmt(r["height_before"]), unit, _fmt(r["height_after"]), unit,
            _fmt(r["d_height"], 2, True), unit, _fmt(r["d_height_pct"], 1, True),
            ("|" + state) if state else "")
        parts.append('<g class="pt" tabindex="0" data-tip="%s">' % esc(tip, quote=True))
        parts.append('<rect class="hit" x="%.1f" y="%d" width="%.1f" height="%d"/>' % (x - step / 2, mt, step, ph))
        parts.append('<line class="link%s" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>'
                     % (" dashed" if r["check"] else "", x, x, yb, ya))
        parts.append('<circle class="dot before%s" cx="%.1f" cy="%.1f" r="6"/>' % (" hollow" if r["check"] else "", x, yb))
        parts.append('<circle class="dot after%s" cx="%.1f" cy="%.1f" r="6"/>' % (" hollow" if r["check"] else "", x, ya))
        if r["anomalies"] and not r["check"]:          # 이상 bump만 값 라벨을 붙인다
            parts.append('<text class="val" x="%.1f" y="%.1f">%s</text>'
                         % (x + 10, ya + 4, _fmt(r["d_height"], 1, True)))
        parts.append('</g>')
        name = "#%d" % r["before_id"] if r["before_id"] == r["after_id"] else "#%d→#%d" % (r["before_id"], r["after_id"])
        parts.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (x, h - mb + 18, name))
        if state:
            parts.append('<text class="state" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (x, h - mb + 34, state))
    parts.append('</svg>')
    legend = ('<div class="legend"><span><i class="sw before"></i>전 (before)</span>'
              '<span><i class="sw after"></i>후 (after)</span>'
              '<span><i class="sw hollow"></i>빈 원 = 사람 확인 필요 (통계 제외)</span></div>')
    return '<div class="viz">%s%s<div class="tip" hidden></div></div>' % (legend, "".join(parts))


def _strip(session, cmp_, unit):
    """평균·분포 비교용. 전/후 bump 높이를 한 줄씩 점으로 찍는다."""
    cb, ca = set(cmp_["check"]["before"]), set(cmp_["check"]["after"])
    groups = []
    for role, label, chk in (("before", "전 (before)", cb), ("after", "후 (after)", ca)):
        pts = [(b["id"], b["height"]) for b in session.result(role)["bumps"]
               if "border" not in b["flags"] and b["id"] not in chk]
        groups.append((role, label, pts))
    vals = [v for _, _, pts in groups for _, v in pts]
    if not vals:
        return ""
    ticks = _ticks(min(vals), max(vals))
    lo, hi = ticks[0], ticks[-1]
    w, h = 760, 190
    ml, mr, mt, mb = 96, 24, 26, 40
    pw, ph = w - ml - mr, h - mt - mb

    def x(v):
        return ml + pw * (v - lo) / (hi - lo)

    parts = ['<svg class="chart" viewBox="0 0 %d %d" role="img" aria-label="전후 높이 분포">' % (w, h)]
    for t in ticks:
        parts.append('<line class="grid" x1="%.1f" x2="%.1f" y1="%d" y2="%d"/>' % (x(t), x(t), mt, h - mb))
        parts.append('<text class="tick" x="%.1f" y="%d" text-anchor="middle">%g</text>' % (x(t), h - mb + 18, t))
    parts.append('<text class="axis-title" x="%d" y="%d" text-anchor="end">높이 (%s)</text>' % (w - mr, h - 6, unit))
    for gi, (role, label, pts) in enumerate(groups):
        cy = mt + ph * (gi + 0.5) / 2.0
        parts.append('<text class="tick" x="%d" y="%.1f" text-anchor="end">%s</text>' % (ml - 12, cy + 4, label))
        if pts:
            mean = sum(v for _, v in pts) / len(pts)
            parts.append('<line class="ref" x1="%.1f" x2="%.1f" y1="%.1f" y2="%.1f"/>' % (x(mean), x(mean), cy - 22, cy + 22))
            parts.append('<text class="val" x="%.1f" y="%.1f" text-anchor="middle">평균 %s</text>' % (x(mean), cy - 27, _fmt(mean)))
        for bid, v in pts:
            tip = "%s #%d|높이 %s %s" % (label, bid, _fmt(v), unit)
            parts.append('<g class="pt" tabindex="0" data-tip="%s"><circle class="hit" cx="%.1f" cy="%.1f" r="12"/>'
                         '<circle class="dot %s" cx="%.1f" cy="%.1f" r="6"/></g>' % (esc(tip, quote=True), x(v), cy, role, x(v), cy))
    parts.append('</svg>')
    return '<div class="viz">%s<div class="tip" hidden></div></div>' % "".join(parts)


# ── 조각 ──────────────────────────────────────────────────────────────

def _badge(kind, text):
    icon = {"good": "✓", "warn": "!", "crit": "✕", "mute": "–"}[kind]
    return '<span class="badge %s"><b>%s</b>%s</span>' % (kind, icon, esc(text))


def _verdict_badge(v):
    kind = {"비교 가능": "good", "보정 후 비교 가능": "warn"}.get(v, "crit")
    return _badge(kind, v)


def _tile(label, value, sub=""):
    return ('<div class="tile"><div class="tl">%s</div><div class="tv">%s</div><div class="ts">%s</div></div>'
            % (esc(label), value, sub))


def _input_table(session):
    rows = []
    for role, name in (("before", "전"), ("after", "후")):
        info = session.verdict["이미지"].get(role)
        if not info:
            continue
        rows.append("<tr><th>%s</th>%s</tr>" % (name, "".join(
            "<td>%s</td>" % esc(str(info[k]) if info[k] is not None else "–")
            for k in ("파일", "크기(px)", "배율", "각도(°)", "위치", "um/px", "스케일 출처", "대비", "선명도"))))
    if not rows:
        files = session.verdict["이미지"].get("파일") or [os.path.basename(f) for f in session.files]
        return "<p>입력 파일: %s</p>" % esc(", ".join(files) or "없음")
    head = "".join("<th>%s</th>" % k for k in
                   ("", "파일", "크기(px)", "배율", "각도(°)", "위치", "um/px", "스케일 출처", "대비", "선명도"))
    return '<div class="scroll"><table><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>' % (head, "".join(rows))


def _paired_table(cmp_, unit):
    head = ("bump<br>전→후", "높이 전", "높이 후", "Δ높이", "Δ%", "cap 폭<br>전→후 (Δ%)", "돔 높이<br>전→후",
            "평탄 비율<br>전→후", "apex 치우침<br>(후)", "단면적 Δ%", "판정")
    body = []
    for r in cmp_["pairs"]:
        if r["check"]:
            state = _badge("warn", "사람 확인 필요")
        elif r["anomalies"]:
            state = _badge("crit", "이상") + " " + esc(", ".join(matching.ANOMALY_TEXT[a] for a in r["anomalies"]))
        else:
            state = _badge("good", "정상 범위")
        body.append("<tr%s><th>#%d → #%d</th><td>%s</td><td>%s</td><td>%s</td><td>%s</td>"
                    "<td>%s → %s (%s)</td><td>%s → %s</td><td>%s → %s</td><td>%s</td><td>%s</td><td class='l'>%s</td></tr>" % (
                        ' class="chk"' if r["check"] else "",
                        r["before_id"], r["after_id"], _fmt(r["height_before"]), _fmt(r["height_after"]),
                        _fmt(r["d_height"], 2, True), _fmt(r["d_height_pct"], 1, True),
                        _fmt(r["cap_width_before"]), _fmt(r["cap_width_after"]), _fmt(r["d_cap_width_pct"], 1, True),
                        _fmt(r["dome_before"]), _fmt(r["dome_after"]),
                        _fmt(r["flat_before"]), _fmt(r["flat_after"]),
                        _fmt(r["apex_after"], 3, True), _fmt(r["d_area_pct"], 1, True), state))
    for role, name in (("before", "전"), ("after", "후")):
        for i in cmp_["unmatched"][role]:
            body.append("<tr class='chk'><th>%s #%d</th><td colspan='9' class='l'>상대 이미지에서 짝을 찾지 못함</td>"
                        "<td class='l'>%s</td></tr>" % (name, i, _badge("warn", "사람 확인 필요")))
    ds = cmp_["delta_stats"]
    foot = ""
    if ds.get("d_height"):
        foot = ("<tfoot><tr><th>평균 (n=%d)</th><td></td><td></td><td>%s</td><td>%s</td><td>%s</td><td></td>"
                "<td>%s</td><td></td><td>%s</td><td></td></tr></tfoot>" % (
                    ds["d_height"]["n"], _fmt(ds["d_height"]["mean"], 2, True),
                    _fmt(ds["d_height_pct"]["mean"], 1, True) if ds.get("d_height_pct") else "–",
                    _fmt(ds["d_cap_width_pct"]["mean"], 1, True) + "%" if ds.get("d_cap_width_pct") else "–",
                    "Δ " + _fmt(ds["d_flat_top"]["mean"], 2, True) if ds.get("d_flat_top") else "–",
                    _fmt(ds["d_area_pct"]["mean"], 1, True) if ds.get("d_area_pct") else "–"))
    return ('<div class="scroll"><table class="num"><thead><tr>%s</tr></thead><tbody>%s</tbody>%s</table></div>'
            '<p class="note">길이 단위 %s. Δ는 후 − 전. 평균은 "사람 확인 필요"와 화면 경계 bump를 뺀 값.</p>'
            % ("".join("<th>%s</th>" % h for h in head), "".join(body), foot, unit))


_METRIC_NAME = {"height": "높이", "body_width": "몸통 폭", "cap_width": "cap 폭", "dome_height": "돔 높이",
                "flat_top_ratio": "평탄 비율", "apex_offset": "apex 치우침", "area": "단면적"}


def _dist_table(cmp_, unit):
    body = []
    for m in imaging.METRICS:
        row = cmp_["distribution"].get(m) or {}
        b, a = row.get("before"), row.get("after")
        p = row.get("welch_p")
        body.append("<tr><th>%s</th><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % (
            _METRIC_NAME[m],
            "%s ± %s" % (_fmt(b["mean"]), _fmt(b["std"])) if b else "–",
            "%s ~ %s" % (_fmt(b["min"]), _fmt(b["max"])) if b else "–",
            "%s ± %s" % (_fmt(a["mean"]), _fmt(a["std"])) if a else "–",
            "%s ~ %s" % (_fmt(a["min"]), _fmt(a["max"])) if a else "–",
            _fmt(row.get("d_mean"), 2, True), _fmt(row.get("d_mean_pct"), 1, True),
            ("&lt; 0.001" if p is not None and p < 0.001 else _fmt(p, 3)),
            "%d / %d" % (b["n"] if b else 0, a["n"] if a else 0)))
    head = ("지표", "전 평균 ± 표준편차", "전 범위", "후 평균 ± 표준편차", "후 범위", "Δ평균", "Δ%", "Welch p", "n (전/후)")
    return ('<div class="scroll"><table class="num"><thead><tr>%s</tr></thead><tbody>%s</tbody></table></div>'
            '<p class="note">길이 단위 %s. 같은 bump를 짝지은 것이 아니므로 개별 bump의 변화량은 알 수 없다. '
            'Welch p는 두 집단 평균 차이에 대한 참고값이며 n이 작으면 믿기 어렵다.</p>'
            % ("".join("<th>%s</th>" % h for h in head), "".join(body), unit))


def _coplanarity(cmp_, unit):
    cp = cmp_.get("coplanarity") or {}
    b, a = cp.get("before"), cp.get("after")
    if not b or not a:
        return ""
    rows = "".join("<tr><th>%s</th><td>%s</td><td>%s</td><td>%s</td></tr>" % (
        name, _fmt(b[k], 2), _fmt(a[k], 2), _fmt(a[k] - b[k], 2, True))
        for k, name in (("range", "최대 − 최소"), ("std", "표준편차")))
    trend = cmp_.get("trend_d_height")
    extra = ""
    if trend:
        extra = ('<p class="note">위치에 따른 Δ높이 기울기: 가로 100%s당 %s %s, R² %s — %s</p>' % (
            unit, _fmt(trend["slope_per_100"], 2, True), unit, _fmt(trend["r2"], 2),
            "한쪽으로 갈수록 변화가 커지는 경향이 있다" if trend.get("significant") else "뚜렷한 방향성은 없다"))
    return ('<table class="num narrow"><thead><tr><th>bump간 높이 편차 (%s)</th><th>전</th><th>후</th><th>변화</th></tr></thead>'
            '<tbody>%s</tbody></table>%s' % (unit, rows, extra))


def _verification(session):
    out = []
    for role, name in (("before", "전 이미지"), ("after", "후 이미지")):
        attempts = session.attempts[role]
        if not attempts:
            continue
        entry = session.verification.get(role) or {}
        rows = []
        for i, a in enumerate(attempts):
            changed = {k: v for k, v in a["params"].items() if v != imaging.DEFAULT_PARAMS[k]}
            flags = [imaging.IMAGE_FLAG_TEXT[f] for f in a["image_flags"]]
            flagged = ["#%d %s" % (b["id"], "/".join(f for f in b["flags"] if f != "border"))
                       for b in a["bumps"] if [f for f in b["flags"] if f != "border"]]
            rows.append("<tr><th>%d%s</th><td class='l'>%s</td><td>%d</td><td class='l'>%s</td></tr>" % (
                i + 1, " (채택)" if i == session.adopted[role] else "",
                esc(", ".join("%s=%s" % kv for kv in changed.items()) or "기본 설정"),
                len(a["bumps"]), esc("; ".join(flags + flagged) or "없음")))
        items = "".join("<li>%s <b>%s</b> — %s</li>" % (
            _badge("good" if i["상태"] == "재현됨" else "warn", i["상태"] if i["상태"] == "재현됨" else "사람 확인 필요"),
            esc(i["대상"]), esc(i["내용"])) for i in entry.get("항목", []))
        out.append('<h3>%s</h3><table class="narrow"><thead><tr><th>시도</th><th>설정</th><th>bump 수</th>'
                   '<th>의심 표시</th></tr></thead><tbody>%s</tbody></table>%s' % (
                       name, "".join(rows), ("<ul class='plain'>%s</ul>" % items) if items else
                       "<p class='note'>남은 의심 없음.</p>"))
    return "".join(out)


CSS = """
:root{color-scheme:light;--plane:#f9f9f9;--surface:#fff;--ink:#191919;--ink2:#666;--grid:#e7e7e7;--axis:#c2c2c2;
--border:rgba(11,11,11,.10);--before:#84b9f3;--after:#1b64be;--good:#0aac23;--warn:#fbb315;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--plane:#0b0b0b;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--before:#1757ac;--after:#6aabf1}}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI","Malgun Gothic",sans-serif}
main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin:0 0 12px}h3{font-size:15px;margin:18px 0 8px}
.meta{color:var(--ink2);font-size:13px;margin-bottom:18px}
section{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:20px 22px;margin:16px 0}
p{margin:0 0 10px}.note{color:var(--ink2);font-size:13px;margin-top:8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-top:14px}
.tile{border:1px solid var(--border);border-radius:8px;padding:10px 12px}
.tl{color:var(--ink2);font-size:12px}.tv{font-size:20px;font-weight:600;line-height:1.3}.ts{color:var(--ink2);font-size:12px}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:12.5px;white-space:nowrap}
.badge b{display:inline-flex;align-items:center;justify-content:center;width:16px;height:16px;border-radius:50%;font-size:11px;color:#fff}
.badge.good b{background:var(--good)}.badge.warn b{background:var(--warn);color:#0b0b0b}.badge.crit b{background:var(--crit)}
.badge.mute b{background:var(--axis)}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{padding:7px 9px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
table.num td{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
table.num td.l,td.l{text-align:left;white-space:normal}
thead th{color:var(--ink2);font-weight:600;font-size:12.5px;border-bottom:1px solid var(--axis)}
tfoot th,tfoot td{font-weight:600;border-top:1px solid var(--axis);border-bottom:0}
tr.chk td,tr.chk th{color:var(--ink2)}
table.narrow{width:auto;min-width:420px}
figure{margin:0 0 16px}figure img{width:100%;height:auto;border-radius:6px;display:block}
figcaption{font-size:13px;color:var(--ink2);margin-top:6px}
.keys{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--ink2);margin-bottom:12px}
.keys i{display:inline-block;width:14px;height:10px;border:2px solid;margin-right:5px;vertical-align:-1px}
.cause{border:1px solid var(--border);border-radius:8px;padding:12px 14px;margin:10px 0}
.cause h3{margin:0 0 6px;font-size:15px}.cause dl{display:grid;grid-template-columns:92px 1fr;gap:4px 10px;margin:0;font-size:14px}
.cause dt{color:var(--ink2)}.cause dd{margin:0}
.callout{border-left:3px solid var(--axis);padding:8px 12px;background:var(--plane);font-size:14px;margin-bottom:12px}
ul{margin:0;padding-left:20px}ul.plain{list-style:none;padding:0;margin-top:8px}ul.plain li{margin:4px 0;font-size:14px}
.viz{position:relative;margin:14px 0 4px}.chart{width:100%;height:auto;display:block}
.grid{stroke:var(--grid);stroke-width:1}.tick,.axis-title,.state{fill:var(--ink2);font-size:12px}
.state{font-size:11.5px}.val{fill:var(--ink);font-size:12px;font-weight:600}
.link{stroke:var(--axis);stroke-width:2;stroke-linecap:round}.link.dashed{stroke-dasharray:4 4}
.ref{stroke:var(--ink2);stroke-width:1.5;stroke-dasharray:6 4}
.dot{stroke:var(--surface);stroke-width:2}.dot.before{fill:var(--before)}.dot.after{fill:var(--after)}
.dot.hollow{fill:var(--surface);stroke-width:2}.dot.before.hollow{stroke:var(--before)}.dot.after.hollow{stroke:var(--after)}
.hit{fill:transparent}.pt{outline:none}.pt:hover .dot,.pt:focus .dot{r:7.5}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:13px;color:var(--ink2);margin-bottom:6px}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.sw.before{background:var(--before)}.sw.after{background:var(--after)}.sw.hollow{border:2px solid var(--after)}
.tip{position:absolute;pointer-events:none;background:var(--ink);color:var(--surface);font-size:12.5px;line-height:1.5;
padding:6px 9px;border-radius:6px;white-space:nowrap;z-index:2}
@media print{body{background:#fff}section{break-inside:avoid}}
"""

JS = """
document.querySelectorAll('.viz').forEach(function(viz){
  var tip=viz.querySelector('.tip');
  function show(g){
    tip.innerHTML='';
    g.dataset.tip.split('|').forEach(function(line,i){var d=document.createElement('div');d.textContent=line;
      if(i===0)d.style.fontWeight='600';tip.appendChild(d);});
    tip.hidden=false;
    var a=g.querySelector('.dot').getBoundingClientRect(),b=viz.getBoundingClientRect();
    var x=a.left-b.left+a.width/2+12,y=a.top-b.top-10;
    if(x+tip.offsetWidth>b.width)x=a.left-b.left-tip.offsetWidth-12;
    tip.style.left=Math.max(0,x)+'px';tip.style.top=Math.max(0,y)+'px';
  }
  viz.querySelectorAll('.pt').forEach(function(g){
    g.addEventListener('mouseenter',function(){show(g)});g.addEventListener('focus',function(){show(g)});
    g.addEventListener('mouseleave',function(){tip.hidden=true});g.addEventListener('blur',function(){tip.hidden=true});
  });
});
"""


def _page(title, body):
    return ("<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'><title>%s</title>"
            "<style>%s</style></head><body><main>%s</main><script>%s</script></body></html>"
            % (esc(title), CSS, body, JS))


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


# ── 분석 리포트 ───────────────────────────────────────────────────────

def build(session, summary, causes, inspections, limitations):
    cmp_ = session.comparison
    unit = _unit(cmp_["unit"])
    rb, ra = session.result("before"), session.result("after")
    mb, ma = _marks(session)
    img_b = imaging.draw_overlay(session.images["before"]["gray"], rb, mb)
    img_a = imaging.draw_overlay(session.images["after"]["gray"], ra, ma)
    imaging.imwrite(os.path.join(session.run_dir, "annotated_before.png"), img_b)
    imaging.imwrite(os.path.join(session.run_dir, "annotated_after.png"), img_a)

    n_check = (len(cmp_["check"]["before"]) + len(cmp_["check"]["after"])
               + sum(len(v) for v in cmp_["image_notes"].values()))
    if cmp_["mode"] == "paired":                    # 짝 없는 bump도 확인 대상. 이미 센 것은 빼고 센다
        n_check += len(set(cmp_["unmatched"]["before"]) - set(cmp_["check"]["before"]))
        n_check += len(set(cmp_["unmatched"]["after"]) - set(cmp_["check"]["after"]))
    n_anom = len(cmp_.get("anomalies") or [])
    mode_name = {"paired": "1:1 매칭", "distribution": "평균·분포 비교", "none": "비교 불가"}[cmp_["mode"]]

    # 헤더 수치
    tiles = [_tile("비교 방식", esc(mode_name)),
             _tile("유효 bump (전 / 후)", "%d / %d" % (cmp_["n_before"], cmp_["n_after"]))]
    if cmp_["mode"] == "paired" and cmp_["delta_stats"].get("d_height"):
        d = cmp_["delta_stats"]
        tiles.append(_tile("평균 높이 변화", "%s %s" % (_fmt(d["d_height"]["mean"], 2, True), unit),
                           "%s%%" % _fmt(d["d_height_pct"]["mean"], 1, True)))
    elif cmp_["mode"] == "distribution" and cmp_["distribution"]["height"].get("d_mean") is not None:
        row = cmp_["distribution"]["height"]
        tiles.append(_tile("평균 높이 차이", "%s %s" % (_fmt(row["d_mean"], 2, True), unit),
                           "%s%%" % _fmt(row.get("d_mean_pct"), 1, True)))
    cp = cmp_.get("coplanarity") or {}
    if cp.get("before") and cp.get("after"):
        tiles.append(_tile("bump간 높이 편차 (최대−최소)",
                           "%s → %s %s" % (_fmt(cp["before"]["range"]), _fmt(cp["after"]["range"]), unit)))
    tiles.append(_tile("이상 위치", "%d곳" % n_anom))
    tiles.append(_tile("사람 확인 필요", "%d건" % n_check))

    parts = []
    parts.append("<h1>Cu pillar bump contact 전/후 분석 리포트</h1>")
    parts.append('<div class="meta">%s · 전: %s · 후: %s · 입력 판정 %s</div>' % (
        _now(), esc(session.images["before"]["name"]), esc(session.images["after"]["name"]),
        _verdict_badge(session.verdict["판정"])))

    parts.append("<section><h2>요약</h2><p>%s</p><div class='tiles'>%s</div></section>"
                 % (esc(summary).replace("\n", "<br>"), "".join(tiles)))

    # 이상 위치 이미지
    keys = ('<div class="keys"><span><i style="border-color:#3caa3c"></i>정상 범위</span>'
            '<span><i style="border-color:#dc2828"></i>이상 위치 (라벨 = Δ높이)</span>'
            '<span><i style="border-color:#ff9600"></i>사람 확인 필요 (CHECK / NO PAIR)</span>'
            '<span><i style="border-color:#969696"></i>화면 경계로 제외 (EXCL)</span>'
            '<span>하늘색 선 = 기준선(기판 표면), ▽ = 꼭대기</span></div>')
    parts.append("<section><h2>이상 위치 표시 이미지</h2>%s"
                 "<figure><img src='%s' alt='전 이미지 표시'><figcaption>전 (before) — %s</figcaption></figure>"
                 "<figure><img src='%s' alt='후 이미지 표시'><figcaption>후 (after) — %s</figcaption></figure></section>"
                 % (keys, _b64(img_b), esc(session.images["before"]["name"]),
                    _b64(img_a), esc(session.images["after"]["name"])))

    # 비교표
    sec = ["<section><h2>전후 비교표</h2>",
           "<p>비교 방식: <b>%s</b> — %s</p>" % (esc(mode_name), esc(cmp_["mode_reason"]))]
    if cmp_["mode"] == "paired":
        sec.append(_dumbbell(cmp_, unit))
        sec.append(_paired_table(cmp_, unit))
    elif cmp_["mode"] == "distribution":
        sec.append(_strip(session, cmp_, unit))
        sec.append(_dist_table(cmp_, unit))
    else:
        sec.append("<p>%s</p>" % _badge("crit", "측정 실패로 비교하지 못했습니다. 사람 확인이 필요합니다."))
    sec.append(_coplanarity(cmp_, unit))
    for role, name in (("before", "전"), ("after", "후")):
        for note in cmp_["image_notes"][role]:
            sec.append("<p>%s %s 이미지 전체 — %s</p>" % (_badge("warn", "사람 확인 필요"), name, esc(note)))
    sec.append("</section>")
    parts.append("".join(sec))

    # 원인 해석
    sec = ["<section><h2>원인 해석 (추정)</h2>",
           '<div class="callout">아래는 측정값을 근거로 한 <b>원인 후보</b>이며 확정이 아닙니다. '
           '확정하려면 "추가 검사 제안"의 확인이 필요합니다.</div>']
    if causes:
        for i, c in enumerate(causes):
            sec.append('<div class="cause"><h3>후보 %d (추정) — %s</h3><dl>'
                       '<dt>대상</dt><dd>%s</dd><dt>근거 측정값</dt><dd>%s</dd>%s'
                       '<dt>가능성</dt><dd>%s</dd></dl></div>' % (
                           i + 1, esc(c["cause"]), esc(c["targets"] or "–"), esc(c["evidence"] or "–"),
                           ("<dt>반대 근거·한계</dt><dd>%s</dd>" % esc(c["counter"])) if c["counter"] else "",
                           esc(c["confidence"])))
    else:
        sec.append("<p>측정값으로 뒷받침되는 원인 후보가 없습니다.</p>")
    sec.append("</section>")
    parts.append("".join(sec))

    if inspections:
        parts.append("<section><h2>추가 검사 제안</h2><ul>%s</ul></section>"
                     % "".join("<li>%s</li>" % esc(x) for x in inspections))

    parts.append("<section><h2>자체 검증 기록</h2>"
                 "<p class='note'>분할 실패나 비정상 값이 보이면 설정을 바꿔 다시 측정했고(이미지당 최대 %d회), "
                 "그래도 풀리지 않은 항목은 '사람 확인 필요'로 남겼습니다.</p>%s</section>"
                 % (config.MAX_REMEASURE, _verification(session)))

    warn = "".join("<li>%s</li>" % esc(w) for w in session.verdict["경고"])
    parts.append("<section><h2>입력 확인</h2>%s%s</section>"
                 % (_input_table(session), ("<ul class='plain'>%s</ul>" % warn) if warn else ""))

    r = config.ANOMALY_RULES
    lim = ["이미지는 측면(profile) 2D 윤곽으로 측정했습니다. 화면 깊이 방향의 변형은 보이지 않습니다.",
           "이상 판정 기준(예시값): 높이 감소 ≥ %g%%, 높이 증가 ≥ %g%%, cap 폭 증가 ≥ %g%%, 평탄 비율 증가 ≥ %g, "
           "apex 치우침 ≥ %g, 단면적 감소 ≥ %g%%. 공정 spec에 맞게 config.py에서 바꿉니다."
           % (r["height_drop_pct"], r["height_rise_pct"], r["cap_widen_pct"], r["flat_top_increase"],
              r["apex_offset"], r["area_drop_pct"])]
    if cmp_["unit"] == "um":
        lim.append("길이 환산: 전 %s, 후 %s. 환산 기준이 장비와 다르면 절대값(µm)은 달라지지만 전/후 상대 비교는 유지됩니다."
                   % (session.images["before"]["scale_source"], session.images["after"]["scale_source"]))
    if limitations:
        lim.append(limitations)
    parts.append("<section><h2>판정 기준과 한계</h2><ul>%s</ul></section>"
                 % "".join("<li>%s</li>" % esc(x) for x in lim))

    path = os.path.join(session.run_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_page("Cu pillar bump 전/후 분석 리포트", "".join(parts)))
    _write_data(session, summary, causes, inspections, limitations)
    return path


def _write_data(session, summary, causes, inspections, limitations):
    """표로 다시 쓸 수 있게 측정값을 CSV·JSON으로도 남긴다."""
    cmp_ = session.comparison
    cols = ["image", "id", "x", "height", "body_width", "cap_width", "dome_height", "flat_top_ratio",
            "apex_offset", "top_tilt_deg", "area", "flags", "status"]
    with open(os.path.join(session.run_dir, "measurements.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for role in ("before", "after"):
            chk = set(cmp_["check"][role])
            for b in session.result(role)["bumps"]:
                status = "excluded" if "border" in b["flags"] else ("human_check" if b["id"] in chk else "ok")
                w.writerow([role] + [b[c] for c in cols[1:11]] + ["/".join(b["flags"]), status])
    data = {
        "created": _now(), "request": session.request,
        "input": session.verdict,
        "measurements": {role: {"params": session.result(role)["params"], "unit": session.result(role)["unit"],
                                "bumps": [imaging.public_bump(b) for b in session.result(role)["bumps"]]}
                         for role in ("before", "after")},
        "verification": {role: {k: v for k, v in e.items()} for role, e in session.verification.items()},
        "comparison": cmp_,
        "interpretation": {"summary": summary, "causes": causes, "next_inspections": inspections,
                           "limitations": limitations},
    }
    with open(os.path.join(session.run_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


# ── 재촬영 요청서 ─────────────────────────────────────────────────────

def build_reshoot(session, message, guidance):
    v = session.verdict
    parts = ["<h1>재촬영 · 정보 보완 요청</h1>",
             '<div class="meta">%s · 입력 판정 %s</div>' % (_now(), _verdict_badge(v["판정"]))]
    body = "<section><h2>요청</h2>"
    if message:
        body += "<p>%s</p>" % esc(message)
    body += "<h3>비교할 수 없는 이유</h3><ul>%s</ul>" % "".join("<li>%s</li>" % esc(r) for r in v["사유"])
    if guidance:
        body += "<h3>다시 촬영할 때 맞출 조건</h3><ul>%s</ul>" % "".join("<li>%s</li>" % esc(g) for g in guidance)
    body += "</section>"
    parts.append(body)
    warn = "".join("<li>%s</li>" % esc(w) for w in v["경고"])
    parts.append("<section><h2>입력 확인</h2>%s%s<p class='note'>이 판정으로는 측정과 원인 해석을 하지 않았습니다.</p></section>"
                 % (_input_table(session), ("<ul class='plain'>%s</ul>" % warn) if warn else ""))
    path = os.path.join(session.run_dir, "report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(_page("재촬영 요청", "".join(parts)))
    with open(os.path.join(session.run_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"created": _now(), "request": session.request, "input": v,
                   "reshoot": {"message": message, "guidance": guidance}}, f, ensure_ascii=False, indent=2)
    return path
