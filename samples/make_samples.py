# -*- coding: utf-8 -*-
"""합성 예제 이미지를 만든다. 실제 장비 이미지가 아니다.

    python samples/make_samples.py

Cu pillar bump 한 줄을 옆에서 본 SEM 사진을 흉내 낸다. 세트마다 Agent의 다른 경로를 탄다.

  A_same_site     같은 위치 전/후. 전체가 조금 눌리고 #5는 크게 눌림, #3은 cap이 한쪽으로 쏠림
  B_diff_site     서로 다른 위치 전/후 → 1:1 매칭 대신 평균·분포 비교
  C_mismatch      배율·각도가 다른 전/후 → 재촬영 요청
  D_hard_image    후 이미지에 가로 밝기 기울기 + #2~#3 사이 bridge → 재측정, 사람 확인 필요

정답값은 samples/_truth/<세트>.json 에 남긴다 (검증용. Agent는 읽지 않는다).
"""

import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1600, 900
SS = 3                                   # 계단 현상을 줄이려고 3배로 그린 뒤 줄인다
HFW_UM_AT_1X = 127000.0                  # agent/config.py와 같은 값


def um_per_px(mag):
    return HFW_UM_AT_1X / mag / W


def render(bumps, mag, seed, shift=(0, 0), gradient=0.0, bridges=(), noise=7.0, contrast=1.0):
    """bumps: [{"x": 중심(um), "w": 몸통 폭, "body": 몸통 높이, "cap": cap 높이,
                "cut": 꼭대기에서 눌린 깊이, "widen": cap 폭 배수, "shift": cap 치우침(um)}]"""
    rng = np.random.default_rng(seed)
    s = SS / um_per_px(mag)              # um → 큰 캔버스 픽셀
    canvas = np.full((H * SS, W * SS), 30, np.uint8)
    y_sub = int(700 * SS + shift[1] * SS)
    ox = shift[0] * SS

    canvas[y_sub:, :] = 95               # 기판
    for b in bumps:
        cx = int(b["x"] * s + ox)
        half = int(b["w"] * s / 2)
        body_h = int(b["body"] * s)
        y_body_top = y_sub - body_h
        cv2.rectangle(canvas, (cx - half, y_body_top), (cx + half, y_sub), 150, -1)
        # solder cap: 반타원. 눌리면 위가 잘리고 옆으로 퍼진다
        a = int(half * 1.04 * b.get("widen", 1.0))
        cap_h = int(b["cap"] * s)
        ccx = cx + int(b.get("shift", 0.0) * s)
        layer = np.zeros_like(canvas)
        cv2.ellipse(layer, (ccx, y_body_top), (a, cap_h), 0, 180, 360, 255, -1)
        cut = int(b.get("cut", 0.0) * s)
        if cut > 0:
            layer[: y_body_top - cap_h + cut, :] = 0
        canvas[layer > 0] = 190
    for (b1, b2, level_um, thick_um) in bridges:   # 두 bump의 cap을 잇는 solder bridge
        x1 = int(b1["x"] * s + ox)
        x2 = int(b2["x"] * s + ox)
        y = y_sub - int(level_um * s)
        cv2.rectangle(canvas, (x1, y - int(thick_um * s / 2)), (x2, y + int(thick_um * s / 2)), 185, -1)

    img = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA).astype(np.float64)
    # SEM의 edge 밝아짐 흉내
    gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
    img += 0.10 * np.hypot(gx, gy)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    img = 30 + (img - 30) * contrast
    if gradient:
        img += gradient * np.linspace(0, 1, W)[None, :]
    img += rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def make_row(n, x0, pitch, seed, w=25.0, body=22.0, cap=13.0):
    rng = np.random.default_rng(seed)
    return [{"x": x0 + i * pitch, "w": w + rng.normal(0, 0.25),
             "body": body + rng.normal(0, 0.3), "cap": cap + rng.normal(0, 0.25)}
            for i in range(n)]


def contacted(bumps, cuts, widen=None, shift=None):
    out = []
    for i, b in enumerate(bumps):
        c = dict(b)
        c["cut"] = cuts[i]
        c["widen"] = (widen or {}).get(i, 1.0 + 0.012 * cuts[i])
        c["shift"] = (shift or {}).get(i, 0.0)
        out.append(c)
    return out


def truth(bumps):
    return [{"id": i + 1, "x": round(b["x"], 2),
             "height": round(b["body"] + b["cap"] - b.get("cut", 0.0), 2),
             "body_width": round(b["w"], 2)} for i, b in enumerate(bumps)]


def save(folder, name, img):
    os.makedirs(folder, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(os.path.join(folder, name))


def main():
    truth_dir = os.path.join(HERE, "_truth")
    os.makedirs(truth_dir, exist_ok=True)
    rng = np.random.default_rng(7)

    def dump(name, data):
        with open(os.path.join(truth_dir, name + ".json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    # A: 같은 위치. 전체 1.2um 안팎 눌림, #5 크게 눌림, #3 cap 쏠림
    row = make_row(7, 38.0, 40.0, seed=11)
    cuts = [1.2 + rng.normal(0, 0.2) for _ in row]
    cuts[4] = 6.0
    cuts[2] = 2.4
    after = contacted(row, cuts, widen={4: 1.16}, shift={2: 4.0})
    d = os.path.join(HERE, "A_same_site")
    save(d, "lot12_siteA_before_x400_t90.png", render(row, 400, 1))
    save(d, "lot12_siteA_after_x400_t90.png", render(after, 400, 2, shift=(14, -5)))
    dump("A_same_site", {"before": truth(row), "after": truth(after)})

    # B: 다른 위치. bump 개수와 배열 위치가 다르다
    row_b = make_row(7, 38.0, 40.0, seed=21)
    row_a = make_row(6, 55.0, 40.0, seed=22)
    cuts = [2.0 + rng.normal(0, 0.35) for _ in row_a]
    after = contacted(row_a, cuts)
    d = os.path.join(HERE, "B_diff_site")
    save(d, "lot12_siteA_before_x400_t90.png", render(row_b, 400, 3))
    save(d, "lot12_siteD_after_x400_t90.png", render(after, 400, 4))
    dump("B_diff_site", {"before": truth(row_b), "after": truth(after)})

    # C: 배율·각도 불일치 (x400/90° vs x1000/60°)
    row = make_row(7, 38.0, 40.0, seed=31)
    row_zoom = make_row(3, 22.0, 40.0, seed=31)
    d = os.path.join(HERE, "C_mismatch")
    save(d, "lot12_siteA_before_x400_t90.png", render(row, 400, 5))
    save(d, "lot12_siteA_after_x1000_t60.png",
         render(contacted(row_zoom, [1.5, 1.5, 1.5]), 1000, 6))

    # D: 후 이미지가 어렵다. 가로 밝기 기울기 + bridge
    row = make_row(7, 38.0, 40.0, seed=41)
    cuts = [1.5 + rng.normal(0, 0.2) for _ in row]
    after = contacted(row, cuts)
    d = os.path.join(HERE, "D_hard_image")
    save(d, "lot12_siteA_before_x400_t90.png", render(row, 400, 7))
    save(d, "lot12_siteA_after_x400_t90.png",
         render(after, 400, 8, shift=(-9, 4), gradient=95.0, noise=9.0,
                bridges=[(after[1], after[2], 27.0, 5.0)]))
    dump("D_hard_image", {"before": truth(row), "after": truth(after)})

    print("samples/ 아래에 예제 4세트를 만들었습니다.")


if __name__ == "__main__":
    main()
