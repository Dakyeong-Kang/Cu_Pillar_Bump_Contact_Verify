# -*- coding: utf-8 -*-
"""LLM 없이 도구만 순서대로 돌려 본다 (API 키·비용 없음).

    python tests/smoke.py

LLM 자리에 고정된 순서를 넣었을 뿐이다. 도구가 예제 4세트에서 기대한 경로를 타는지 확인한다.
결과는 runs/_smoke/<세트>/ 에 남는다.
"""

import glob
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent import config, tools  # noqa: E402


def run_set(name):
    files = sorted(glob.glob(os.path.join(config.SAMPLES_DIR, name, "*.png")))
    run_dir = os.path.join(config.RUNS_DIR, "_smoke", name)
    shutil.rmtree(run_dir, ignore_errors=True)
    s = tools.Session(files, run_dir)
    log = []

    v = tools.call(s, "check_images", {})
    log.append("판정=%s" % v["판정"])
    if v["판정"] not in (tools.VERDICT_OK, tools.VERDICT_ADJ):
        out = tools.call(s, "request_reshoot", {"message": "조건을 맞춰 다시 촬영해 주세요.",
                                                "guidance": ["전/후 같은 배율", "전/후 같은 각도"]})
        assert "요청서" in out, out
        blocked = tools.call(s, "measure_bumps", {"image": "before"})
        assert "오류" in blocked, "판정이 나쁘면 측정을 거절해야 한다"
        return s, log

    for role in ("before", "after"):
        out = tools.call(s, "measure_bumps", {"image": role})
        assert "오류" not in out, out
    for _ in range(4):
        ver = tools.call(s, "verify_measurements", {})
        log.append("검증 " + "/".join("%s:%s" % (r, ver[r]["상태"]) for r in ("before", "after")))
        todo = [r for r in ("before", "after") if ver[r]["상태"] == "재측정 권장"]
        if not todo:
            break
        for role in todo:
            args = dict(ver[role]["권장 설정"])
            args["image"] = role
            out = tools.call(s, "measure_bumps", args)
            assert "오류" not in out, out
            log.append("재측정 %s %s → %s" % (role, ver[role]["권장 설정"], out["채택"]))
    cmp_ = tools.call(s, "compare_bumps", {})
    assert "오류" not in cmp_, cmp_
    log.append("비교=%s 이상=%s 확인필요=%s" % (cmp_["비교 방식"], [a.get("after_id") for a in cmp_["이상 위치"]],
                                          cmp_["사람 확인 필요"]))
    assert "내용" in tools.call(s, "read_guide", {"name": "cause_guide"})
    out = tools.call(s, "write_report", {
        "summary": "(smoke test) LLM 없이 만든 리포트입니다.",
        "causes": [{"cause": "contact 하중 과다 가능성", "targets": "#5", "evidence": "smoke test",
                    "confidence": "낮음"}],
        "next_inspections": ["3D profiler로 cap 높이 확인"]})
    assert "리포트" in out, out
    return s, log


def main():
    expect = {
        "A_same_site": lambda s: s.comparison["mode"] == "paired"
        and {a["after_id"] for a in s.comparison["anomalies"]} == {3, 5}
        and not s.comparison["check"]["after"],
        "B_diff_site": lambda s: s.comparison["mode"] == "distribution",
        "C_mismatch": lambda s: s.report_kind == "reshoot" and s.comparison is None,
        "D_hard_image": lambda s: s.result("after")["params"]["threshold"] == "flatten"
        and s.comparison["check"]["after"] == [2],
    }
    failed = 0
    for name, check in expect.items():
        s, log = run_set(name)
        ok = bool(check(s))
        failed += 0 if ok else 1
        print("[%s] %s" % ("OK" if ok else "FAIL", name))
        for line in log:
            print("     " + line)
        print("     → " + str(s.report_path))
    print("\n%d개 실패" % failed if failed else "\n전부 통과")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
