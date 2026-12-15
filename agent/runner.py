# -*- coding: utf-8 -*-
"""Agent 루프.

    사용자 요청 → LLM이 필요한 행동 판단 → Tool 실행 → 실제 결과 → (반복) → 업무 결과물

LLM은 어떤 도구를 어떤 인자로 부를지 결정만 한다. 실제 실행은 이 파일이 tools.call로 한다.
도구 결과를 다시 LLM에 돌려주고, LLM이 도구를 더 부르지 않으면 끝난다.
"""

import datetime
import json
import os
import time

from . import config, llm, tools

SYSTEM_PROMPT = """너는 Cu pillar bump의 contact 전/후 이미지를 비교 분석하는 검사 보조 Agent다.
이미지를 직접 볼 수 없다. 도구가 돌려준 측정값만 근거로 쓴다.

## 작업 순서
1. check_images로 입력을 확인한다.
   - 판정이 "재촬영 필요" 또는 "확인 불가"면 측정하지 않는다. request_reshoot으로 요청서를 만들고 끝낸다.
2. measure_bumps로 before와 after를 각각 측정한다 (처음에는 기본 설정).
3. verify_measurements로 자체 검증한다.
   - "재측정 권장"인 이미지는 권장 설정으로 measure_bumps를 다시 호출하고, 다시 verify_measurements를 실행한다.
   - 재측정은 이미지당 최대 2회다. 그래도 남은 항목은 도구가 "사람 확인 필요"로 넘긴다. 억지로 풀려고 하지 않는다.
4. compare_bumps로 전후를 비교한다.
5. read_guide로 cause_guide를 읽고, 측정값에 맞는 원인 후보를 고른다.
6. write_report로 리포트를 만든다.

## 규칙
- 수치는 도구 결과에 있는 값만 쓴다. 지어내거나 어림하지 않는다.
- 원인은 확정하지 않는다. "~로 추정", "~ 가능성"으로 쓰고, 후보마다 근거 측정값과 맞지 않는 점을 함께 적는다.
- "사람 확인 필요"인 bump의 값은 원인 해석의 근거로 쓰지 않는다. 그런 bump가 있다는 사실은 요약에 적는다.
- 변화가 판정 기준 안이면 이상이 없다고 쓴다. 없는 문제를 만들지 않는다.
- 추가 검사 제안은 어떤 원인 후보를 가르기 위한 것인지 함께 적는다.
- 도구가 오류를 돌려주면 오류 내용에 따라 다음 행동을 정한다.
- 마지막 답변은 한국어로 3~6줄: 입력 판정, 핵심 변화(수치), 이상 위치, 사람 확인 필요 여부, 가장 유력한 원인 후보(추정). 리포트 경로는 앱이 따로 보여 주므로 적지 않는다."""


def new_run_dir():
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(config.RUNS_DIR, stamp)
    n = 1
    while os.path.exists(path):
        n += 1
        path = os.path.join(config.RUNS_DIR, "%s_%d" % (stamp, n))
    os.makedirs(path)
    return path


def _short(value, limit=1200):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + " …"


def _headline(name, result):
    """화면에 한 줄로 보여 줄 도구 결과 요지."""
    if "오류" in result:
        return "오류: " + result["오류"]
    if name == "check_images":
        return "판정: %s" % result.get("판정") + ("".join(" · " + r for r in result.get("사유", [])[:2]))
    if name == "measure_bumps":
        flags = result.get("이미지 의심") or []
        marked = [b["id"] for b in result.get("bump", []) if [f for f in b["flags"] if f != "border"]]
        h = result.get("높이 통계") or {}
        return "%s 시도 %d: bump %d개, 평균 높이 %s %s%s%s" % (
            result["이미지"], result["시도"], result["유효 bump 수"], h.get("mean", "–"), result["단위"],
            (" · 의심: " + ", ".join(flags)) if flags else "",
            (" · 의심 bump: " + ", ".join("#%d" % i for i in marked)) if marked else "")
    if name == "verify_measurements":
        return " · ".join("%s %s" % (r, result[r]["상태"]) for r in ("before", "after") if r in result)
    if name == "compare_bumps":
        return "%s · 이상 위치 %d곳 · 사람 확인 필요 bump %d개" % (
            result.get("비교 방식"), len(result.get("이상 위치") or []),
            len(result["사람 확인 필요"]["before bump"]) + len(result["사람 확인 필요"]["after bump"]))
    if name == "read_guide":
        return "가이드 %s 읽음" % result.get("가이드")
    if name == "write_report":
        return "리포트 생성 · 원인 후보 %d개 · 추가 검사 %d개" % (result["원인 후보 수"], result["추가 검사 제안 수"])
    if name == "request_reshoot":
        return "재촬영 요청서 생성"
    return _short(result, 200)


def run(files, request="", on_event=None, run_dir=None):
    """이미지 2장에 대한 분석을 끝까지 돌린다.

    on_event : 진행 상황을 받는 함수. {"kind": "llm"|"tool"|"done", ...}
    반환     : {"answer", "report", "report_kind", "run_dir", "steps", "tokens", "elapsed", "events"}
    """
    started = time.time()
    session = tools.Session(files, run_dir or new_run_dir(), request)
    events = []

    def emit(ev):
        ev["t"] = round(time.time() - started, 1)
        events.append(ev)
        if on_event:
            on_event(ev)

    names = [os.path.basename(f) for f in files]
    message = ("분석 요청: %s\n\n입력 이미지 파일:\n%s"
               % (request.strip() or "contact 전/후 bump 이미지를 비교 분석해 리포트를 만들어 주세요.",
                  "\n".join("- " + n for n in names)))
    items = [{"role": "user", "content": message}]
    decls = tools.declarations()
    tokens, answer, steps = 0, "", 0

    for _ in range(config.MAX_TOOL_STEPS):
        out = llm.call(SYSTEM_PROMPT, items, decls)
        tokens += out["tokens"]
        steps += 1
        items.extend(out["items"])           # 모델의 메시지·도구 호출 요청을 그대로 이어 붙인다
        emit({"kind": "llm", "step": steps, "text": out["text"],
              "calls": [{"name": c["name"], "args": c["args"]} for c in out["calls"]]})
        if not out["calls"]:
            answer = out["text"]
            break
        for c in out["calls"]:
            t0 = time.time()
            try:
                result = tools.call(session, c["name"], dict(c["args"]))
            except Exception as exc:          # noqa: BLE001
                # 도구가 실패해도 멈추지 않는다. 오류를 모델에게 돌려주어 다른 방법을 찾게 한다.
                result = {"오류": "도구를 실행하지 못했습니다.", "내용": str(exc)[:300]}
            items.append({"type": "function_call_output", "call_id": c["call_id"],
                          "output": tools.dumps(result)})
            emit({"kind": "tool", "step": steps, "name": c["name"], "args": c["args"],
                  "headline": _headline(c["name"], result), "result": _short(result, 6000),
                  "ok": "오류" not in result, "elapsed": round(time.time() - t0, 2)})
    else:
        answer = "정해진 단계 수 안에 끝내지 못했습니다."

    if not answer:
        answer = "답변을 만들지 못했습니다."
    result = {
        "answer": answer,
        "report": session.report_path,
        "report_kind": session.report_kind,
        "run_dir": session.run_dir,
        "steps": steps, "tokens": tokens,
        "elapsed": round(time.time() - started, 1),
        "events": events,
    }
    try:
        with open(os.path.join(session.run_dir, "trace.json"), "w", encoding="utf-8") as f:
            json.dump({"request": request, "files": names, "answer": answer, "steps": steps,
                       "tokens": tokens, "elapsed": result["elapsed"], "events": events},
                      f, ensure_ascii=False, indent=2, default=str)
    except OSError:
        pass
    emit({"kind": "done", "answer": answer, "report": session.report_path})
    return result
