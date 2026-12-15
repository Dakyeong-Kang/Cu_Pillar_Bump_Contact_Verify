# -*- coding: utf-8 -*-
"""명령줄에서 Agent를 돌린다.

    python run_cli.py --sample A_same_site
    python run_cli.py 전이미지.png 후이미지.png
    python run_cli.py 전.png 후.png --request "두 사진은 다른 위치입니다"
    python run_cli.py --list
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import config, imaging, llm, runner  # noqa: E402


def sample_sets():
    if not os.path.isdir(config.SAMPLES_DIR):
        return []
    return sorted(d for d in os.listdir(config.SAMPLES_DIR)
                  if not d.startswith("_") and os.path.isdir(os.path.join(config.SAMPLES_DIR, d)))


def sample_files(name):
    folder = os.path.join(config.SAMPLES_DIR, os.path.basename(name))
    return sorted(f for f in glob.glob(os.path.join(folder, "*"))
                  if os.path.splitext(f)[1].lower() in imaging.IMAGE_EXTS)


def show(ev):
    if ev["kind"] == "llm":
        for c in ev["calls"]:
            args = ", ".join("%s=%s" % kv for kv in c["args"].items())
            print("[%5.1fs] LLM 판단 → %s(%s)" % (ev["t"], c["name"], args if len(args) < 120 else args[:120] + " …"))
    elif ev["kind"] == "tool":
        print("          Tool 결과 %s %s" % ("✓" if ev["ok"] else "✕", ev["headline"]))


def main():
    ap = argparse.ArgumentParser(description="Cu pillar bump contact 전/후 이미지 분석 Agent")
    ap.add_argument("images", nargs="*", help="전/후 이미지 2장")
    ap.add_argument("--sample", help="samples/ 아래 예제 세트 이름")
    ap.add_argument("--request", default="", help="Agent에게 전할 말 (선택)")
    ap.add_argument("--list", action="store_true", help="예제 세트 목록")
    a = ap.parse_args()

    if a.list:
        print("\n".join(sample_sets()) or "예제가 없습니다. python samples/make_samples.py 를 먼저 실행하세요.")
        return 0
    files = sample_files(a.sample) if a.sample else [os.path.abspath(p) for p in a.images]
    if not files:
        ap.print_help()
        return 1
    missing = [f for f in files if not os.path.isfile(f)]
    if missing:
        print("파일이 없습니다: " + ", ".join(missing))
        return 1

    print("입력: " + ", ".join(os.path.basename(f) for f in files))
    try:
        out = runner.run(files, a.request, on_event=show)
    except RuntimeError as exc:
        if str(exc) == "NO_API_KEY":
            print(".env 파일에 OPENAI_API_KEY가 없습니다.")
            return 1
        raise
    except llm.QuotaExceeded:
        print("API 호출 한도를 넘었습니다. 잠시 후 다시 시도해 주세요.")
        return 1
    except llm.LLMError as exc:
        print("LLM 호출에 실패했습니다: %s" % exc)
        return 1
    print("\n" + out["answer"])
    print("\n결과물: %s" % (out["report"] or "(만들지 못함)"))
    print("LLM 호출 %d회 · %d토큰 · %.1f초" % (out["steps"], out["tokens"], out["elapsed"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
