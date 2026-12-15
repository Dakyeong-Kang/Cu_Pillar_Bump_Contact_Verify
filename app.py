# -*- coding: utf-8 -*-
"""bump 분석 Agent 로컬 서버.

run.bat이 이 파일을 실행한다. 브라우저 화면과 /api/*를 제공한다.
분석은 한 번에 하나만 돈다. 진행 상황은 화면이 /api/status로 가져간다.
"""

import base64
import binascii
import json
import os
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent import config, imaging, llm, runner  # noqa: E402

MAX_BODY = 60 * 1024 * 1024             # 이미지 2장을 base64로 받는다
ALLOWED_HOSTS = {"%s:%d" % (h, config.PORT) for h in ("127.0.0.1", "localhost")}
ALLOWED_ORIGINS = {"http://" + h for h in ALLOWED_HOSTS}
MIME = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
        ".js": "application/javascript; charset=utf-8", ".png": "image/png",
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".json": "application/json; charset=utf-8",
        ".csv": "text/csv; charset=utf-8", ".bmp": "image/bmp", ".tif": "image/tiff", ".tiff": "image/tiff"}

RUNS = {}                                # run id → {events, done, answer, report, error}
RUNS_LOCK = threading.Lock()
BUSY = threading.Lock()                  # 분석은 한 번에 하나

SAMPLE_NOTES = {
    "A_same_site": "같은 위치 전/후. 전체가 조금 눌리고 일부 bump만 크게 변형 → 1:1 매칭",
    "B_diff_site": "서로 다른 위치 전/후 → 평균·분포 비교",
    "C_mismatch": "배율·각도가 다른 전/후 → 재촬영 요청",
    "D_hard_image": "후 이미지가 어렵다 (밝기 기울기, bridge) → 재측정, 사람 확인 필요",
}


def samples():
    out = []
    if not os.path.isdir(config.SAMPLES_DIR):
        return out
    for name in sorted(os.listdir(config.SAMPLES_DIR)):
        folder = os.path.join(config.SAMPLES_DIR, name)
        if name.startswith("_") or not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder)
                       if os.path.splitext(f)[1].lower() in imaging.IMAGE_EXTS)
        if files:
            out.append({"name": name, "note": SAMPLE_NOTES.get(name, ""), "files": files})
    return out


def _safe_name(name):
    """올린 파일 이름에서 경로를 떼고 위험한 글자를 바꾼다. 전/후 표기는 그대로 남는다."""
    name = os.path.basename(str(name).replace("\\", "/"))
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip(" .")
    return name or "image.png"


def _worker(run_id, files, request, run_dir):
    state = RUNS[run_id]

    def on_event(ev):
        with RUNS_LOCK:
            state["events"].append(ev)

    try:
        out = runner.run(files, request, on_event=on_event, run_dir=run_dir)
        with RUNS_LOCK:
            state["answer"] = out["answer"]
            state["report"] = bool(out["report"])
            state["report_kind"] = out["report_kind"]
            state["stats"] = {"steps": out["steps"], "tokens": out["tokens"], "elapsed": out["elapsed"]}
    except RuntimeError as exc:
        state["error"] = (".env 파일에 키가 없습니다. OPENAI_API_KEY를 확인해 주세요."
                          if str(exc) == "NO_API_KEY" else "처리 중 문제가 생겼습니다.")
    except llm.QuotaExceeded:
        state["error"] = "API 호출 한도를 넘었습니다. 잠시 후 다시 시도해 주세요."
    except llm.LLMError as exc:
        state["error"] = "LLM 응답을 받지 못했습니다 (%s)." % str(exc)[:120]
    except Exception:                    # noqa: BLE001
        state["error"] = "처리 중 문제가 생겼습니다."
    finally:
        state["done"] = True
        BUSY.release()


def start_run(payload):
    request = str(payload.get("request") or "")[:2000]
    if not BUSY.acquire(blocking=False):
        return {"ok": False, "message": "이미 분석이 진행 중입니다. 끝난 뒤 다시 시도해 주세요."}
    try:
        run_dir = runner.new_run_dir()
        run_id = os.path.basename(run_dir)
        if payload.get("sample"):
            folder = os.path.join(config.SAMPLES_DIR, os.path.basename(str(payload["sample"])))
            files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                           if os.path.splitext(f)[1].lower() in imaging.IMAGE_EXTS) if os.path.isdir(folder) else []
            if not files:
                raise ValueError("그런 예제 세트는 없습니다.")
        else:
            uploads = payload.get("files") or []
            if not isinstance(uploads, list) or not uploads:
                raise ValueError("이미지 2장을 올려 주세요.")
            if len(uploads) > 4:
                raise ValueError("파일이 너무 많습니다. 전/후 이미지 2장(과 사이드카 json)만 올려 주세요.")
            in_dir = os.path.join(run_dir, "input")
            os.makedirs(in_dir, exist_ok=True)
            files = []
            for item in uploads:
                name = _safe_name(item.get("name"))
                ext = os.path.splitext(name)[1].lower()
                if ext not in imaging.IMAGE_EXTS and ext != ".json":
                    raise ValueError("지원하지 않는 파일입니다: %s" % name)
                try:
                    data = base64.b64decode(item.get("data") or "", validate=True)
                except (binascii.Error, ValueError):
                    raise ValueError("파일을 읽지 못했습니다: %s" % name)
                path = os.path.join(in_dir, name)
                with open(path, "wb") as f:
                    f.write(data)
                if ext != ".json":
                    files.append(path)
        RUNS[run_id] = {"events": [], "done": False, "answer": "", "report": False,
                        "report_kind": None, "error": "", "stats": None,
                        "files": [os.path.basename(f) for f in files]}
        threading.Thread(target=_worker, args=(run_id, files, request, run_dir), daemon=True).start()
        return {"ok": True, "run": run_id, "files": RUNS[run_id]["files"]}
    except ValueError as exc:
        BUSY.release()
        return {"ok": False, "message": str(exc)}
    except Exception:                    # noqa: BLE001
        BUSY.release()
        return {"ok": False, "message": "분석을 시작하지 못했습니다."}


def status(run_id, since):
    state = RUNS.get(run_id)
    if state is None:
        return {"ok": False, "message": "그런 실행은 없습니다."}
    with RUNS_LOCK:
        return {"ok": True, "events": state["events"][since:], "done": state["done"],
                "answer": state["answer"], "error": state["error"], "stats": state["stats"],
                "report": ("/runs/%s/report.html" % run_id) if state["report"] else "",
                "report_kind": state["report_kind"]}


# ── HTTP ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, content_type):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, payload, code=200):
        self._send(code, json.dumps(payload, ensure_ascii=False, default=str),
                   "application/json; charset=utf-8")

    def _file(self, root, parts):
        """root 아래 파일만 내준다. 경로 조각에 구분자나 '..'이 있으면 거절한다."""
        if not parts or any(p in ("", ".", "..") or "/" in p or "\\" in p or ":" in p for p in parts):
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        path = os.path.join(root, *parts)
        ext = os.path.splitext(path)[1].lower()
        if ext not in MIME or not os.path.isfile(path):
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        with open(path, "rb") as f:
            self._send(200, f.read(), MIME[ext])

    def _trusted(self, post=False):
        """이 앱의 화면에서 온 요청인지 확인한다 (다른 웹페이지가 이 앱을 조작하는 것을 막는다)."""
        origin = self.headers.get("Origin")
        ok = (self.headers.get("Host") or "").lower() in ALLOWED_HOSTS
        ok = ok and (origin is None or origin.lower() in ALLOWED_ORIGINS)
        if post:
            kind = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            ok = ok and kind == "application/json"
        if not ok:
            self.close_connection = True
            self._json({"ok": False, "message": "허용되지 않은 요청입니다."}, 403)
        return ok

    def do_GET(self):
        if not self._trusted():
            return
        url = urlsplit(self.path)
        path = unquote(url.path)
        if path in ("/", "/index.html"):
            self._file(config.STATIC_DIR, ["index.html"])
        elif path.startswith("/static/"):
            self._file(config.STATIC_DIR, path[len("/static/"):].split("/"))
        elif path.startswith("/runs/"):
            self._file(config.RUNS_DIR, path[len("/runs/"):].split("/"))
        elif path.startswith("/samples/"):
            parts = path[len("/samples/"):].split("/")
            if parts and parts[0].startswith("_"):
                parts = []
            self._file(config.SAMPLES_DIR, parts)
        elif path == "/api/samples":
            self._json({"ok": True, "samples": samples(), "model": config.GEN_MODEL})
        elif path == "/api/status":
            q = parse_qs(url.query)
            try:
                since = max(0, int((q.get("since") or ["0"])[0]))
            except ValueError:
                since = 0
            self._json(status((q.get("run") or [""])[0], since))
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if not self._trusted(post=True):
            return
        if self.path.split("?")[0] != "/api/run":
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self.close_connection = True
                self._json({"ok": False, "message": "파일이 너무 큽니다 (합계 약 40MB까지)."}, 413)
                return
            payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
        except (ValueError, UnicodeDecodeError):
            self._json({"ok": False, "message": "요청을 읽지 못했습니다."}, 400)
            return
        if not isinstance(payload, dict):
            self._json({"ok": False, "message": "요청을 읽지 못했습니다."}, 400)
            return
        self._json(start_run(payload))


class Server(ThreadingHTTPServer):
    # Windows에서 주소 재사용을 켜 두면 이미 쓰는 포트에도 오류 없이 붙는다. 앱이 두 개 뜨지 않게 끈다.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True


def main():
    print("bump 분석 Agent를 시작합니다.")
    if not samples():
        print("  예제 이미지가 없습니다. python samples/make_samples.py 로 만들 수 있습니다.")
    address = "http://%s:%d/" % (config.HOST, config.PORT)
    try:
        server = Server((config.HOST, config.PORT), Handler)
    except OSError:
        print("\n%d 포트를 열지 못했습니다. 이미 실행 중인 창이 있으면 닫고 다시 실행해 주세요." % config.PORT)
        return
    print("\n주소: %s" % address)
    print("이 창을 닫으면 앱이 종료됩니다.\n")
    if not os.environ.get("BUMP_AGENT_NO_BROWSER"):
        threading.Timer(1.0, lambda: webbrowser.open(address)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
