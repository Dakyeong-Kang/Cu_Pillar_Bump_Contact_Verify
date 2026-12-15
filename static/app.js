"use strict";
// 화면. 서버에서 받은 글자는 전부 textContent로 넣는다 (HTML로 해석하지 않는다).

const $ = (id) => document.getElementById(id);
const TOOL_NAME = {
  check_images: "이미지 입력 확인",
  measure_bumps: "측정",
  verify_measurements: "자체 검증",
  compare_bumps: "전후 매칭 · 비교",
  read_guide: "원인 해석 가이드 읽기",
  write_report: "리포트 작성",
  request_reshoot: "재촬영 요청",
};
let mode = "sample";
let samples = [];
let picked = [];
let running = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function setStage(stage) {
  const order = ["request", "llm", "tool", "result", "done"];
  const at = order.indexOf(stage);
  document.querySelectorAll("#flow li").forEach((li) => {
    const i = order.indexOf(li.dataset.stage);
    li.classList.toggle("on", i === at);
    li.classList.toggle("past", at >= 0 && i < at);
  });
}

// ── 입력 ──────────────────────────────────────────────────────────────

function roleOf(name) {
  const low = name.toLowerCase();
  const tokens = low.replace(/\.[^.]+$/, "").split(/[_\-\s.()\[\]]+/);
  if (tokens.some((t) => ["before", "pre", "bf", "전", "접촉전"].includes(t)) || low.includes("before")) return "전";
  if (tokens.some((t) => ["after", "post", "af", "후", "접촉후"].includes(t)) || low.includes("after")) return "후";
  return "";
}

function showThumbs(sample) {
  const box = $("thumbs");
  box.replaceChildren();
  if (!sample) return;
  sample.files.forEach((f) => {
    const fig = el("figure");
    const img = el("img");
    img.src = "/samples/" + encodeURIComponent(sample.name) + "/" + encodeURIComponent(f);
    img.alt = f;
    fig.append(img, el("figcaption", "", f));
    box.append(fig);
  });
}

function renderSamples() {
  const box = $("samples");
  box.replaceChildren();
  if (!samples.length) {
    box.append(el("p", "hint", "예제가 없습니다. python samples/make_samples.py 로 만들 수 있습니다."));
    return;
  }
  samples.forEach((s, i) => {
    const label = el("label");
    const radio = el("input");
    radio.type = "radio";
    radio.name = "sample";
    radio.value = s.name;
    radio.checked = i === 0;
    radio.addEventListener("change", () => showThumbs(s));
    const text = el("div");
    text.append(el("b", "", s.name), el("span", "", s.note));
    label.append(radio, text);
    box.append(label);
  });
  showThumbs(samples[0]);
}

function renderPicked() {
  const list = $("picked");
  list.replaceChildren();
  picked.forEach((f) => {
    const li = el("li");
    const isJson = f.name.toLowerCase().endsWith(".json");
    const role = isJson ? "사이드카" : roleOf(f.name);
    const tag = el("span", "role" + (role ? "" : " bad"), role || "전/후 표기 없음");
    li.append(el("span", "", f.name), tag);
    list.append(li);
  });
}

function setMode(next) {
  mode = next;
  $("tab-sample").setAttribute("aria-selected", String(next === "sample"));
  $("tab-upload").setAttribute("aria-selected", String(next === "upload"));
  $("pane-sample").hidden = next !== "sample";
  $("pane-upload").hidden = next !== "upload";
}

function readBase64(file) {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result).split(",")[1] || "");
    r.onerror = () => reject(new Error("read"));
    r.readAsDataURL(file);
  });
}

// ── 진행 과정 ─────────────────────────────────────────────────────────

function addItem(cls, kind, t) {
  const li = el("li", cls);
  const k = el("div", "kind", kind);
  if (t !== undefined) k.append(el("time", "", t.toFixed(1) + "초"));
  li.append(k);
  $("timeline").append(li);
  return li;
}

function argText(args) {
  const keys = Object.keys(args || {});
  if (!keys.length) return "";
  return keys.map((k) => {
    let v = args[k];
    v = typeof v === "string" ? v : JSON.stringify(v);
    if (v.length > 70) v = v.slice(0, 70) + "…";
    return k + "=" + v;
  }).join(", ");
}

function renderEvent(ev) {
  const wait = document.querySelector("#timeline .working");
  if (wait) wait.closest("li").remove();
  if (ev.kind === "llm") {
    if (!ev.calls.length) return;                       // 마지막 답변은 결과 칸에 보인다
    ev.calls.forEach((c) => {
      const li = addItem("llm", "LLM 판단", ev.t);
      const what = el("div", "what", (TOOL_NAME[c.name] || c.name) + " ");
      what.append(el("code", "", c.name));
      li.append(what);
      const a = argText(c.args);
      if (a) li.append(el("div", "args", a));
    });
    setStage("tool");
  } else if (ev.kind === "tool") {
    const li = addItem("tool " + (ev.ok ? "ok" : "fail"), "Tool 실행 결과 · " + (TOOL_NAME[ev.name] || ev.name), ev.t);
    li.append(el("div", "head", ev.headline));
    const d = el("details");
    d.append(el("summary", "", "LLM에 돌려준 값 보기"));
    let pretty = ev.result;
    try { pretty = JSON.stringify(JSON.parse(ev.result), null, 1); } catch (e) { /* 잘린 JSON은 그대로 */ }
    d.append(el("pre", "", pretty));
    li.append(d);
    setStage("result");
  }
  if (ev.kind !== "done") {
    const li = addItem("", "");
    li.append(el("div", "working", ev.kind === "tool" ? "LLM이 다음 행동을 판단하는 중" : "Tool 실행 중"));
    if (ev.kind === "tool") setStage("llm");
  }
}

function finish(st) {
  running = false;
  $("start").disabled = false;
  $("start").textContent = "분석 시작";
  const wait = document.querySelector("#timeline .working");
  if (wait) wait.closest("li").remove();
  if (st.error) {
    $("notice").textContent = st.error;
    $("notice").hidden = false;
    setStage("");
    return;
  }
  setStage("done");
  $("result").hidden = false;
  $("result-title").textContent = st.report_kind === "reshoot" ? "결과 — 재촬영 요청" : "결과 — 분석 리포트";
  $("answer").textContent = st.answer;
  $("stats").textContent = st.stats
    ? "LLM 호출 " + st.stats.steps + "회 · " + st.stats.tokens.toLocaleString() + " 토큰 · " + st.stats.elapsed + "초" : "";
  const links = $("links");
  links.replaceChildren();
  const frame = $("report");
  if (st.report) {
    const base = st.report.replace(/report\.html$/, "");
    const add = (href, text) => { const a = el("a", "", text); a.href = href; a.target = "_blank"; a.rel = "noopener"; links.append(a); };
    add(st.report, "리포트 새 창에서 열기");
    if (st.report_kind === "report") {
      add(base + "measurements.csv", "측정값 CSV");
      add(base + "annotated_after.png", "표시 이미지 (후)");
    }
    add(base + "trace.json", "실행 기록 JSON");
    frame.hidden = false;
    frame.src = st.report;
  } else {
    frame.hidden = true;
  }
}

async function poll(run) {
  let since = 0;
  while (true) {
    let st;
    try {
      st = await (await fetch("/api/status?run=" + encodeURIComponent(run) + "&since=" + since)).json();
    } catch (e) {
      finish({ error: "서버에 연결하지 못했습니다." });
      return;
    }
    if (!st.ok) { finish({ error: st.message }); return; }
    st.events.forEach(renderEvent);
    since += st.events.length;
    if (st.done) { finish(st); return; }
    await new Promise((r) => setTimeout(r, 500));
  }
}

async function start() {
  if (running) return;
  const body = { request: $("request").value };
  if (mode === "sample") {
    const chosen = document.querySelector('input[name="sample"]:checked');
    if (!chosen) return;
    body.sample = chosen.value;
  } else {
    if (!picked.length) { $("notice").textContent = "이미지 2장을 선택해 주세요."; $("notice").hidden = false; return; }
    try {
      body.files = await Promise.all(picked.map(async (f) => ({ name: f.name, data: await readBase64(f) })));
    } catch (e) {
      $("notice").textContent = "파일을 읽지 못했습니다."; $("notice").hidden = false; return;
    }
  }
  running = true;
  $("start").disabled = true;
  $("start").textContent = "분석 중…";
  $("notice").hidden = true;
  $("empty").hidden = true;
  $("result").hidden = true;
  $("timeline").replaceChildren();
  setStage("request");

  let res;
  try {
    res = await (await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) })).json();
  } catch (e) {
    finish({ error: "서버에 연결하지 못했습니다." });
    return;
  }
  if (!res.ok) { finish({ error: res.message }); return; }
  const li = addItem("", "사용자 요청");
  li.append(el("div", "head", res.files.join(" , ")));
  if (body.request.trim()) li.append(el("div", "args", body.request.trim()));
  const wait = addItem("", "");
  wait.append(el("div", "working", "LLM이 다음 행동을 판단하는 중"));
  setStage("llm");
  poll(res.run);
}

// ── 시작 ──────────────────────────────────────────────────────────────

$("tab-sample").addEventListener("click", () => setMode("sample"));
$("tab-upload").addEventListener("click", () => setMode("upload"));
$("start").addEventListener("click", start);
$("files").addEventListener("change", (e) => { picked = Array.from(e.target.files); renderPicked(); });
const drop = document.querySelector(".drop");
["dragenter", "dragover"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((n) => drop.addEventListener(n, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => { picked = Array.from(e.dataTransfer.files); renderPicked(); });

fetch("/api/samples").then((r) => r.json()).then((d) => {
  samples = d.samples || [];
  $("model").textContent = "모델 " + d.model;
  renderSamples();
}).catch(() => { $("samples").append(el("p", "hint", "서버에 연결하지 못했습니다.")); });
