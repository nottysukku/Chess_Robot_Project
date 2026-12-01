"use strict";
const $ = (id) => document.getElementById(id);
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* ignore */ } },
};

let S = null;               // latest server state
let lastSpeech = null;      // speech id already handled
let lastSound = null;
let boardKey = null;
let activeTab = "play";
let viewMode = store.get("viewMode", "live");
let chosenColor = "white";
let levelDragging = false;

async function post(url, body = {}) {
  try {
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body) });
    const j = await r.json();
    if (j && j.ok === false && j.error) toast(j.error);
    return j;
  } catch (e) { toast("Server not reachable"); return { ok: false }; }
}

function toast(text, ok = false) {
  const t = $("toast");
  t.textContent = text;
  t.className = "toast" + (ok ? " ok" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.add("hidden"), 4500);
}

/* ---------------- tabs and video streams ---------------- */
function setTab(name) {
  activeTab = name;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === name));
  document.querySelectorAll(".tabpane").forEach(p => p.classList.toggle("active", p.id === "tab-" + name));
  // only one MJPEG stream open at a time
  $("video").src = name === "play" ? `/video_feed?mode=${viewMode}&t=${Date.now()}` : "";
  $("video-train").src = name === "train" ? `/video_feed?mode=topdown&t=${Date.now()}` : "";
  $("video-setup").src = name === "setup" ? `/video_feed?mode=live&t=${Date.now()}` : "";
  if (name === "train") loadDataset();
}
document.querySelectorAll(".tab").forEach(b => b.addEventListener("click", () => setTab(b.dataset.tab)));
document.querySelectorAll("#view-seg button").forEach(b => b.addEventListener("click", () => {
  viewMode = b.dataset.mode; store.set("viewMode", viewMode);
  document.querySelectorAll("#view-seg button").forEach(x => x.classList.toggle("on", x === b));
  $("video").src = `/video_feed?mode=${viewMode}&t=${Date.now()}`;
}));
document.querySelectorAll("#view-seg button").forEach(x => x.classList.toggle("on", x.dataset.mode === viewMode));

/* ---------------- voice and sounds ---------------- */
let audioCtx = null;
function beep(kind) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    const seq = { move: [[660, .08]], ok: [[520, .07], [780, .09]], engine: [[440, .1], [660, .12]],
      error: [[220, .18]], start: [[523, .1], [659, .1], [784, .14]], win: [[523, .12], [659, .12], [784, .12], [1046, .25]],
      lose: [[392, .2], [330, .3]], draw: [[440, .2], [440, .2]] }[kind] || [[600, .08]];
    let t = audioCtx.currentTime;
    for (const [f, d] of seq) {
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      o.frequency.value = f; o.type = "sine";
      g.gain.setValueAtTime(0.0001, t); g.gain.exponentialRampToValueAtTime(0.15, t + 0.01);
      g.gain.exponentialRampToValueAtTime(0.0001, t + d);
      o.connect(g).connect(audioCtx.destination); o.start(t); o.stop(t + d + 0.02); t += d + 0.03;
    }
  } catch { /* audio unavailable */ }
}
let voiceMode = store.get("voiceMode", "vocoder");
let vocoderAvailable = true;
let ttsAbort = null;
let ttsAudio = null;
let ttsUrl = null;

function stopSpeech() {
  if (ttsAbort) { ttsAbort.abort(); ttsAbort = null; }
  if (ttsAudio) { ttsAudio.pause(); ttsAudio.src = ""; ttsAudio = null; }
  if (ttsUrl) { URL.revokeObjectURL(ttsUrl); ttsUrl = null; }
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}

function browserSpeak(text) {
  if (!("speechSynthesis" in window)) return;
  speechSynthesis.cancel();
  const u = new SpeechSynthesisUtterance(text);
  u.lang = "en-US";
  u.rate = 1.0;
  speechSynthesis.speak(u);
}

async function speak(text, force = false) {
  if ((!force && !$("t-voice").checked) || !text) return;
  stopSpeech();
  if (voiceMode === "vocoder" && vocoderAvailable) {
    const ctrl = new AbortController();
    ttsAbort = ctrl;
    try {
      const r = await fetch(`/api/tts?text=${encodeURIComponent(text)}`, { signal: ctrl.signal });
      if (!r.ok) throw new Error("tts http " + r.status);
      const blob = await r.blob();
      if (ctrl.signal.aborted) return;
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      ttsUrl = url;
      ttsAudio = audio;
      const cleanup = () => {
        if (ttsAudio === audio) ttsAudio = null;
        if (ttsUrl === url) { URL.revokeObjectURL(url); ttsUrl = null; }
      };
      audio.onended = cleanup;
      audio.onerror = cleanup;
      await audio.play();
      return;
    } catch (e) {
      if (e && e.name === "AbortError") return;
      /* fall through to browser voice */
    }
  }
  browserSpeak(text);
}

$("t-voice").checked = store.get("voice", true);
$("t-voice").addEventListener("change", e => {
  store.set("voice", e.target.checked);
  if (!e.target.checked) stopSpeech();
});
$("voice-mode").value = voiceMode;
$("voice-mode").addEventListener("change", e => {
  voiceMode = e.target.value;
  store.set("voiceMode", voiceMode);
  stopSpeech();
});
$("btn-voice-test").addEventListener("click", () => {
  speak("English vocoder active. I play knight to f3.", true);
});
fetch("/api/tts/status").then(r => r.json()).then(st => {
  vocoderAvailable = !!st.available;
  const opt = $("voice-mode").querySelector('option[value="vocoder"]');
  if (!vocoderAvailable && opt) {
    opt.disabled = true;
    opt.textContent = "English vocoder (not installed)";
    if (voiceMode === "vocoder") { voiceMode = "browser"; $("voice-mode").value = "browser"; }
  }
}).catch(() => {});

/* ---------------- state rendering ---------------- */
const PHASE_LABEL = { idle: "IDLE", sync: "SETTING UP", human: "YOUR MOVE", thinking: "ENGINE THINKING",
  execute: "MOVE FOR THE ENGINE", restore: "RESTORE POSITION", over: "GAME OVER" };

function chip(id, state, text) {
  const el = $(id);
  el.className = "chip " + state;
  el.querySelector("b").textContent = text;
}

function render(s) {
  S = s;
  // chips
  const cam = s.camera || {};
  chip("chip-camera", cam.connected ? "ok" : "bad", cam.connected ? `Camera ${cam.fps} fps` : "Camera offline");
  $("chip-camera").title = cam.message || "";
  chip("chip-board", s.calibrated ? "ok" : "mid", s.calibrated ? "Board calibrated" : "Not calibrated");
  chip("chip-engine", s.engine.ok ? "ok" : "bad", s.engine.ok ? (s.engine.name || "Stockfish") : "Engine error");

  // guidance
  const m = s.message || {};
  const g = $("guide");
  g.className = "card guide tone-" + (m.tone || "info");
  $("phase-chip").textContent = PHASE_LABEL[s.phase] || s.phase.toUpperCase();
  $("msg-title").textContent = m.title || "";
  $("msg-detail").textContent = m.detail || "";
  $("msg-big").textContent = m.big || "";
  $("msg-big").classList.toggle("hidden", !m.big);
  const steps = $("msg-steps");
  steps.innerHTML = "";
  (m.steps || []).forEach(t => { const li = document.createElement("li"); li.textContent = t; steps.appendChild(li); });
  steps.classList.toggle("hidden", !(m.steps || []).length);
  $("btn-engine-done").classList.toggle("hidden", s.phase !== "execute");
  $("btn-matches").classList.toggle("hidden", !(s.phase === "sync" || s.phase === "restore"));

  const c = $("coach");
  if (s.coach && s.coach.text) {
    c.className = "coach " + s.coach.kind;
    c.textContent = `${s.coach.move}: ${s.coach.text}`;
  } else c.className = "coach hidden";
  const w = $("warnings");
  w.innerHTML = "";
  (s.warnings || []).forEach(t => { const li = document.createElement("li"); li.textContent = t; w.appendChild(li); });

  // board + eval
  if (s.board_key !== boardKey) {
    boardKey = s.board_key;
    $("board").src = "/api/board.svg?k=" + encodeURIComponent(boardKey);
  }
  const cp = s.eval ? s.eval.cp : 0;
  const winW = 50 + 50 * (2 / (1 + Math.exp(-0.00368208 * cp)) - 1);
  $("eval-black").style.height = (100 - winW) + "%";
  $("eval-text").textContent = s.eval ? s.eval.text : "0.0";

  // moves
  const mv = $("moves");
  if (!s.history.length) { mv.textContent = "No moves yet."; mv.classList.add("muted"); }
  else {
    mv.classList.remove("muted");
    let html = "";
    for (let i = 0; i < s.history.length; i += 2) {
      const last1 = i === s.history.length - 1 ? " last" : "";
      const last2 = i + 1 === s.history.length - 1 ? " last" : "";
      html += `<span class="n">${i / 2 + 1}.</span><span class="${last1}">${s.history[i]}</span>` +
              `<span class="${last2}">${s.history[i + 1] || ""}</span>`;
    }
    mv.innerHTML = html;
    mv.scrollTop = mv.scrollHeight;
  }

  // motion / vision
  const moving = s.motion && s.motion.moving;
  for (const [d, t] of [["motion-dot", "motion-text"], ["motion-dot2", "motion-text2"]]) {
    $(d).className = "dot " + (cam.connected ? (moving ? "moving" : "still") : "");
    $(t).textContent = !cam.connected ? (cam.message || "camera offline") : moving ? "Hand / movement on board" : "Board steady";
  }
  const v = s.vision;
  if (v) {
    const reasons = { ok: "move recognised", no_change: "nothing changed", weak: "change too small",
      ambiguous: "ambiguous", extra_changes: "unexpected changes" };
    const cands = (v.candidates || []).slice(0, 3).map(x => `${x.san} ${x.score.toFixed(2)}`).join(" · ");
    $("vision-detail").innerHTML = `Last check ${v.time}: <span class="${v.accepted ? "ok" : "bad"}">` +
      `${reasons[v.reason] || v.reason}</span>` + (cands ? ` — candidates: ${cands}` : "") +
      (v.hot_squares && v.hot_squares.length ? ` — changed: ${v.hot_squares.join(" ")}` : "");
  }

  // controls reflect settings
  const st = s.settings;
  if (!levelDragging) { $("level").value = st.engine_level; }
  $("level-name").textContent = `${$("level").value} · ${s.level_name}`;
  $("t-coach").checked = !!st.coach;
  $("t-hints").checked = !!st.show_hints;
  $("t-orient").checked = !!st.auto_orient;
  $("t-collect").checked = !!st.collect_training_data;
  $("btn-hint").disabled = s.phase !== "human";
  $("btn-takeback").disabled = !["human", "execute", "over"].includes(s.phase) || !s.history.length;

  // setup tab
  const adv = $("advice");
  adv.innerHTML = "";
  (s.advice && s.advice.length ? s.advice : ["Calibrate first to get advice."]).forEach(t => {
    const li = document.createElement("li"); li.textContent = t; adv.appendChild(li); });
  if (s.pose) {
    $("pose").textContent = `Measured: lens ≈ ${s.pose.camera_height_squares} squares above the board, ` +
      `tilted ${s.pose.tilt_deg}° from vertical.`;
  }

  // speech + sounds (skip whatever was pending when the page loaded)
  if (lastSpeech === null) lastSpeech = s.speech.id;
  else if (s.speech.id !== lastSpeech) { lastSpeech = s.speech.id; speak(s.speech.text); }
  if (lastSound === null) lastSound = s.sound.id;
  else if (s.sound.id !== lastSound) { lastSound = s.sound.id; beep(s.sound.kind); }
}

function connect() {
  const es = new EventSource("/api/events");
  es.onmessage = (e) => { try { render(JSON.parse(e.data)); } catch (err) { console.error(err); } };
  es.onerror = () => { chip("chip-camera", "bad", "Server offline"); };
}

/* ---------------- play controls ---------------- */
document.querySelectorAll("#color-seg button").forEach(b => b.addEventListener("click", () => {
  chosenColor = b.dataset.color;
  document.querySelectorAll("#color-seg button").forEach(x => x.classList.toggle("on", x === b));
}));
$("level").addEventListener("input", () => { levelDragging = true;
  $("level-name").textContent = $("level").value; });
$("level").addEventListener("change", async () => { levelDragging = false;
  await post("/api/settings", { engine_level: +$("level").value }); });
$("btn-new").addEventListener("click", () => post("/api/new_game", { color: chosenColor, level: +$("level").value }));
$("btn-hint").addEventListener("click", () => post("/api/hint"));
$("btn-takeback").addEventListener("click", () => post("/api/takeback"));
$("btn-resync").addEventListener("click", async () => { const r = await post("/api/resync"); if (r.ok) toast("Re-synced", true); });
$("btn-matches").addEventListener("click", () => post("/api/resync"));
$("btn-engine-done").addEventListener("click", () => post("/api/engine_done"));
$("move-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const r = await post("/api/move", { move: $("move-input").value });
  if (r.ok) $("move-input").value = "";
});
for (const [id, key] of [["t-coach", "coach"], ["t-hints", "show_hints"], ["t-orient", "auto_orient"],
                         ["t-collect", "collect_training_data"]]) {
  $(id).addEventListener("change", (e) => post("/api/settings", { [key]: e.target.checked }));
}
$("promo").addEventListener("change", (e) => post("/api/settings", { promotion: e.target.value }));
$("btn-rot-l").addEventListener("click", () => post("/api/rotate", { delta: -1 }));
$("btn-rot-r").addEventListener("click", () => post("/api/rotate", { delta: 1 }));

$("btn-yolo").addEventListener("click", () => {
  const img = $("yolo-img");
  img.classList.remove("hidden");
  img.src = "/api/yolo_test.jpg?t=" + Date.now();
});

/* ---------------- training photos ---------------- */
const PIECE_GLYPH = { wk: "♔", wq: "♕", wr: "♖", wb: "♗", wn: "♘", wp: "♙",
  bk: "♚", bq: "♛", br: "♜", bb: "♝", bn: "♞", bp: "♟", empty: "□" };
let steps = [];
let stepIdx = store.get("stepIdx", 0);
let shots = store.get("shots", {});

async function loadDataset() {
  const r = await fetch("/api/dataset").then(x => x.json()).catch(() => null);
  if (!r) return;
  steps = r.steps;
  renderCounts(r.counts);
  renderStep();
}
function renderCounts(counts) {
  const el = $("counts");
  el.innerHTML = "";
  for (const k of ["wk", "wq", "wr", "wb", "wn", "wp", "empty", "bk", "bq", "br", "bb", "bn", "bp"]) {
    const d = document.createElement("div");
    d.className = "count" + ((counts[k] || 0) < 60 ? " low" : "");
    d.innerHTML = `<div class="p">${PIECE_GLYPH[k]}</div><div class="v">${counts[k] || 0}</div>`;
    d.title = k;
    el.appendChild(d);
  }
}
function renderStep() {
  if (!steps.length) return;
  stepIdx = Math.max(0, Math.min(steps.length - 1, stepIdx));
  store.set("stepIdx", stepIdx);
  const s = steps[stepIdx];
  $("step-title").textContent = s.title;
  $("step-how").textContent = s.how;
  $("step-diagram").src = `/api/dataset/diagram/${s.id}.svg`;
  $("step-status").textContent = `Photos of this arrangement: ${shots[s.id] || 0} (aim for 2 per lighting round)`;
  const dots = $("step-dots");
  dots.innerHTML = "";
  steps.forEach((x, i) => {
    const b = document.createElement("button");
    b.textContent = i + 1;
    b.className = (i === stepIdx ? "on " : "") + ((shots[x.id] || 0) >= 2 ? "done" : "");
    b.title = x.title;
    b.addEventListener("click", () => { stepIdx = i; renderStep(); });
    dots.appendChild(b);
  });
}
$("step-prev").addEventListener("click", () => { stepIdx--; renderStep(); });
$("step-next").addEventListener("click", () => { stepIdx++; renderStep(); });
$("step-capture").addEventListener("click", async () => {
  const btn = $("step-capture");
  if (btn.disabled || !steps.length) return;
  btn.disabled = true; btn.classList.add("counting");
  for (let n = 3; n > 0; n--) { btn.textContent = `Hands off… ${n}`; beep("move"); await new Promise(r => setTimeout(r, 1000)); }
  btn.textContent = "Capturing…";
  const s = steps[stepIdx];
  const r = await post("/api/dataset/capture", { step: s.id });
  btn.disabled = false; btn.classList.remove("counting"); btn.textContent = "📸 Take photo";
  if (r.ok) {
    shots[s.id] = (shots[s.id] || 0) + 1; store.set("shots", shots);
    beep("ok");
    renderCounts(r.counts);
    renderStep();
    $("step-status").textContent = `Saved ${r.saved} square images. Photos of this arrangement: ${shots[s.id]}.`;
  } else {
    beep("error");
    $("step-status").textContent = r.error || "Capture failed.";
  }
});

/* ---------------- calibration ---------------- */
const cal = { img: new Image(), pts: [], drag: -1, scale: 1, mouse: null, size: [1280, 720] };
const cv = $("calib-canvas");
const ctx = cv.getContext("2d");

function solveHomography(src, dst) {
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  for (let c = 0; c < 8; c++) {           // Gaussian elimination with pivoting
    let p = c;
    for (let r = c + 1; r < 8; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = c + 1; r < 8; r++) {
      const f = A[r][c] / A[c][c];
      for (let k = c; k < 8; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  const h = new Array(8);
  for (let r = 7; r >= 0; r--) {
    let s = b[r];
    for (let k = r + 1; k < 8; k++) s -= A[r][k] * h[k];
    h[r] = s / A[r][r];
  }
  return [...h, 1];
}
function applyH(H, x, y) {
  const w = H[6] * x + H[7] * y + H[8];
  return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
}
function orderCorners(p) {
  const cx = p.reduce((a, q) => a + q[0], 0) / 4, cy = p.reduce((a, q) => a + q[1], 0) / 4;
  return [...p].sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
}
function drawCalib() {
  if (!cal.img.naturalWidth) return;
  const s = cal.scale;
  ctx.drawImage(cal.img, 0, 0, cv.width, cv.height);
  if (cal.pts.length === 4) {
    const H = solveHomography([[0, 0], [8, 0], [8, 8], [0, 8]], orderCorners(cal.pts));
    ctx.strokeStyle = "rgba(120,230,120,.9)"; ctx.lineWidth = 1;
    for (let i = 0; i <= 8; i++) {
      for (const [a, b] of [[[i, 0], [i, 8]], [[0, i], [8, i]]]) {
        const p = applyH(H, ...a), q = applyH(H, ...b);
        ctx.beginPath(); ctx.moveTo(p[0] * s, p[1] * s); ctx.lineTo(q[0] * s, q[1] * s); ctx.stroke();
      }
    }
  } else if (cal.pts.length > 1) {
    ctx.strokeStyle = "#f59f00"; ctx.beginPath();
    cal.pts.forEach((p, i) => i ? ctx.lineTo(p[0] * s, p[1] * s) : ctx.moveTo(p[0] * s, p[1] * s));
    ctx.stroke();
  }
  cal.pts.forEach((p, i) => {
    ctx.fillStyle = "#f59f00"; ctx.strokeStyle = "#000"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(p[0] * s, p[1] * s, 7, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#000"; ctx.font = "bold 10px sans-serif"; ctx.fillText(i + 1, p[0] * s - 3, p[1] * s + 3.5);
  });
  if (cal.mouse) {                     // magnifier
    const [mx, my] = cal.mouse, z = 4, r = 22, box = 2 * r * z;
    const bx = mx * s + 20 + box > cv.width ? mx * s - 20 - box : mx * s + 20;
    const by = Math.max(0, Math.min(cv.height - box, my * s - box / 2));
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(cal.img, mx - r, my - r, 2 * r, 2 * r, bx, by, box, box);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(bx, by, box, box);
    ctx.strokeStyle = "#f00"; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(bx + box / 2, by); ctx.lineTo(bx + box / 2, by + box);
    ctx.moveTo(bx, by + box / 2); ctx.lineTo(bx + box, by + box / 2); ctx.stroke();
    ctx.restore();
  }
  $("calib-status").textContent = cal.pts.length < 4 ? `Click corner ${cal.pts.length + 1} of 4` :
    "Grid shown — adjust if needed, then Auto-snap and Save.";
}
function loadCalibImage() {
  cal.img = new Image();
  cal.img.onload = () => {
    cal.size = [cal.img.naturalWidth, cal.img.naturalHeight];
    const w = Math.min(cal.img.naturalWidth, cv.parentElement.clientWidth || 1100);
    cal.scale = w / cal.img.naturalWidth;
    cv.width = w; cv.height = Math.round(cal.img.naturalHeight * cal.scale);
    drawCalib();
  };
  cal.img.onerror = () => { $("calib-status").textContent = "No camera image — is DroidCam streaming?"; };
  cal.img.src = "/api/frame.jpg?t=" + Date.now();
}
async function openCalib() {
  $("calib").classList.remove("hidden");
  const c = await fetch("/api/calibration").then(r => r.json()).catch(() => ({}));
  cal.pts = (c && c.corners) ? c.corners.map(p => [...p]) : [];
  loadCalibImage();
}
function evtPt(e) {
  const r = cv.getBoundingClientRect();
  const k = cv.width / r.width;
  return [(e.clientX - r.left) * k / cal.scale, (e.clientY - r.top) * k / cal.scale];
}
cv.addEventListener("mousedown", (e) => {
  const p = evtPt(e);
  const hit = cal.pts.findIndex(q => Math.hypot(q[0] - p[0], q[1] - p[1]) * cal.scale < 14);
  if (hit >= 0) cal.drag = hit;
  else if (cal.pts.length < 4) { cal.pts.push(p); cal.drag = cal.pts.length - 1; }
  drawCalib();
});
cv.addEventListener("mousemove", (e) => {
  const p = evtPt(e);
  cal.mouse = p;
  if (cal.drag >= 0) cal.pts[cal.drag] = p;
  drawCalib();
});
window.addEventListener("mouseup", () => { cal.drag = -1; });
cv.addEventListener("mouseleave", () => { cal.mouse = null; drawCalib(); });
$("btn-calibrate").addEventListener("click", openCalib);
$("calib-close").addEventListener("click", () => $("calib").classList.add("hidden"));
$("calib-refresh").addEventListener("click", loadCalibImage);
$("calib-reset").addEventListener("click", () => { cal.pts = []; drawCalib(); });
$("calib-snap").addEventListener("click", async () => {
  if (cal.pts.length !== 4) return toast("Place 4 corners first");
  $("calib-status").textContent = "Snapping…";
  const r = await post("/api/calibration/refine", { corners: cal.pts });
  if (r.ok) { cal.pts = r.corners; drawCalib(); $("calib-status").textContent = "Snapped to the grid lines."; }
});
$("calib-save").addEventListener("click", async () => {
  if (cal.pts.length !== 4) return toast("Place 4 corners first");
  const r = await post("/api/calibration", { corners: cal.pts, frame_size: cal.size });
  if (r.ok) { $("calib").classList.add("hidden"); toast("Calibration saved", true); }
});

/* ---------------- detect & resume position ---------------- */
const FEN_GLYPH = { K: "♔", Q: "♕", R: "♖", B: "♗", N: "♘", P: "♙",
  k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
const PALETTE = ["K", "Q", "R", "B", "N", "P", "k", "q", "r", "b", "n", "p", ""];
const pos = { grid: Array.from({ length: 8 }, () => Array(8).fill("")),
  turn: "white", color: "white", sel: null, low: new Set() };

function parseFenGrid(fen) {
  const placement = (fen || "").split(" ")[0] || "8/8/8/8/8/8/8/8";
  return placement.split("/").map(row => {
    const out = [];
    for (const ch of row) {
      if (ch >= "1" && ch <= "8") out.push(...Array(+ch).fill(""));
      else out.push(ch);
    }
    while (out.length < 8) out.push("");
    return out.slice(0, 8);
  });
}

function buildFen() {
  const rows = pos.grid.map(row => {
    let s = "", empty = 0;
    for (const c of row) {
      if (!c) empty++;
      else { if (empty) { s += empty; empty = 0; } s += c; }
    }
    return s + (empty || "");
  });
  let castling = "";
  if (pos.grid[7][4] === "K") { if (pos.grid[7][7] === "R") castling += "K"; if (pos.grid[7][0] === "R") castling += "Q"; }
  if (pos.grid[0][4] === "k") { if (pos.grid[0][7] === "r") castling += "k"; if (pos.grid[0][0] === "r") castling += "q"; }
  return `${rows.join("/")} ${pos.turn === "black" ? "b" : "w"} ${castling || "-"} - 0 1`;
}

function renderPosBoard() {
  const el = $("pos-board");
  el.innerHTML = "";
  const flip = pos.color === "black";
  for (let vi = 0; vi < 8; vi++) {
    const r = flip ? 7 - vi : vi;
    for (let vj = 0; vj < 8; vj++) {
      const f = flip ? 7 - vj : vj;
      const sqName = "abcdefgh"[f] + (8 - r);
      const sq = document.createElement("div");
      const light = (r + f) % 2 === 0;
      const sel = pos.sel && pos.sel[0] === r && pos.sel[1] === f;
      sq.className = "pos-sq " + (light ? "light" : "dark") + (sel ? " sel" : "") + (pos.low.has(sqName) ? " low" : "");
      sq.title = sqName;
      const ch = pos.grid[r][f];
      if (ch) {
        const sp = document.createElement("span");
        sp.className = ch === ch.toUpperCase() ? "wp" : "bp";
        sp.textContent = FEN_GLYPH[ch] || ch;
        sq.appendChild(sp);
      }
      sq.addEventListener("click", () => { pos.sel = [r, f]; renderPosBoard(); });
      el.appendChild(sq);
    }
  }
  document.querySelectorAll("#pos-turn-seg button").forEach(b => b.classList.toggle("on", b.dataset.turn === pos.turn));
  document.querySelectorAll("#pos-color-seg button").forEach(b => b.classList.toggle("on", b.dataset.color === pos.color));
}

function buildPalette() {
  const pal = $("pos-palette");
  pal.innerHTML = "";
  for (const ch of PALETTE) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = ch ? "" : "clear";
    b.textContent = ch ? FEN_GLYPH[ch] : "Clear";
    b.title = ch ? `Set ${ch}` : "Empty square";
    b.addEventListener("click", () => {
      if (!pos.sel) return toast("Click a square on the detected board first");
      const [r, f] = pos.sel;
      pos.grid[r][f] = ch;
      pos.low.delete("abcdefgh"[f] + (8 - r));
      renderPosBoard();
    });
    pal.appendChild(b);
  }
}
buildPalette();

async function scanPosition() {
  $("pos-status").textContent = "Scanning board from camera…";
  $("pos-continue").disabled = true;
  const r = await post("/api/detect_position", { turn: pos.turn });
  $("pos-continue").disabled = false;
  if (!r.ok) {
    $("pos-status").textContent = r.error || "Detection failed.";
    return;
  }
  pos.grid = parseFenGrid(r.fen);
  pos.turn = r.turn || pos.turn;
  pos.low = new Set(r.low_conf_squares || []);
  pos.sel = null;
  renderPosBoard();
  const pct = Math.round((r.avg_conf || 0) * 100);
  $("pos-status").textContent = r.issue
    ? `${r.piece_count} pieces (${pct}% conf) — ${r.issue}`
    : `${r.piece_count} pieces detected (${pct}% avg confidence).${pos.low.size ? " Amber dots = low confidence." : ""}`;
}

function closePosModal() {
  $("pos-modal").classList.add("hidden");
  $("pos-cam").src = "";
}

$("btn-detect-pos").addEventListener("click", () => {
  pos.color = chosenColor;
  pos.turn = "white";
  $("pos-modal").classList.remove("hidden");
  $("pos-cam").src = `/video_feed?mode=topdown&t=${Date.now()}`;
  scanPosition();
});
$("pos-close").addEventListener("click", closePosModal);
$("pos-rescan").addEventListener("click", scanPosition);
$("pos-rot-l").addEventListener("click", async () => { await post("/api/rotate", { delta: -1 }); await scanPosition(); });
$("pos-rot-r").addEventListener("click", async () => { await post("/api/rotate", { delta: 1 }); await scanPosition(); });
document.querySelectorAll("#pos-turn-seg button").forEach(b => b.addEventListener("click", () => {
  pos.turn = b.dataset.turn; renderPosBoard();
}));
document.querySelectorAll("#pos-color-seg button").forEach(b => b.addEventListener("click", () => {
  pos.color = b.dataset.color; renderPosBoard();
}));
$("pos-continue").addEventListener("click", async () => {
  const fen = buildFen();
  const r = await post("/api/resume_position", { fen, color: pos.color, level: +$("level").value });
  if (r.ok) {
    chosenColor = pos.color;
    document.querySelectorAll("#color-seg button").forEach(x => x.classList.toggle("on", x.dataset.color === chosenColor));
    closePosModal();
    toast("Resumed game from detected position", true);
  }
});

/* ---------------- boot ---------------- */
setTab("play");
connect();
