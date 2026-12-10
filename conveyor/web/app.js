const ROWS = 6; // object table height
const WINDOW_S = 60; // chart width
const SIGNAL_TIMEOUT_MS = 2000;
const DIGIT_INTERVAL_MS = 250; // numbers refresh slowly enough to read
const LIGHT_NOTICE_S = 8;
const CONFIDENCE_TICKS = 10;

const STATE = {
  STARTING_UP: ["STARTING UP", ""],
  RUNNING: ["RUNNING", ""],
  ACCELERATING: ["SPEEDING UP", ""],
  SLOWING: ["SLOWING", "warn"],
  STOPPED: ["STOPPED", "bad"],
};
const MOTION = {
  MEASURING: ["measuring", ""],
  RIDING: ["with belt", ""],
  SLIPPING: ["slipping", "warn"],
  JAMMED: ["JAMMED", "bad"],
  STOPPED: ["stopped", ""],
};
const EVENT_TONE = { BELT_STOPPED: "bad", JAM: "bad", LIGHT_CHANGE: "warn" };

const $ = (id) => document.getElementById(id);
const css = getComputedStyle(document.documentElement);
const colour = (name) => css.getPropertyValue(name).trim();

let latest = null;
let lastMessageAt = -Infinity;
let lastDigitsAt = 0;
let lastCount = null;
let belt = { state: null, since: 0 };
let history = []; // [t, belt speed, stopped]
let counts = []; // count events, oldest first
let beltEvents = []; // every other event, oldest first
let chartTop = 100;

/* ---- formatting ---- */

const clock = (date) => date.toLocaleTimeString("en-GB");
const whole = (n) => (n == null ? "–" : String(Math.round(n)));

function signed(n) {
  const r = Math.round(n);
  return r === 0 ? "0" : (r > 0 ? "+" : "−") + Math.abs(r);
}

function duration(s) {
  return `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
}

function plural(n, word) {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/* ---- data ---- */

function onData(data) {
  lastMessageAt = performance.now();
  latest = data;
  if (data.t != null) {
    remember(data);
    showCount(data.count);
    showState(data);
    if (lastMessageAt - lastDigitsAt > DIGIT_INTERVAL_MS) {
      lastDigitsAt = lastMessageAt;
      showDigits(data);
    }
  }
  showSignal();
  drawChart();
}

function remember(data) {
  if (data.history.length) {
    // First message after (re)connecting carries the whole recent past.
    history = data.history;
    counts = [];
    beltEvents = [];
  }
  if (data.belt_state !== "STARTING_UP") history.push([data.t, data.belt_speed_mm_s, data.belt_state === "STOPPED"]);

  const oldest = data.t - WINDOW_S;
  const first = history.findIndex((p) => p[0] >= oldest);
  if (first > 1) history = history.slice(first - 1);

  const isCount = (e) => e.kind === "COUNT";
  if (!data.events.length) return;
  counts = counts.concat(data.events.filter(isCount)).slice(-200);
  beltEvents = beltEvents.concat(data.events.filter((e) => !isCount(e))).slice(-20);
  showLog();
}

/* ---- readings ---- */

function showCount(count) {
  if (count === lastCount) return;
  $("count").textContent = count;
  if (count > lastCount && lastCount !== null) {
    $("count").animate([{ transform: "scale(1.06)" }, { transform: "none" }], {
      duration: 300,
      easing: "ease-out",
    });
  }
  lastCount = count;
}

function showState(data) {
  if (data.belt_state !== belt.state) belt = { state: data.belt_state, since: data.t };
  const [word, tone] = STATE[data.belt_state];
  $("state").className = `state ${tone}`;
  $("state-word").textContent = word;
  $("state-since").textContent = `for ${duration(Math.max(0, data.t - belt.since))}`;
}

function showDigits(data) {
  $("line").textContent = data.line;
  $("camera").textContent = sourceName(data.source);
  $("health").textContent =
    `light ${Math.round(data.light_level * 100)} %    ${data.fps.toFixed(0)} fps    ${data.latency_ms.p50.toFixed(0)} ms latency`;
  $("per-minute").textContent = whole(data.throughput_per_min);
  $("on-belt").textContent = data.objects.length;
  $("belt-speed").textContent = whole(data.belt_speed_mm_s);
  $("belt-mpm").textContent = (data.belt_speed_mm_s * 0.06).toFixed(1);

  const lit = Math.round(data.belt_confidence * CONFIDENCE_TICKS);
  [...$("ticks").children].forEach((tick, i) => tick.classList.toggle("on", i < lit));
  $("confidence").classList.toggle("warn", data.belt_confidence < 0.4);
  showObjects(data);
}

function sourceName({ spec = "", size }) {
  const name = /^\d+$/.test(spec) ? `Camera ${spec}` : spec.replace(/\/\/[^@/]*@/, "//").split(/[\\/]/).at(-1);
  return size ? `${name}, ${size[0]} × ${size[1]}` : name;
}

/* An object keeps its row for as long as it is on the belt, so rows never jump. */
const slots = new Array(ROWS).fill(null);

function showObjects({ objects, belt_speed_mm_s }) {
  const byId = new Map(objects.map((o) => [o.id, o]));
  slots.forEach((id, i) => byId.has(id) || (slots[i] = null));
  const urgent = (o) => (MOTION[o.motion][1] ? 0 : 1);
  for (const o of objects.filter((o) => !slots.includes(o.id)).sort((a, b) => urgent(a) - urgent(b))) {
    const free = slots.indexOf(null);
    if (free < 0) break;
    slots[free] = o.id;
  }

  slots.forEach((id, i) => {
    const row = $("rows").rows[i];
    const o = byId.get(id);
    const [word, tone] = o ? MOTION[o.motion] : ["", ""];
    row.className = tone;
    row.cells[0].textContent = o ? `#${o.id}` : "";
    const speed = o?.speed_mm_s == null ? null : Math.max(0, o.speed_mm_s);
    row.cells[1].textContent = o ? whole(speed) : "";
    row.cells[2].textContent = speed == null ? "" : signed(speed - belt_speed_mm_s);
    row.cells[3].textContent = word;
  });
  const hidden = objects.length - slots.filter((id) => id !== null).length;
  $("more").textContent = hidden > 0 ? `+${hidden} more` : "";
}

function showLog() {
  const item = (e, text) => {
    const li = document.createElement("li");
    const time = document.createElement("time");
    const span = document.createElement("span");
    li.className = EVENT_TONE[e.kind] ?? "";
    time.textContent = clock(new Date(e.wall * 1000));
    span.textContent = text;
    li.append(time, span);
    return li;
  };
  const recent = (list) => list.slice(-5).reverse();
  $("belt-events").replaceChildren(...recent(beltEvents).map((e) => item(e, e.message)));
  $("count-events").replaceChildren(
    ...recent(counts).map((e) => item(e, e.speed_mm_s == null ? `#${e.object_id}` : `#${e.object_id} at ${whole(e.speed_mm_s)} mm/s`)),
  );
}

/* ---- alarms and signal ---- */

function signalLost() {
  const silent = performance.now() - lastMessageAt > SIGNAL_TIMEOUT_MS;
  const frozen = latest?.status === "running" && latest.frame_age_s * 1000 > SIGNAL_TIMEOUT_MS;
  return silent || frozen || latest?.status === "error";
}

function showSignal() {
  const lost = signalLost();
  const waiting = latest?.t == null;
  document.body.classList.toggle("stale", lost || waiting);
  document.body.dataset.signal = lost ? "lost" : waiting ? "waiting" : "ok";
  $("no-signal").hidden = !lost;
  if (lost) {
    $("state").className = "state";
    $("state-word").textContent = "UNKNOWN";
    $("state-since").textContent = "";
  }
  const [tone, title, detail] = lost ? lostAlarm() : waiting ? ["", "", "Waiting for the camera"] : topAlarm(latest);
  $("alarm").className = `alarm ${tone}`;
  $("alarm").children[0].textContent = title;
  $("alarm").children[1].textContent = detail;
}

function lostAlarm() {
  return ["bad", "NO SIGNAL", latest?.error ?? "The camera stream has dropped. Readings below are the last received."];
}

/** The single most important thing wrong right now. */
function topAlarm(data) {
  const names = (list) => list.map((o) => `#${o.id}`).join(", ");
  const jammed = data.objects.filter((o) => o.motion === "JAMMED");
  if (jammed.length) {
    const verb = jammed.length === 1 ? "is" : "are";
    return ["bad", "JAM", `${names(jammed)} ${verb} not moving while the belt runs at ${whole(data.belt_speed_mm_s)} mm/s`];
  }
  if (data.belt_state === "STOPPED") {
    return ["bad", "BELT STOPPED", `${plural(data.objects.length, "object")} on the belt`];
  }
  const slipping = data.objects.filter((o) => o.motion === "SLIPPING");
  if (slipping.length) return ["warn", "SLIP", `${names(slipping)} moving slower than the belt`];
  const light = beltEvents.findLast((e) => e.kind === "LIGHT_CHANGE");
  if (light && data.t >= light.t && data.t - light.t < LIGHT_NOTICE_S) return ["warn", "LIGHT CHANGED", light.message];
  return ["", "", data.status === "ended" ? "End of recording" : "No active alarms"];
}

/* ---- pictures ---- */

async function refreshLinescan() {
  try {
    const response = await fetch("/linescan.jpg");
    if (response.status === 200) {
      const image = await createImageBitmap(await response.blob());
      const canvas = $("linescan");
      if (canvas.width !== image.width || canvas.height !== image.height) {
        canvas.width = image.width;
        canvas.height = image.height;
      }
      canvas.getContext("2d").drawImage(image, 0, 0);
      image.close();
    }
  } catch {
    // The signal check reports the outage; keep the last strip on screen.
  }
  setTimeout(refreshLinescan, 80);
}

function drawChart() {
  const canvas = $("chart");
  const rem = parseFloat(css.fontSize);
  const dpr = devicePixelRatio;
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const box = { left: 3 * rem, right: w - 0.5 * rem, top: 0.5 * rem, bottom: h - 1.5 * rem };
  const now = history.at(-1)?.[0] ?? 0;
  const peak = Math.max(0, ...history.map((p) => p[1]));
  while (peak * 1.1 > chartTop) chartTop += 50;
  const x = (t) => box.right - ((now - t) / WINDOW_S) * (box.right - box.left);
  const y = (v) => box.bottom - (v / chartTop) * (box.bottom - box.top);

  ctx.font = `${0.9375 * rem}px Bahnschrift, "Segoe UI", sans-serif`;
  ctx.fillStyle = colour("--label");
  ctx.strokeStyle = "#383c40";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const v of [0, chartTop / 2, chartTop]) {
    const py = Math.round(y(v)) + 0.5;
    ctx.beginPath();
    ctx.moveTo(box.left, py);
    ctx.lineTo(box.right, py);
    ctx.stroke();
    ctx.fillText(v, box.left - 0.5 * rem, py);
  }
  ctx.textBaseline = "bottom";
  for (const ago of [60, 45, 30, 15, 0]) {
    ctx.textAlign = ago === 0 ? "right" : ago === 60 ? "left" : "center";
    ctx.fillText(ago ? `−${ago} s` : "now", x(now - ago), h);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(box.left, 0, box.right - box.left + 0.5 * rem, box.bottom + 2);
  ctx.clip();

  ctx.fillStyle = "rgb(216 51 42 / .4)";
  for (let i = 1; i < history.length; i++) {
    if (history[i][2]) {
      const left = Math.floor(x(history[i - 1][0]));
      ctx.fillRect(left, box.top, Math.floor(x(history[i][0])) - left, box.bottom - box.top);
    }
  }

  ctx.strokeStyle = colour("--text");
  ctx.lineWidth = 2;
  ctx.lineJoin = "round";
  ctx.beginPath();
  history.forEach(([t, v], i) => (i ? ctx.lineTo(x(t), y(v)) : ctx.moveTo(x(t), y(v))));
  ctx.stroke();

  ctx.fillStyle = colour("--value");
  for (const e of counts) {
    if (e.speed_mm_s == null || e.t < now - WINDOW_S) continue;
    ctx.beginPath();
    ctx.arc(x(e.t), y(e.speed_mm_s), 0.25 * rem, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}

/* ---- start ---- */

for (let i = 0; i < ROWS; i++) {
  const row = $("rows").insertRow();
  for (let c = 0; c < 4; c++) row.insertCell().className = c === 1 || c === 2 ? "num" : "";
}
$("ticks").append(...Array.from({ length: CONFIDENCE_TICKS }, () => document.createElement("i")));

$("reset").onclick = () => {
  if (confirm("Reset the count to zero?")) fetch("/reset", { method: "POST" });
};

const stream = new EventSource("/stream");
stream.onmessage = (e) => onData(JSON.parse(e.data));
let dropped = false;
stream.onerror = () => (dropped = true);
stream.onopen = () => {
  if (dropped) $("video").src = `/video?${Date.now()}`; // a broken MJPEG image does not recover by itself
  dropped = false;
};

const tickClock = () => ($("clock").textContent = clock(new Date()));
tickClock();
setInterval(() => {
  tickClock();
  showSignal();
}, 500);
setTimeout(refreshLinescan, 200);
addEventListener("resize", drawChart);
