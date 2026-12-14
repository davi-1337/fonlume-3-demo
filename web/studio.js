import { pt, en } from "./words.js";
import { ribbon, WeightPanel, inspect } from "./scope.js";

const $ = (id) => document.getElementById(id);
const $$ = (selector) => document.querySelectorAll(selector);
const icon = (node, name) =>
  node.querySelector("use").setAttribute("href", "#" + name);
const models = ["s8", "c4"];
const panels = {};
let lang = pt;
let state = "boot",
  status = "preparing",
  notice = "",
  online = false;
let atlas,
  last,
  example,
  take,
  context,
  player,
  stamp = 0;
let progress = 0,
  interim = false;
const wave = ribbon($("wave"));
const ws = new WebSocket("ws://" + location.host + "/stream");
const send = (data) => {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(data));
};
const available = () => online && (state === "ready" || state === "done");
const locale = () => (lang === pt ? "pt-BR" : "en-US");

for (const model of models) {
  const view = $("panel").content.firstElementChild.cloneNode(true);
  view.classList.add(model);
  const find = (key) => view.querySelector(key);
  const panel = (panels[model] = {
    view,
    text: find("p"),
    copy: find(".copy"),
    map: find(".map"),
    ms: find(".latency"),
    weights: new WeightPanel(find("canvas"), model),
    content: "",
  });
  icon(find(".badge"), model === "s8" ? "sound" : "spark");
  panel.copy.onclick = async () => {
    try {
      await navigator.clipboard.writeText(panel.content);
      icon(panel.copy, "check");
      panel.copy.title = lang.copied;
      setTimeout(() => {
        icon(panel.copy, "copy");
        panel.copy.title = lang.copy;
      }, 1100);
    } catch {
      message("copyError");
    }
  };
  panel.map.onclick = () => openAtlas(model);
  $("panels").append(view);
}

function showText(model, text) {
  const p = panels[model];
  p.content = text;
  p.text.classList.toggle("empty", !text);
  p.text.textContent = text || lang[model === "s8" ? "rawEmpty" : "draftEmpty"];
  p.copy.disabled = !text || !available();
  if (!available())
    p.text.parentElement.scrollTop = p.text.parentElement.scrollHeight;
}

function updateMaps() {
  for (const model of models) {
    const p = panels[model],
      view = p.view,
      meta = atlas?.[model];
    view.querySelector(".weights").textContent = meta
      ? meta.size.toLocaleString(locale()) + " " + lang.weights
      : "";
    view.querySelector(".layer-label").textContent = meta
      ? meta.layers.length + " " + lang.layers + " · Q / V"
      : "";
    view.querySelector(".count").textContent = meta
      ? p.weights.total.toLocaleString(locale()) + " " + lang.calls
      : "";
  }
}

function message(code) {
  notice = code;
  $("notice").hidden = !code;
  $("notice").textContent = lang[code] || "";
}

function showTime(seconds) {
  $("elapsed").textContent =
    "00:" + String(Math.min(35, Math.floor(seconds))).padStart(2, "0");
}

function render() {
  const idle = available(),
    recording = state === "recording",
    booting = state === "boot";
  document.body.dataset.state = state;
  document.body.toggleAttribute("data-online", online);
  $("engine").textContent =
    lang[online ? "local" : state === "dead" ? "disconnected" : "connect"];
  $("status").textContent =
    lang[status] + (booting && progress > 0 ? " · " + progress + "%" : "");
  $("progress").hidden = !booting;
  $("progress").firstElementChild.style.width = progress + "%";
  $("language").disabled = !idle;
  $("upload").disabled = $("example").disabled = !idle;
  $("record").disabled = !idle && !recording;
  $("action").textContent =
    lang[
      recording
        ? "stop"
        : idle
          ? "start"
          : state === "dead"
            ? "unavailable"
            : booting
              ? "load"
              : "work"
    ];
  icon($("record"), recording ? "stop" : "mic");
  $("record").querySelector("kbd").hidden = !(recording || idle);
  $("replay").hidden = !last || !idle;
  $("replay").title = $("replay").ariaLabel = lang[player ? "pause" : "replay"];
  $("speed").hidden = !last?.ms;
  $("speed").textContent = last?.ms ? last.ms + " ms " + lang.total : "";
  $("max").hidden = !!last && idle;
  $("clear").disabled = !(idle && (last || notice));
  for (const m of models) {
    const p = panels[m];
    p.map.disabled = !atlas;
    p.copy.disabled = !p.content || !idle;
    p.text.classList.toggle(
      "working",
      (m === "s8" && (recording || state === "decoding")) ||
        (m === "c4" && state === "editing"),
    );
  }
}

function move(next, label = next) {
  state = next;
  status = label;
  render();
}

function translate() {
  document.documentElement.lang = locale();
  document.title = "Fonlume 3 · " + lang.title;
  for (const node of $$("[data-t]")) node.textContent = lang[node.dataset.t];
  $("locale").textContent = lang === pt ? "EN" : "PT";
  $("locale").ariaLabel = lang === pt ? "English" : "Português";
  $("help").ariaLabel = $("help").title = lang.helpTitle;
  $("language").ariaLabel = lang.micLanguage;
  $("example").title = lang.synthetic;
  $("matrix").ariaLabel = lang.matrixName;
  for (const c of $$(".close")) c.ariaLabel = lang.close;
  for (const m of models) {
    const p = panels[m];
    const title = lang[m === "s8" ? "sound" : "draft"];
    p.view.querySelector("h2").textContent = title;
    p.view.querySelector("strong").textContent = lang[m];
    p.copy.ariaLabel = lang.copy + " · " + title;
    p.copy.title = lang.copy;
    p.map.ariaLabel = lang.openWeights + " · " + lang[m];
    p.map.title = lang.openWeights;
    showText(m, p.content);
  }
  updateMaps();
  message(notice);
  render();
}

function stopPlayer() {
  if (player) {
    const current = player;
    player = null;
    current.onended = null;
    current.stop();
    current.disconnect();
    wave.listen(false);
    icon($("replay"), "play");
    if (last) showTime(last.buffer.duration);
    render();
  }
}

function reset() {
  stopPlayer();
  last = null;
  example = false;
  interim = false;
  for (const m of models) {
    const p = panels[m];
    showText(m, "");
    p.ms.textContent = "";
    p.weights.reset();
  }
  message("");
  showTime(0);
  updateMaps();
}

function release() {
  const t = take;
  take = null;
  if (!t) return;
  clearTimeout(t.timer);
  if (t.stream) {
    t.stream.getTracks().forEach((track) => {
      track.onended = null;
      track.stop();
    });
    t.source?.disconnect();
    t.node?.disconnect();
    t.mute?.disconnect();
    t.node?.port.close();
  }
  wave.listen(false);
}

function abort(code = "") {
  if (take?.started) send({ type: "cancel" });
  release();
  reset();
  move("ready");
  message(code);
  render();
}

async function audio() {
  if (!context || context.state === "closed") context = new AudioContext();
  if (context.state !== "running") await context.resume();
  return context;
}

function begin(rate, live) {
  take.rate = rate;
  take.started = true;
  send({ type: "start", rate, language: $("language").value, live });
}

function push(data) {
  if (ws.readyState !== WebSocket.OPEN || !take) return;
  const frames = data.subarray(
    0,
    Math.min(data.length, 35 * take.rate - take.size),
  );
  if (frames.length) {
    take.size += frames.length;
    take.chunks.push(frames);
    ws.send(frames);
    showTime(take.size / take.rate);
    wave.feed(frames);
  }
  if (take.size >= 35 * take.rate && state === "recording") finish();
}

function finalize() {
  if (!take) return;
  const { rate, chunks, size } = take;
  if (!size) {
    abort("nothing");
    return;
  }
  const buffer = context.createBuffer(1, size, rate);
  let offset = 0;
  for (const block of chunks) {
    buffer.copyToChannel(block, 0, offset);
    offset += block.length;
  }
  last = { buffer };
  take.chunks = [];
  send({ type: "finish" });
  move("decoding");
  // Release the device as soon as the final frame is on the wire.
  release();
  take = { started: true, final: true };
}

function finish() {
  if (!take || state !== "recording") return;
  move("decoding");
  take.node.port.postMessage("finish");
  take.timer = setTimeout(() => {
    if (take && !take.final) finalize();
  }, 300);
}

async function start() {
  if (!available()) return;
  reset();
  const current = (take = { size: 0, chunks: [] });
  move("permission", "wait");
  try {
    const ctx = await audio();
    if (take !== current) return;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
      },
      video: false,
    });
    if (take !== current) {
      stream.getTracks().forEach((tr) => tr.stop());
      return;
    }
    current.stream = stream;
    stream.getAudioTracks()[0].onended = () => {
      if (take === current) abort("lost");
    };
    await ctx.audioWorklet.addModule("/recorder.js");
    if (take !== current) return;
    const source = (current.source = ctx.createMediaStreamSource(stream));
    const node = (current.node = new AudioWorkletNode(ctx, "capture", {
      channelCount: 1,
      channelCountMode: "explicit",
    }));
    const mute = (current.mute = ctx.createGain());
    mute.gain.value = 0;
    node.port.onmessage = ({ data }) => {
      if (take !== current) return;
      if (data === null) finalize();
      else push(data);
    };
    begin(ctx.sampleRate, true);
    source.connect(node).connect(mute).connect(ctx.destination);
    wave.listen(true);
    move("recording", "record");
  } catch {
    if (take === current) abort("mic");
  }
}

function toggle() {
  if (state === "recording") finish();
  else if (available()) start();
}

async function fromFile(file) {
  if (!available()) return;
  reset();
  move("importing");
  const current = (take = { size: 0, chunks: [] });
  example = !file;
  try {
    const ctx = await audio();
    if (file && (file.size > 48 * 1024 * 1024 || file.size === 0))
      throw Error("size");
    const response =
      file ||
      (await fetch("/example/" + ($("language").value === "en" ? "en" : "pt")));
    if (!file && !response.ok) throw Error("sample");
    const decoded = await ctx.decodeAudioData(await response.arrayBuffer());
    if (take !== current) return;
    if (
      !decoded.length ||
      decoded.duration > 35 ||
      decoded.numberOfChannels > 8
    )
      throw Error("duration");
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      const input = decoded.getChannelData(c);
      for (let i = 0; i < input.length; i++)
        mono[i] += input[i] / decoded.numberOfChannels;
    }
    begin(decoded.sampleRate, false);
    for (let offset = 0; offset < mono.length; offset += 16384)
      push(mono.subarray(offset, offset + 16384));
    finalize();
  } catch {
    if (take === current) abort(file ? "format" : "noVoice");
  }
}

async function replay() {
  if (player) {
    stopPlayer();
    return;
  }
  if (!last || !available()) return;
  const ctx = await audio();
  if (!last || !available()) return;
  const node = (player = ctx.createBufferSource());
  node.buffer = last.buffer;
  const meter = ctx.createAnalyser();
  meter.fftSize = 1024;
  const values = new Float32Array(meter.fftSize);
  node.connect(meter).connect(ctx.destination);
  node.onended = () => {
    if (player === node) stopPlayer();
  };
  icon($("replay"), "pause");
  render();
  const began = ctx.currentTime;
  node.start();
  wave.listen(true);
  function step() {
    if (player !== node) return;
    meter.getFloatTimeDomainData(values);
    wave.feed(values);
    showTime(ctx.currentTime - began);
    requestAnimationFrame(step);
  }
  step();
}

let model;
function openAtlas(id) {
  model = id;
  $("layer").replaceChildren(
    ...atlas[model].layers.map((n) => new Option(n, n)),
  );
  $("adapter").textContent = lang[model] + " · LoRA FP32";
  $("explorer").showModal();
  paintMatrix();
}
async function paintMatrix() {
  if (!$("explorer").open) return;
  const key = [
    model,
    $("layer").value,
    $("projection").value,
    $("factor").value,
  ].join("-");
  const info = atlas[model].matrices[key];
  const request = ++stamp;
  $("matrixInfo").textContent = info.name + " · " + info.shape.join(" × ");
  $("matrixValue").textContent = "";
  try {
    const response = await fetch("/matrix/" + key);
    if (!response.ok) throw Error();
    const values = new Float32Array(await response.arrayBuffer());
    if (values.length !== info.shape[0] * info.shape[1]) throw Error();
    if (stamp !== request || !$("explorer").open) return;
    inspect($("matrix"), values, info, model, (i, j, v) => {
      $("matrixValue").textContent =
        "[" +
        i +
        ", " +
        j +
        "]  " +
        v.toPrecision(8) +
        "   ·   " +
        lang.rms +
        "  " +
        info.rms.toPrecision(5);
    });
  } catch {
    if (stamp === request) $("matrixValue").textContent = lang.atlasError;
  }
}
for (const selector of $$("#controls select")) selector.onchange = paintMatrix;
window.addEventListener("resize", () => {
  if ($("explorer").open) paintMatrix();
});

ws.onmessage = ({ data }) => {
  const e = JSON.parse(data);
  if (e.type === "starting") return;
  if (e.type === "download") {
    progress = Math.floor((e.done / e.total) * 100);
    move("boot", e.status === "download" ? "downloading" : "verifying");
  } else if (e.type === "loading") {
    progress = 100;
    move("boot", "loading");
  } else if (e.type === "unavailable") {
    move("dead", "unavailable");
    message(e.code);
  } else if (e.type === "ready") {
    atlas = e.weights;
    online = true;
    $("language").value = e.language;
    models.forEach((m) => panels[m].weights.set(atlas[m]));
    updateMaps();
    move("ready");
  } else if (e.type === "toggle") {
    if (!document.querySelector("dialog[open]")) toggle();
  } else if (e.type === "error") {
    abort(e.code);
  } else if (!take || e.type === "cancelled") {
    return;
  } else if (e.type === "activity") {
    for (const [m, layer, p, n] of e.calls)
      panels[m].weights.touch(layer, p, n);
    updateMaps();
  } else if (e.type === "preview" && state === "recording") {
    interim = true;
    showText("s8", e.text);
    move("recording", "preview");
  } else if (
    e.type === "partial" &&
    (!interim || e.text.length >= panels.s8.content.length)
  ) {
    showText("s8", e.text);
  } else if (e.type === "transcript") {
    panels.s8.ms.textContent = e.ms + " ms";
    showText("s8", e.text);
    move("editing");
  } else if (e.type === "draft") {
    showText("c4", e.text);
  } else if (e.type === "result") {
    last.ms = e.total_ms;
    panels.s8.ms.textContent = e.voice_ms + " ms";
    panels.c4.ms.textContent = e.edit_ms + " ms";
    release();
    move(
      "done",
      example ? "release" : e.text === e.original ? "unchanged" : "done",
    );
    showText("s8", e.original);
    showText("c4", e.text);
    for (const element of $$(".content")) element.scrollTop = 0;
    if (e.limits.length) message("length");
  } else if (e.type === "silent") {
    release();
    move("ready");
    message("nothing");
    render();
  }
};
ws.onclose = () => {
  online = false;
  release();
  stopPlayer();
  move("dead", "disconnected");
  message("closed");
};
$("record").onclick = toggle;
$("file").onchange = (e) => {
  const [file] = e.target.files;
  e.target.value = "";
  if (file) fromFile(file);
};
$("upload").onclick = () => $("file").click();
$("example").onclick = () => fromFile();
$("replay").onclick = replay;
$("clear").onclick = () => {
  reset();
  move("ready");
};
$("locale").onclick = () => {
  lang = lang === pt ? en : pt;
  translate();
};
$("help").onclick = () => $("guide").showModal();
for (const dialog of $$("dialog")) {
  dialog.onclick = (e) => {
    const r = dialog.getBoundingClientRect();
    if (
      e.target === dialog &&
      (e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom)
    )
      dialog.close();
  };
}
document.addEventListener("keydown", (e) => {
  if (
    document.querySelector("dialog[open]") ||
    e.isComposing ||
    e.ctrlKey ||
    e.altKey ||
    e.metaKey
  )
    return;
  if (e.key === "Escape") {
    if (take) abort();
    else stopPlayer();
    return;
  }
  if (e.key !== "Enter" || e.shiftKey) return;
  if (
    state !== "recording" &&
    e.target.matches("select, input, button:not(#record):focus-visible")
  )
    return;
  e.preventDefault();
  if (!e.repeat) toggle();
});
window.addEventListener("pagehide", () => {
  release();
  stopPlayer();
  ws.close();
  context?.close();
});
const stage = $("stage");
stage.ondragover = (e) => {
  e.preventDefault();
  if (available()) stage.dataset.drag = "true";
};
stage.ondragleave = () => delete stage.dataset.drag;
stage.ondrop = (e) => {
  e.preventDefault();
  delete stage.dataset.drag;
  const [file] = e.dataTransfer.files;
  if (file) fromFile(file);
};
translate();
