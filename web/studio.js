import { pt, en } from "./words.js";
import { ribbon, WeightPanel, inspect } from "./scope.js";

const $ = (id) => document.getElementById(id);
const $$ = (selector) => document.querySelectorAll(selector);
const icon = (node, name) =>
  node.querySelector("use").setAttribute("href", "#" + name);
const models = ["s8", "c4"];
const voices = ["fonlume", "base"];
let voice = "fonlume",
  cancelling = 0;
const panels = {};
let lang = pt;
let state = "boot",
  status = "preparing",
  notice = "",
  online = false;
let atlas,
  last,
  example,
  decision,
  comparing = false,
  take,
  context,
  player;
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
    details: find(".details"),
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
panels.c4.details.replaceChildren($("tools").content.cloneNode(true));
const voiceDetails = $("voiceDetails").content.cloneNode(true);
panels.s8.text.before(voiceDetails.querySelector("#currentVoice"));
panels.s8.text.after(voiceDetails.querySelector("#alternateVoice"));
panels.s8.map.after(voiceDetails.querySelector("#baseCard"));
for (const key of voices) $(key).onclick = () => chooseVoice(key);
$("decision").onclick = () => openAtlas("c4", true);
$("compareText").onclick = () => {
  comparing = !comparing;
  details();
};

// Highlight changed tokens in place. The clipboard always gets the untouched model string.
const words = /[\p{L}\p{M}\p{N}]+(?:[’'-][\p{L}\p{M}\p{N}]+)*/gu;
function wordCount(text) {
  const count = (text.match(words) || []).length;
  return (
    count.toLocaleString(locale()) +
    " " +
    (count === 1 ? lang.word : lang.words)
  );
}

function differences() {
  const split = (text) => text.match(/\s+|[\p{L}\p{M}\p{N}]+|./gu) ?? [];
  const a = split(panels.s8.content),
    b = split(panels.c4.content);
  const same = [new Set(), new Set()];
  const len = Array.from(
    { length: a.length + 1 },
    () => new Uint16Array(b.length + 1),
  );
  for (let i = a.length - 1; i >= 0; i--)
    for (let j = b.length - 1; j >= 0; j--)
      len[i][j] =
        a[i] === b[j]
          ? 1 + len[i + 1][j + 1]
          : Math.max(len[i + 1][j], len[i][j + 1]);
  let i = 0,
    j = 0;
  while (i < a.length && j < b.length) {
    if (a[i] === b[j]) {
      same[0].add(i++);
      same[1].add(j++);
    } else if (len[i + 1][j] >= len[i][j + 1]) i++;
    else j++;
  }
  for (const [side, tokens] of [a, b].entries()) {
    const target = panels[models[side]].text;
    target.replaceChildren();
    for (const [index, token] of tokens.entries()) {
      if (same[side].has(index)) target.append(token);
      else {
        const mark = document.createElement(side ? "ins" : "del");
        mark.textContent = token;
        target.append(mark);
      }
    }
  }
}

function details() {
  const raw = panels.s8.content,
    draft = panels.c4.content;
  const compare = $("compareText"),
    route = $("decision");
  // The comparison table is quadratic. Never make copying or inspection wait for it.
  const compared = Boolean(
    raw &&
      draft &&
      raw !== draft &&
      Math.max(raw.length, draft.length) <= 4096 &&
      raw.length * draft.length <= 2_000_000,
  );
  const done = Boolean(last && last.ms != null && raw);
  panels.s8.details.hidden = !done || !$("alternateVoice").hidden;
  panels.c4.details.hidden = !done;
  panels.s8.details.querySelector(".word-count").textContent = wordCount(raw);
  route.disabled = !atlas?.c4.router;
  route.querySelector("span").textContent = decision?.action
    ? lang.decisionLabel + " · " + lang[decision.action]
    : lang.routerTab;
  route.title = lang.routerTab + " · " + lang.openWeights;
  compare.hidden = !compared;
  compare.setAttribute("aria-pressed", String(comparing));
  compare.querySelector("span").textContent = comparing
    ? lang.hideChanges
    : lang.compare;
  if (!done) return;
  if (comparing && compared) differences();
  else {
    panels.s8.text.textContent = raw;
    panels.c4.text.textContent = draft || lang.omitted;
  }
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
      ? meta.layers.length +
        " " +
        lang.layers +
        " · " +
        meta.projections.join(" / ").toUpperCase() +
        " · " +
        (meta.kind === "dense" ? lang.dense : "LoRA")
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

function voiceControls() {
  const base = voice === "base",
    other = base ? "fonlume" : "base",
    current = last?.results[voice],
    alternative = current && last.results[other],
    compare = Boolean(last && available());
  const label = (key, result) =>
    (key === "base" ? "Cohere · " + lang.base : "FonLume 4") +
    (result.original ? " · " + wordCount(result.original) : "");
  const originalLanguage =
    compare && last.language !== $("language").value
      ? " · " +
        $("language").querySelector('option[value="' + last.language + '"]')
          .textContent
      : "";
  $("voiceTitle").textContent = compare
    ? lang.compareVoice + originalLanguage
    : lang.voiceTitle;
  $("voiceHint").textContent = !compare
    ? lang.voiceHint
    : alternative
      ? lang.switchVoice
      : base
        ? lang.tryFonlume
        : lang.tryBase;
  for (const key of voices) {
    $(key).disabled = !available();
    $(key).setAttribute("aria-pressed", String(key === voice));
  }
  panels.s8.map.hidden = base;
  $("baseCard").hidden = !base;
  $("baseCard").querySelector("span").textContent = current?.original
    ? lang.baseInfo
    : lang.baseIdle;
  $("currentVoice").hidden = $("alternateVoice").hidden = !alternative;
  $("currentVoice").textContent = alternative ? label(voice, current) : "";
  $("alternateVoice").querySelector(".voice-label").textContent = alternative
    ? label(other, alternative) +
      (alternative.voice_ms != null ? " · " + alternative.voice_ms + " ms" : "")
    : "";
  $("alternateText").textContent = !alternative
    ? ""
    : !alternative.original
      ? lang.silentVoice
      : current?.original === alternative.original
        ? lang.equalVoice
        : alternative.original;
  if (current?.type === "silent") panels.s8.text.textContent = lang.silentVoice;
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
  voiceControls();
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
    p.map.disabled = !atlas || (m === "s8" && voice === "base");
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
  document.title = "FonLume 4 · " + lang.title;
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
  details();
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

function clearOutput() {
  if (last) last.ms = null;
  decision = undefined;
  $("routerResult").textContent = "";
  $("probabilities").replaceChildren();
  comparing = false;
  interim = false;
  for (const m of models) {
    const p = panels[m];
    showText(m, "");
    p.ms.textContent = "";
    p.weights.reset();
  }
  message("");
  updateMaps();
  details();
}

function reset() {
  stopPlayer();
  last = null;
  example = false;
  clearOutput();
  showTime(0);
  voiceControls();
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
  const fallback = take?.fallback;
  if (take?.started && ws.readyState === WebSocket.OPEN) {
    cancelling++;
    send({ type: "cancel" });
  }
  release();
  if (fallback && last?.results[fallback]) {
    voice = fallback;
    clearOutput();
    showSaved();
    if (code) message(code);
    return;
  }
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

function begin(rate, live, language = $("language").value) {
  take.rate = rate;
  take.language = language;
  take.started = true;
  send({ type: "start", rate, language, live, voice });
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
  last = { buffer, language: take.language, results: {} };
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

function chooseVoice(next) {
  if (!available() || next === voice) return;
  const fallback = voice;
  stopPlayer();
  voice = next;
  clearOutput();
  if (!last) {
    render();
    return;
  }
  if (last.results[voice]) {
    showSaved();
    return;
  }
  // Use the original mono frames and language. Never reopen the microphone
  // or fetch another synthetic example when comparing a take.
  take = { final: true, fallback };
  move("decoding");
  begin(last.buffer.sampleRate, false, last.language);
  const samples = last.buffer.getChannelData(0);
  for (let offset = 0; offset < samples.length; offset += 16384)
    ws.send(samples.subarray(offset, offset + 16384));
  send({ type: "finish" });
}

function showSaved() {
  const result = last.results[voice];
  decision = result.decision;
  for (const m of models) panels[m].weights.total = result.calls[m];
  updateMaps();
  showTime(last.buffer.duration);
  if (result.type === "silent") {
    move("ready");
    message("nothing");
    return;
  }
  last.ms = result.total_ms;
  panels.s8.ms.textContent = result.voice_ms + " ms";
  panels.c4.ms.textContent = result.edit_ms + " ms";
  move(
    "done",
    example
      ? "release"
      : result.text === result.original
        ? "unchanged"
        : "done",
  );
  showText("s8", result.original);
  showText("c4", result.text);
  details();
  for (const element of $$(".content")) element.scrollTop = 0;
  if (result.limits?.length) message("length");
  else if (decision?.action === "review") message("caution");
}

let model, classifier, request, dispose;
function recordDecision(e) {
  if (!["keep", "edit", "empty", "review"].includes(e.action)) return;
  const scores = e.probabilities;
  const valid =
    Array.isArray(scores) &&
    scores.length === 3 &&
    scores.every((p) => Number.isFinite(p) && p >= 0 && p <= 1);
  decision = {
    action: e.action,
    probabilities: valid ? scores : decision?.probabilities,
  };
  if ($("explorer").open && classifier) renderRouter();
}

function renderRouter() {
  const bar = $("probabilities");
  bar.replaceChildren();
  const labels = atlas.c4.router.labels;
  $("rowNames").replaceChildren(
    ...labels.map((label) => {
      const cell = document.createElement("span");
      cell.textContent = lang[label];
      return cell;
    }),
  );
  $("routerResult").textContent =
    decision?.action === "review"
      ? lang.caution
      : decision
        ? lang.decisionLabel + " · " + lang[decision.action]
        : lang.noDecision;
  bar.hidden = !decision?.probabilities;
  if (bar.hidden) return;
  const formatter = new Intl.NumberFormat(locale(), {
    style: "percent",
    maximumFractionDigits: 1,
  });
  for (const [i, name] of labels.entries()) {
    const p = decision.probabilities[i];
    const item = document.createElement("div");
    const text = document.createElement("span"),
      number = document.createElement("b"),
      meter = document.createElement("progress");
    text.textContent = lang[name];
    number.textContent = formatter.format(p);
    meter.max = 1;
    meter.value = p;
    meter.setAttribute("aria-label", lang[name]);
    item.toggleAttribute("data-selected", decision.action === name);
    item.append(text, number, meter);
    bar.append(item);
  }
  const note = document.createElement("small");
  note.textContent = lang.probabilities;
  bar.append(note);
}

function openAtlas(id, router = false) {
  model = id;
  const data = atlas[id];
  $("layer").replaceChildren(...data.layers.map((n) => new Option(n, n)));
  $("projection").replaceChildren(
    ...data.projections.map((proj) => new Option(proj.toUpperCase(), proj)),
  );
  $("factorControl").hidden = data.kind !== "lora";
  $("factor").value = "a";
  $("routerPart").value = "weight";
  $("components").hidden = !data.router;
  $("explorer").dataset.model = id;
  $("explorer").showModal();
  component(router);
}

function component(useRouter) {
  const data = atlas[model];
  classifier = useRouter && !!data.router;
  $("adapterTab").setAttribute("aria-pressed", String(!classifier));
  $("routerTab").setAttribute("aria-pressed", String(classifier));
  $("controls").hidden = classifier;
  $("routerPanel").hidden = !classifier;
  $("rowNames").hidden = !classifier;
  $("adapter").textContent =
    lang[model] +
    " · " +
    (classifier
      ? lang.routerTab +
        " · " +
        data.router.size.toLocaleString(locale()) +
        " " +
        lang.weights
      : data.kind === "dense"
        ? lang.dense
        : lang.factorName);
  if (classifier) renderRouter();
  paintMatrix();
}

function resetMatrix() {
  request?.abort();
  dispose?.();
  dispose = null;
  const canvas = $("matrix");
  canvas.getContext("2d").clearRect(0, 0, canvas.width, canvas.height);
}

async function paintMatrix() {
  if (!$("explorer").open) return;
  resetMatrix();
  const data = atlas[model];
  const key = classifier
    ? "c4-router-" + $("routerPart").value
    : [
        model,
        $("layer").value,
        $("projection").value,
        data.kind === "dense" ? "delta" : $("factor").value,
      ].join("-");
  const info = (classifier ? data.router : data).matrices[key];
  const full =
    info.shape.reduce((a, b) => a * b, 1) === info.grid[0] * info.grid[1];
  $("matrixInfo").textContent = info.name;
  $("sampleMeta").textContent =
    info.dtype +
    " · " +
    info.shape.join(" × ") +
    " · " +
    (full ? lang.full : lang.sample + " " + info.grid.join(" × "));
  $("matrixValue").textContent = lang.reading;
  $("stats").replaceChildren(
    ...["min", "rms", "max"].map((metric) => {
      const cell = document.createElement("span"),
        value = document.createElement("b");
      value.textContent = info[metric].toPrecision(5);
      cell.append(lang[metric] + " ", value);
      return cell;
    }),
  );
  const explanation = classifier
    ? lang.routerInfo
    : data.kind === "dense"
      ? lang.denseInfo
      : lang.loraInfo;
  $("explain").textContent =
    explanation + " " + (full ? lang.biasInfo : lang.explain);
  const pending = (request = new AbortController());
  try {
    const response = await fetch("/matrix/" + key, { signal: pending.signal });
    if (!response.ok) throw Error("Missing grid");
    const values = new Float32Array(await response.arrayBuffer());
    if (values.length !== info.grid[0] * info.grid[1])
      throw Error("Unexpected grid size");
    if (request !== pending || !$("explorer").open) return;
    dispose = inspect($("matrix"), values, info, model, (coords, v) => {
      $("matrixValue").textContent =
        "[" + coords.join(", ") + "]  " + v.toPrecision(9);
    });
  } catch {
    if (!pending.signal.aborted && request === pending)
      $("matrixValue").textContent = lang.atlasError;
  }
}

$("adapterTab").onclick = () => component(false);
$("routerTab").onclick = () => component(true);
$("explorer").onclose = resetMatrix;
for (const selector of $$("#explorer select")) selector.onchange = paintMatrix;

ws.onmessage = ({ data }) => {
  const e = JSON.parse(data);
  if (e.type === "cancelled") {
    cancelling = Math.max(0, cancelling - 1);
    return;
  }
  if (cancelling) return;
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
    voice = e.voice === "base" ? "base" : "fonlume";
    models.forEach((m) => panels[m].weights.set(atlas[m]));
    updateMaps();
    move("ready");
  } else if (e.type === "toggle") {
    if (!document.querySelector("dialog[open]")) toggle();
  } else if (e.type === "error") {
    abort(e.code);
  } else if (!take) {
    return;
  } else if (e.type === "activity") {
    for (const [m, layer, p, n] of e.calls) {
      if (m === "s8" && voice === "base") continue;
      panels[m].weights.touch(layer, p, n);
    }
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
  } else if (e.type === "decision") {
    recordDecision(e);
  } else if (e.type === "draft") {
    showText("c4", e.text);
  } else if (e.type === "result" || e.type === "silent") {
    recordDecision(e);
    last.results[voice] = {
      ...e,
      decision,
      calls: { s8: panels.s8.weights.total, c4: panels.c4.weights.total },
    };
    release();
    showSaved();
  }
};
ws.onclose = () => {
  online = false;
  release();
  reset();
  move("dead", "disconnected");
  message("closed");
};
$("record").onclick = toggle;
$("language").onchange = voiceControls;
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
  $("locale").blur();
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
  reset();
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
