// Optional, isolated UI smoke test. Run with Node, Playwright and Chrome installed.
// No demo process, microphone, model cache, network or production inference is used.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { execFileSync } from "node:child_process";
const { chromium } = createRequire(import.meta.url)("playwright");
const root = fileURLToPath(new URL("../", import.meta.url));
const sample = Buffer.alloc(44 + 32000);
sample.write("RIFF");
sample.writeUInt32LE(sample.length - 8, 4);
sample.write("WAVEfmt ", 8);
sample.writeUInt32LE(16, 16);
sample.writeUInt16LE(1, 20);
sample.writeUInt16LE(1, 22);
sample.writeUInt32LE(16000, 24);
sample.writeUInt32LE(32000, 28);
sample.writeUInt16LE(2, 32);
sample.writeUInt16LE(16, 34);
sample.write("data", 36);
sample.writeUInt32LE(32000, 40);
for (let i = 0; i < 16000; i++)
  sample.writeInt16LE(Math.round(2600 * Math.sin(i * 0.04)), 44 + 2 * i);

function fixture(dense) {
  const program = [
    "import json, tempfile, base64",
    "from pathlib import Path",
    "from instruments import Atlas",
    "from tests.test_instruments import _fixture",
    "with tempfile.TemporaryDirectory() as temp:",
    " atlas = Atlas(_fixture(Path(temp), dense=" +
      (dense ? "True" : "False") +
      "))",
    " views = [*atlas.overview.values(), atlas.overview['c4']['router']]",
    " data = {key:base64.b64encode(atlas.binary(key)).decode() for v in views for key in v['matrices']}",
    " print(json.dumps([atlas.overview,data]))",
  ].join("\n");
  return JSON.parse(
    execFileSync(
      process.env.PYTHON || root + ".venv/bin/python",
      ["-B", "-c", program],
      { cwd: root, maxBuffer: 8 * 1024 * 1024 },
    ),
  );
}
const browser = await chromium.launch({ channel: "chrome", headless: true });
const base = "http://127.0.0.1:42815";
async function exercise(dense) {
  const [weights, grids] = fixture(dense);
  const page = await browser.newPage({
    viewport: { width: 1360, height: 945 },
    reducedMotion: "reduce",
  });
  page.setDefaultTimeout(4000);
  const failures = [];
  const requests = [];
  // Let Chromium drive the audio clock even on a headless host with no
  // active output device. Keep the real AudioWorklet and stream graph.
  await page.addInitScript(() => {
    window.AudioContext = class extends AudioContext {
      constructor(options) {
        super({ ...options, sinkId: { type: "none" } });
      }
    };
  });
  let samples = 0,
    hold = false,
    silent = false;
  let index = 0,
    brokenGrid = false;
  page.on("pageerror", (err) => failures.push(String(err)));
  await page.route("**/*", async (route) => {
    const url = new URL(route.request().url());
    assert.equal(url.origin, base);
    const path = url.pathname.slice(1) || "index.html";
    if (path.startsWith("matrix/")) {
      const key = path.slice(7);
      assert.ok(grids[key], key);
      if (brokenGrid)
        return route.fulfill({
          contentType: "application/octet-stream",
          body: Buffer.alloc(4),
        });
      return route.fulfill({
        contentType: "application/octet-stream",
        body: Buffer.from(grids[key], "base64"),
      });
    }
    if (path.startsWith("example/")) {
      samples++;
      return route.fulfill({ contentType: "audio/wav", body: sample });
    }
    const body = await readFile(root + "web/" + path);
    const type = {
      html: "text/html",
      js: "application/javascript",
      css: "text/css",
      svg: "image/svg+xml",
    }[path.split(".").at(-1)];
    return route.fulfill({ contentType: type, body });
  });
  await page.routeWebSocket("ws://127.0.0.1:42815/stream", (socket) => {
    const emit = (type, values = {}) =>
      socket.send(JSON.stringify({ type, ...values }));
    emit("ready", { weights, language: "auto" });
    socket.onMessage((data) => {
      if (typeof data !== "string") {
        requests.at(-1).chunks.push(Buffer.from(data));
        return;
      }
      const event = JSON.parse(data);
      const { type } = event;
      if (type === "start") requests.push({ ...event, chunks: [] });
      if (type === "cancel") {
        // A late event for a cancelled operation must not touch the next one.
        emit("partial", { text: "discard" });
        emit("cancelled");
        return;
      }
      if (type !== "finish") return;
      if (hold) return;
      if (silent) return emit("silent");
      const baseVoice = requests.at(-1).voice === "base";
      const original = baseVoice
        ? "Oito mapas."
        : "São quatro, perdão, oito mapas.";
      const action = baseVoice
        ? "keep"
        : (["edit", "empty", "keep", "review"][index++] ?? "edit");
      const text =
        action === "edit"
          ? "São oito mapas."
          : action === "empty"
            ? ""
            : original;
      const probabilities =
        action === "empty"
          ? [0, 0, 1]
          : action === "keep"
            ? [1, 0, 0]
            : [0.124, 0.786, 0.09];
      emit("activity", {
        calls: baseVoice
          ? [["c4", 10, "k", 4]]
          : [
              ["s8", 3, "q", 7],
              ["c4", 10, "k", 2],
            ],
      });
      emit("transcript", { text: original, ms: 142 });
      emit("decision", { action, probabilities });
      emit("result", {
        original,
        text,
        ...(dense ? { action, probabilities } : {}),
        voice_ms: 142,
        edit_ms: 66,
        total_ms: 208,
        limits: [],
      });
    });
  });
  const assertWidth = async () => {
    assert.ok(
      await page.evaluate(
        () => document.documentElement.scrollWidth <= innerWidth,
      ),
    );
    assert.ok(
      await page.evaluate(() =>
        [
          ...document.querySelectorAll(
            "dialog[open],.map,.details,#voiceTools,#voiceSwitch,#alternateVoice",
          ),
        ].every((el) => el.scrollWidth <= el.clientWidth + 1),
      ),
    );
  };
  const click = async (selector) => page.locator(selector).click();
  const text = async (selector) => page.locator(selector).textContent();
  const waitMap = async () =>
    page.locator("#matrixValue").filter({ hasText: "[" }).waitFor();
  await page.goto(base);
  await page.locator("#record:enabled").waitFor();
  assert.equal(
    await page.locator("#fonlume").getAttribute("aria-pressed"),
    "true",
  );
  assert.match(await text("#fonlume"), /experimental/);
  await click("#base");
  assert.ok(await page.locator(".s8 .map").isHidden());
  assert.match(await text("#baseCard"), /Cohere/);
  assert.equal(requests.length, 0);
  await click("#fonlume");
  assert.match(await page.title(), /FonLume 4/);
  assert.match(await text(".c4 .layer-label"), /K \/ V/);
  assert.match(await text(".s8 .layer-label"), /Q \/ V/);
  await click(".s8 .map");
  await waitMap();
  assert.equal(await page.locator("#layer option").count(), 8);
  assert.ok(await page.locator("#components").isHidden());
  await page.locator("#matrix").press("End");
  assert.match(await text("#matrixValue"), /\[1023, 1023\]/);
  await page.keyboard.press("Escape");
  await click("#example");
  await page.locator("#compareText").waitFor();
  await assertWidth();
  assert.equal(await text(".c4 .count"), "2 chamadas");
  await click("#compareText");
  assert.match(await text(".s8 .content p"), /perdão/);
  assert.ok((await page.locator(".s8 del").count()) >= 2);
  await click("#locale");
  assert.equal(await text("#compareText span"), "Hide changes");
  assert.match(await text("#voiceTitle"), /same audio/);
  await page.locator("#language").selectOption("en");
  await click("#base");
  await page.locator("#decision span").filter({ hasText: "Keep" }).waitFor();
  assert.equal(requests.length, 2);
  assert.equal(samples, 1);
  assert.deepEqual(
    requests.map((r) => [r.voice, r.language, r.live]),
    [
      ["fonlume", "auto", false],
      ["base", "auto", false],
    ],
  );
  const [first, second] = requests.map((r) => Buffer.concat(r.chunks));
  assert.ok(first.length > 0 && first.some((n) => n));
  assert.ok(first.equals(second));
  assert.equal(await text(".s8 .content p"), "Oito mapas.");
  assert.match(await text("#currentVoice"), /2 words/);
  assert.match(await text("#voiceTitle"), /Automatic/);
  assert.match(await text("#alternateText"), /perdão/);
  assert.equal(await text(".s8 .count"), "0 calls");
  assert.equal(await text(".c4 .count"), "4 calls");
  assert.ok(await page.locator(".s8 .map").isHidden());
  assert.ok(await page.locator(".c4 .map").isVisible());
  await click("#replay");
  await page.locator("#replay[aria-label='Pause audio']").waitFor();
  await click("#replay");
  for (const width of [768, 390, 320]) {
    await page.setViewportSize({ width, height: 770 });
    await assertWidth();
  }
  await click("#locale");
  assert.match(await text("#voiceTitle"), /mesmo áudio/);
  await assertWidth();
  await click("#locale");
  await click("#fonlume");
  assert.equal(requests.length, 2);
  assert.equal(await text("#alternateText"), "Oito mapas.");
  assert.equal(await text(".s8 .count"), "7 calls");
  assert.equal(await text(".c4 .count"), "2 calls");
  await click("#decision");
  await waitMap();
  assert.match(await text("#probabilities"), /78\.6%/);
  assert.match(await text("#adapter"), /9,219 weights/);
  await page.locator("#matrix").press("End");
  assert.match(await text("#matrixValue"), /\[2, 3071\]/);
  await page.locator("#routerPart").selectOption("bias");
  await waitMap();
  await page.locator("#matrix").press("ArrowDown");
  assert.match(await text("#matrixValue"), /\[1\]\s+4\.0/);
  await click("#adapterTab");
  await waitMap();
  assert.equal(await page.locator("#layer option").count(), 12);
  assert.equal(await page.locator("#factorControl").isHidden(), dense);
  await page.locator("#layer").selectOption("21");
  await page.locator("#projection").selectOption("v");
  if (!dense) await page.locator("#factor").selectOption("b");
  await waitMap();
  assert.match(await text("#matrixInfo"), /layers\.21\.self_attn\.v_proj/);
  await page.locator("#matrix").press("End");
  assert.match(
    await text("#matrixValue"),
    dense ? /\[1023, 3071\]/ : /\[7, 1023\]/,
  );
  for (const width of [768, 390, 320]) {
    await page.setViewportSize({ width, height: 770 });
    await assertWidth();
  }
  await click("#routerTab");
  await waitMap();
  await assertWidth();
  await page.keyboard.press("Escape");
  await click("#locale");
  await assertWidth();
  for (const label of ["Omitir", "Manter", "Revisar"]) {
    await click("#example");
    await page.locator("#decision span").filter({ hasText: label }).waitFor();
    if (label === "Omitir") {
      assert.match(await text(".c4 .content p"), /em branco/);
      assert.ok(await page.locator(".c4 .copy").isDisabled());
    }
    if (label === "Revisar") {
      assert.match(await text("#notice"), /omitido um trecho/);
      assert.equal(await text(".c4 .content p"), await text(".s8 .content p"));
      assert.equal(await text(".c4 .content p"), "São quatro, perdão, oito mapas.");
    }
    assert.ok(await page.locator("#compareText").isHidden());
  }
  await click("#clear");
  assert.equal(await text("#alternateText"), "");
  assert.ok(await page.locator("#replay").isHidden());
  await click("#base");
  await click("#example");
  await page.locator("#decision span").filter({ hasText: "Manter" }).waitFor();
  assert.ok(await page.locator("#alternateVoice").isHidden());
  hold = true;
  await click("#fonlume");
  await page.locator("#voiceSwitch button:disabled").first().waitFor();
  await page.keyboard.press("Escape");
  assert.equal(await text(".s8 .content p"), "Oito mapas.");
  assert.equal(
    await page.locator("#base").getAttribute("aria-pressed"),
    "true",
  );
  hold = false;
  silent = true;
  await click("#fonlume");
  await page.locator("#notice").filter({ hasText: "Sem fala" }).waitFor();
  assert.equal(await text("#alternateText"), "Oito mapas.");
  await click("#base");
  assert.match(await text("#alternateText"), /Nenhuma fala/);
  await click("#clear");
  await click("#fonlume");
  assert.equal(await text("#alternateText"), "");
  assert.deepEqual(
    await page.evaluate(() => [localStorage.length, sessionStorage.length]),
    [0, 0],
  );
  assert.ok(await page.locator("#decision").isHidden());
  assert.equal(await text(".s8 .count"), "0 chamadas");
  assert.equal(await text("#probabilities"), "");
  silent = false;
  await page.locator("#file").setInputFiles({
    name: "tone.wav",
    mimeType: "audio/wav",
    buffer: sample,
  });
  await page.locator("#decision span").filter({ hasText: "Editar" }).waitFor();
  await click("#base");
  await page.locator("#decision span").filter({ hasText: "Manter" }).waitFor();
  assert.ok(
    Buffer.concat(requests.at(-1).chunks).equals(
      Buffer.concat(requests.at(-2).chunks),
    ),
  );
  await click("#clear");
  await page.evaluate(
    (recorder) => {
      // Chromium loads worklet modules outside the test's intercepted page routes.
      // Run the same recorder source in memory, with no listening server.
      const add = AudioWorklet.prototype.addModule;
      AudioWorklet.prototype.addModule = async function (path) {
        if (path !== "/recorder.js") throw Error("Unexpected worklet path");
        const url = URL.createObjectURL(
          new Blob([recorder], { type: "application/javascript" }),
        );
        try {
          return await add.call(this, url);
        } finally {
          URL.revokeObjectURL(url);
        }
      };
      // The oscillator feeds only the test stream. No microphone or audible output.
      window.testMic = { calls: 0 };
      navigator.mediaDevices.getUserMedia = async () => {
        const mic = window.testMic;
        mic.calls++;
        const ctx = (mic.context = new AudioContext());
        await ctx.resume();
        const output = ctx.createMediaStreamDestination();
        const source = ctx.createOscillator();
        source.connect(output);
        source.start();
        mic.track = output.stream.getAudioTracks()[0];
        return output.stream;
      };
    },
    await readFile(root + "web/recorder.js", "utf8"),
  );
  await click("#record");
  await page.locator("body[data-state='recording']").waitFor();
  await page.waitForFunction(
    () => document.querySelector("#elapsed").textContent >= "00:01",
    undefined,
    { polling: 60, timeout: 10000 },
  );
  assert.ok(requests.at(-1).chunks.length > 0);
  await click("#record");
  await page.locator("#decision span").filter({ hasText: "Manter" }).waitFor();
  await click("#fonlume");
  await page.locator("#decision span").filter({ hasText: "Editar" }).waitFor();
  assert.deepEqual(
    requests.slice(-2).map((r) => [r.voice, r.live]),
    [
      ["base", true],
      ["fonlume", false],
    ],
  );
  assert.ok(
    Buffer.concat(requests.at(-1).chunks).equals(
      Buffer.concat(requests.at(-2).chunks),
    ),
  );
  assert.deepEqual(
    await page.evaluate(() => [
      window.testMic.calls,
      window.testMic.track.readyState,
    ]),
    [1, "ended"],
  );
  await page.evaluate(() => window.testMic.context.close());
  await click("#clear");
  brokenGrid = true;
  await click(".c4 .map");
  await page
    .locator("#matrixValue")
    .filter({ hasText: "Não foi possível" })
    .waitFor();
  brokenGrid = false;
  await click("#routerTab");
  await waitMap();
  assert.ok(await page.locator("#probabilities").isHidden());
  assert.match(await text("#routerResult"), /Ao processar/);
  await assertWidth();
  assert.deepEqual(failures, []);
  await page.close();
  console.log((dense ? "Dense" : "LoRA") + " studio passed");
}
try {
  await exercise(true);
  await exercise(false);
} finally {
  await browser.close();
}
