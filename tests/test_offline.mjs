// Optional end-to-end check. Real MLX, HTTP, WebSocket and AudioWorklet.
// Input comes from a local synthetic example. No real microphone is opened.
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const { chromium } = createRequire(import.meta.url)("playwright");
const cwd = fileURLToPath(new URL("../", import.meta.url));
const server = spawn(
  cwd + ".venv/bin/python",
  ["-B", "demo.py", "--offline", "--no-browser", "--language", "pt"],
  { cwd, stdio: ["ignore", "pipe", "inherit"] },
);
const stopped = once(server, "exit");

async function address() {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => reject(Error("Server startup timeout")), 30_000);
    stopped.then(() => {
      clearTimeout(timer);
      reject(Error("Server exited"));
    });
    let output = "";
    server.stdout.on("data", (data) => {
      output = (output + data.toString()).slice(-1024);
      const url = output.match(/http:\/\/127\.0\.0\.1:\d+/);
      if (url) {
        clearTimeout(timer);
        resolve(url[0]);
      }
    });
  });
}

async function exercise(browser, url) {
  const page = await browser.newPage({
    viewport: { width: 1360, height: 945 },
    reducedMotion: "reduce",
  });
  page.setDefaultTimeout(45_000);
  const messages = [];
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("request", (request) => {
    if (new URL(request.url()).origin !== url) errors.push("Non-local request");
  });
  page.on("websocket", (socket) => {
    socket.on("framereceived", ({ payload }) => {
      const event = JSON.parse(payload);
      messages.push(event.type);
      if (event.type === "error") errors.push(event.code);
    });
  });
  await page.addInitScript(() => {
    window.AudioContext = class extends AudioContext {
      constructor(options) {
        super({ ...options, sinkId: { type: "none" } });
      }
    };
    // Use the local example as the source of the capture stream.
    window.testAudio = { tracks: [], nodes: [] };
    navigator.mediaDevices.getUserMedia = async () => {
      const test = window.testAudio;
      const ctx = (test.context ||= new AudioContext());
      await ctx.resume();
      if (!test.clip) {
        const response = await fetch("/example/pt");
        if (!response.ok) throw Error("Install the macOS Luciana system voice");
        test.clip = await ctx.decodeAudioData(await response.arrayBuffer());
      }
      const dest = ctx.createMediaStreamDestination();
      const source = ctx.createBufferSource();
      source.buffer = test.clip;
      source.connect(dest);
      test.nodes.push(source);
      test.tracks.push(dest.stream.getAudioTracks()[0]);
      source.start(ctx.currentTime + 0.25);
      return dest.stream;
    };
  });
  const wait = (value) => page.locator("body[data-state='" + value + "']").waitFor();
  const enter = () => page.keyboard.press("Enter");
  const get = (panel) => page.locator(panel + " .content p").innerText();
  await page.goto(url);
  await wait("ready");
  await enter();
  await wait("recording");
  await page.waitForFunction(
    () => Number(document.querySelector("#elapsed").textContent.slice(-2)) >=
      Math.ceil(window.testAudio.clip.duration + 0.4),
    undefined,
    { polling: 60 },
  );
  await enter();
  await wait("done");
  const recognized = await get(".s8");
  const draft = await get(".c4");
  assert.ok(recognized.trim() && draft.trim());
  assert.ok(messages.includes("preview"));
  assert.ok(messages.indexOf("transcript") > messages.indexOf("preview"));
  assert.ok(messages.indexOf("result") > messages.indexOf("transcript"));
  assert.equal(await page.evaluate(() => window.testAudio.tracks[0].readyState), "ended");
  await page.click("#base");
  await page.locator("#alternateVoice:not([hidden])").waitFor();
  await wait("done");
  assert.ok((await get(".s8")).trim().length);
  await page.click("#fonlume");
  assert.equal(await get(".s8"), recognized);
  assert.equal(await get(".c4"), draft);
  assert.equal(await page.evaluate(() => window.testAudio.tracks.length), 1);
  await page.click("#clear");
  await page.focus("#record");
  await enter();
  await wait("recording");
  await page.keyboard.press("Escape");
  await wait("ready");
  await enter();
  await wait("recording");
  await page.keyboard.press("Escape");
  await wait("ready");
  assert.deepEqual(
    await page.evaluate(() => window.testAudio.tracks.map((t) => t.readyState)),
    ["ended", "ended", "ended"],
  );
  await page.evaluate(() => window.testAudio.context.close());
  await page.close();
  assert.deepEqual(errors, []);
  console.log("Local PT sample", JSON.stringify({ recognized, draft }));
  console.log("Streaming, final edit, comparison, cancellation and restart passed.");
}

let browser;
try {
  const url = await address();
  browser = await chromium.launch({ channel: "chrome", headless: true });
  await exercise(browser, url);
} finally {
  await browser?.close();
  if (server.exitCode === null) server.kill("SIGINT");
  const timer = setTimeout(() => server.kill("SIGTERM"), 5000);
  await stopped;
  clearTimeout(timer);
}
