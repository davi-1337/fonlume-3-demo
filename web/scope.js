// The ribbon is a decorative audio meter. Its motion follows the live RMS envelope.
// The grids below are drawn separately, exclusively from measured adapter weights.
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
const ratio = () => Math.min(devicePixelRatio || 1, 2);
function surface(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = ratio();
  if (
    canvas.width !== Math.round(w * d) ||
    canvas.height !== Math.round(h * d)
  ) {
    canvas.width = Math.round(w * d);
    canvas.height = Math.round(h * d);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(d, 0, 0, d, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return [ctx, w, h];
}

export function ribbon(canvas) {
  let energy = 0,
    peak = 0,
    last = 0,
    phase = 0,
    live = false;
  const history = new Float32Array(100);
  // A deterministic sprinkling of dust gives the idle illustration depth.
  const dust = Array.from({ length: 460 }, (_, i) => [
    (i * 0.61803398875) % 1,
    Math.sin(i * 19.125) * Math.sin(i * 1.53),
    (i * 0.23989) % 1,
  ]);
  function draw(now, force = false) {
    const frozen = reduced.matches;
    if (
      !force &&
      (document.hidden || (frozen && !live) || now - last < (live ? 24 : 56))
    )
      return;
    const dt = Math.min(80, now - last) / 1000;
    last = now;
    energy += (peak - energy) * (peak > energy ? 0.66 : 0.28);
    peak *= 0.82;
    history.copyWithin(1, 0, history.length - 1);
    history[0] = energy;
    phase += frozen ? 0 : dt * (0.68 + energy * 1.3);
    const t = phase;
    const [ctx, w, h] = surface(canvas);
    const mobile = innerWidth <= 740;
    const mid = h * (mobile ? 0.354 : 0.392);
    const amp = h * (mobile ? 0.185 : 0.251);
    const palette = ctx.createLinearGradient(0, 0, w, 0);
    for (const [x, color] of [
      [0, "#4539e800"],
      [0.07, "#6967ff9e"],
      [0.21, "#9474ff"],
      [0.36, "#cb83ff"],
      [0.51, "#ff7ccb"],
      [0.66, "#ff7896"],
      [0.81, "#ff9967"],
      [0.94, "#ffb36c85"],
      [1, "#ffb67800"],
    ])
      palette.addColorStop(x, color);
    ctx.fillStyle = ctx.strokeStyle = palette;
    ctx.lineCap = "round";
    ctx.globalCompositeOperation = "lighter";
    const bell = (x, c, s) => Math.exp(-(((x - c) / s) ** 2));
    const count = Math.ceil(w / 3.1);
    // Precompute x-only terms once for all the strands.
    const points = [];
    for (let i = 0; i <= count; i++) {
      const x = i / count;
      const envelope =
        0.09 +
        0.72 * bell(x, 0.315 + 0.036 * Math.sin(t), 0.12) +
        0.38 * bell(x, 0.51 - 0.045 * Math.cos(t), 0.16) +
        0.66 * bell(x, 0.717 - 0.02 * Math.sin(t * 1.5), 0.11);
      const pulse = history[Math.floor(Math.abs(x - 0.5) * 115)] || 0;
      points.push([x * w, x, amp * envelope * (0.87 + 0.21 * pulse), pulse]);
    }
    function strand(p, family) {
      ctx.beginPath();
      const angle = p * 1.8;
      for (const [px, x, a, v] of points) {
        const y =
          family === 0
            ? Math.sin(15 * x - 2.4 + t + angle) * 0.63 +
              Math.sin(25 * x + 1.3 - t * 0.72 - angle * 0.45) * 0.31 +
              Math.cos(9 * x + 1.7 * t) * 0.21 +
              p * 0.27 * Math.sin(x * 18 + t)
            : Math.sin(15 * x + 1.2 - t - angle * 0.85) * 0.54 +
              Math.sin(22 * x - 3 + t * 1.21 + angle * 0.66) * 0.36 +
              Math.sin(x * 10 - t + 2) * 0.24;
        const emphasis = v * 0.4 * Math.sin(x * 83 + t * 8 + p * 2);
        ctx.lineTo(px, mid + a * (y + emphasis));
      }
    }
    for (let family = 0; family < 2; family++) {
      ctx.setLineDash([]);
      for (let i = 0; i < 5; i++) {
        strand((i - 2) * 0.16, family);
        ctx.lineWidth = 5 + i * 4;
        ctx.globalAlpha = 0.028;
        ctx.stroke();
      }
      for (let i = 0; i <= 38; i++) {
        const p = (i - 19) / 19;
        const focus = Math.pow(Math.cos(p * 1.57), 3);
        strand(p, family);
        if (i % 4 === 0 || i === 19) {
          ctx.setLineDash([]);
          ctx.lineWidth = i === 19 ? 1.48 : 0.68;
          ctx.globalAlpha =
            (i === 19 ? 0.85 : 0.13 + 0.2 * focus) * (family ? 0.8 : 1);
        } else {
          ctx.setLineDash([0.16, 2.9 + 0.6 * Math.abs(p)]);
          ctx.lineDashOffset = i * 2.44 + t * (family ? 4 : -4);
          ctx.lineWidth = 0.7 + focus * 0.44;
          ctx.globalAlpha = (0.14 + 0.43 * focus) * (family ? 0.75 : 1);
        }
        ctx.stroke();
      }
    }
    ctx.setLineDash([]);
    for (const [x, b, z] of dust) {
      const a = amp * (0.17 + 0.95 * Math.sin(x * Math.PI));
      const y =
        mid + a * (b * 1.12 + 0.16 * Math.sin(t * 1.3 + 37 * x + z * 12));
      ctx.globalAlpha = 0.14 + 0.58 * z * z;
      ctx.fillRect(x * w, y, 0.6 + z, 0.6 + z);
    }
    ctx.globalAlpha = 1;
    ctx.globalCompositeOperation = "source-over";
  }
  function animate(now) {
    draw(now);
    requestAnimationFrame(animate);
  }
  new ResizeObserver(() => draw(performance.now(), true)).observe(canvas);
  draw(0, true);
  requestAnimationFrame(animate);
  return {
    feed(samples) {
      let sum = 0;
      for (let i = 0; i < samples.length; i++) sum += samples[i] * samples[i];
      peak = Math.min(1, Math.sqrt(sum / samples.length) * 8);
    },
    listen(active) {
      live = active;
      if (!live) {
        peak = 0;
        energy = 0;
        history.fill(0);
        draw(performance.now(), true);
      }
    },
  };
}

const tones = {
  s8: [
    [104, 145, 255],
    [208, 145, 255],
  ],
  c4: [
    [255, 99, 162],
    [255, 183, 103],
  ],
};
function tint(model, value, rms, boost = 0) {
  const tone = tones[model][value >= 0 ? 1 : 0];
  const a = rms ? Math.min(1, Math.abs(value) / (rms * 2)) : 0;
  return (
    "rgb(" +
    tone.map((c) => Math.round(23 + (c - 23) * a + boost * 68)).join(",") +
    ")"
  );
}

export class WeightPanel {
  constructor(canvas, model) {
    this.canvas = canvas;
    this.model = model;
    this.metrics = null;
    this.reset();
    new ResizeObserver(() => this.paint()).observe(canvas);
  }
  reset() {
    this.hits = new Map();
    this.total = 0;
    this.paint();
  }
  set(data) {
    this.metrics = data;
    this.paint();
  }
  touch(layer, proj, count) {
    this.total += count;
    if (reduced.matches) return;
    this.hits.set(layer + proj, performance.now());
    if (!this.frame) this.frame = requestAnimationFrame(() => this.paint());
  }
  paint() {
    if (this.frame) cancelAnimationFrame(this.frame);
    this.frame = null;
    const [ctx, w, h] = surface(this.canvas);
    if (!this.metrics || !w) return;
    const { layers, matrices, factors, projections } = this.metrics;
    const now = performance.now();
    const colWidth = (w - 6) / projections.length;
    const dy = h / (layers.length * factors.length);
    let anim = false;
    for (const [i, layer] of layers.entries()) {
      for (const [p, proj] of projections.entries()) {
        const hit = this.hits.get(layer + proj);
        const light =
          hit === undefined ? 0 : Math.max(0, 1 - (now - hit) / 520);
        if (light) anim = true;
        for (const [j, factor] of factors.entries()) {
          const m = matrices[[this.model, layer, proj, factor].join("-")];
          const y = (i * factors.length + j) * dy;
          const dx = colWidth / m.sample.length;
          const gap = Math.max(0.5, Math.min(1.5, dx * 0.24));
          for (const [k, value] of m.sample.entries()) {
            const x = p * (colWidth + 6) + k * dx;
            ctx.fillStyle = tint(this.model, value, m.rms, light);
            const between = j === factors.length - 1 ? 1.5 : 0.5;
            ctx.fillRect(x, y, dx - gap, Math.max(1, dy - between));
          }
        }
      }
    }
    this.canvas.parentElement.toggleAttribute("data-active", anim);
    if (anim) this.frame = requestAnimationFrame(() => this.paint());
  }
}

// Match the original integer coordinates in instruments._positions.
function sourceIndex(i, size, count) {
  return Math.floor((i * (size - 1)) / Math.max(1, count - 1));
}

export function inspect(canvas, values, matrix, model, report) {
  const [height, width] = matrix.grid;
  const [rows, cols = 1] = matrix.shape;
  let selected = 0,
    ctx,
    dx,
    dy;
  const raster = document.createElement("canvas");
  raster.width = width;
  raster.height = height;
  const rasterCtx = raster.getContext("2d");
  for (const [i, v] of values.entries()) {
    rasterCtx.fillStyle = tint(model, v, matrix.rms);
    rasterCtx.fillRect(i % width, Math.floor(i / width), 1, 1);
  }
  function show(row, col) {
    row = Math.min(height - 1, Math.max(0, row));
    col = Math.min(width - 1, Math.max(0, col));
    selected = row * width + col;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(raster, 0, 0, dx * width, dy * height);
    const x = col * dx,
      y = row * dy;
    ctx.strokeStyle = "#ffffff70";
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let i = 1; i < height && height <= 8; i++) {
      ctx.moveTo(0, i * dy);
      ctx.lineTo(width * dx, i * dy);
    }
    if (width > 8 && height > 8) {
      ctx.moveTo(x + dx / 2, 0);
      ctx.lineTo(x + dx / 2, height * dy);
      ctx.moveTo(0, y + dy / 2);
      ctx.lineTo(width * dx, y + dy / 2);
    }
    ctx.stroke();
    ctx.strokeStyle = "white";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(x, y, dx, dy);
    const coords = [sourceIndex(row, rows, height)];
    if (matrix.shape.length > 1) coords.push(sourceIndex(col, cols, width));
    report(coords, values[selected]);
  }
  function resize() {
    const [context, w, h] = surface(canvas);
    if (!w || !h) return;
    ctx = context;
    dx = w / width;
    dy = h / height;
    show(Math.floor(selected / width), selected % width);
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  resize();
  canvas.onpointermove = canvas.onpointerdown = (e) => {
    const rect = canvas.getBoundingClientRect();
    show(
      Math.floor((e.clientY - rect.top) / dy),
      Math.floor((e.clientX - rect.left) / dx),
    );
  };
  canvas.onkeydown = (e) => {
    const move = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    }[e.key];
    if (move) {
      e.preventDefault();
      show(
        Math.floor(selected / width) + move[0],
        (selected % width) + move[1],
      );
    } else if (e.key === "Home" || e.key === "End") {
      e.preventDefault();
      if (e.key === "Home") show(0, 0);
      else show(height - 1, width - 1);
    }
  };
  return () => {
    observer.disconnect();
    canvas.onpointerdown = canvas.onpointermove = canvas.onkeydown = null;
  };
}
