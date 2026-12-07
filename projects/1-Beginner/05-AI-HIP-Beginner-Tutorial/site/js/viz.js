// viz.js - every animated figure in the course, drawn on <canvas>.
// Each figure is an object with draw(ctx, W, H, nowSeconds) and play().
{
const RM = matchMedia("(prefers-reduced-motion: reduce)").matches;
const HIP = (window.HIP = window.HIP || {});
HIP.viz = {};

// ---------- palette from CSS custom properties (follows light/dark theme) ----------
const P = {};
const probe = document.createElement("i");
probe.style.display = "none";
document.body.appendChild(probe);
const readPal = () => {
  for (const k of ["bg", "ink", "muted", "pale", "line", "gpu", "gpu-soft", "cpu", "cpu-soft", "ok", "bad"]) {
    probe.style.color = `var(--${k})`;
    P[k] = getComputedStyle(probe).color;
  }
};
readPal();
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", readPal);
const themeObs = new MutationObserver(readPal);
themeObs.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

// ---------- drawing helpers ----------
const A = (col, a) => {
  const m = String(col).match(/[\d.]+/g);
  return m && m.length >= 3 ? `rgba(${m[0]},${m[1]},${m[2]},${a})` : col;
};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const ease = (x) => { x = clamp(x, 0, 1); return x < 0.5 ? 2 * x * x : 1 - (-2 * x + 2) ** 2 / 2; };
const FONTS = { t: "Inter,system-ui,sans-serif", d: '"Space Grotesk",Inter,sans-serif', m: '"JetBrains Mono",Consolas,monospace' };
function T(c, s, x, y, o = {}) {
  c.font = `${o.w || 500} ${o.s || 13}px ${FONTS[o.f || "t"]}`;
  c.fillStyle = o.c || P.ink;
  c.textAlign = o.a || "left";
  c.textBaseline = o.b || "middle";
  if (o.halo) { c.lineWidth = 5; c.lineJoin = "round"; c.strokeStyle = o.halo; c.strokeText(s, x, y); }
  c.fillText(s, x, y);
}
function R(c, x, y, w, h, r, fill, stroke, lw) {
  if (w <= 0 || h <= 0) return;
  c.beginPath();
  c.roundRect(x, y, w, h, Math.max(0, Math.min(r, w / 2, h / 2)));
  if (fill) { c.fillStyle = fill; c.fill(); }
  if (stroke) { c.strokeStyle = stroke; c.lineWidth = lw || 1; c.stroke(); }
}
function hatch(c, x, y, w, h, col) {
  c.save();
  c.beginPath(); c.rect(x, y, w, h); c.clip();
  c.strokeStyle = col; c.lineWidth = 1.2;
  c.beginPath();
  for (let i = -h; i < w; i += 6) { c.moveTo(x + i, y + h); c.lineTo(x + i + h, y); }
  c.stroke();
  c.restore();
}
function line(c, x1, y1, x2, y2, col, lw = 1.5) {
  c.strokeStyle = col; c.lineWidth = lw;
  c.beginPath(); c.moveTo(x1, y1); c.lineTo(x2, y2); c.stroke();
}
const fit = (c, s, maxW, size, w = 500, f = "t") => { // shrink a label until it fits
  let z = size;
  for (; z > 10; z--) { c.font = `${w} ${z}px ${FONTS[f]}`; if (c.measureText(s).width <= maxW) break; }
  return z;
};
let seed = 7;
const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;

// ---------- Stage: sizes a canvas, runs the loop only while visible ----------
class Stage {
  constructor(id, viz) {
    this.fig = document.getElementById(id);
    this.cv = this.fig.querySelector("canvas");
    this.ctx = this.cv.getContext("2d");
    this.viz = viz; viz.stage = this;
    this.W = 0; this.H = 0; this.vis = false; this.started = false; this.raf = 0;
    this.ro = new ResizeObserver(() => this.resize());
    this.ro.observe(this.fig);
    this.io = new IntersectionObserver((es) => {
      for (const e of es) {
        this.vis = e.isIntersecting;
        if (this.vis) { if (!this.started) { this.started = true; viz.play(); } this.kick(); }
      }
    }, { threshold: 0.15 });
    this.io.observe(this.fig);
    this.cv.addEventListener("pointermove", (e) => viz.pointer && viz.pointer(e.offsetX, e.offsetY));
    this.cv.addEventListener("pointerdown", (e) => viz.pointer && viz.pointer(e.offsetX, e.offsetY));
    this.cv.addEventListener("pointerleave", () => viz.pointer && viz.pointer(null, null));
  }
  resize() {
    const r = this.fig.getBoundingClientRect();
    if (!r.width) return;
    const d = Math.min(2, devicePixelRatio || 1);
    this.W = r.width; this.H = r.height;
    this.cv.width = Math.round(r.width * d); this.cv.height = Math.round(r.height * d);
    this.ctx.setTransform(d, 0, 0, d, 0, 0);
    this.render(performance.now());
  }
  kick() {
    if (RM) { this.render(performance.now()); return; }
    if (this.raf) return;
    const f = (n) => { this.raf = 0; this.render(n); if (this.vis) this.raf = requestAnimationFrame(f); };
    this.raf = requestAnimationFrame(f);
  }
  render(nowMs) {
    if (!this.W) return;
    const v = this.viz;
    const now = RM ? (v.t0 || 0) + (v.rest ?? 100) : nowMs / 1000;
    this.ctx.clearRect(0, 0, this.W, this.H);
    v.draw(this.ctx, this.W, this.H, now);
  }
}
const mk = (o) => Object.assign({ t0: 0, play() { this.t0 = performance.now() / 1000; this.onPlay && this.onPlay(); this.stage && this.stage.kick(); } }, o);

// =====================================================================
// HERO - the APU: 16 CPU cores + 40 GPU compute units on shared memory
// =====================================================================
const hero = mk({
  rest: 2.2,
  draw(c, W, H, now) {
    const t = now - this.t0;
    const vert = W < 700, memH = 42, gap = 14;
    let cpu, gpu;
    if (!vert) {
      const cw = Math.max(230, W * 0.27);
      cpu = { x: 0, y: 0, w: cw, h: H - memH - gap };
      gpu = { x: cw + gap, y: 0, w: W - cw - gap, h: H - memH - gap };
    } else {
      const ch = (H - memH - gap * 2) * 0.36;
      cpu = { x: 0, y: 0, w: W, h: ch };
      gpu = { x: 0, y: ch + gap, w: W, h: H - memH - gap * 2 - ch };
    }
    // shared memory bar
    const my = H - memH;
    R(c, 0, my, W, memH, 10, P.ink);
    for (let i = 0; i < 18; i++) {
      const x = ((t * 0.07 + i / 18) % 1) * (W - 24) + 4;
      R(c, x, my + memH - 10, 20, 4, 2, A(i % 3 ? P["gpu-soft"] : P["cpu-soft"], 0.9));
    }
    const ml = W < 520 ? "Shared LPDDR5X memory" : "Unified LPDDR5X memory: one pool shared by CPU and GPU";
    T(c, ml, 16, my + memH / 2 - 3, { c: P.bg, w: 600, s: 14 });

    // CPU panel
    R(c, cpu.x, cpu.y, cpu.w, cpu.h, 12, P.bg, P.line);
    T(c, "CPU · Ryzen AI Max+ 395", cpu.x + 16, cpu.y + 22, { f: "d", w: 600, s: 16, c: P.cpu });
    T(c, "16 Zen 5 cores · 32 threads", cpu.x + 16, cpu.y + 43, { c: P.muted });
    const ccols = vert ? 8 : 4, crows = 16 / ccols, cg = 10;
    const ax = cpu.x + 16, ay = cpu.y + 60, aw = cpu.w - 32, ah = cpu.h - 74;
    const cs = Math.min((aw - (ccols - 1) * cg) / ccols, (ah - (crows - 1) * cg) / crows);
    const ox = ax + (aw - (cs * ccols + cg * (ccols - 1))) / 2;
    for (let i = 0; i < 16; i++) {
      const x = ox + (i % ccols) * (cs + cg), y = ay + Math.floor(i / ccols) * (cs + cg);
      const act = 0.5 + 0.5 * Math.sin(t * 1.6 + i * 1.37);
      R(c, x, y, cs, cs, 6, P["cpu-soft"]);
      R(c, x, y, cs, cs, 6, A(P.cpu, 0.25 + act * 0.75));
      if (cs >= 30) T(c, "C" + i, x + cs / 2, y + cs / 2, { a: "center", c: "#fff", w: 600, s: 13 });
    }

    // GPU panel
    R(c, gpu.x, gpu.y, gpu.w, gpu.h, 12, P.bg, P.line);
    T(c, "GPU · Radeon 8060S", gpu.x + 16, gpu.y + 22, { f: "d", w: 600, s: 16, c: P.gpu });
    T(c, "40 compute units × 64 lanes = 2,560 lanes", gpu.x + 16, gpu.y + 43, { c: P.muted });
    if (gpu.w > 640) {
      const done = Math.floor((t * 7300) % 65536);
      T(c, "vector_add<<<65536, 256>>>", gpu.x + gpu.w - 16, gpu.y + 22, { a: "right", f: "m", c: P.gpu, w: 600 });
      T(c, `blocks done ${done.toLocaleString("en-US")}`, gpu.x + gpu.w - 16, gpu.y + 43, { a: "right", f: "m", c: P.muted });
    }
    const cols = vert ? 8 : 10, rows = 40 / cols, g = vert ? 6 : 8;
    const gx = gpu.x + 16, gy = gpu.y + 60, gw = gpu.w - 32, gh = gpu.h - 74;
    const cuW = (gw - (cols - 1) * g) / cols, cuH = (gh - (rows - 1) * g) / rows;
    const showLbl = cuW > 64 && cuH > 58;
    for (let k = 0; k < 40; k++) {
      const x = gx + (k % cols) * (cuW + g), y = gy + Math.floor(k / cols) * (cuH + g);
      R(c, x, y, cuW, cuH, 6, P.pale, P.line);
      const top = showLbl ? 18 : 4;
      if (showLbl) T(c, "CU " + k, x + 6, y + 10, { s: 13, c: P.muted, w: 600 });
      const iw = cuW - 8, ih = cuH - top - 4;
      const lw = (iw - 7 * 1.5) / 8, lh = (ih - 7 * 1.5) / 8;
      const ph = (t * 0.5 + ((k * 0.618) % 1)) % 1;
      const active = ph < 0.78;
      const fillRows = ph < 0.12 ? Math.ceil((ph / 0.12) * 8) : 8;
      for (let wv = 0; wv < 2; wv++) {
        const b = active ? 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 8 + k * 0.9 + wv * Math.PI)) : 0.1;
        c.fillStyle = A(P.gpu, b);
        for (let r = wv * 4; r < wv * 4 + 4; r++) {
          if (active && r >= fillRows) continue;
          for (let q = 0; q < 8; q++) c.fillRect(x + 4 + q * (lw + 1.5), y + top + r * (lh + 1.5), lw, lh);
        }
      }
    }
  },
});
new Stage("hero", hero);
HIP.viz.hero = hero;

// =====================================================================
// 1 - CPU vs GPU race (illustrative)
// =====================================================================
const race = mk({
  rest: 4.5,
  draw(c, W, H, now) {
    let t = now - this.t0;
    const cpuEnd = 256 * 0.014, gpuStart = 0.15, step = 0.14, gpuEnd = gpuStart + 4 * step;
    if (t > cpuEnd + 3) { this.t0 = now; t = 0; }
    const vert = W < 640;
    const panels = vert
      ? [{ x: 0, y: 0, w: W, h: H / 2 - 6 }, { x: 0, y: H / 2 + 6, w: W, h: H / 2 - 6 }]
      : [{ x: 0, y: 0, w: W / 2 - 8, h: H }, { x: W / 2 + 8, y: 0, w: W / 2 - 8, h: H }];
    const spec = [
      { name: "CPU · 16 cores", sub: "each core walks its chunk, one item at a time", col: P.cpu, end: cpuEnd, units: 16, busy: 16 },
      { name: "GPU · 40 compute units", sub: "each block: 64 lanes per step, 4 steps", col: P.gpu, end: gpuEnd, units: 40, busy: 16 },
    ];
    panels.forEach((p, idx) => {
      const s = spec[idx];
      R(c, p.x, p.y, p.w, p.h, 12, P.bg, P.line);
      T(c, s.name, p.x + 16, p.y + 22, { f: "d", w: 600, s: 16, c: s.col });
      if (p.w > 340) T(c, s.sub, p.x + 16, p.y + 42, { c: P.muted });
      const foot = vert ? 34 : 64;
      const cell = Math.min((p.w - 32) / 128, (p.h - 60 - foot) / 32);
      const gw = cell * 128, gh = cell * 32, gx = p.x + 16, gy = p.y + 56;
      c.fillStyle = A(P.line, 0.7); c.fillRect(gx, gy, gw, gh);
      c.fillStyle = A(s.col, 0.85);
      if (idx === 0) {
        const d = clamp(Math.floor(t / 0.014), 0, 256);
        for (let k = 0; k < 16; k++) {
          const r0 = gy + 2 * k * cell;
          c.fillRect(gx, r0, Math.min(d, 128) * cell, cell);
          if (d > 128) c.fillRect(gx, r0 + cell, (d - 128) * cell, cell);
        }
        if (d < 256) {
          c.fillStyle = P.ink;
          for (let k = 0; k < 16; k++) {
            const r = d < 128 ? 2 * k : 2 * k + 1, col = d % 128;
            c.fillRect(gx + col * cell, gy + r * cell, cell, cell);
          }
        }
      } else {
        const tt = t - gpuStart;
        const st = clamp(tt / step, 0, 4), full = Math.floor(st), frac = st - full;
        for (let b = 0; b < 16; b++) {
          const r0 = gy + 2 * b * cell;
          const cells = full * 64;
          c.fillStyle = A(s.col, 0.85);
          c.fillRect(gx, r0, Math.min(cells, 128) * cell, cell);
          if (cells > 128) c.fillRect(gx, r0 + cell, (cells - 128) * cell, cell);
          if (full < 4 && tt > 0) { // the 64 cells in flight this step
            const off = cells, rr = off < 128 ? 0 : 1, cc = off % 128;
            c.fillStyle = A(s.col, 0.25 + 0.5 * frac);
            c.fillRect(gx + cc * cell, r0 + rr * cell, 64 * cell, cell);
          }
        }
      }
      if (cell >= 4) { // cell grid lines
        c.strokeStyle = P.bg; c.lineWidth = 1; c.beginPath();
        for (let i = 1; i < 128; i++) { c.moveTo(gx + i * cell, gy); c.lineTo(gx + i * cell, gy + gh); }
        for (let i = 1; i < 32; i++) { c.moveTo(gx, gy + i * cell); c.lineTo(gx + gw, gy + i * cell); }
        c.stroke();
      }
      const el = clamp(t, 0, s.end), running = t < s.end && (idx === 0 || t > gpuStart);
      const fy = gy + gh + 12;
      R(c, gx, fy, gw, 8, 4, P.pale);
      R(c, gx, fy, gw * clamp(idx === 0 ? t / cpuEnd : (t - gpuStart) / (gpuEnd - gpuStart), 0, 1), 8, 4, s.col);
      if (!vert) {
        const us = Math.min(12, (gw * 0.6 - (s.units - 1) * 3) / s.units);
        for (let u = 0; u < s.units; u++) {
          const on = running && u < s.busy;
          R(c, gx + u * (us + 3), fy + 24, us, us, 2, on ? s.col : P.pale, on ? null : P.line);
        }
        T(c, idx === 0 ? "16 of 16 cores busy" : "16 of 40 CUs busy: only 16 blocks to hand out", gx, fy + 50, { c: P.muted });
      }
      const done = t >= s.end;
      T(c, (done ? "✓ " : "") + el.toFixed(2) + " s", gx + gw, vert ? fy + 22 : fy + 34, { a: "right", f: "d", w: 600, s: 22, c: done ? P.ok : P.ink });
    });
  },
});
new Stage("f1", race);
HIP.viz[1] = race;

// =====================================================================
// 2 - HIP architecture: one source, two compilations, one executable
// =====================================================================
const arch = mk({
  rest: 7,
  nodes: [
    ["src", "vector_add.hip", "host + device code", "ink"],
    ["cc", "hipcc", "clang driver", "ink"],
    ["host", "Host pass", "x86-64 CPU code", "cpu"],
    ["dev", "Device pass", "gfx1151 GPU ISA", "gpu"],
    ["exe", "app.exe", "fat binary", "ink"],
    ["cpu", "Zen 5 CPU", "runs host code", "cpu"],
    ["rt", "HIP runtime", "amdhip64 DLL", "gpu"],
    ["drv", "AMD driver", "Adrenalin", "gpu"],
    ["gpu", "Radeon 8060S", "runs the kernel", "gpu"],
  ],
  phases: [[["src", "cc", "ink"]], [["cc", "host", "cpu"], ["cc", "dev", "gpu"]], [["host", "exe", "cpu"], ["dev", "exe", "gpu"]], [["exe", "cpu", "cpu"], ["exe", "rt", "gpu"]], [["rt", "drv", "gpu"]], [["drv", "gpu", "gpu"]]],
  layout(W, H) {
    const vert = W < 760, L = {};
    if (!vert) {
      const cw = W / 7, nw = Math.min(150, cw - 18), nh = 54, my = H / 2 + 10, dy = Math.min(84, H / 2 - 50);
      const pos = { src: [0, 0], cc: [1, 0], host: [2, -1], dev: [2, 1], exe: [3, 0], cpu: [5, -1], rt: [4, 0.5], drv: [5, 0.5], gpu: [6, 0.5] };
      for (const k in pos) L[k] = { x: cw * pos[k][0] + cw / 2, y: my + pos[k][1] * dy, w: nw, h: nh };
    } else {
      const rh = H / 7, nw = Math.min(170, W / 2 - 16), nh = Math.min(48, rh - 12);
      const pos = { src: [0.5, 0], cc: [0.5, 1], host: [0.25, 2], dev: [0.75, 2], exe: [0.5, 3], cpu: [0.25, 4], rt: [0.75, 4], drv: [0.75, 5], gpu: [0.75, 6] };
      for (const k in pos) L[k] = { x: W * pos[k][0], y: rh * pos[k][1] + rh / 2, w: nw, h: nh };
    }
    L.vert = vert;
    return L;
  },
  path(L, a, b) { // elbow route between node edges
    const A1 = L[a], B1 = L[b];
    if (!L.vert) {
      const x1 = A1.x + A1.w / 2, x2 = B1.x - B1.w / 2, mx = (x1 + x2) / 2;
      return [[x1, A1.y], [mx, A1.y], [mx, B1.y], [x2, B1.y]];
    }
    const y1 = A1.y + A1.h / 2, y2 = B1.y - B1.h / 2, my = (y1 + y2) / 2;
    return [[A1.x, y1], [A1.x, my], [B1.x, my], [B1.x, y2]];
  },
  at(pts, f) {
    let tot = 0; const seg = [];
    for (let i = 1; i < pts.length; i++) { const l = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]); seg.push(l); tot += l; }
    let d = f * tot;
    for (let i = 0; i < seg.length; i++) {
      if (d <= seg[i] || i === seg.length - 1) { const u = seg[i] ? d / seg[i] : 0; return [pts[i][0] + (pts[i + 1][0] - pts[i][0]) * u, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * u]; }
      d -= seg[i];
    }
    return pts[0];
  },
  draw(c, W, H, now) {
    let t = now - this.t0;
    const PH = 0.85, period = this.phases.length * PH + 2.4;
    if (t > period) { this.t0 = now; t = 0; }
    const L = this.layout(W, H), col = (k) => P[k];
    const lit = new Set(["src"]);
    this.phases.forEach((ph, i) => { if (t > (i + 1) * PH) ph.forEach((e) => lit.add(e[1])); });
    // edges
    this.phases.flat().forEach(([a, b, k]) => {
      const pts = this.path(L, a, b);
      c.strokeStyle = lit.has(b) ? col(k) : P.line; c.lineWidth = 2; c.lineJoin = "round";
      c.beginPath(); pts.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.stroke();
      const e = pts[pts.length - 1], pr = pts[pts.length - 2], ang = Math.atan2(e[1] - pr[1], e[0] - pr[0]);
      c.fillStyle = lit.has(b) ? col(k) : P.line;
      c.beginPath(); c.moveTo(e[0], e[1]); c.lineTo(e[0] - 8 * Math.cos(ang - 0.45), e[1] - 8 * Math.sin(ang - 0.45)); c.lineTo(e[0] - 8 * Math.cos(ang + 0.45), e[1] - 8 * Math.sin(ang + 0.45)); c.fill();
    });
    // nodes
    for (const [k, title, sub, ck] of this.nodes) {
      const n = L[k], on = lit.has(k), cc = col(ck);
      const x = n.x - n.w / 2, y = n.y - n.h / 2;
      R(c, x, y, n.w, n.h, 9, on ? (ck === "ink" ? P.pale : A(cc, 0.12)) : P.bg, on ? cc : P.line, on ? 2 : 1);
      const ts = fit(c, title, n.w - 14, 15, 600, "d");
      T(c, title, n.x, n.y - (n.h > 46 ? 9 : 7), { a: "center", f: "d", w: 600, s: ts, c: on ? (ck === "ink" ? P.ink : cc) : P.muted });
      const ss = fit(c, sub, n.w - 14, 13);
      T(c, sub, n.x, n.y + (n.h > 46 ? 11 : 9), { a: "center", s: ss, c: P.muted });
    }
    // tokens
    this.phases.forEach((ph, i) => {
      const f = (t - i * PH) / PH;
      if (f < 0 || f > 1) return;
      ph.forEach(([a, b, k]) => {
        const [x, y] = this.at(this.path(L, a, b), ease(f));
        c.beginPath(); c.arc(x, y, 9, 0, 7); c.fillStyle = A(col(k), 0.25); c.fill();
        c.beginPath(); c.arc(x, y, 5, 0, 7); c.fillStyle = col(k); c.fill();
      });
    });
    if (lit.has("gpu")) { // the GPU node pulses once the kernel runs
      const n = L.gpu, pulse = 0.5 + 0.5 * Math.sin(t * 8);
      R(c, n.x - n.w / 2 - 5, n.y - n.h / 2 - 5, n.w + 10, n.h + 10, 12, null, A(P.gpu, 0.3 + 0.5 * pulse), 2);
    }
    if (!L.vert) {
      T(c, "compile time", W / 7 * 1.5, 16, { a: "center", c: P.muted, w: 600 });
      T(c, "run time", W / 7 * 5, 16, { a: "center", c: P.muted, w: 600 });
      c.setLineDash([4, 5]); line(c, W / 7 * 3.5 + W / 14, 6, W / 7 * 3.5 + W / 14, H - 6, P.line, 1); c.setLineDash([]);
    }
  },
});
new Stage("f2", arch);
HIP.viz[2] = arch;

// =====================================================================
// 4 - Hello GPU: 2 blocks x 4 threads print in a block order that varies
// =====================================================================
const hello = mk({
  rest: 6,
  onPlay() {
    const first = Math.random() < 0.5 ? 0 : 1;
    const s0 = 1.1, s1 = s0 + 0.55 + Math.random() * 0.35;
    this.start = first === 0 ? [s0, s1] : [s1, s0];
    const ev = [];
    for (let b = 0; b < 2; b++) for (let th = 0; th < 4; th++) ev.push({ b, th, t: this.start[b] + 0.12 * th });
    ev.sort((a, z) => a.t - z.t);
    this.ev = ev;
    this.end = ev[ev.length - 1].t + 0.9;
  },
  draw(c, W, H, now) {
    if (!this.ev) this.onPlay();
    const t = now - this.t0;
    const vert = W < 700;
    let cpu, gpu, con;
    if (!vert) {
      cpu = { x: 0, y: H * 0.28, w: W * 0.21, h: H * 0.44 };
      gpu = { x: W * 0.255, y: 10, w: W * 0.34, h: H - 20 };
      con = { x: W * 0.63, y: 10, w: W * 0.37, h: H - 20 };
    } else {
      cpu = { x: 0, y: 0, w: W, h: 60 };
      gpu = { x: 0, y: 72, w: W, h: 132 };
      con = { x: 0, y: 216, w: W, h: H - 216 };
    }
    // CPU
    R(c, cpu.x, cpu.y, cpu.w, cpu.h, 10, A(P.cpu, 0.1), P.cpu, 1.5);
    T(c, "CPU · main()", cpu.x + 12, cpu.y + 18, { f: "d", w: 600, s: 15, c: P.cpu });
    T(c, "hello_gpu<<<2, 4>>>();", cpu.x + 12, cpu.y + (vert ? 42 : 46), { f: "m", s: fit(c, "hello_gpu<<<2, 4>>>();", cpu.w - 24, 13, 500, "m") });
    if (!vert) {
      const waiting = t > 0.9 && t < this.end;
      T(c, t > this.end ? "sync returned ✓" : waiting ? "hipDeviceSynchronize…" : "", cpu.x + 12, cpu.y + 72, { c: t > this.end ? P.ok : P.muted, s: 13 });
    }
    // launch arrow
    const lf = clamp((t - 0.3) / 0.6, 0, 1);
    if (lf > 0) {
      const [x1, y1, x2, y2] = vert ? [W / 2, cpu.y + cpu.h, W / 2, gpu.y] : [cpu.x + cpu.w, cpu.y + cpu.h / 2, gpu.x, cpu.y + cpu.h / 2];
      line(c, x1, y1, x1 + (x2 - x1) * ease(lf), y1 + (y2 - y1) * ease(lf), P.ink, 2);
    }
    // GPU with 2 blocks
    R(c, gpu.x, gpu.y, gpu.w, gpu.h, 10, P.bg, P.line);
    T(c, "GPU", gpu.x + 12, gpu.y + 16, { f: "d", w: 600, s: 15, c: P.gpu });
    const th = {};
    for (let b = 0; b < 2; b++) {
      const bx = vert ? gpu.x + 12 + b * (gpu.w - 24) / 2 : gpu.x + 14;
      const by = vert ? gpu.y + 32 : gpu.y + 40 + b * (gpu.h - 52) / 2;
      const bw = vert ? (gpu.w - 36) / 2 : gpu.w - 28, bh = vert ? gpu.h - 44 : (gpu.h - 64) / 2;
      const act = t >= this.start[b] && t < this.start[b] + 0.7;
      const doneB = t >= this.start[b] + 0.7;
      R(c, bx, by, bw, bh, 8, act ? A(P.gpu, 0.14) : P.pale, act ? P.gpu : P.line, act ? 2 : 1);
      T(c, `block ${b}` + (doneB ? " ✓" : ""), bx + 10, by + 14, { w: 600, s: 13, c: P.gpu });
      const ts = Math.min((bw - 20 - 3 * 8) / 4, bh - 36);
      for (let k = 0; k < 4; k++) {
        const x = bx + 10 + k * (ts + 8), y = by + 28;
        const fl = t >= this.start[b] + 0.12 * k && t < this.start[b] + 0.12 * k + 0.5;
        R(c, x, y, ts, ts, 6, fl ? P.gpu : P["gpu-soft"]);
        T(c, "t" + k, x + ts / 2, y + ts / 2, { a: "center", w: 600, s: 13, c: fl ? "#fff" : P.gpu });
        th[b + "," + k] = [x + ts / 2, y + ts / 2];
      }
    }
    // console
    R(c, con.x, con.y, con.w, con.h, 10, "#0b1022");
    T(c, "Console", con.x + 12, con.y + 16, { w: 600, s: 13, c: "#8fa0d8" });
    const lh = Math.min(26, (con.h - 36) / 11);
    const fs = fit(c, "Hello GPU from block 1, thread 3", con.w - 24, 13, 500, "m");
    const slot = (i) => [con.x + 12, con.y + 36 + i * lh + lh / 2];
    if (t > 0.1) T(c, "Hello CPU - launching...", ...slot(0), { f: "m", s: fs, c: "#ffb59a" });
    this.ev.forEach((e, i) => {
      const f = (t - e.t) / 0.6;
      if (f < 0) return;
      const [sx, sy] = th[e.b + "," + e.th], [dx, dy] = slot(i + 1);
      const u = ease(f), x = sx + (dx - sx) * u, y = sy + (dy - sy) * u;
      T(c, `Hello GPU from block ${e.b}, thread ${e.th}`, x, y, { f: "m", s: fs, c: f >= 1 ? "#cfe0ff" : P.gpu, w: f >= 1 ? 500 : 600 });
    });
    if (t > this.end) T(c, "Done.", ...slot(9), { f: "m", s: fs, c: "#ffb59a" });
  },
});
new Stage("f4", hello);
HIP.viz[4] = hello;

// =====================================================================
// 5 - Execution model: interactive thread / block / grid map
// =====================================================================
const exec = mk({
  rest: 1, n: 10, B: 4, hover: null, rects: [], last: "",
  set(n, B) { this.n = n; this.B = B; this.play(); },
  pointer(x, y) {
    if (x == null) { this.hover = null; return; }
    y -= this.oy || 0;
    const r = this.rects.find((q) => x >= q.x && x <= q.x + q.w && y >= q.y && y <= q.y + q.h);
    this.hover = r ? r.i : null;
  },
  draw(c, W, H, now) {
    const t = now - this.t0, n = this.n, B = this.B;
    const blocks = Math.ceil(n / B), total = blocks * B;
    const h = this.hover != null ? this.hover : Math.floor(t / 0.5) % total;
    // choose a cell size so every row fits
    let cell = 44, perRow = 1, rowsN = 1;
    for (; cell >= 14; cell -= 2) {
      const maxPer = Math.floor((W - 16) / (cell + 4));
      perRow = maxPer >= B ? Math.floor(maxPer / B) * B : maxPer;
      rowsN = Math.ceil(total / perRow);
      if (rowsN * (cell * 2 + 44) + 34 <= H) break;
    }
    const gap = 4, rowH = cell * 2 + 44;
    const rowW = Math.min(perRow, total) * (cell + gap) - gap, ox = Math.max(8, (W - rowW) / 2);
    const oy = Math.max(0, (H - (rowsN * rowH + 34)) / 2);
    c.save(); c.translate(0, oy);
    T(c, `grid = ${blocks} block${blocks > 1 ? "s" : ""} × ${B} threads = ${total} threads for n = ${n}` + (total > n ? ` · ${total - n} idle` : ""), W / 2, 14, { a: "center", w: 600, s: 14 });
    this.rects = []; this.oy = oy;
    for (let i = 0; i < total; i++) {
      const row = Math.floor(i / perRow), col = i % perRow;
      const x = ox + col * (cell + gap), y = 34 + row * rowH;
      const b = Math.floor(i / B), tid = i % B, idle = i >= n, hi = i === h;
      // element cell
      if (!idle) {
        R(c, x, y, cell, cell, 4, hi ? P["gpu-soft"] : P.bg, hi ? P.gpu : P.line, hi ? 2 : 1);
        if (cell >= 18) T(c, String(i), x + cell / 2, y + cell / 2, { a: "center", f: "m", s: cell >= 26 ? 13 : 11, c: P.muted });
      }
      // thread cell
      const ty = y + cell + 14;
      if (hi && !idle) line(c, x + cell / 2, y + cell, x + cell / 2, ty, P.gpu, 2);
      R(c, x, ty, cell, cell, cell / 2.6, hi ? (idle ? P.cpu : P.gpu) : idle ? P.bg : P["gpu-soft"], idle ? P.muted : null);
      if (idle) hatch(c, x + 2, ty + 2, cell - 4, cell - 4, A(P.muted, 0.6));
      if (cell >= 18 && !(idle && !hi)) T(c, String(tid), x + cell / 2, ty + cell / 2, { a: "center", w: 600, s: cell >= 26 ? 13 : 11, c: hi ? "#fff" : P.gpu });
      this.rects.push({ x, y, w: cell, h: cell * 2 + 14, i });
      // block outline once per block segment in this row
      if (tid === 0 || col === 0) {
        const segEnd = Math.min((b + 1) * B, (row + 1) * perRow) - 1;
        const w = (segEnd - i + 1) * (cell + gap) - gap;
        R(c, x - 2, ty - 2, w + 4, cell + 4, cell / 2.4, null, A(P.gpu, 0.7), 1.5);
        T(c, `block ${b}`, x, ty + cell + 13, { s: 13, w: 600, c: P.gpu });
      }
    }
    if (rowsN > 0 && ox > 70) T(c, "elements", ox - 6, 34 + cell / 2, { a: "right", s: 13, c: P.muted });
    c.restore();
    // formula (HTML), updated only when it changes
    const b = Math.floor(h / B), tid = h % B;
    const key = n + "," + B + "," + h;
    if (key !== this.last) {
      this.last = key;
      const el = document.getElementById("f5formula");
      if (el) el.innerHTML = `i = blockIdx.x × blockDim.x + threadIdx.x = <b>${b}</b> × <b>${B}</b> + <b>${tid}</b> = <em>${h}</em>` +
        (h >= n ? `  → ${h} ≥ n (${n}): guard skips this thread` : `  → works on element ${h}`);
    }
  },
});
new Stage("f5", exec);
HIP.viz[5] = exec;

// =====================================================================
// 6 - Memory: hipMalloc -> H2D -> kernel -> D2H -> hipFree
// =====================================================================
const mem = mk({
  rest: 9.5, auto: true, ms: 0, msT: 0, L: 1.9,
  titles: ["float host[8] = {1 … 8}", "1 · hipMalloc(&device, 32 bytes)", "2 · hipMemcpy(device, host, 32, HostToDevice)", "3 · times_two<<<1, 32>>>(device, 8)", "4 · hipMemcpy(host, device, 32, DeviceToHost)", "hipFree(device)"],
  onPlay() { this.auto = true; },
  step() {
    const now = performance.now() / 1000;
    const cur = this.auto ? Math.min(5, Math.floor((now - this.t0) / this.L)) : this.ms;
    this.auto = false; this.ms = (cur + 1) % 6; this.msT = now;
    this.stage.kick();
  },
  draw(c, W, H, now) {
    let s, p;
    if (this.auto) {
      let t = now - this.t0;
      if (t > 6 * this.L + 1.6) { this.t0 = now; t = 0; }
      s = Math.min(5, Math.floor(t / this.L)); p = clamp((t - s * this.L) / 1.25, 0, 1);
    } else { s = this.ms; p = clamp((now - this.msT) / 1.25, 0, 1); }
    const v = [1, 2, 3, 4, 5, 6, 7, 8];
    const vert = W < 700;
    const title = this.titles[s];
    T(c, title, W / 2, 18, { a: "center", f: "m", w: 600, s: fit(c, title, W - 16, 17, 600, "m"), c: s === 0 ? P.ink : s === 3 ? P.gpu : P.ink });
    let hp, dp, bus;
    if (!vert) {
      hp = { x: 0, y: 46, w: W * 0.34, h: H - 56 }; dp = { x: W * 0.66, y: 46, w: W * 0.34, h: H - 56 };
      bus = { x: W * 0.36, y: 46, w: W * 0.28, h: H - 56 };
    } else {
      const ph = (H - 46 - 70) / 2;
      hp = { x: 0, y: 46, w: W, h: ph }; bus = { x: 0, y: 46 + ph, w: W, h: 70 }; dp = { x: 0, y: 46 + ph + 70, w: W, h: ph };
    }
    // panels
    R(c, hp.x, hp.y, hp.w, hp.h, 12, A(P.cpu, 0.07), P.cpu, 1.5);
    T(c, "Host (CPU) memory", hp.x + 14, hp.y + 18, { f: "d", w: 600, s: 15, c: P.cpu });
    const alloc = s === 1 ? ease(p) : s >= 2 && s <= 4 ? 1 : s === 5 ? 1 - ease(p) : 0;
    R(c, dp.x, dp.y, dp.w, dp.h, 12, A(P.gpu, 0.07), P.gpu, 1.5);
    T(c, "Device (GPU) memory", dp.x + 14, dp.y + 18, { f: "d", w: 600, s: 15, c: P.gpu });
    // cells
    const cellsAt = (pn) => {
      const cs = Math.min(54, (pn.w - 40 - 3 * 10) / 4, (pn.h - 60 - 26) / 2);
      const gx = pn.x + (pn.w - (cs * 4 + 30)) / 2, gy = pn.y + 34 + (pn.h - 34 - (cs * 2 + 26)) / 2;
      return v.map((_, i) => ({ x: gx + (i % 4) * (cs + 10), y: gy + Math.floor(i / 4) * (cs + 26), s: cs }));
    };
    const hc = cellsAt(hp), dc = cellsAt(dp);
    const arrive = (i) => clamp(p * 1.6 - i * 0.08, 0, 1);
    v.forEach((val, i) => {
      // host
      const h = hc[i];
      const hv = s < 4 ? val : s === 4 ? (arrive(i) >= 1 ? val * 2 : val) : val * 2;
      const hFresh = (s === 4 && arrive(i) >= 1) || s === 5;
      R(c, h.x, h.y, h.s, h.s, 7, P.bg, hFresh ? P.ok : P.line, hFresh ? 2 : 1);
      T(c, String(hv), h.x + h.s / 2, h.y + h.s / 2, { a: "center", f: "d", w: 600, s: Math.min(20, h.s * 0.42) });
      T(c, `host[${i}]`, h.x + h.s / 2, h.y + h.s + 11, { a: "center", s: 11, c: P.muted, f: "m" });
      // device
      if (alloc > 0) {
        const d = dc[i], sc = alloc, ds = d.s * sc, dx = d.x + (d.s - ds) / 2, dy = d.y + (d.s - ds) / 2;
        const flash = s === 3 && p > 0.3 && p < 0.75;
        R(c, dx, dy, ds, ds, 7, flash ? P.gpu : P.bg, P.gpu, 1.5);
        let dv = "?";
        if (s === 2) dv = arrive(i) >= 1 ? String(val) : "?";
        else if (s === 3) dv = String(p > 0.5 ? val * 2 : val);
        else if (s >= 4) dv = String(val * 2);
        if (sc > 0.6) {
          T(c, dv, d.x + d.s / 2, d.y + d.s / 2, { a: "center", f: "d", w: 600, s: Math.min(20, d.s * 0.42), c: flash ? "#fff" : dv === "?" ? P.muted : P.ink });
          T(c, `device[${i}]`, d.x + d.s / 2, d.y + d.s + 11, { a: "center", s: 11, c: P.muted, f: "m" });
        }
      } else if (s === 5) T(c, "freed", dp.x + dp.w / 2, dp.y + dp.h / 2, { a: "center", c: P.muted, w: 600, s: 15 });
      // flying values
      if ((s === 2 || s === 4) && arrive(i) > 0 && arrive(i) < 1) {
        const [a, b] = s === 2 ? [hc[i], dc[i]] : [dc[i], hc[i]];
        const u = ease(arrive(i)), x = a.x + (b.x - a.x) * u + a.s / 2, y = a.y + (b.y - a.y) * u + a.s / 2 - Math.sin(u * Math.PI) * 30;
        R(c, x - 16, y - 13, 32, 26, 6, s === 2 ? P.cpu : P.gpu);
        T(c, String(s === 2 ? val : val * 2), x, y, { a: "center", w: 700, s: 14, c: "#fff" });
      }
    });
    // threads over the device during the kernel
    if (s === 3) {
      const d0 = dc[0], dots = 32, dw = Math.min(10, (dp.w - 28) / dots - 2);
      for (let k = 0; k < dots; k++) {
        const x = dp.x + 14 + k * (dw + 2), y = dp.y + dp.h - 20;
        R(c, x, y, dw, dw, 2, k < 8 ? P.gpu : P.line);
      }
      if (dp.w > 300) T(c, "8 threads work · 24 fail i < n", dp.x + dp.w - 14, dp.y + 18, { a: "right", s: 13, c: P.muted });
      void d0;
    }
    // bus
    const h2d = s === 2, d2h = s === 4;
    if (!vert) {
      const y1 = bus.y + bus.h * 0.38, y2 = bus.y + bus.h * 0.62, x1 = bus.x + 8, x2 = bus.x + bus.w - 8;
      line(c, x1, y1, x2, y1, h2d ? P.cpu : P.line, h2d ? 3 : 2); line(c, x2, y2, x1, y2, d2h ? P.gpu : P.line, d2h ? 3 : 2);
      c.fillStyle = h2d ? P.cpu : P.line; c.beginPath(); c.moveTo(x2, y1); c.lineTo(x2 - 10, y1 - 6); c.lineTo(x2 - 10, y1 + 6); c.fill();
      c.fillStyle = d2h ? P.gpu : P.line; c.beginPath(); c.moveTo(x1, y2); c.lineTo(x1 + 10, y2 - 6); c.lineTo(x1 + 10, y2 + 6); c.fill();
      T(c, "HostToDevice", (x1 + x2) / 2, y1 - 14, { a: "center", f: "m", s: 13, c: h2d ? P.cpu : P.muted, w: 600 });
      T(c, "DeviceToHost", (x1 + x2) / 2, y2 + 14, { a: "center", f: "m", s: 13, c: d2h ? P.gpu : P.muted, w: 600 });
      if (bus.w > 220) T(c, "same LPDDR5X chips on the 8060S", (x1 + x2) / 2, bus.y + bus.h - 12, { a: "center", s: 13, c: P.muted });
    } else {
      T(c, h2d ? "↓ HostToDevice" : d2h ? "↑ DeviceToHost" : "hipMemcpy", W / 2, bus.y + bus.h / 2, { a: "center", f: "m", w: 600, s: 14, c: h2d ? P.cpu : d2h ? P.gpu : P.muted });
    }
    // step pips
    for (let i = 0; i < 6; i++) R(c, W / 2 - 54 + i * 18, H - 8, 12, 4, 2, i <= s ? P.gpu : P.line);
  },
});
new Stage("f6", mem);
HIP.viz[6] = mem;

// =====================================================================
// 7 - Vector add: every thread adds one pair
// =====================================================================
const vadd = mk({
  rest: 5,
  onPlay() {
    const ord = [0, 1, 2, 3].sort(() => Math.random() - 0.5);
    this.st = []; ord.forEach((b, r) => (this.st[b] = 0.5 + r * 0.45 + Math.random() * 0.2));
    this.cu = [0, 1, 2, 3].map(() => Math.floor(Math.random() * 40));
  },
  draw(c, W, H, now) {
    if (!this.st) this.onPlay();
    let t = now - this.t0;
    const dur = 1.1, end = Math.max(...this.st) + dur;
    if (t > end + 2.6) { this.t0 = now; this.onPlay(); t = 0; }
    const n = W >= 900 ? 48 : W >= 560 ? 32 : 16, B = n / 4;
    const lx = W < 600 ? 22 : 30, cw = (W - lx - 4) / n, cs = Math.min(cw - (W < 600 ? 2 : 3), 40);
    const yA = 34, yB = yA + cs + 8, yT = H * 0.52, yC = H - cs - 30;
    const a = (i) => (i * 7) % 10, b = (i) => (i * 3 + 4) % 10;
    T(c, `vector_add<<<4, ${B}>>>  ·  C[i] = A[i] + B[i]`, lx, 12, { f: "m", w: 600, s: fit(c, `vector_add<<<4, ${B}>>>  ·  C[i] = A[i] + B[i]`, W < 600 ? W - lx : W * 0.62, 13, 600, "m") });
    const doneN = this.st.filter((s) => t >= s + dur).length;
    T(c, `blocks done ${doneN} / 4`, W, W < 600 ? H - 8 : 12, { a: "right", w: 600, c: doneN === 4 ? P.ok : P.muted });
    [["A", yA], ["B", yB], ["C", yC]].forEach(([l, y]) => T(c, l, 8, y + cs / 2, { f: "d", w: 600, s: 16 }));
    const ts = Math.min(cs, 26);
    for (let i = 0; i < n; i++) {
      const blk = Math.floor(i / B), x = lx + i * cw, cx = x + cs / 2;
      const p = (t - this.st[blk]) / dur;
      const act = p >= 0 && p < 1, done = p >= 1;
      const showNum = cs >= 16;
      R(c, x, yA, cs, cs, 4, act && p < 0.5 ? P["cpu-soft"] : P.bg, P.line);
      R(c, x, yB, cs, cs, 4, act && p < 0.5 ? P["cpu-soft"] : P.bg, P.line);
      if (showNum) { T(c, String(a(i)), cx, yA + cs / 2, { a: "center", f: "m", s: 13 }); T(c, String(b(i)), cx, yB + cs / 2, { a: "center", f: "m", s: 13 }); }
      // lines into the thread, then out to C
      if (act && p < 0.45) line(c, cx, yB + cs, cx, yB + cs + (yT - yB - cs) * ease(p / 0.45), P.gpu, 1.5);
      if (act && p >= 0.45 && p < 0.65) line(c, cx, yB + cs, cx, yT, A(P.gpu, 0.5), 1.5);
      if (act && p >= 0.6) line(c, cx, yT + ts, cx, yT + ts + (yC - yT - ts) * ease((p - 0.6) / 0.4), P.gpu, 1.5);
      R(c, cx - ts / 2, yT, ts, ts, ts / 2.6, act ? P.gpu : done ? A(P.gpu, 0.35) : P["gpu-soft"]);
      if (act && p > 0.35 && p < 0.75 && ts >= 16) T(c, "+", cx, yT + ts / 2, { a: "center", w: 700, s: 14, c: "#fff" });
      const pop = done ? 1 : act && p > 0.92 ? (p - 0.92) / 0.08 : 0;
      R(c, x, yC, cs, cs, 4, pop > 0 ? A(P.gpu, 0.14 + 0.2 * (1 - Math.min(1, (t - this.st[blk] - dur) / 0.6))) : P.bg, pop > 0 ? P.gpu : P.line, pop > 0 ? 1.5 : 1);
      if (pop > 0 && showNum) T(c, String(a(i) + b(i)), cx, yC + cs / 2, { a: "center", f: "m", s: 13, w: 600, c: P.gpu });
    }
    for (let blk = 0; blk < 4; blk++) {
      const x = lx + blk * B * cw - 2, w = B * cw - 1;
      const p = (t - this.st[blk]) / dur;
      R(c, x, yT - 6, w, ts + 12, 10, null, p >= 0 && p < 1 ? P.gpu : A(P.gpu, 0.35), p >= 0 && p < 1 ? 2 : 1);
      const lbl = cw * B > 120 ? `block ${blk} → CU ${this.cu[blk]}` : `block ${blk}`;
      T(c, lbl, x + 4, yT + ts + 18, { s: 13, w: 600, c: p >= 0 ? P.gpu : P.muted, halo: P.pale });
    }
  },
});
new Stage("f7", vadd);
HIP.viz[7] = vadd;

// =====================================================================
// 8 - Synchronization timeline
// =====================================================================
const sync = mk({
  rest: 7, withSync: true,
  setMode(v) { this.withSync = v; this.play(); },
  draw(c, W, H, now) {
    let t = now - this.t0;
    const T_END = 6.2;
    if (t > T_END + 2.2) { this.t0 = now; t = 0; }
    const ph = Math.min(t, T_END);
    const lx = W < 600 ? 60 : 90, rx = W - 12, sx = (s) => lx + ((rx - lx) * s) / T_END;
    const laneH = Math.min(64, H * 0.2), yC = H * 0.2, yG = H * 0.55;
    T(c, "CPU", 8, yC + laneH / 2, { f: "d", w: 600, s: 18, c: P.cpu });
    T(c, "GPU", 8, yG + laneH / 2, { f: "d", w: 600, s: 18, c: P.gpu });
    R(c, lx, yC, rx - lx, laneH, 8, P.pale); R(c, lx, yG, rx - lx, laneH, 8, P.pale);
    const ws = this.withSync;
    const cpuSeg = ws
      ? [[0, 0.35, "launch", P.cpu], [0.35, 2.0, "other CPU work", A(P.cpu, 0.55)], [2.0, 4.6, "hipDeviceSynchronize: waiting", "hatch"], [4.6, 5.6, "read C ✓", P.ok]]
      : [[0, 0.35, "launch", P.cpu], [0.35, 2.0, "other CPU work", A(P.cpu, 0.55)], [2.0, 3.0, "read C ✗", P.bad]];
    const gpuSeg = [[0.4, 4.6, "slow_kernel writing C", P.gpu]];
    const seg = (arr, y) => arr.forEach(([a, b, lbl, col]) => {
      if (ph <= a) return;
      const e = Math.min(b, ph), x = sx(a) + 1, w = sx(e) - sx(a) - 2;
      if (col === "hatch") { R(c, x, y + 4, w, laneH - 8, 6, P.bg, P.cpu); hatch(c, x + 2, y + 6, w - 4, laneH - 12, A(P.cpu, 0.45)); }
      else R(c, x, y + 4, w, laneH - 8, 6, col);
      const full = sx(b) - sx(a) - 12;
      c.font = `600 13px ${FONTS.t}`;
      if (ph >= b || c.measureText(lbl).width < w - 12) {
        if (c.measureText(lbl).width <= full) T(c, lbl, x + 8, y + laneH / 2, { w: 600, s: 13, c: col === "hatch" ? P.cpu : "#fff" });
        else T(c, lbl, x, y - 10, { w: 600, s: 13, c: col === "hatch" ? P.cpu : col });
      }
    });
    seg(cpuSeg, yC); seg(gpuSeg, yG);
    // GPU progress shading within the kernel
    if (ph > 0.4) {
      const k = clamp((ph - 0.4) / 4.2, 0, 1);
      T(c, `C ${Math.round(k * 100)}% written`, sx(0.4) + 8, yG + laneH + 16, { s: 13, c: P.gpu, w: 600 });
    }
    // launch arrow from CPU to GPU
    if (ph > 0.3) { line(c, sx(0.35), yC + laneH, sx(0.4), yG, P.ink, 1.5); }
    if (ph > 0.4 && W > 600) T(c, "launch returns in microseconds", sx(0.42) + 4, (yC + laneH + yG) / 2, { s: 13, c: P.muted });
    // the read: arrow to GPU lane
    if (!ws && ph > 2.0) {
      line(c, sx(2.0), yC + laneH, sx(2.0), yG, P.bad, 2);
      if (ph > 2.2) T(c, "CPU reads C at 38%: results are incomplete", Math.min(sx(2.05), W - 330), yG + laneH + 38, { s: 14, w: 600, c: P.bad });
    }
    if (ws && ph > 4.6) {
      line(c, sx(4.6), yG, sx(4.6), yC + laneH, P.ok, 2);
      T(c, "GPU done → sync returns → CPU reads the finished C", Math.max(lx, sx(4.6) - 360), yG + laneH + 38, { s: 14, w: 600, c: P.ok });
    }
    // axis + playhead
    line(c, lx, H - 18, rx, H - 18, P.line, 1);
    T(c, "time →", rx, H - 6, { a: "right", s: 13, c: P.muted });
    const px = sx(ph);
    line(c, px, yC - 22, px, H - 18, A(P.ink, 0.5), 1);
  },
});
new Stage("f8", sync);
HIP.viz[8] = sync;

// =====================================================================
// 10 - Matrix multiplication
// =====================================================================
const mm = mk({
  rest: 5, mode: "one",
  setMode(m) { this.mode = m; this.play(); },
  draw(c, W, H, now) {
    let t = now - this.t0;
    const N = 6, Bs = 3;
    const Am = (r, k) => (r + 2 * k) % 4, Bm = (k, cc) => (2 * k + cc + 1) % 3;
    const Cm = (r, cc, upto = N) => { let s = 0; for (let k = 0; k < upto; k++) s += Am(r, k) * Bm(k, cc); return s; };
    const one = this.mode === "one", stepT = one ? 0.75 : 0.55, kEnd = N * stepT + 0.3;
    if (t > kEnd + 2.6) { this.t0 = now; t = 0; }
    const kf = clamp((t - 0.3) / stepT, 0, N), k = Math.min(N - 1, Math.floor(kf));
    const vert = W < 700;
    const foot = one ? 64 : 30;
    let cs, posA, posB, posC;
    if (!vert) {
      cs = Math.min((W - 120) / 18, (H - foot - 34) / N);
      const tot = cs * 18 + 100, x0 = (W - tot) / 2, y0 = 28;
      posA = [x0, y0]; posB = [x0 + cs * 6 + 50, y0]; posC = [x0 + cs * 12 + 100, y0];
      T(c, "×", x0 + cs * 6 + 25, y0 + cs * 3, { a: "center", f: "d", s: 26, w: 600, c: P.muted });
      T(c, "=", x0 + cs * 12 + 75, y0 + cs * 3, { a: "center", f: "d", s: 26, w: 600, c: P.muted });
    } else {
      cs = Math.min((W - 40) / 12, (H - foot - 60) / 12);
      const x0 = (W - (cs * 12 + 24)) / 2;
      posA = [x0, 24]; posB = [x0 + cs * 6 + 24, 24]; posC = [(W - cs * 6) / 2, 24 + cs * 6 + 30];
    }
    const lab = (s, p) => T(c, s, p[0], p[1] - 12, { f: "d", w: 600, s: 15 });
    lab("A", posA); lab("B", posB); lab("C", posC);
    const tr = 1, tc = 4;
    const grid = (pos, val, style) => {
      for (let r = 0; r < N; r++) for (let q = 0; q < N; q++) {
        const x = pos[0] + q * cs, y = pos[1] + r * cs, st = style(r, q);
        R(c, x + 1, y + 1, cs - 2, cs - 2, 4, st.f || P.bg, st.s || P.line, st.w || 1);
        const v = val(r, q);
        if (v !== "" && cs >= 18) T(c, String(v), x + cs / 2, y + cs / 2, { a: "center", f: "m", s: cs >= 30 ? 14 : 12, w: st.b ? 700 : 500, c: st.tc || P.ink });
      }
    };
    if (one) {
      grid(posA, Am, (r, q) => (r === tr ? (q === k && t > 0.3 ? { f: P.cpu, tc: "#fff", b: 1 } : { f: P["cpu-soft"] }) : {}));
      grid(posB, Bm, (r, q) => (q === tc ? (r === k && t > 0.3 ? { f: P.gpu, tc: "#fff", b: 1 } : { f: P["gpu-soft"] }) : {}));
      grid(posC, (r, q) => (r === tr && q === tc ? (t > 0.3 ? Cm(tr, tc, Math.min(N, Math.floor(kf) + (kf >= N ? 0 : 1))) : "") : ""),
        (r, q) => (r === tr && q === tc ? { f: kf >= N ? P.gpu : A(P.gpu, 0.2), s: P.gpu, w: 2, tc: kf >= N ? "#fff" : P.ink, b: 1 } : Math.floor(r / Bs) === 0 && Math.floor(q / Bs) === 1 ? { f: A(P.gpu, 0.05) } : {}));
      // block outline around the thread's block in C
      R(c, posC[0] + 3 * cs, posC[1], 3 * cs, 3 * cs, 6, null, A(P.gpu, 0.8), 2);
      const fy = vert ? posC[1] + cs * 6 + 18 : posA[1] + cs * 6 + 22;
      const terms = [];
      for (let q = 0; q <= Math.min(k, N - 1) && t > 0.3; q++) terms.push(`${Am(tr, q)}·${Bm(q, tc)}`);
      const sumTxt = `C[1][4] = ${terms.join(" + ")}${t > 0.3 ? " = " + Cm(tr, tc, terms.length) : ""}`;
      T(c, sumTxt, W / 2, fy, { a: "center", f: "m", s: fit(c, sumTxt, W - 16, 15, 600, "m"), w: 600 });
      const idx = "row = 0·3 + 1 = 1   col = 1·3 + 1 = 4   (blockIdx = (1,0), threadIdx = (1,1))";
      T(c, idx, W / 2, fy + 24, { a: "center", f: "m", s: fit(c, idx, W - 16, 13, 500, "m"), c: P.muted });
    } else {
      const shade = (r, q) => ((Math.floor(r / Bs) + Math.floor(q / Bs)) % 2 ? 0.22 : 0.1);
      grid(posA, Am, (r, q) => (q === k && t > 0.3 && kf < N ? { f: P["cpu-soft"], s: P.cpu, b: 1 } : {}));
      grid(posB, Bm, (r, q) => (r === k && t > 0.3 && kf < N ? { f: P["gpu-soft"], s: P.gpu, b: 1 } : {}));
      const upto = t > 0.3 ? Math.min(N, Math.floor(kf) + (kf >= N ? 0 : 1)) : 0;
      grid(posC, (r, q) => (upto ? Cm(r, q, upto) : ""), (r, q) => ({ f: kf >= N ? A(P.gpu, shade(r, q) + 0.25) : A(P.gpu, shade(r, q)), tc: P.ink, b: kf >= N }));
      for (let by = 0; by < 2; by++) for (let bx = 0; bx < 2; bx++) R(c, posC[0] + bx * 3 * cs, posC[1] + by * 3 * cs, 3 * cs, 3 * cs, 6, null, P.gpu, 1.5);
      const fy = vert ? posC[1] + cs * 6 + 18 : posA[1] + cs * 6 + 20;
      const msg = kf >= N ? "All 36 threads finished together: 4 blocks × 9 threads" : `step k = ${k}: every thread reads column ${k} of A and row ${k} of B`;
      T(c, msg, W / 2, fy, { a: "center", s: fit(c, msg, W - 16, 14, 600), w: 600, c: kf >= N ? P.ok : P.ink });
    }
  },
});
new Stage("f10", mm);
HIP.viz[10] = mm;

// =====================================================================
// 3 - Terminal session (HTML)
// =====================================================================
const term = {
  el: document.getElementById("term"),
  script: [
    ["cmd", "hipcc --version"], ["out", "HIP version: 7.13.99004-3309c6114a\nAMD clang version 23.0.0git\nTarget: x86_64-pc-windows-msvc"],
    ["cmd", "build.bat"], ["out", "Using \"…\\.rocm-venv\\…\\_rocm_sdk_core\\bin\\hipcc.exe\"  arch=gfx1151"], ["out", "  building 01_cpu_baseline\n  building 02_arch_peek\n  building 03_check_env\n  …"], ["ok", "All labs built into .\\bin"],
    ["cmd", "bin\\03_check_env.exe"], ["out", "[1] HIP runtime version : 7.13 (71399004)\n[2] GPUs found          : 1\n\n    Device 0: AMD Radeon(TM) 8060S Graphics\n      Architecture        : gfx1151\n      Multiprocessors     : 20  (RDNA WGPs, 2 CUs each)\n      Wavefront (warp)    : 32 threads\n      Max threads / block : 1024\n      Shared mem / block  : 64 KB\n      Global memory       : 36.7 GB\n      Integrated (APU)    : yes - shares system RAM"],
    ["ok", "\n[3] Test kernel returned 42 -> environment OK, ready for Module 4"],
  ],
  timer: 0,
  play() {
    clearTimeout(this.timer);
    const el = this.el; el.textContent = "";
    let i = 0;
    const next = () => {
      if (i >= this.script.length) { const p = document.createElement("span"); p.className = "pr"; p.textContent = "C:\\hip-course> "; el.append(p); const cur = document.createElement("span"); cur.className = "cur"; el.append(cur); return; }
      const [kind, text] = this.script[i++];
      if (kind === "cmd") {
        const p = document.createElement("span"); p.className = "pr"; p.textContent = "C:\\hip-course> "; el.append(p);
        const s = document.createElement("span"); el.append(s);
        let j = 0;
        const type = () => {
          if (RM) j = text.length;
          s.textContent = text.slice(0, ++j);
          if (j < text.length) this.timer = setTimeout(type, 45 + Math.random() * 40);
          else { el.append("\n"); this.timer = setTimeout(next, RM ? 0 : 380); }
        };
        type();
      } else {
        const s = document.createElement("span"); if (kind === "ok") s.className = "ok";
        s.textContent = text + "\n"; el.append(s); el.scrollTop = el.scrollHeight;
        this.timer = setTimeout(next, RM ? 0 : kind === "ok" ? 700 : 520);
      }
    };
    next();
  },
};
HIP.viz[3] = term;

// =====================================================================
// 9 - Error log (HTML)
// =====================================================================
const errs = {
  steps: [
    ["fill<<<1, 2048>>>(d, 1024);", "launch rejected", 1, "hipErrorInvalidConfiguration", ""],
    ["hipGetLastError()", "InvalidConfiguration", 1, "hipSuccess", "1. launch <<<1, 2048>>>  -> hipErrorInvalidConfiguration"],
    ["hipGetLastError()   // again", "hipSuccess", 0, "hipSuccess", "   ...asking again        -> hipSuccess"],
    ["hipMalloc(&huge, 1 TB)", "OutOfMemory", 1, "hipErrorOutOfMemory", "2. hipMalloc(1 TB)        -> hipErrorOutOfMemory"],
    ["(void)hipGetLastError();  // clear", "cleared", 0, "hipSuccess", ""],
    ["hipMemcpy(d, nullptr, 64, …)", "InvalidValue", 1, "hipErrorInvalidValue", "3. hipMemcpy from nullptr -> hipErrorInvalidValue"],
    ["(void)hipGetLastError();  // clear", "cleared", 0, "hipSuccess", ""],
    ["fill<<<4, 256>>>(d, 1024); hipGetLastError()", "hipSuccess", 0, "hipSuccess", "4. launch <<<4, 256>>>    -> hipSuccess"],
    ["hipDeviceSynchronize()", "hipSuccess", 0, "hipSuccess", "   hipDeviceSynchronize()  -> hipSuccess"],
    ["HIP_CHECK(hipMalloc(&huge, 1 TB));", "exit(1)", 1, "hipErrorOutOfMemory", "HIP error 2 (hipErrorOutOfMemory) at errors.hip:43\n  -> out of memory"],
  ],
  timer: 0,
  play() {
    clearTimeout(this.timer);
    const ol = document.getElementById("f9calls"), reg = document.getElementById("f9reg"), out = document.getElementById("f9out");
    ol.innerHTML = "";
    const lis = this.steps.map(([code, st, e]) => {
      const li = document.createElement("li");
      const cd = document.createElement("span"); cd.textContent = code;
      const b = document.createElement("span"); b.className = "st " + (e ? "e" : "s"); b.textContent = st; b.style.visibility = "hidden";
      li.append(cd, b); ol.append(li); return li;
    });
    reg.textContent = "hipSuccess"; reg.className = "val s"; out.textContent = "";
    let i = 0;
    const go = () => {
      if (i > 0) lis[i - 1].classList.remove("now");
      if (i >= lis.length) return;
      const [, , , r, o] = this.steps[i];
      lis[i].classList.add("seen", "now"); lis[i].lastChild.style.visibility = "visible";
      reg.textContent = r; reg.className = "val " + (r === "hipSuccess" ? "s" : "e");
      if (o) out.textContent += (out.textContent ? "\n" : "") + o;
      i++;
      this.timer = setTimeout(go, RM ? 0 : 1050);
    };
    go();
  },
};
HIP.viz[9] = errs;

// HTML figures start when they scroll into view
const htmlIO = new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting && !e.target.dataset.started) {
    e.target.dataset.started = 1;
    (e.target.id === "term" ? term : errs).play();
  }
}, { threshold: 0.3 });
htmlIO.observe(document.getElementById("term"));
htmlIO.observe(document.getElementById("f9"));
}
