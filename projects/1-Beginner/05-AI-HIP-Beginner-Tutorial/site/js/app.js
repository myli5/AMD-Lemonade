// app.js - page wiring: curriculum, code viewer, controls, benchmark, guided tour.
{
const HIP = window.HIP, V = HIP.viz;
const $ = (id) => document.getElementById(id);
const RM = matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

const MODULES = [
  [1, "Introduction to GPU programming", "CPU vs GPU", "01_cpu_vs_gpu/cpu_baseline.cpp"],
  [2, "Introduction to HIP", "Understand HIP architecture", "02_hip_architecture/arch_peek.hip"],
  [3, "HIP development environment", "Verify compiler and GPU", "03_environment/check_env.hip"],
  [4, "Your first HIP program", "Hello GPU", "04_hello_gpu/hello_gpu.hip"],
  [5, "HIP execution model", "Threads, blocks, grids", "05_execution_model/thread_ids.hip"],
  [6, "GPU memory fundamentals", "hipMalloc, hipMemcpy", "06_memory/memory_basics.hip"],
  [7, "First GPU kernel", "Vector addition", "07_vector_add/vector_add.hip"],
  [8, "Synchronization", "hipDeviceSynchronize", "08_synchronization/sync_demo.hip"],
  [9, "Error handling", "hipGetLastError", "09_error_handling/errors.hip"],
  [10, "Matrix multiplication", "Basic GPU matrix computation", "10_matmul/matmul.hip"],
  [11, "GPU performance", "CPU vs GPU benchmark", "11_benchmark/benchmark.hip"],
];
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// ---- curriculum table + module nav ----
$("curBody").innerHTML = MODULES.map(([n, topic, ex, lab]) =>
  `<tr data-n="${n}"><td>${n}</td><td><a href="#m${n}">${esc(topic)}</a></td><td>${esc(ex)}</td><td><code>${esc(lab.split("/")[1])}</code></td></tr>`).join("");
$("curBody").addEventListener("click", (e) => { const tr = e.target.closest("tr"); if (tr) location.hash = "m" + tr.dataset.n; });
$("mnav").innerHTML = MODULES.map(([n, topic]) => `<a href="#m${n}" data-n="${n}" title="${esc(topic)}">${n}<span>${esc(topic.replace(/^Introduction to /, ""))}</span></a>`).join("");

// ---- syntax highlighter for C++/HIP ----
const KW = new Set("int float double void const return if else for while do size_t auto struct static template typename constexpr unsigned using namespace char bool true false sizeof long short".split(" "));
function highlight(src) {
  const re = /(\/\/[^\n]*|\/\*[\s\S]*?\*\/)|("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])')|(^[ \t]*#\s*\w+[^\n]*)|(<<<|>>>)|\b(hip[A-Z]\w*|HIP_\w+|__\w+__|__syncthreads|blockIdx|threadIdx|blockDim|gridDim|dim3|warpSize)\b|\b(\d+(?:\.\d+)?f?|0x[0-9a-fA-F]+)\b|\b([A-Za-z_]\w*)\b/gm;
  let out = "", last = 0, m;
  while ((m = re.exec(src))) {
    out += esc(src.slice(last, m.index));
    const [tok, cm, str, pp, launch, hip, num, word] = m;
    if (cm) out += `<span class="tk-c">${esc(tok)}</span>`;
    else if (str) out += `<span class="tk-s">${esc(tok)}</span>`;
    else if (pp) out += `<span class="tk-p">${esc(tok)}</span>`;
    else if (launch) out += `<span class="tk-l">${esc(tok)}</span>`;
    else if (hip) out += `<span class="tk-h">${esc(tok)}</span>`;
    else if (num) out += `<span class="tk-n">${esc(tok)}</span>`;
    else if (word && KW.has(word)) out += `<span class="tk-k">${esc(tok)}</span>`;
    else out += esc(tok);
    last = re.lastIndex;
  }
  return out + esc(src.slice(last));
}
document.querySelectorAll(".lab[data-lab]").forEach((lab) => {
  const path = lab.dataset.lab, src = (window.LABS || {})[path] || "// lab file not found: " + path;
  const box = document.createElement("div");
  box.className = "codebox";
  box.innerHTML = `<div class="codebar"><span>labs/${esc(path)}</span><button type="button">Copy</button></div><pre><code>${highlight(src)}</code></pre>`;
  box.querySelector("button").addEventListener("click", async (e) => {
    try { await navigator.clipboard.writeText(src); e.target.textContent = "Copied"; } catch { e.target.textContent = "Select and copy"; }
    setTimeout(() => (e.target.textContent = "Copy"), 1600);
  });
  lab.prepend(box);
});

// ---- per-module controls ----
const modOf = (el) => +el.closest(".mod").id.slice(1);
document.querySelectorAll(".viz [data-act]").forEach((b) => b.addEventListener("click", () => {
  const n = modOf(b), act = b.dataset.act, v = V[n];
  const group = (on) => { b.parentElement.querySelectorAll("[data-act]:not([data-act=play])").forEach((x) => x.classList.toggle("on", x === on)); };
  if (n === 11 && act === "play") return bench.run();
  if (act === "play") return v.play();
  if (act === "step") return v.step();
  if (act === "sync" || act === "nosync") { group(b); return v.setMode(act === "sync"); }
  if (act === "one" || act === "all") { group(b); return v.setMode(act); }
}));
const f5n = $("f5n"), f5b = $("f5b");
const f5 = () => { $("f5nv").textContent = f5n.value; V[5].set(+f5n.value, +f5b.value); };
f5n.addEventListener("input", f5); f5b.addEventListener("change", f5);
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => {
  const n = modOf(c); HIP.instructor.setModule(n, MODULES[n - 1][1]); HIP.instructor.ask(c.textContent);
}));

// ---- scroll spy: highlight nav, tell the instructor where we are ----
const navLinks = [...document.querySelectorAll("#mnav a")];
const spy = new IntersectionObserver((es) => {
  for (const e of es) if (e.isIntersecting) {
    const n = +e.target.id.slice(1);
    navLinks.forEach((a) => a.classList.toggle("on", +a.dataset.n === n));
    navLinks[n - 1].scrollIntoView({ block: "nearest", inline: "nearest" });
    HIP.instructor.setModule(n, MODULES[n - 1][1]);
  }
}, { rootMargin: "-45% 0px -50% 0px" });
document.querySelectorAll(".mod").forEach((s) => spy.observe(s));

// =====================================================================
// Module 11: live benchmark - JS on one CPU thread vs WebGPU on the GPU
// =====================================================================
const WGSL_HEAD = `struct P { n: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> p: P;
`;
const WGSL_NAIVE = WGSL_HEAD + `
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let n = p.n; let row = g.y; let col = g.x;
  if (row >= n || col >= n) { return; }
  var s = 0.0;
  for (var k = 0u; k < n; k = k + 1u) { s = s + A[row * n + k] * B[k * n + col]; }
  C[row * n + col] = s;
}`;
const WGSL_TILED = WGSL_HEAD + `
var<workgroup> As: array<array<f32, 16>, 16>;
var<workgroup> Bs: array<array<f32, 16>, 16>;
@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {
  let n = p.n; let row = w.y * 16u + l.y; let col = w.x * 16u + l.x;
  var s = 0.0;
  let tiles = (n + 15u) / 16u;
  for (var t = 0u; t < tiles; t = t + 1u) {
    let ak = t * 16u + l.x; let bk = t * 16u + l.y;
    var a = 0.0; if (row < n && ak < n) { a = A[row * n + ak]; }
    var b = 0.0; if (bk < n && col < n) { b = B[bk * n + col]; }
    As[l.y][l.x] = a; Bs[l.y][l.x] = b;
    workgroupBarrier();
    for (var k = 0u; k < 16u; k = k + 1u) { s = s + As[l.y][k] * Bs[k][l.x]; }
    workgroupBarrier();
  }
  if (row < n && col < n) { C[row * n + col] = s; }
}`;
const CPU_WORKER = `onmessage = (e) => {
  const { N, A, B } = e.data, C = new Float32Array(N * N);
  const t0 = performance.now();
  for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
    let s = 0; for (let k = 0; k < N; k++) s += A[r * N + k] * B[k * N + c];
    C[r * N + c] = s;
  }
  postMessage({ ms: performance.now() - t0, C }, [C.buffer]);
};`;

async function gpuBench(dev, N, A, B) {
  const U = GPUBufferUsage, bytes = N * N * 4;
  const buf = (usage, size) => dev.createBuffer({ size, usage });
  const bA = buf(U.STORAGE | U.COPY_DST, bytes), bB = buf(U.STORAGE | U.COPY_DST, bytes);
  const bC = buf(U.STORAGE | U.COPY_SRC, bytes), bP = buf(U.UNIFORM | U.COPY_DST, 16), bR = buf(U.MAP_READ | U.COPY_DST, bytes);
  dev.queue.writeBuffer(bA, 0, A); dev.queue.writeBuffer(bB, 0, B); dev.queue.writeBuffer(bP, 0, new Uint32Array([N, 0, 0, 0]));
  dev.pushErrorScope("validation");
  const make = (code) => {
    const p = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code }), entryPoint: "main" } });
    return { p, bg: dev.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [bA, bB, bC, bP].map((buffer, i) => ({ binding: i, resource: { buffer } })) }) };
  };
  const kn = make(WGSL_NAIVE), kt = make(WGSL_TILED);
  const err = await dev.popErrorScope();
  if (err) throw new Error(err.message);
  const g = Math.ceil(N / 16), reps = N <= 256 ? 40 : N <= 512 ? 15 : 5;
  const run = async (k, n) => {
    const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(k.p); pass.setBindGroup(0, k.bg);
    for (let r = 0; r < n; r++) pass.dispatchWorkgroups(g, g);
    pass.end(); dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
  };
  const time = async (k) => { await run(k, 1); const t0 = performance.now(); await run(k, reps); return (performance.now() - t0) / reps; };
  const naive = await time(kn), tiled = await time(kt);
  const enc = dev.createCommandEncoder(); enc.copyBufferToBuffer(bC, 0, bR, 0, bytes); dev.queue.submit([enc.finish()]);
  await bR.mapAsync(GPUMapMode.READ);
  const C = new Float32Array(bR.getMappedRange().slice(0));
  bR.unmap();
  [bA, bB, bC, bP, bR].forEach((b) => b.destroy());
  return { naive, tiled, C };
}

const bench = {
  busy: false,
  set(id, ms, gf, max) {
    $("b" + id).style.width = Math.max(0.6, (gf / max) * 100) + "%";
    $("v" + id).textContent = `${ms < 10 ? ms.toFixed(2) : ms.toFixed(0)} ms · ${gf.toFixed(gf < 10 ? 2 : 0)} GFLOP/s`;
  },
  async run() {
    if (this.busy) return;
    this.busy = true;
    const N = +$("bN").value, flops = 2 * N ** 3, note = $("bNote");
    for (const id of ["Cpu", "Naive", "Tiled"]) { $("b" + id).style.width = "0"; $("v" + id).textContent = "waiting"; }
    $("bSpeed").textContent = "…"; $("bSpeedL").textContent = `running ${N} × ${N} matrix multiply`;
    const A = new Float32Array(N * N), B = new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) { A[i] = (i % 13) * 0.1; B[i] = (i % 11) * 0.1; }
    const r = {}; let info = "";
    try {
      if (!navigator.gpu) throw new Error("WebGPU is not available in this browser");
      const ad = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
      if (!ad) throw new Error("no WebGPU adapter was found");
      const dev = await ad.requestDevice();
      const ai = ad.info || {};
      info = [ai.vendor, ai.architecture, ai.description].filter(Boolean).join(" · ");
      note.textContent = "Running on the GPU through WebGPU…";
      $("vNaive").textContent = $("vTiled").textContent = "running";
      Object.assign(r, await gpuBench(dev, N, A, B));
      dev.destroy();
    } catch (e) { r.err = e.message; }
    const gfN = r.naive ? flops / (r.naive * 1e6) : 0, gfT = r.tiled ? flops / (r.tiled * 1e6) : 0;
    if (r.naive) { this.set("Naive", r.naive, gfN, Math.max(gfN, gfT)); this.set("Tiled", r.tiled, gfT, Math.max(gfN, gfT)); }
    else { $("vNaive").textContent = $("vTiled").textContent = "unavailable"; }
    note.textContent = "Running on one CPU thread… (a few seconds for larger sizes)";
    $("vCpu").textContent = "running";
    const cpu = await new Promise((res) => {
      const url = URL.createObjectURL(new Blob([CPU_WORKER], { type: "text/javascript" }));
      const w = new Worker(url);
      w.onmessage = (e) => { res(e.data); w.terminate(); URL.revokeObjectURL(url); };
      w.postMessage({ N, A, B });
    });
    const gfC = flops / (cpu.ms * 1e6), max = Math.max(gfC, gfN, gfT);
    this.set("Cpu", cpu.ms, gfC, max);
    if (r.naive) { this.set("Naive", r.naive, gfN, max); this.set("Tiled", r.tiled, gfT, max); }
    let check = "";
    if (r.C) {
      let e = 0; for (let i = 0; i < N * N; i++) e = Math.max(e, Math.abs(r.C[i] - cpu.C[i]) / (Math.abs(cpu.C[i]) + 1));
      check = e < 1e-3 ? ` GPU result matches the CPU (max relative error ${e.toExponential(1)}).` : ` Warning: GPU and CPU differ (max relative error ${e.toExponential(1)}).`;
    }
    if (r.tiled) {
      const best = Math.min(r.naive, r.tiled);
      $("bSpeed").textContent = Math.round(cpu.ms / best).toLocaleString("en-US") + "×";
      $("bSpeedL").textContent = `faster than one CPU thread at N = ${N}, measured just now in this browser`;
      note.textContent = (info ? `GPU: ${info}.` : "") + check + " Bars show GFLOP/s.";
    } else {
      $("bSpeed").textContent = "CPU only";
      $("bSpeedL").textContent = "";
      note.textContent = `GPU part skipped: ${r.err}. Use a current Edge or Chrome, or run bin\\11_benchmark.exe for native numbers.`;
    }
    this.busy = false;
  },
};
HIP.bench = bench;

// =====================================================================
// Guided demo: scrolls through every module, plays each animation,
// asks the AI instructor a question. Start: button, or ?tour in the URL.
// =====================================================================
const cap = $("tourcap");
let touring = false;
// voice-over: clips made by record/narrate.mjs (Lemonade kokoro TTS); the tour
// waits for each line to finish before showing the next caption
let NARR = {}, narrEnd = 0, voice = null;
async function loadNarration() {
  try {
    NARR = await (await fetch("audio/narration.json")).json();
    for (const id in NARR) { const a = new Audio(`audio/${id}.mp3`); a.preload = "auto"; NARR[id].audio = a; }
  } catch { NARR = {}; }
}
const waitVoice = async () => { const w = narrEnd - performance.now(); if (w > 0) await sleep(w); };
async function say(id, step, text) {
  await waitVoice(); guard();
  $("tourStep").textContent = step; $("tourText").textContent = text; cap.classList.add("on");
  console.log(`NARR|${id}|${Date.now()}`);
  const n = NARR[id];
  if (n) {
    narrEnd = performance.now() + n.dur * 1000 + 450;
    if (n.audio) { voice = n.audio; try { voice.currentTime = 0; voice.play().catch(() => {}); } catch { /* no audio */ } }
  }
}
function scrollToY(y, ms = 1100) {
  y = Math.max(0, Math.min(y, document.documentElement.scrollHeight - innerHeight));
  if (RM) { scrollTo(0, y); return sleep(50); }
  const y0 = scrollY, t0 = performance.now();
  document.documentElement.style.scrollBehavior = "auto";
  return new Promise((res) => {
    const f = (now) => {
      const u = Math.min(1, (now - t0) / ms), e = u < 0.5 ? 4 * u ** 3 : 1 - (-2 * u + 2) ** 3 / 2;
      scrollTo(0, y0 + (y - y0) * e);
      if (u < 1) requestAnimationFrame(f); else { document.documentElement.style.scrollBehavior = ""; res(); }
    };
    requestAnimationFrame(f);
  });
}
const top = (el, off = 64) => el.getBoundingClientRect().top + scrollY - off;
const toSection = (n) => scrollToY(top($("m" + n)) + 8);
const toViz = (n) => { const v = $("m" + n).querySelector(".viz"); const r = v.getBoundingClientRect(); return scrollToY(r.top + scrollY - (innerHeight - r.height) / 2 + 20); };
const toLab = (n) => scrollToY(top($("m" + n).querySelector(".lab"), 90));
const until = async (fn, maxMs) => { const t0 = Date.now(); while (!fn() && Date.now() - t0 < maxMs) await sleep(250); };
const guard = () => { if (!touring) throw new Error("stopped"); };

async function tour() {
  if (touring) { touring = false; return; }
  touring = true; document.body.classList.add("touring"); $("tourBtn").textContent = "Stop the demo";
  HIP.instructor.close();
  await loadNarration(); narrEnd = 0;
  const live = await HIP.instructor.probe();
  if (live) HIP.instructor.warm();
  try {
    await scrollToY(0, 600); guard();
    await say("intro", "HIP from scratch", "A beginner GPU course for Windows 11 on the Ryzen AI Max+ 395 with Radeon 8060S graphics");
    await sleep(5200); guard();
    await say("chip", "One chip", "16 Zen 5 CPU cores and 40 RDNA 3.5 compute units share one pool of memory");
    await scrollToY(top($("hero"), 120), 900); await sleep(4200); guard();
    await say("curriculum", "Curriculum", "11 modules, each with an animation, a C++/HIP lab and an AI instructor");
    await scrollToY(top($("curriculum"), 70)); await sleep(4000); guard();

    await say("m1", "Module 1", "CPU vs GPU: a few strong cores against thousands of simple lanes");
    await toSection(1); await sleep(2600); guard();
    await toViz(1); V[1].play(); await sleep(6000); guard();

    await say("m2", "Module 2", "hipcc compiles one .hip file twice: x86-64 for the CPU, gfx1151 for the GPU");
    await toSection(2); await sleep(2400); guard();
    await toViz(2); V[2].play(); await sleep(6200); guard();

    await say("m3", "Module 3", "Verify the toolchain: hipcc, build.bat and a device check on the Radeon 8060S");
    await toViz(3); V[3].play(); await sleep(7500); guard();

    await say("m4", "Module 4", "Hello GPU: launch 2 blocks of 4 threads, each prints its own ID");
    await toSection(4); await sleep(2200); guard();
    await toViz(4); V[4].play(); await sleep(4800); V[4].play(); await sleep(4200); guard();

    await say("m5", "Module 5", "Threads, blocks and grids: i = blockIdx.x × blockDim.x + threadIdx.x");
    await toViz(5);
    const setF5 = (n, b) => { f5n.value = n; f5b.value = b; f5(); };
    setF5(10, 4); await sleep(3800); guard();
    setF5(37, 8); await sleep(3800); guard();
    setF5(64, 32); await sleep(3400); guard();
    setF5(10, 4);

    await say("m6", "Module 6", "GPU memory: hipMalloc, copy in, compute, copy out, hipFree");
    await toViz(6); V[6].play(); await sleep(12000); guard();

    await say("m7", "Module 7", "Vector addition: one thread per element, C[i] = A[i] + B[i]");
    await toSection(7); await sleep(2200); guard();
    await toViz(7); V[7].play(); await sleep(4800); guard();
    await toLab(7); await sleep(2400); guard();
    if (live) {
      await say("ai", "AI instructor", "Ask Qwen3, running locally on Lemonade Server, about the code");
      HIP.instructor.setModule(7, "First GPU kernel");
      const p = HIP.instructor.ask("Why do we need the if (i < n) check in vector_add?");
      await sleep(500);
      await Promise.race([p, sleep(60000)]);
      await sleep(4500); guard();
      HIP.instructor.close(); await sleep(600);
    }

    await say("m8a", "Module 8", "Launches are asynchronous: read too early and the data is incomplete");
    await toViz(8);
    document.querySelector('#m8 [data-act="nosync"]').click(); await sleep(6400); guard();
    await say("m8b", "Module 8", "hipDeviceSynchronize makes the CPU wait for the finished result");
    document.querySelector('#m8 [data-act="sync"]').click(); await sleep(6800); guard();

    await say("m9", "Module 9", "Catch errors: hipGetLastError reads and clears the last error");
    await toViz(9); V[9].play(); await sleep(11000); guard();

    await say("m10a", "Module 10", "Matrix multiply: each thread computes one dot product");
    await toViz(10);
    document.querySelector('#m10 [data-act="one"]').click(); await sleep(6400); guard();
    await say("m10b", "Module 10", "The whole grid at once: 4 blocks × 9 threads finish together");
    document.querySelector('#m10 [data-act="all"]').click(); await sleep(5000); guard();

    await say("m11", "Module 11", "Benchmark live on this machine: one CPU thread vs the Radeon 8060S");
    await toViz(11); await sleep(800);
    await bench.run(); await sleep(5000); guard();

    await say("outro", "Your turn", "Build the labs with build.bat, open the course with serve.bat, and ask Qwen3 anything");
    await scrollToY(0, 1600); await waitVoice(); await sleep(1200);
  } catch { /* stopped */ }
  if (voice) voice.pause();
  touring = false; document.body.classList.remove("touring"); cap.classList.remove("on"); $("tourBtn").textContent = "Play the guided demo";
  document.documentElement.dataset.tourDone = "1";
}
$("tourBtn").addEventListener("click", tour);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && touring) touring = false; });
HIP.tour = tour;
if (/[?&]tour\b/.test(location.search)) setTimeout(tour, 1200);
}
