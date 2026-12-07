// Records a narrated demo of building and running the labs in Visual Studio Code.
//   node record/record-vscode.mjs [out.mp4]
// Needs: VS Code, the labs toolchain (build.bat works), voice clips from
//   NARR_SCRIPT=record/narration-vscode.json NARR_OUT=record/vscode-audio node record/narrate.mjs
// VS Code runs with a throwaway profile (record/.vscode-profile), so your own
// settings and extensions are untouched. Frames come from the DevTools screencast.
import { _electron as electron } from "playwright";
import { mkdirSync, rmSync, writeFileSync, readFileSync, existsSync } from "node:fs";
import { join, resolve, dirname } from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const outFile = resolve(process.argv[2] || join(root, "demo", "hip-vscode-demo.mp4"));
const audioDir = join(here, "vscode-audio");
const NARR = JSON.parse(readFileSync(join(audioDir, "narration.json"), "utf8"));
const code = process.env.VSCODE_EXE || join(process.env.LOCALAPPDATA, "Programs", "Microsoft VS Code", "Code.exe");
const profile = join(here, ".vscode-profile"), frames = join(here, ".frames-vscode");
for (const d of [profile, frames]) rmSync(d, { recursive: true, force: true });
mkdirSync(join(profile, "user", "User"), { recursive: true });
mkdirSync(frames, { recursive: true });
mkdirSync(dirname(outFile), { recursive: true });

writeFileSync(join(profile, "user", "User", "settings.json"), JSON.stringify({
  "workbench.colorTheme": "Default Dark Modern",
  "workbench.startupEditor": "none",
  "workbench.secondarySideBar.defaultVisibility": "hidden",
  "workbench.tips.enabled": false,
  "workbench.layoutControl.enabled": false,
  "chat.disableAIFeatures": true,
  "editor.fontSize": 16, "editor.lineHeight": 24, "editor.minimap.enabled": false,
  "editor.cursorBlinking": "smooth", "editor.renderWhitespace": "none",
  "terminal.integrated.fontSize": 15,
  "terminal.integrated.gpuAcceleration": "off",
  "terminal.integrated.enablePersistentSessions": false,
  "security.workspace.trust.enabled": false,
  "extensions.ignoreRecommendations": true,
  "update.mode": "none", "telemetry.telemetryLevel": "off", "git.enabled": false,
}, null, 1));

const app = await electron.launch({
  executablePath: code,
  args: [root, `--user-data-dir=${join(profile, "user")}`, `--extensions-dir=${join(profile, "ext")}`,
    "--disable-workspace-trust", "--skip-welcome", "--skip-release-notes", "--disable-telemetry", "--disable-updates", "--new-window"],
  timeout: 90000,
});
const win = await app.firstWindow();
win.on("close", () => console.warn("VS Code window closed"));
win.on("crash", () => console.warn("VS Code renderer crashed"));
await win.waitForSelector(".monaco-workbench", { timeout: 90000 });
await app.evaluate(({ BrowserWindow }) => { const w = BrowserWindow.getAllWindows()[0]; w.unmaximize(); w.setContentSize(1408, 792); w.center(); });
await win.waitForTimeout(2500);

// ---- helpers ----
const sleep = (ms) => win.waitForTimeout(ms);
const key = (k) => win.keyboard.press(k);
const type = (s, delay = 55) => win.keyboard.type(s, { delay });
const termText = () => win.evaluate(() => [...document.querySelectorAll(".terminal .xterm-rows")].map((e) => e.innerText).join("\n"));
async function waitTerm(re, ms = 180000) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if (re.test(await termText())) return true; await sleep(400); }
  console.warn("timed out waiting for", re); return false;
}
async function openFile(name, line, top = 1) {
  await key("Control+P"); await sleep(500); await type(name, 70); await sleep(900); await key("Enter"); await sleep(900);
  // scroll so `top` is the first visible line, then put the cursor on `line`
  await key("Control+Home");
  for (let i = 1; i < top; i++) { await key("Control+ArrowDown"); await sleep(35); }
  if (line) { await key("Control+G"); await sleep(300); await type(String(line), 90); await sleep(400); await key("Enter"); await sleep(500); }
}
async function command(name) { await key("Control+Shift+P"); await sleep(500); await type(name, 45); await sleep(900); await key("Enter"); await sleep(600); }

// caption card in the top-right of the editor area
await win.evaluate(() => {
  const d = document.createElement("div");
  d.id = "demo-cap";
  Object.assign(d.style, { position: "fixed", left: "60px", bottom: "38px", zIndex: "100000", width: "262px", background: "#1240e0", color: "#fff",
    font: "600 15px/1.35 'Segoe UI', Inter, sans-serif", padding: "12px 16px", borderRadius: "12px", boxShadow: "0 10px 34px rgba(0,0,0,.45)",
    opacity: "0", transition: "opacity .4s, transform .4s", transform: "translateY(8px)", pointerEvents: "none" });
  const b = document.createElement("div"); b.id = "demo-cap-step"; Object.assign(b.style, { font: "700 14px 'Segoe UI', sans-serif", opacity: ".8", marginBottom: "4px" });
  const t = document.createElement("div"); t.id = "demo-cap-text";
  d.append(b, t); document.body.append(d);
});
const cues = [];
let narrEnd = 0;
async function say(id, step, text) {
  const w = narrEnd - Date.now(); if (w > 0) await sleep(w);
  await win.evaluate(([s, t]) => {
    document.getElementById("demo-cap-step").textContent = s; document.getElementById("demo-cap-text").textContent = t;
    const d = document.getElementById("demo-cap"); d.style.opacity = "1"; d.style.transform = "none";
  }, [step, text]);
  cues.push({ id, t: Date.now() / 1000 });
  narrEnd = Date.now() + NARR[id].dur * 1000 + 450;
}
const voiceDone = async (extra = 0) => { const w = narrEnd - Date.now() + extra; if (w > 0) await sleep(w); };

// ---- screencast ----
const cdp = await win.context().newCDPSession(win);
const list = [];
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  const f = join(frames, `f${String(list.length).padStart(6, "0")}.jpg`);
  writeFileSync(f, Buffer.from(data, "base64"));
  list.push({ f, t: metadata.timestamp });
  try { await cdp.send("Page.screencastFrameAck", { sessionId }); } catch { /* closing */ }
});
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 });
console.log("Recording VS Code demo...");
await sleep(1200);

// ---- the demo ----
await say("v_intro", "Visual Studio Code", "Open the course folder: 11 labs, one folder per module");
const labs = win.locator(".explorer-folders-view .monaco-list-row", { hasText: /^labs$/ });
if (await labs.count()) { await labs.first().click(); await sleep(1500); }
const l7 = win.locator(".explorer-folders-view .monaco-list-row", { hasText: /^07_vector_add$/ });
if (await l7.count()) { await l7.first().click(); await sleep(800); }
await voiceDone(-2500);

await say("v_code", "Module 7 · vector_add.hip", "One thread per element: compute the index, guard it, add one pair");
await openFile("vector_add.hip", 8, 7);
await key("Shift+ArrowDown"); await sleep(250); await key("Shift+ArrowDown"); await sleep(250); await key("Shift+ArrowDown"); await sleep(250); await key("Shift+End");
await voiceDone(-1500);

await say("v_build", "Ctrl+Shift+B", "Build all labs with hipcc for gfx1151 (Radeon 8060S)");
await key("Escape"); await key("Control+Shift+B");
await waitTerm(/All labs built|failed to build/);
await voiceDone(-800);

await say("v_run", "Tasks: Run Test Task", "Build & run the lab that is open: vector_add on the GPU");
await command("Tasks: Run Test Task");
await waitTerm(/PASSED|FAILED/);
await voiceDone(-600);

await say("v_hello", "Module 4 · hello_gpu.hip", "Two blocks × four threads, each printing its own ID");
await openFile("hello_gpu.hip", 7, 6);
await command("Tasks: Run Test Task");
await waitTerm(/block 0, thread 3[\s\S]*block 1, thread 3|block 1, thread 3[\s\S]*block 0, thread 3/);
await sleep(1800);
await command("Tasks: Run Test Task");
await waitTerm(/block 0, thread 3[\s\S]*block 1, thread 3|block 1, thread 3[\s\S]*block 0, thread 3/);
await voiceDone(-500);

await say("v_bench", "Module 11 · benchmark.hip", "1024 × 1024 matrix multiply: CPU vs GPU naive vs GPU tiled");
await openFile("benchmark.hip", 24, 22);
await command("Tasks: Run Test Task");
await sleep(1500);
await command("View: Toggle Maximized Panel");
await waitTerm(/Result check/);
await voiceDone(-200);

await say("v_result", "Measured on this machine", "Tiled GPU kernel vs one CPU thread, result verified");
await voiceDone(500);
await command("View: Toggle Maximized Panel");

await say("v_tasks", ".vscode/tasks.json", "Build, run and debug tasks ship with the course");
await openFile("tasks.json", 1);
await voiceDone(1500);

await cdp.send("Page.stopScreencast");
await app.close();

// ---- encode: frames -> 30 fps H.264, voice clips mixed at their cue times ----
const lines = ["ffconcat version 1.0"];
list.forEach((fr, i) => {
  const d = i + 1 < list.length ? Math.max(0.001, list[i + 1].t - fr.t) : 1.5;
  lines.push(`file '${fr.f.replace(/\\/g, "/")}'`, `duration ${d.toFixed(4)}`);
});
lines.push(`file '${list[list.length - 1].f.replace(/\\/g, "/")}'`);
writeFileSync(join(frames, "list.txt"), lines.join("\n"));
console.log(`Captured ${list.length} frames over ${(list[list.length - 1].t - list[0].t).toFixed(1)} s; encoding...`);
const silent = join(frames, "video.mp4");
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frames, "list.txt"),
  "-vf", "scale=1920:1080:force_original_aspect_ratio=decrease:flags=lanczos,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,fps=30",
  "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", silent], { stdio: "inherit" });
const t0 = list[0].t, args = ["-y", "-loglevel", "error", "-i", silent], parts = [];
cues.forEach((c, i) => {
  const ms = Math.max(0, Math.round((c.t - t0) * 1000));
  args.push("-i", join(audioDir, c.id + ".mp3"));
  parts.push(`[${i + 1}:a]adelay=${ms}|${ms}[a${i}]`);
  console.log(`  voice ${c.id.padEnd(9)} at ${(ms / 1000).toFixed(1)} s`);
});
const fc = parts.join(";") + ";" + cues.map((_, i) => `[a${i}]`).join("") +
  `amix=inputs=${cues.length}:normalize=0:dropout_transition=0,aresample=48000,apad[aout]`;
execFileSync("ffmpeg", [...args, "-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
  "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-shortest", "-movflags", "+faststart", outFile], { stdio: "inherit" });
for (const d of [frames, profile]) if (existsSync(d)) rmSync(d, { recursive: true, force: true });
console.log("Saved", outFile);
