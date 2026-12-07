// Records the guided demo of the course to an MP4.
//   1. serve the site:  serve.bat   (or python -m http.server 8080 --bind 127.0.0.1 -d site)
//   2. start Lemonade Server so the AI instructor answers live
//   3. node record/record.mjs [out.mp4]
// Frames come from the DevTools screencast (sharp JPEGs with timestamps), then
// ffmpeg turns them into a constant 30 fps H.264 video.
import { chromium } from "playwright";
import { mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve, dirname } from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outFile = resolve(process.argv[2] || join(here, "..", "demo", "hip-course-demo.mp4"));
const frames = join(here, ".frames");
const URL_ = process.env.COURSE_URL || "http://localhost:8080/?tour";
rmSync(frames, { recursive: true, force: true });
mkdirSync(frames, { recursive: true });
mkdirSync(dirname(outFile), { recursive: true });

const browser = await chromium.launch({ channel: "msedge", headless: true, args: ["--enable-unsafe-webgpu", "--hide-scrollbars"] });
const ctx = await browser.newContext({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 1.2, colorScheme: "light" });
const page = await ctx.newPage();
page.on("pageerror", (e) => console.error("page error:", e.message));
const cues = []; // voice-over cues logged by the tour: NARR|id|epochMs
page.on("console", (m) => { const t = m.text(); if (t.startsWith("NARR|")) { const [, id, ms] = t.split("|"); cues.push({ id, t: +ms / 1000 }); } });
const cdp = await ctx.newCDPSession(page);

const list = [];
cdp.on("Page.screencastFrame", async ({ data, metadata, sessionId }) => {
  const f = join(frames, `f${String(list.length).padStart(6, "0")}.jpg`);
  writeFileSync(f, Buffer.from(data, "base64"));
  list.push({ f, t: metadata.timestamp });
  try { await cdp.send("Page.screencastFrameAck", { sessionId }); } catch { /* closing */ }
});

await page.goto(URL_.replace("?tour", ""), { waitUntil: "networkidle" });
await page.waitForTimeout(800);
await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 });
await page.goto(URL_, { waitUntil: "networkidle" });
console.log("Recording the guided demo...");
await page.waitForFunction(() => document.documentElement.dataset.tourDone === "1", null, { timeout: 8 * 60 * 1000, polling: 500 });
await page.waitForTimeout(600);
await cdp.send("Page.stopScreencast");
await browser.close();

// concat list with real frame durations -> constant 30 fps
const lines = ["ffconcat version 1.0"];
list.forEach((fr, i) => {
  const d = i + 1 < list.length ? Math.max(0.001, list[i + 1].t - fr.t) : 1.5;
  lines.push(`file '${fr.f.replace(/\\/g, "/")}'`, `duration ${d.toFixed(4)}`);
});
lines.push(`file '${list[list.length - 1].f.replace(/\\/g, "/")}'`);
writeFileSync(join(frames, "list.txt"), lines.join("\n"));
const secs = list[list.length - 1].t - list[0].t;
console.log(`Captured ${list.length} frames over ${secs.toFixed(1)} s; encoding...`);
const silent = join(frames, "video.mp4");
execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", join(frames, "list.txt"),
  "-vf", "scale=1920:1080:flags=lanczos,fps=30", "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", silent], { stdio: "inherit" });

// mix the narration clips in at the moment each caption appeared
const audioDir = join(here, "..", "site", "audio");
const t0 = list[0].t, args = ["-y", "-loglevel", "error", "-i", silent], parts = [];
cues.forEach((c, i) => {
  const ms = Math.max(0, Math.round((c.t - t0) * 1000));
  args.push("-i", join(audioDir, c.id + ".mp3"));
  parts.push(`[${i + 1}:a]adelay=${ms}|${ms}[a${i}]`);
  console.log(`  voice ${c.id.padEnd(11)} at ${(ms / 1000).toFixed(1)} s`);
});
if (cues.length) {
  const fc = parts.join(";") + ";" + cues.map((_, i) => `[a${i}]`).join("") +
    `amix=inputs=${cues.length}:normalize=0:dropout_transition=0,aresample=48000,apad[aout]`;
  execFileSync("ffmpeg", [...args, "-filter_complex", fc, "-map", "0:v", "-map", "[aout]", "-c:v", "copy",
    "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-shortest", "-movflags", "+faststart", outFile], { stdio: "inherit" });
} else {
  console.warn("No narration cues were logged; saving the video without a voice track.");
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", silent, "-c", "copy", "-movflags", "+faststart", outFile], { stdio: "inherit" });
}
rmSync(frames, { recursive: true, force: true });
console.log("Saved", outFile);
