// Generates the voice-over for the guided demo with Lemonade Server's local
// text-to-speech (kokoro-v1), one clip per tour step:
//   site/audio/<id>.mp3  - played by the page during the guided demo
//   site/audio/narration.json - durations, so the tour waits for each line
// Usage: node record/narrate.mjs [voice]   (default af_heart)
// Other scripts: NARR_SCRIPT=record/narration-vscode.json NARR_OUT=record/vscode-audio
import { readFileSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = process.env.NARR_OUT || join(here, "..", "site", "audio");
const api = (process.env.LEMONADE_URL || "http://127.0.0.1:13305/api/v1").replace(/\/$/, "");
const voice = process.argv[2] || "af_heart";
const lines = JSON.parse(readFileSync(process.env.NARR_SCRIPT || join(here, "narration.json"), "utf8"));
mkdirSync(outDir, { recursive: true });

const manifest = {};
for (const { id, say } of lines) {
  const res = await fetch(api + "/audio/speech", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model: "kokoro-v1", input: say, voice, response_format: "wav" }),
  });
  if (!res.ok) throw new Error(`${id}: HTTP ${res.status} ${await res.text()}`);
  const wav = join(outDir, id + ".wav"), mp3 = join(outDir, id + ".mp3");
  writeFileSync(wav, Buffer.from(await res.arrayBuffer()));
  // trim leading/trailing silence, normalise loudness, encode
  execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-i", wav, "-af",
    "silenceremove=start_periods=1:start_threshold=-50dB,areverse,silenceremove=start_periods=1:start_threshold=-50dB,areverse,loudnorm=I=-16:TP=-1.5:LRA=11",
    "-ar", "44100", "-ac", "1", "-b:a", "128k", mp3]);
  rmSync(wav);
  const dur = parseFloat(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", mp3]).toString());
  manifest[id] = { dur: Math.round(dur * 100) / 100, text: say };
  console.log(`${id.padEnd(11)} ${dur.toFixed(2)} s`);
}
writeFileSync(join(outDir, "narration.json"), JSON.stringify(manifest, null, 1));
console.log("Wrote", Object.keys(manifest).length, "clips to", outDir);
