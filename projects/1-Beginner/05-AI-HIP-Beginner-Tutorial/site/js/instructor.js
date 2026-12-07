// instructor.js - the AI instructor: Qwen3 served locally by Lemonade Server
// through its OpenAI-compatible API (default http://127.0.0.1:13305/api/v1).
{
const HIP = (window.HIP = window.HIP || {});
const $ = (id) => document.getElementById(id);
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};
const coach = $("coach"), log = $("log"), q = $("q"), form = $("askForm");
const urlIn = $("cfgUrl"), modelSel = $("cfgModel"), ctxEl = $("ctx");
const PREF = "Qwen3-4B-Instruct-2507-GGUF";
let url = store.get("hip.url") || urlIn.value;
let model = store.get("hip.model") || PREF;
let online = false, busy = false, mod = { n: 0, title: "Course overview" };
const history = [];
urlIn.value = url;

const setStatus = (kind, text) => {
  $("coachStatus").textContent = text;
  for (const d of [$("dot1"), $("dot2")]) d.className = "dot " + kind;
};

async function probe() {
  try {
    const r = await fetch(url.replace(/\/$/, "") + "/models", { signal: AbortSignal.timeout(4000) });
    if (!r.ok) throw new Error(r.status);
    const j = await r.json();
    const ids = (j.data || [])
      .filter((m) => m.downloaded !== false && (!m.labels || m.labels.includes("chat")))
      .map((m) => m.id)
      .sort((a, b) => (b === PREF) - (a === PREF) || (/qwen3/i.test(b) - /qwen3/i.test(a)));
    if (ids.length) {
      if (!ids.includes(model)) model = ids[0];
      modelSel.innerHTML = "";
      for (const id of ids) { const o = document.createElement("option"); o.textContent = id; o.value = id; modelSel.append(o); }
      modelSel.value = model;
    }
    online = true;
    setStatus("live", "Connected · " + model);
  } catch {
    online = false;
    setStatus("off", "Offline: Lemonade Server not reachable");
  }
  return online;
}

// ---- tiny, safe markdown: escape first, then a few constructs ----
const esc = (s) => s.replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]);
function md(src) {
  const parts = src.split("```");
  return parts.map((part, i) => {
    if (i % 2) return "<pre><code>" + esc(part.replace(/^[a-z+]*\n/i, "")) + "</code></pre>";
    const blocks = part.trim().split(/\n{2,}/);
    return blocks.map((b) => {
      const lines = b.split("\n");
      const inl = (s) => esc(s).replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>");
      if (lines.every((l) => /^\s*[-*] /.test(l))) return "<ul>" + lines.map((l) => "<li>" + inl(l.replace(/^\s*[-*] /, "")) + "</li>").join("") + "</ul>";
      if (lines.every((l) => /^\s*\d+[.)] /.test(l))) return "<ol>" + lines.map((l) => "<li>" + inl(l.replace(/^\s*\d+[.)] /, "")) + "</li>").join("") + "</ol>";
      return b.trim() ? "<p>" + lines.map((l) => inl(l.replace(/^#+\s*/, ""))).join("<br>") + "</p>" : "";
    }).join("");
  }).join("");
}

function bubble(kind, html, who) {
  const d = document.createElement("div");
  d.className = "msg " + kind;
  if (who) { const w = document.createElement("span"); w.className = "who"; w.textContent = who; d.append(w); }
  const body = document.createElement("div");
  if (html != null) body.innerHTML = html;
  d.append(body);
  log.append(d);
  log.scrollTop = log.scrollHeight;
  return body;
}

const system = () =>
  "You are a friendly, precise instructor for a beginner course on AMD HIP GPU programming in C++. " +
  "The student uses Windows 11 with the AMD HIP SDK on a Ryzen AI Max+ 395 APU with integrated Radeon 8060S graphics " +
  "(RDNA 3.5, gfx1151, 40 compute units, wavefront size 32, max 1024 threads per block, CPU and GPU share LPDDR5X memory). " +
  `They are currently on module ${mod.n}: ${mod.title}. ` +
  "Answer in under 160 words unless asked for more. Use plain language, one short analogy when it helps, " +
  "and short HIP C++ snippets in ``` code blocks when useful. Use real HIP API names (hipMalloc, hipMemcpy, hipDeviceSynchronize, hipGetLastError). " +
  "If you are unsure about a hardware detail, say so.";

async function ask(question) {
  open();
  question = String(question || "").trim();
  if (!question || busy) return;
  busy = true;
  bubble("u", null).textContent = question;
  if (!online) await probe();
  if (!online) {
    bubble("sys", md(
      "Qwen3 isn't reachable from this page. To talk to the instructor:\n\n" +
      "1. Start **Lemonade Server** (Start menu, or the tray app)\n" +
      "2. Run `lemonade pull " + PREF + "` once\n" +
      "3. Open the course with `serve.bat`, which serves it at http://localhost:8080\n\n" +
      "Lemonade only accepts requests from pages on localhost, so a copy opened from a file or a website can't reach it."));
    busy = false;
    return;
  }
  const out = bubble("a", "", "Qwen3 · " + model.replace(/-GGUF$/, ""));
  out.classList.add("typing");
  const messages = [{ role: "system", content: system() }, ...history.slice(-6), { role: "user", content: question }];
  let text = "";
  try {
    const res = await fetch(url.replace(/\/$/, "") + "/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, messages, stream: true, temperature: 0.4, max_tokens: 700 }),
    });
    if (!res.ok || !res.body) throw new Error("HTTP " + res.status);
    const reader = res.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n")) >= 0) {
        const ln = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
        if (!ln.startsWith("data:")) continue;
        const data = ln.slice(5).trim();
        if (data === "[DONE]") continue;
        try {
          const d = JSON.parse(data).choices?.[0]?.delta?.content;
          if (d) {
            text += d;
            const shown = text.replace(/<think>[\s\S]*?<\/think>/g, "").replace(/<think>[\s\S]*$/, "");
            out.innerHTML = shown.trim() ? md(shown) : "<p><i>thinking…</i></p>";
            log.scrollTop = log.scrollHeight;
          }
        } catch { /* partial line */ }
      }
    }
    text = text.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
    history.push({ role: "user", content: question }, { role: "assistant", content: text });
  } catch (e) {
    out.innerHTML = md("The request failed (" + e.message + "). Is the model downloaded and Lemonade Server running?");
    online = false; probe();
  }
  out.classList.remove("typing");
  busy = false;
}

function open() { coach.classList.add("open"); }
function close() { coach.classList.remove("open"); }

$("coachBtn").addEventListener("click", () => { open(); q.focus(); });
$("coachClose").addEventListener("click", close);
document.querySelectorAll("[data-open-coach]").forEach((a) => a.addEventListener("click", (e) => { e.preventDefault(); open(); }));
form.addEventListener("submit", (e) => { e.preventDefault(); const v = q.value; q.value = ""; ask(v); });
q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); } });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
urlIn.addEventListener("change", () => { url = urlIn.value.trim(); store.set("hip.url", url); probe(); });
modelSel.addEventListener("change", () => { model = modelSel.value; store.set("hip.model", model); setStatus(online ? "live" : "off", (online ? "Connected · " : "Offline · ") + model); });

bubble("sys", md("Hi! I'm your HIP instructor, running **Qwen3 on this machine** through Lemonade Server. Ask anything, or tap a question under any lab."));

HIP.instructor = {
  ask, open, close, probe,
  setModule(n, title) { mod = { n, title }; ctxEl.textContent = n ? `Context: module ${n} · ${title}` : ""; },
  // load the model ahead of time so the first answer streams quickly
  warm() { if (online) fetch(url.replace(/\/$/, "") + "/chat/completions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model, messages: [{ role: "user", content: "hi" }], max_tokens: 1 }) }).catch(() => {}); },
  get busy() { return busy; },
};
probe();
}
