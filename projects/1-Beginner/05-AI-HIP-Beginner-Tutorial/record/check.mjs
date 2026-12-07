// Smoke test: load the course, report console errors, take screenshots.
import { chromium } from "playwright";
const out = process.argv[2] || ".";
const browser = await chromium.launch({ channel: "msedge", headless: true, args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan"] });
for (const [w, h] of [[1440, 900], [720, 1000], [390, 844]]) {
  const page = await browser.newPage({ viewport: { width: w, height: h } });
  const errs = [];
  page.on("pageerror", (e) => errs.push("pageerror: " + e.message));
  page.on("console", (m) => m.type() === "error" && errs.push("console: " + m.text()));
  await page.goto("http://localhost:8080/", { waitUntil: "networkidle" });
  await page.waitForTimeout(1500);
  const sw = await page.evaluate(() => document.documentElement.scrollWidth);
  await page.screenshot({ path: `${out}/shot-${w}-top.png` });
  for (const id of ["m1", "m2", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "m11"]) {
    await page.evaluate((id) => document.getElementById(id).querySelector(".viz").scrollIntoView({ block: "center" }), id);
    await page.waitForTimeout(id === "m9" || id === "m6" ? 4000 : 2200);
    if (w !== 720) await page.locator(`#${id} .viz`).screenshot({ path: `${out}/shot-${w}-${id}.png` });
  }
  const gpu = await page.evaluate(async () => { try { const a = await navigator.gpu?.requestAdapter(); return a ? JSON.stringify(a.info || {}) : "no adapter"; } catch (e) { return "err " + e.message; } });
  console.log(`${w}px: scrollWidth=${sw} webgpu=${gpu} errors=${errs.length}`);
  errs.forEach((e) => console.log("  ", e));
  await page.close();
}
await browser.close();
