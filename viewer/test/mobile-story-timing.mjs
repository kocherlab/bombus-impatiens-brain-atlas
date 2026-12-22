/* How long does the scroll story's "One section" transition take after the step switches?
 *
 * The cut runs in three beats (cells dissolve, DAPI fades in, the section's cells settle in), on
 * exponential approaches. On a phone each step is one screen of scroll, so a flick reaches the last
 * step long before the beats finish: the stage sat dark and the cells came back ~2 s after the
 * card. Phones now run the beats faster (boot.js, narrow.matches); desktop is unchanged.
 *
 * Needs playwright-core (npm i playwright-core in a scratch dir; NODE_PATH or run from there) and
 * a built pages/ with data (node viewer/build-pages.mjs, pages/data from the export).
 *
 *   node viewer/test/mobile-story-timing.mjs
 */
import { createRequire } from "node:module";
import { createServer } from "node:http";
import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, extname, join, normalize } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = process.env.BIMP_PAGES || join(dirname(HERE), "pages");
let pw;
try { pw = createRequire(join(process.env.PW_DIR || process.cwd(), "x.js"))("playwright-core"); }
catch { console.error("playwright-core not found (set PW_DIR to a folder with it installed)"); process.exit(2); }
const CH = [".cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64/chrome-headless-shell",
  ".cache/ms-playwright/chromium-1248/chrome-linux64/chrome", ".cache/ms-playwright/chromium_headless_shell-1228/chrome-headless-shell-linux64/chrome-headless-shell"]
  .map((p) => join(process.env.HOME || "", p)).find(existsSync);
if (!CH || !existsSync(join(ROOT, "data", "manifest.json"))) { console.error("Chromium or pages/data missing"); process.exit(2); }

const TYPES = { ".html": "text/html", ".json": "application/json", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".webp": "image/webp", ".png": "image/png" };
const server = createServer((req, res) => {   // exposes the story state to the probe (BIMP.__story), nothing else
  let p = normalize(decodeURIComponent(req.url.split("?")[0])).replace(/^(\.\.[/\\])+/, ""); if (p === "/") p = "/index.html";
  const f = join(ROOT, p);
  if (!f.startsWith(ROOT) || !existsSync(f) || statSync(f).isDirectory()) { res.writeHead(404); return res.end(); }
  let buf = readFileSync(f);
  if (/atlas\.[0-9a-f]+\.js$/.test(f)) buf = Buffer.from(buf.toString().replace("async function startHero() {", "BIMP.__story = story;\n  async function startHero() {"));
  res.writeHead(200, { "content-type": TYPES[extname(f)] || "application/octet-stream" }); res.end(buf);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const url = `http://127.0.0.1:${server.address().port}/`;

async function run(label, ctxOpts) {
  const browser = await pw.chromium.launch({ executablePath: CH, args: ["--no-sandbox", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"] });
  const page = await (await browser.newContext(ctxOpts)).newPage();
  await page.goto(url);
  await page.waitForFunction(() => window.BIMP && BIMP.__story && BIMP.data, null, { timeout: 90000 });
  await page.waitForTimeout(4000);
  const r = await page.evaluate(async () => {
    const S = BIMP.__story, intro = document.getElementById("intro"), s = BIMP.state.s;
    const step4 = document.querySelector('#intro .story .step[data-step="4"]');
    // park on the third step, settled, then bring the fourth card up to the reading line
    const at = (f) => { intro.scrollTop += (matchMedia("(max-width:1000px)").matches ? step4.querySelector(".card") : step4).getBoundingClientRect().top - innerHeight * f; };
    at(1.3); await new Promise((r) => setTimeout(r, 5000));
    const NONE = 1 << 30; let t0 = null, tCells = null, tThin = null;
    const start = performance.now();
    at(0.5);
    await new Promise((res) => (function f() {
      const t = performance.now() - start;
      if (S.want === 4 && t0 === null) t0 = t;
      if (t0 !== null && tThin === null && S.cur.thin >= 0.8) tThin = t - t0;
      if (t0 !== null && tCells === null && s.regionMask !== NONE && S.cur.thin >= 0.8) tCells = t - t0;
      if (tCells !== null || t > 9000) return res();
      requestAnimationFrame(f);
    })());
    return { narrow: matchMedia("(max-width:1000px)").matches, tThin, tCells };
  });
  await browser.close();
  console.log(label, JSON.stringify(r));
  return r;
}
let fail = 0;
const phone = await run("phone  ", { ...pw.devices["iPhone 13"] });
const desk = await run("desktop", { viewport: { width: 1280, height: 860 } });
server.close();
// phone: the cells are back within 0.7 s of the card switching (was ~1.0 s); desktop keeps its slower beats
if (!(phone.tCells != null && phone.tCells < 700)) { console.log("FAIL phone cells back after", phone.tCells); fail = 1; }
if (!(desk.tCells != null && desk.tCells > 800)) { console.log("FAIL desktop timing changed", desk.tCells); fail = 1; }
console.log(fail ? "FAIL" : "PASS");
process.exit(fail);
