// Several histology stains on at once must ALL stay visible: none may overwrite another, with
// or without tiles for it, at the fitted view and zoomed into the finer tile levels.
//
//   node viewer/test/stain-blend.mjs [pages dir, default viewer/pages] [out dir for the frames]
//
// The pages directory needs its data/ (atlas and histology manifest). The test serves it itself
// and swaps the stain images for synthetic ones, so the expected colour of every pixel is known:
//   DAPI      every tile fully saturated (the worst case: the channel that used to cover the rest)
//   boundary  saturated on the LEFT half of the section, black on the right
//   rna18s    saturated on the TOP half, black below
// so the four quadrants hold DAPI+boundary+18S, DAPI+18S, DAPI+boundary and DAPI alone. Two
// manifests are run: "tiled" (every stain has tiles) and "fallback" (only DAPI has tiles, the
// other stains are read from the section's whole image inside the tile pass). In each, the
// frame must hold all four quadrant colours, each over a real area; with DAPI taken out the
// colour must change (DAPI is not covered either); and a stain's own gain must scale it.
// Colours are compared with the values the shader's rule gives (sum in linear light, scaled back
// as a whole when above 1). Exits non-zero on any failure or page error.
//
// Starts its own headless Chrome: CHROME=/path/to/chrome, CHROME_ARGS="--use-angle=swiftshader ..."
// (node < 22 needs --experimental-websocket).
import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { mkdtempSync, rmSync, mkdirSync, writeFileSync } from "node:fs";
import { readFile, stat } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(process.argv[2] || join(HERE, "..", "pages"));
const OUT = process.argv[3] ? resolve(process.argv[3]) : null;
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const CHROME_ARGS = (process.env.CHROME_ARGS || "--use-angle=metal").split(/\s+/).filter(Boolean);
const SECTION = +(process.env.SECTION || 6);          // a queen section
const W = 1280, H = 800;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- synthetic images: 8-bit grey PNG ----------------------------------------------------------
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
const crc = (b) => { let c = 0xffffffff; for (const x of b) c = CRC[(c ^ x) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
const chunk = (type, data) => { const len = Buffer.alloc(4); len.writeUInt32BE(data.length); const td = Buffer.concat([Buffer.from(type), data]); const c = Buffer.alloc(4); c.writeUInt32BE(crc(td)); return Buffer.concat([len, td, c]); };
function png(w, h, f) {          // f(x, y) -> 0..255
  const raw = Buffer.alloc((w + 1) * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) raw[y * (w + 1) + 1 + x] = f(x, y);
  const ihdr = Buffer.alloc(13); ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
const FLAT = { 0: png(8, 8, () => 0), 255: png(8, 8, () => 255) };
const OVERVIEW = { boundary: png(64, 64, (x) => (x < 32 ? 255 : 0)), rna18s: png(64, 64, (x, y) => (y < 32 ? 255 : 0)), smavim: png(64, 64, () => 0) };

// ---- the site, with the stain images swapped ---------------------------------------------------
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".webp": "image/webp", ".png": "image/png", ".bin": "application/octet-stream", ".woff2": "font/woff2" };
let mode = "tiled", levels = {};                      // levels["queen/06"] = [{l, nx, ny}, ...]
const asked = {};
const server = createServer(async (req, res) => {
  const path = decodeURIComponent(new URL(req.url, "http://x").pathname);
  const send = (body, type) => { res.writeHead(200, { "content-type": type, "cache-control": "no-store", "access-control-allow-origin": "*" }); res.end(body); };
  let m;
  if ((m = path.match(/^\/__tiles\/(\w+)\/(\d+)\/(\w+)\/(\d)\/(\d+)_(\d+)\.webp$/))) {
    const [, caste, ii, key, l, tx, ty] = m, lv = (levels[caste + "/" + ii] || []).find((x) => x.l === +l);
    asked[key + " L" + l] = (asked[key + " L" + l] || 0) + 1;
    if (!lv) { res.writeHead(404).end(); return; }
    const on = key === "dapi" || (key === "boundary" && +tx < lv.nx / 2) || (key === "rna18s" && +ty < lv.ny / 2);
    return send(FLAT[on ? 255 : 0], "image/png");
  }
  if ((m = path.match(/^\/data\/histo_stains\/\w+\/\d+-(\w+?)(-s)?\.webp$/)) && OVERVIEW[m[1]]) return send(OVERVIEW[m[1]], "image/png");
  let file = normalize(join(ROOT, path));
  if (!file.startsWith(ROOT)) { res.writeHead(403).end(); return; }
  try {
    if ((await stat(file)).isDirectory()) file = join(file, "index.html");
    let body = await readFile(file);
    if (path === "/data/histo/manifest.json") {
      const man = JSON.parse(body);
      for (const [caste, c] of Object.entries(man.castes)) for (const s of c.sections) {
        if (!s.tiles) continue;
        s.tiles.path = `http://127.0.0.1:${server.address().port}/__tiles/{caste}/{ii}/{key}/{l}/{tx}_{ty}.webp`;
        s.tiles.stains = mode === "tiled" ? ["dapi", "boundary", "rna18s", "smavim"] : ["dapi"];
        s.tiles.levels.forEach((lv) => delete lv.stains);
        levels[caste + "/" + String(s.i).padStart(2, "0")] = s.tiles.levels.map((lv) => ({ l: lv.l, nx: lv.nx, ny: lv.ny }));
      }
      body = Buffer.from(JSON.stringify(man));
    }
    send(body, TYPES[extname(file)] || "application/octet-stream");
  } catch { res.writeHead(404).end(); }
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const BASE = `http://127.0.0.1:${server.address().port}/`;

// ---- Chrome ------------------------------------------------------------------------------------
const PORT = 9300 + Math.floor(Math.random() * 500);
const prof = mkdtempSync(join(tmpdir(), "bimp-blend-"));
const chrome = spawn(CHROME, ["--headless=new", "--hide-scrollbars", ...CHROME_ARGS, `--remote-debugging-port=${PORT}`, `--user-data-dir=${prof}`, "about:blank"], { stdio: "ignore" });
const done = (code) => { chrome.kill(); server.close(); try { rmSync(prof, { recursive: true, force: true }); } catch {} process.exit(code); };
let t;
for (let i = 0; i < 60 && !t; i++) { await sleep(250); try { t = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json(); } catch {} }
if (!t) { console.log("chrome did not start"); done(2); }
const ws = new WebSocket(t.webSocketDebuggerUrl); await new Promise((r) => (ws.onopen = r));
let id = 0; const pend = new Map(); const errs = [];
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (m.id && pend.has(m.id)) { pend.get(m.id)(m); pend.delete(m.id); }
  if (m.method === "Runtime.exceptionThrown") errs.push(m.params.exceptionDetails.exception?.description?.split("\n")[0]);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") errs.push("console: " + m.params.args.map((a) => a.value || a.description).join(" ").slice(0, 160)); };
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pend.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const ev = async (x) => (await send("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true })).result?.result?.value;
await send("Runtime.enable"); await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });

// ---- the colours the rule gives for saturated stains -------------------------------------------
const COL = { dapi: [0x4f, 0x86, 0xff], boundary: [0x3f, 0xe0, 0x7a], rna18s: [0xff, 0x4f, 0x4f] };
function expected(parts) {       // parts: [[key, level 0..1], ...] -> display RGB 0..255
  const s = [0, 0, 0];
  for (const [k, l] of parts) COL[k].forEach((c, i) => { s[i] += Math.pow((c / 255) * l, 2.2); });
  const m = Math.max(1, ...s);
  return s.map((v) => Math.round(255 * Math.pow(v / m, 1 / 2.2)));
}
const QUADS = { "DAPI+boundary+18S": ["dapi", "boundary", "rna18s"], "DAPI+18S": ["dapi", "rna18s"], "DAPI+boundary": ["dapi", "boundary"], "DAPI alone": ["dapi"] };
const TOL = 14, MIN_PX = 1500;

async function open(q) {
  await send("Page.navigate", { url: `${BASE}?atlas&theta=1.57&phi=1.57&radius=2.11&histo=1&view=2d&cells=0&sq=${SECTION}&${q}` });
  for (let i = 0; i < 240; i++) { await sleep(500); if (await ev("!!(window.BIMP && BIMP.fullReady && BIMP.histology)")) break; }
  await ev(`(()=>{const s=document.createElement('style');s.textContent='*{transition:none!important;animation:none!important}';document.head.appendChild(s)})()`);
  // only the drawing counts: the page's own controls (some near-white) are taken out of the frame
  await ev(`(()=>{const s=document.createElement('style');s.textContent='body *{visibility:hidden!important} canvas{visibility:visible!important}';document.head.appendChild(s)})()`);
  await settle();
}
async function settle() {
  let same = 0, last = "";
  for (let i = 0; i < 120 && same < 4; i++) {
    await sleep(700);
    const s = await ev("(()=>{const t=BIMP.histology.tileStats(),h=BIMP.histology.stats();return JSON.stringify([t.loaded,t.loading,t.cached,h.queued,h.loading])})()");
    const a = JSON.parse(s || "[0,1]");
    same = s === last && a[1] === 0 && !a[3] && !a[4] ? same + 1 : 0; last = s;
  }
  await sleep(800);
}
// screenshot -> per-class pixel counts and centroids (decoded in the page), optionally saved
async function frame(name, classes) {
  const shot = (await send("Page.captureScreenshot", { format: "png" })).result.data;
  if (OUT) { mkdirSync(OUT, { recursive: true }); writeFileSync(join(OUT, name + ".png"), Buffer.from(shot, "base64")); }
  const r = await ev(`(async()=>{const im=new Image();im.src="data:image/png;base64,${shot}";await im.decode();
    const c=document.createElement("canvas");c.width=im.width;c.height=im.height;const x=c.getContext("2d");x.drawImage(im,0,0);
    const d=x.getImageData(0,0,c.width,c.height).data,cls=${JSON.stringify(classes)},tol=${TOL};
    const out=cls.map(()=>({n:0,hx:new Uint32Array(c.width),hy:new Uint32Array(c.height)}));
    for(let p=0,i=0;p<d.length;p+=4,i++){for(let j=0;j<cls.length;j++){const e=cls[j];
      if(Math.abs(d[p]-e[0])<=tol&&Math.abs(d[p+1]-e[1])<=tol&&Math.abs(d[p+2]-e[2])<=tol){const o=out[j];o.n++;o.hx[i%c.width]++;o.hy[(i/c.width)|0]++;break;}}}
    // the 2nd, 50th and 98th percentile of each class along x and y: where it sits and where it ends
    const pct=(h,n,q)=>{let a=0;for(let i=0;i<h.length;i++){a+=h[i];if(a>=n*q)return i;}return -1;};
    return out.map(o=>({n:o.n,x:pct(o.hx,o.n,.5),y:pct(o.hy,o.n,.5),x0:pct(o.hx,o.n,.02),x1:pct(o.hx,o.n,.98),y0:pct(o.hy,o.n,.02),y1:pct(o.hy,o.n,.98)}));})()`);
  return r;
}
const plan = async () => JSON.parse(await ev("JSON.stringify(BIMP.histology.tileStats().plan||{})"));

const fail = [], rows = [];
const check = (ok, msg) => { if (!ok) fail.push(msg); };
for (mode of ["tiled", "fallback"]) {
  // 1. all three at full strength, fitted
  await open("stains=dapi,boundary,rna18s");
  const names = Object.keys(QUADS), exp = names.map((n) => expected(QUADS[n].map((k) => [k, 1])));
  let r = await frame(`${mode}_fit`, exp), p = await plan();
  names.forEach((n, j) => { rows.push(`${mode.padEnd(8)} fit   ${n.padEnd(18)} expected rgb(${exp[j]})  ${r[j].n} px`); check(r[j].n >= MIN_PX, `${mode} fit: ${n} covers ${r[j].n} px (< ${MIN_PX}); expected rgb(${exp[j]})`); });
  // the two stains split the section along different screen axes (the 2D view may show the section
  // turned): the boundary stain's two quadrants [0, 2] face its other two [1, 3] across one axis,
  // the 18S stain's [0, 1] face [2, 3] across the other
  const split = (a, b) => { const dx = (r[a[0]].x + r[a[1]].x - r[b[0]].x - r[b[1]].x) / 2, dy = (r[a[0]].y + r[a[1]].y - r[b[0]].y - r[b[1]].y) / 2, ax = Math.abs(dx) > Math.abs(dy) ? "x" : "y", s = (ax === "x" ? dx : dy) < 0;
    // the line between them: midway from where the first pair ends to where the other begins
    const e = (j, lo) => r[j][ax + (lo ? "0" : "1")], at = s ? (Math.max(e(a[0], 0), e(a[1], 0)) + Math.min(e(b[0], 1), e(b[1], 1))) / 2 : (Math.min(e(a[0], 1), e(a[1], 1)) + Math.max(e(b[0], 0), e(b[1], 0))) / 2;
    return { ax, at: Math.round(at), gap: Math.round(Math.abs(ax === "x" ? dx : dy)) }; };
  const sB = split([0, 2], [1, 3]), sC = split([0, 1], [2, 3]);
  check(sB.ax !== sC.ax && sB.gap > 80 && sC.gap > 80, `${mode} fit: the two stains do not split the section along two axes (${JSON.stringify([sB, sC, r])})`);
  check((p.baseDrawn || 0) + (p.baseHidden || 0) > 0, `${mode} fit: no tile was drawn (${JSON.stringify(p)})`);
  // 2. zoomed about the point where the four quadrants meet, onto each finer tile level in turn
  const cx = sB.ax === "x" ? sB.at : sC.at, cy = sB.ax === "y" ? sB.at : sC.at;
  const base = Math.max(...(p.levels || [[2]]).map((x) => x[0]));
  for (let want = base - 1; want >= 0; want--) {
    for (let i = 0; i < 60 && p.fine > want; i++) { await send("Input.dispatchMouseEvent", { type: "mouseWheel", x: cx, y: cy, deltaX: 0, deltaY: -500 }); await sleep(350); p = await plan(); }
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 4, y: 4 });
    await settle();
    const tag = "level" + want;
    r = await frame(`${mode}_${tag}`, exp); p = await plan();
    names.forEach((n, j) => { rows.push(`${mode.padEnd(8)} ${tag} ${n.padEnd(18)} expected rgb(${exp[j]})  ${r[j].n} px   (tile level drawn ${p.fine}; base tiles drawn ${p.baseDrawn}, hidden under finer ${p.baseHidden})`); check(r[j].n >= MIN_PX, `${mode} ${tag}: ${n} covers ${r[j].n} px (< ${MIN_PX}) at tile level ${p.fine}`); });
    check(p.fine === want, `${mode} ${tag}: tile level ${p.fine} drawn, not ${want} (${JSON.stringify(p)})`);
  }
  // 3. DAPI taken out (strength 0.001): the top-left quadrant must change to boundary+18S alone
  await open("stains=dapi,boundary,rna18s&sint=dapi:0.001");
  const noD = expected([["boundary", 1], ["rna18s", 1]]), withD = exp[0];
  r = await frame(`${mode}_no_dapi`, [noD, withD]);
  rows.push(`${mode.padEnd(8)} fit   boundary+18S, DAPI out   expected rgb(${noD})  ${r[0].n} px; still rgb(${withD}): ${r[1].n} px`);
  check(r[0].n >= MIN_PX && r[1].n < 50, `${mode}: taking DAPI out did not change the three-stain quadrant (${JSON.stringify(r)})`);
  // 4. a stain's own gain: boundary at half strength sits between none and full
  await open("stains=dapi,boundary,rna18s&sint=boundary:0.5");
  const lev = (x) => Math.min((1 - Math.exp(-1.8 * x)) / (1 - Math.exp(-1.8)), 1);
  // boundary's display levels (histology.js LEVELS: lo 0.05, hi 0.98, gamma 0.85) on a saturated texel
  const half = expected([["dapi", 1], ["boundary", lev(0.5 * Math.pow((1 - 0.05) / (0.98 - 0.05), 0.85))]]);
  r = await frame(`${mode}_half_boundary`, [half, exp[2], exp[3]]);
  rows.push(`${mode.padEnd(8)} fit   DAPI+boundary at 0.5     expected rgb(${half})  ${r[0].n} px; at full rgb(${exp[2]}): ${r[1].n} px`);
  check(r[0].n >= MIN_PX && r[1].n < 50 && r[2].n >= MIN_PX, `${mode}: boundary at strength 0.5 is not between none and full (${JSON.stringify(r)})`);
}
console.log(rows.join("\n"));
console.log("tile requests:", JSON.stringify(asked));
for (const e of errs) fail.push("page error: " + e);
console.log(fail.length ? "FAIL\n  " + fail.join("\n  ") : "ok: every stain on show is in every quadrant, with tiles and without, at every level");
done(fail.length ? 1 : 0);
