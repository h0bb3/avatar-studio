#!/usr/bin/env node
/**
 * Renders every scalp hairstyle from Bust, 3/4, Profile and Back, on desktop and at
 * 390 px, as contact sheets: node tools/hair-shots.mjs [--dir dist] [--out tmp/hair]
 *   [--styles a,b] [--views bust,back] [--hair '{"color":"#b6905c"}'] [--identity '{"faceWidth":1}']
 *   [--light rembrandt] [--size 640x640] [--only desktop|mobile] [--bench]
 * Uses the machine's GPU through ANGLE/Vulkan when there is one (--sw forces SwiftShader).
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const arg = (name, def) => {
  const i = process.argv.indexOf(`--${name}`);
  if (i < 0) return def;
  const v = process.argv[i + 1];
  return v === undefined || v.startsWith('--') ? true : v;
};
const DIR = path.resolve(arg('dir', 'dist'));
const OUT = path.resolve(arg('out', 'tmp/hair'));
const STYLES = arg('styles', 'bald,buzz,shortTextured,sweptBack,sidePart,mediumWavy,classicBob,longLayered,highBun,softWaves,lowBun,curls').split(',');
const VIEWS = arg('views', 'bust,threeQuarterL,profileL,back').split(',');
const HAIR = JSON.parse(arg('hair', '{}'));
const IDENTITY = JSON.parse(arg('identity', '{}'));
const EXPR = JSON.parse(arg('expr', '{}'));
const LIGHT = arg('light', null);
const MAGENTA = Boolean(arg('magenta', false)); // paints the scalp under the hair magenta
const [W, H] = arg('size', '640x640').split('x').map(Number);
const ONLY = arg('only', null);
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.wasm': 'application/wasm' };

fs.mkdirSync(OUT, { recursive: true });
const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(req.url.split('?')[0]);
  const file = path.join(DIR, rel === '/' ? 'index.html' : rel);
  if (!file.startsWith(DIR) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const url = `http://127.0.0.1:${server.address().port}/`;
const gpuArgs = arg('sw', false)
  ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  : ['--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu'];
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/chromium', headless: true,
  args: ['--no-sandbox', '--disable-vulkan-surface', ...gpuArgs],
});

async function sheet(name, viewport, w, h) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
  page.on('console', (m) => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 1500)); });
  await page.setViewport(viewport);
  await page.goto(url, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__avatarStudio?.setHair, { timeout: 120000 });
  const res = await page.evaluate(async ({ STYLES, VIEWS, HAIR, IDENTITY, EXPR, LIGHT, MAGENTA, w, h, bench }) => {
    const s = window.__avatarStudio;
    await s.waitForHairReady();
    s.setLiveAnimation(false);
    if (LIGHT) s.setStudio({ lightingPreset: LIGHT });
    if (Object.keys(IDENTITY).length) s.setSemanticSliders(IDENTITY);
    if (Object.keys(EXPR).length) s.setExpressions(EXPR);
    const canvas = document.getElementById('studio-canvas');
    const gl = canvas.getContext('webgl2');
    let lost = gl.isContextLost();
    canvas.addEventListener('webglcontextlost', () => { lost = true; });
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const out = document.createElement('canvas');
    out.width = w * VIEWS.length; out.height = h * STYLES.length;
    const ctx = out.getContext('2d');
    const stats = {};
    for (let r = 0; r < STYLES.length; r++) {
      s.setHair({ style: STYLES[r], ...HAIR });
      s.setDebugScalpMagenta(MAGENTA);
      await s.waitForHairReady();
      s.renderFrames(2);
      for (let c = 0; c < VIEWS.length; c++) {
        s.setCamera(VIEWS[c], true);
        s.renderFrames(1);
        const sc = Math.max(w / canvas.width, h / canvas.height);
        const dw = canvas.width * sc, dh = canvas.height * sc;
        ctx.save(); ctx.beginPath(); ctx.rect(c * w, r * h, w, h); ctx.clip();
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(canvas, c * w + (w - dw) / 2, r * h + (h - dh) / 2, dw, dh);
        ctx.restore();
        ctx.fillStyle = '#fff'; ctx.font = '600 14px sans-serif';
        ctx.fillText(`${STYLES[r]} · ${VIEWS[c]}`, c * w + 10, r * h + 20);
      }
      const st = s.getStats();
      stats[STYLES[r]] = { tris: st.tris, errors: st.errors.length };
      if (bench) {
        s.setCamera('bust', true);
        const px = new Uint8Array(4);
        const t0 = performance.now();
        for (let i = 0; i < 60; i++) { s.renderFrames(1); }
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
        stats[STYLES[r]].msPerFrame = +((performance.now() - t0) / 60).toFixed(2);
      }
    }
    if (lost || gl.isContextLost()) throw new Error('WebGL context lost');
    return { png: out.toDataURL('image/png'), stats, gpu: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : '', canvas: [canvas.width, canvas.height] };
  }, { STYLES, VIEWS, HAIR, IDENTITY, EXPR, LIGHT, MAGENTA, w, h, bench: Boolean(arg('bench', false)) });
  const file = path.join(OUT, `${name}.png`);
  fs.writeFileSync(file, Buffer.from(res.png.split(',')[1], 'base64'));
  console.log(file, res.gpu, res.canvas.join('x'), JSON.stringify(res.stats));
  await page.close();
}
try {
  if (ONLY !== 'mobile') await sheet('desktop', { width: 1440, height: 900, deviceScaleFactor: 1 }, W, H);
  if (ONLY !== 'desktop') await sheet("mobile-390", { width: 390, height: 844, deviceScaleFactor: 3, isMobile: true, hasTouch: true }, 780, 876);
} finally {
  await browser.close();
  server.close();
}
