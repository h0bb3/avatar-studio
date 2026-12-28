#!/usr/bin/env node
/**
 * Renders the avatars large, one column each, for a realism review:
 *   node tools/face-shots.mjs [--dir dist] [--out tmp/faces] [--presets a,b] [--views bust,face,profileL]
 *   [--size 900x1100] [--eval 'code run with s = window.__avatarStudio']
 * Uses the GPU through ANGLE/Vulkan (--sw forces SwiftShader).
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
const OUT = path.resolve(arg('out', 'tmp/faces'));
const VIEWS = arg('views', 'face,threeQuarterL').split(',');
const [W, H] = arg('size', '900x1100').split('x').map(Number);
const EVAL = arg('eval', '');
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.jpg': 'image/jpeg', '.webp': 'image/webp', '.wasm': 'application/wasm' };

fs.mkdirSync(OUT, { recursive: true });
const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(req.url.split('?')[0]);
  const file = path.join(DIR, rel === '/' ? 'index.html' : rel);
  if (!file.startsWith(DIR) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const gpuArgs = arg('sw', false)
  ? ['--use-angle=swiftshader', '--enable-unsafe-swiftshader']
  : ['--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu'];
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/chromium', headless: true,
  args: ['--no-sandbox', '--disable-vulkan-surface', ...gpuArgs],
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
  page.on('console', (m) => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 1500)); });
  await page.setViewport({ width: 1600, height: 1200, deviceScaleFactor: 1 });
  await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__avatarStudio?.setHair, { timeout: 120000 });
  const ids = arg('presets', null)?.split(',') ?? (await import('../src/rig/presets.js')).AVATAR_PRESETS.map((p) => p.id);
  for (const id of ids) {
    const png = await page.evaluate(async ({ id, VIEWS, W, H, EVAL }) => {
      const s = window.__avatarStudio;
      s.setLiveAnimation(false);
      s.applyPreset(id);
      await s.waitForHairReady();
      if (s.waitForSkinReady) await s.waitForSkinReady();
      if (EVAL) await (new Function('s', `return (async () => { ${EVAL} })()`))(s);
      const canvas = document.getElementById('studio-canvas');
      const out = document.createElement('canvas');
      out.width = W * VIEWS.length; out.height = H;
      const ctx = out.getContext('2d');
      ctx.imageSmoothingQuality = 'high';
      for (let c = 0; c < VIEWS.length; c++) {
        s.setCamera(VIEWS[c], true);
        s.renderFrames(3);
        const sc = Math.max(W / canvas.width, H / canvas.height);
        const dw = canvas.width * sc, dh = canvas.height * sc;
        ctx.save(); ctx.beginPath(); ctx.rect(c * W, 0, W, H); ctx.clip();
        ctx.drawImage(canvas, c * W + (W - dw) / 2, (H - dh) / 2, dw, dh);
        ctx.restore();
      }
      const gl = canvas.getContext('webgl2');
      if (gl.isContextLost()) throw new Error('WebGL context lost');
      if (ctx.getImageData(W >> 1, H >> 1, 1, 1).data[3] === 0) throw new Error(`Empty picture, canvas ${canvas.width}x${canvas.height}, GL error ${gl.getError()}`);
      return out.toDataURL('image/png');
    }, { id, VIEWS, W, H, EVAL });
    const file = path.join(OUT, `${id}.png`);
    fs.writeFileSync(file, Buffer.from(png.split(',')[1], 'base64'));
    console.log(file);
  }
} finally {
  await browser.close();
  server.close();
}
