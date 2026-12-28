#!/usr/bin/env node
/**
 * How like a person does the avatar get, by parameters alone?
 *   node tools/likeness.mjs --out tmp/likeness name=front.jpg[,left.jpg,right.jpg] ...  [--eval 'code run with s = window.__avatarStudio after the fit']
 * Fits the photos and draws the avatar from the camera of each photo beside it: <out>/<name>.png, settings in <name>.json.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import puppeteer from 'puppeteer-core';

const args = process.argv.slice(2);
const take = (name, def) => { const i = args.indexOf(`--${name}`); return i < 0 ? def : args.splice(i, 2)[1]; };
const OUT = path.resolve(take('out', 'tmp/likeness'));
const EVAL = take('eval', '');
const DIR = path.resolve(take('dir', 'dist'));
const MIME = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.png': 'image/png', '.webp': 'image/webp', '.wasm': 'application/wasm' };
fs.mkdirSync(OUT, { recursive: true });
const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(req.url.split('?')[0]);
  const file = path.join(DIR, rel === '/' ? 'index.html' : rel);
  if (!file.startsWith(DIR) || !fs.existsSync(file)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { 'Content-Type': MIME[path.extname(file)] || 'application/octet-stream' });
  fs.createReadStream(file).pipe(res);
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/chromium', headless: true, protocolTimeout: 300000,
  args: ['--no-sandbox', '--disable-vulkan-surface', '--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu'],
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.log('PAGE ERROR', e.message));
  page.on('console', (m) => { if (m.type() === 'error') console.log('CONSOLE', m.text().slice(0, 500)); });
  await page.setViewport({ width: 1600, height: 1200 });
  await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__avatarStudio?.isReady(), { timeout: 60000 });
  for (const job of args) {
    const [name, files] = job.split('=');
    const photos = files.split(',').map((f) => ({ name: path.basename(f), dataUrl: `data:image/${f.endsWith('png') ? 'png' : 'jpeg'};base64,${fs.readFileSync(f, 'base64')}` }));
    const out = await page.evaluate(async (photos, EVAL) => {
      const s = window.__avatarStudio;
      s.setLiveAnimation(false);
      s.applyPreset('nordicStudio');
      s.setHair({ style: 'bald', beardStyle: 'none' });
      s.setAppearance({ stubble: 0, wrinkles: 0.15, poreStrength: 0.35, moles: 0 });
      s.setStudio({ lightingPreset: 'neutralFlat' });
      await s.uploadPhotos(photos, { clearExisting: true });
      const fit = await s.fitAvatarFromPhotos({});
      if (EVAL) await new Function('s', `return (async () => { ${EVAL} })()`)(s);
      await s.waitForHairReady();
      const H = 1179;
      const c = document.createElement('canvas');
      const g = c.getContext('2d');
      const load = async (u) => { const i = new Image(); i.src = u; await i.decode(); return i; };
      const pairs = [];
      for (const [i, p] of photos.entries()) {
        const view = s.renderPhotoView(i, { height: H });
        pairs.push([await load(p.dataUrl), view && await load(view.png)]);
      }
      const w = pairs.map(([a]) => Math.round((a.width * H) / a.height));
      c.width = 2 * w.reduce((a, b) => a + b, 0); c.height = H;
      let x = 0;
      pairs.forEach(([a, b], i) => { g.drawImage(a, x, 0, w[i], H); if (b) g.drawImage(b, x + w[i], 0, w[i], H); x += 2 * w[i]; });
      if (document.getElementById('studio-canvas').getContext('webgl2').isContextLost()) throw new Error('WebGL context lost');
      if (!pairs[0][1]) console.error('No fit:', JSON.stringify(fit).slice(0, 400));
      const st = s.getAvatarState();
      return { png: c.toDataURL('image/png'), fit: fit.lastFit || fit, appearance: st.appearance, identity: st.identity };
    }, photos, EVAL);
    fs.writeFileSync(path.join(OUT, `${name}.png`), Buffer.from(out.png.split(',')[1], 'base64'));
    delete out.png;
    fs.writeFileSync(path.join(OUT, `${name}.json`), JSON.stringify(out, null, 1));
    const a = out.appearance;
    console.log(name, out.fit.quality?.status, 'shape', out.fit.shapeErrorMm, 'mm;', ['skinTone', 'skinWarmth', 'skinRedness', 'underEyeShadow', 'beardShadow', 'lipDarkness', 'lipRedness'].map((k) => `${k} ${a[k]}`).join(', '), a.eyeColor);
  }
} finally {
  await browser.close();
  server.close();
}
