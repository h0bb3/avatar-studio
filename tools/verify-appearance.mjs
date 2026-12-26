#!/usr/bin/env node
/**
 * Does the photo fit read skin, eyes and brows correctly in different light?
 *
 * Photographs synthetic heads with known colours, tints the pictures as warm,
 * neutral and cool light would, and compares what the fit reads with the truth.
 *
 *   npm run build && node tools/verify-appearance.mjs
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../dist');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png' };
const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  const file = path.join(DIST, url === '/' ? 'index.html' : url);
  fs.readFile(file, (err, data) => {
    res.writeHead(err ? 404 : 200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
    res.end(data);
  });
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/chromium',
  args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan'],
  protocolTimeout: 300000,
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => window.__avatarStudio?.isReady(), { timeout: 60000 });
  const rows = await page.evaluate(async () => {
    const studio = window.__avatarStudio;
    studio.setLiveAnimation(false);
    const tint = async (url, gain) => {
      const img = new Image();
      img.src = url;
      await img.decode();
      const canvas = document.createElement('canvas');
      canvas.width = img.width;
      canvas.height = img.height;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0);
      const px = ctx.getImageData(0, 0, img.width, img.height);
      // Gain in linear light, applied to sRGB values.
      const g = gain.map((v) => v ** (1 / 2.2));
      for (let i = 0; i < px.data.length; i++) if (i % 4 < 3) px.data[i] *= g[i % 4];
      ctx.putImageData(px, 0, 0);
      return canvas.toDataURL('image/png');
    };
    const eyes = ['#5d7c99', '#5a3d28', '#7d8a5c', '#8a94a0'];
    const brows = [0.5, 1, 1.5, 2];
    const lights = { warm: [1, 0.78, 0.55], neutral: [0.9, 0.9, 0.9], cool: [0.75, 0.88, 1] };
    const out = [];
    let n = 0;
    for (const tone of [0.05, 0.25, 0.45, 0.65, 0.85]) for (const [name, gain] of Object.entries(lights)) {
      const eye = eyes[n % 4];
      const brow = brows[(n + Math.floor(n / 4)) % 4];
      n++;
      studio.applyPreset('nordicStudio');
      studio.setAppearance({ skinTone: tone, undertone: 'neutral', eyeColor: eye, stubble: 0 });
      studio.setHair({ style: 'bald', browThickness: brow, browColor: '#3a2d24' });
      await studio.waitForHairReady();
      const shot = studio.renderPose({ yaw: 0, pitch: 0, roll: 0, scale: 2000, invD: 1, tx: 384, ty: 384 }, { width: 768, height: 768 }, { height: 768 }).png;
      await studio.uploadPhotos([{ name: 'p', dataUrl: await tint(shot, gain) }], { clearExisting: true });
      const fit = await studio.fitAvatarFromPhotos({});
      const ap = (fit.lastFit || fit).appearance || {};
      out.push({ tone, name, eye, brow, read: ap.skinTone, under: ap.skinUndertone, readEye: ap.eyeColor, seen: ap.seen || null });
    }
    return out;
  });
  const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  let toneErr = 0;
  let eyeErr = 0;
  for (const r of rows) {
    const e = Math.hypot(...rgb(r.eye).map((v, i) => v - rgb(r.readEye)[i]));
    toneErr += Math.abs(r.tone - r.read) / rows.length;
    eyeErr += e / rows.length;
    const s = r.seen || {};
    console.log(`${r.name.padEnd(8)} tone ${r.tone} -> ${r.read} (${r.under}; yellow ${s.yellow})  eye ${r.eye} -> ${r.readEye}  brow ${r.brow} -> ${s.browThickness?.toFixed(2)} (${s.browAmount?.toFixed(3)}, skin ${s.skinLinear}, ${s.browColor})`);
  }
  console.log(`mean error: skin tone ${toneErr.toFixed(3)}, eye colour ${eyeErr.toFixed(0)} of 441`);
  if (toneErr > 0.1 || eyeErr > 30) process.exitCode = 1;
} finally {
  await browser.close();
  server.close();
}
