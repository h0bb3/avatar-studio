#!/usr/bin/env node
/**
 * Does the photo fit recover a head it has not seen?
 *
 * Draws random synthetic heads, photographs them from the front and both sides
 * with unknown cameras, fits them and compares the whole front of the face with
 * the truth (mean distance in mm after a similarity alignment). Reports the average
 * face, the slider fit and the dense fit. Fails unless dense is the best.
 *
 *   npm run build && node tools/verify-shape-fit.mjs [heads] [strength]
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const DIST = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../dist');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png' };
const HEADS = Number(process.argv[2]) || 6;
const STRENGTH = Number(process.argv[3]) || undefined;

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
  const rows = await page.evaluate(async (heads, strength) => {
    const studio = window.__avatarStudio;
    const data = studio.getPhotoFitData();
    const { basePos, idQ, idScales, skinRenderToOrig, mouthSock, sliderVectors } = data;
    let seed = 90210;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand());
    const mesh = (z) => {
      const pos = Float64Array.from(basePos);
      z.forEach((c, k) => {
        const w = (c * idScales[k]) / 32767;
        if (w) for (let i = 0; i < pos.length; i++) pos[i] += w * idQ[k * pos.length + i];
      });
      return pos;
    };
    const front = [...new Set(skinRenderToOrig.filter((v, i) => !mouthSock?.[i]))]
      .filter((v) => basePos[v * 3 + 2] > 0.055 && basePos[v * 3 + 1] > 0.19 && basePos[v * 3 + 1] < 0.36);
    // Scale and translation only: both heads share the canonical orientation.
    const distance = (a, b) => {
      const mean = (p) => [0, 1, 2].map((q) => front.reduce((s, v) => s + p[v * 3 + q], 0) / front.length);
      const [ma, mb] = [mean(a), mean(b)];
      let top = 0;
      let bottom = 0;
      for (const v of front) for (let q = 0; q < 3; q++) {
        const x = a[v * 3 + q] - ma[q];
        top += x * (b[v * 3 + q] - mb[q]);
        bottom += x * x;
      }
      const s = top / bottom;
      return (1000 * front.reduce((t, v) => t + Math.hypot(...[0, 1, 2].map((q) => s * (a[v * 3 + q] - ma[q]) - b[v * 3 + q] + mb[q])), 0)) / front.length;
    };
    const fitted = () => {
      const state = studio.getAvatarState();
      const z = Array.from(state.identityDetail);
      for (const [id, v] of Object.entries(state.identity)) (sliderVectors[id] || []).forEach((w, k) => { z[k] += v * w; });
      return mesh(z);
    };
    studio.setLiveAnimation(false);
    const out = [];
    for (let h = 0; h < heads; h++) {
      studio.applyPreset('nordicStudio');
      studio.setAsymmetry({ asymmetry: 0, eyeHeightAsym: 0, browAsym: 0, noseDeviation: 0, mouthAsym: 0, jawAsym: 0 });
      studio.setSemanticSliders(Object.fromEntries(data.sliderDefs.map((s) => [s.id, 0])));
      const z = Array.from(idScales, () => Math.max(-2.2, Math.min(2.2, gauss())));
      studio.setIdentityDetail(z);
      studio.setAppearance({ skinTone: 0.1 + 0.7 * rand(), stubble: 0 });
      studio.setHair({ style: h % 2 ? 'bald' : 'shortTextured' });
      await studio.waitForHairReady();
      const lid = 0.25 * rand();
      studio.setExpressions({ eyes_closed_l: lid, eyes_closed_r: lid, brow_lowerer_l: 0.4 * rand(), lip_corner_depressor_l: 0.3 * rand() });
      const photos = [0, -0.6, 0.6].map((yaw, i) => ({
        name: `view-${i}`,
        dataUrl: studio.renderPose(
          { yaw: yaw + 0.2 * (rand() - 0.5), pitch: 0.3 * (rand() - 0.5), roll: 0.1 * (rand() - 0.5), scale: 1800 + 400 * rand(), invD: 0.6 + rand(), tx: 384, ty: 384 },
          { width: 768, height: 768 }, { height: 768 },
        ).png,
      }));
      const truth = mesh(z);
      const row = [distance(basePos, truth)];
      await studio.uploadPhotos(photos, { clearExisting: true });
      for (const dense of [false, true]) {
        await studio.fitAvatarFromPhotos({ dense, strength });
        row.push(distance(fitted(), truth));
      }
      studio.setExpressions({ eyes_closed_l: 0, eyes_closed_r: 0, brow_lowerer_l: 0, lip_corner_depressor_l: 0 });
      out.push(row);
    }
    return out;
  }, HEADS, STRENGTH);
  rows.forEach((r, i) => console.log(`head ${i + 1}: average ${r[0].toFixed(2)}, sliders ${r[1].toFixed(2)}, dense ${r[2].toFixed(2)} mm`));
  const mean = [0, 1, 2].map((c) => rows.reduce((s, r) => s + r[c], 0) / rows.length);
  console.log(`mean: average ${mean[0].toFixed(2)}, sliders ${mean[1].toFixed(2)}, dense ${mean[2].toFixed(2)} mm`);
  if (!(mean[2] < mean[1] && mean[2] < mean[0])) process.exitCode = 1;
} finally {
  await browser.close();
  server.close();
}
