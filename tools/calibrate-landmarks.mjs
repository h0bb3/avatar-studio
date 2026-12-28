#!/usr/bin/env node
/**
 * Find which point of the GNM head each of MediaPipe's 468 face points lands on.
 *
 * Runs the Face Landmarker on photos of real people whose head model is known and
 * casts every landmark back onto the mesh. The answer differs with the turn of the
 * head (contour points slide along the cheek), so the table has one row per yaw step.
 * The photos come from scripts/scans/face_photos.py and never leave the machine.
 * Also prints how the white of the eye looks in white light, for SCLERA in appearance.js.
 *
 *   npm run build && node tools/calibrate-landmarks.mjs
 *
 * Writes public/assets/face_points.json.
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const DIST = path.join(ROOT, 'dist');
const MP = path.join(ROOT, 'node_modules/@mediapipe/tasks-vision');
const FACES = path.join(ROOT, 'tmp/ava/faces');
const names = [...new Set(fs.readdirSync(FACES).map((f) => f.split('_')[0]))];
const YAWS = [-60, -40, -20, 0, 20, 40, 60];
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png' };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  const file = url.startsWith('/__mp/') ? path.join(MP, url.slice(6)) : url.startsWith('/__faces/') ? path.join(FACES, url.slice(9)) : path.join(DIST, url === '/' ? 'index.html' : url);
  fs.readFile(file, (err, data) => {
    res.writeHead(err ? 404 : 200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' });
    res.end(data);
  });
});
await new Promise((r) => server.listen(0, '127.0.0.1', r));
const browser = await puppeteer.launch({
  executablePath: '/usr/bin/chromium',
  args: ['--no-sandbox', '--enable-gpu', '--ignore-gpu-blocklist', '--use-angle=vulkan'],
  protocolTimeout: 600000,
});
try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error(e.message));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  await page.waitForFunction(() => window.__avatarStudio?.isReady(), { timeout: 60000 });
  const table = await page.evaluate(async (yaws, names) => {
    const studio = window.__avatarStudio;
    const { FaceLandmarker, FilesetResolver } = await import('/__mp/vision_bundle.mjs');
    const detector = await FaceLandmarker.createFromOptions(
      await FilesetResolver.forVisionTasks('/assets/mediapipe/wasm'),
      { baseOptions: { modelAssetPath: '/assets/mediapipe/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1, minFaceDetectionConfidence: 0.3 },
    );
    const data = studio.getPhotoFitData();
    const { basePos, skinRenderToOrig, skinIndices, mouthSock } = data;
    const n = basePos.length / 3;
    const tris = [];
    for (let i = 0; i < skinIndices.length; i += 3) {
      const [a, b, c] = [skinIndices[i], skinIndices[i + 1], skinIndices[i + 2]];
      if (mouthSock && (mouthSock[a] || mouthSock[b] || mouthSock[c])) continue;
      tris.push([skinRenderToOrig[a], skinRenderToOrig[b], skinRenderToOrig[c]]);
    }
    const W = 640;
    const sums = yaws.map(() => Array.from({ length: 468 }, () => []));
    let missed = 0;
    const whites = [];
    for (const name of names) {
      for (let y = 0; y < yaws.length; y++) {
        const res = await fetch(`/__faces/${name}_${yaws[y]}.bin`);
        if (!res.ok) continue;
        const px = new Float32Array(await res.arrayBuffer()); // x, y, nearness
        const img = new Image();
        img.src = `/__faces/${name}_${yaws[y]}.jpg`;
        await img.decode();
        const H = img.height;
        const face = detector.detect(img).faceLandmarks[0];
        if (!face) {
          missed++;
          continue;
        }
        if (yaws[y] === 0) {
          const c = new OffscreenCanvas(W, H).getContext('2d');
          c.drawImage(img, 0, 0);
          const seen = studio.readAppearance([{ imageData: c.getImageData(0, 0, W, H), points478: face.map((p) => [p.x * W, p.y * H]) }]);
          if (seen) whites.push(seen.white);
        }
        const cell = 16;
        const cols = W / cell;
        const grid = Array.from({ length: cols * Math.ceil(H / cell) }, () => []);
        for (const t of tris) {
          const [a, b, c] = t.map((v) => v * 3);
          // Front faces only (image y points down).
          if ((px[b] - px[a]) * (px[c + 1] - px[a + 1]) - (px[c] - px[a]) * (px[b + 1] - px[a + 1]) >= 0) continue;
          const x0 = Math.max(0, Math.floor(Math.min(px[a], px[b], px[c]) / cell));
          const x1 = Math.min(cols - 1, Math.floor(Math.max(px[a], px[b], px[c]) / cell));
          const y0 = Math.max(0, Math.floor(Math.min(px[a + 1], px[b + 1], px[c + 1]) / cell));
          const y1 = Math.min(Math.ceil(H / cell) - 1, Math.floor(Math.max(px[a + 1], px[b + 1], px[c + 1]) / cell));
          for (let v = y0; v <= y1; v++) for (let u = x0; u <= x1; u++) grid[v * cols + u].push(t);
        }
        for (let l = 0; l < 468; l++) {
          const x = face[l].x * W;
          const yy = face[l].y * H;
          const g = grid[Math.floor(yy / cell) * cols + Math.floor(x / cell)] || [];
          let best = -Infinity;
          let hit = null;
          for (const [ta, tb, tc] of g) {
            const [a, b, c] = [ta * 3, tb * 3, tc * 3];
            const d = (px[b + 1] - px[c + 1]) * (px[a] - px[c]) + (px[c] - px[b]) * (px[a + 1] - px[c + 1]);
            const u = ((px[b + 1] - px[c + 1]) * (x - px[c]) + (px[c] - px[b]) * (yy - px[c + 1])) / d;
            const v = ((px[c + 1] - px[a + 1]) * (x - px[c]) + (px[a] - px[c]) * (yy - px[c + 1])) / d;
            if (u < 0 || v < 0 || u + v > 1) continue;
            const depth = u * px[a + 2] + v * px[b + 2] + (1 - u - v) * px[c + 2];
            if (depth > best) {
              best = depth;
              // The same spot on the average head.
              hit = [0, 1, 2].map((q) => u * basePos[a + q] + v * basePos[b + q] + (1 - u - v) * basePos[c + q]);
            }
          }
          if (hit) sums[y][l].push(hit);
        }
      }
    }
    const skin = [...new Set(tris.flat())];
    const median = (a) => a.sort((p, q) => p - q)[a.length >> 1];
    const rows = sums.map((row) =>
      row.map((hits) => {
        if (hits.length < names.length * 0.5) return null;
        const c = [0, 1, 2].map((q) => median(hits.map((p) => p[q])));
        const spread = median(hits.map((p) => Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]))) * 1000;
        let bestV = -1;
        let bestD = Infinity;
        for (const v of skin) {
          const d = Math.hypot(basePos[v * 3] - c[0], basePos[v * 3 + 1] - c[1], basePos[v * 3 + 2] - c[2]);
          if (d < bestD) {
            bestD = d;
            bestV = v;
          }
        }
        return [bestV, Number(Math.hypot(spread, bestD * 1000).toFixed(2))];
      }),
    );
    return { rows, missed, white: [0, 1, 2].map((q) => median(whites.map((w) => w[q])).toFixed(3)) };
  }, YAWS, names);
  const { rows, missed, white } = table;
  const out = { note: 'MediaPipe face point -> GNM vertex and spread in mm, per yaw. From tools/calibrate-landmarks.mjs.', yaws: YAWS, vertex: rows.map((r) => r.map((p) => p?.[0] ?? -1)), spread: rows.map((r) => r.map((p) => p?.[1] ?? 0)) };
  fs.writeFileSync(path.join(ROOT, 'public/assets/face_points.json'), JSON.stringify(out));
  for (let y = 0; y < YAWS.length; y++) {
    const s = out.spread[y].filter((v) => v > 0).sort((a, b) => a - b);
    console.log(`yaw ${YAWS[y]}: ${s.length} points, median ${s[s.length >> 1]} mm, p90 ${s[Math.floor(s.length * 0.9)]} mm`);
  }
  console.log(`white of the eye, seen in white light: ${white}`);
  console.log(`missed detections: ${missed}`);
} finally {
  await browser.close();
  server.close();
}
