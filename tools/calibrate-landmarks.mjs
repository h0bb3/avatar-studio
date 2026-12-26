#!/usr/bin/env node
/**
 * Find which point of the GNM head each of MediaPipe's 468 face points lands on.
 *
 * Renders random synthetic heads at known camera poses, runs the Face Landmarker
 * on the pictures and casts every landmark back onto the mesh. The answer differs
 * with the turn of the head (contour points slide along the cheek), so the table
 * has one row per yaw step. Only synthetic heads are used.
 *
 *   npm run build && node tools/calibrate-landmarks.mjs [heads per yaw]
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
const HEADS = Number(process.argv[2]) || 14;
const YAWS = [-60, -40, -20, 0, 20, 40, 60];
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.mjs': 'text/javascript', '.css': 'text/css', '.json': 'application/json', '.wasm': 'application/wasm', '.png': 'image/png' };

const server = http.createServer((req, res) => {
  const url = decodeURIComponent(req.url.split('?')[0]);
  const file = url.startsWith('/__mp/') ? path.join(MP, url.slice(6)) : path.join(DIST, url === '/' ? 'index.html' : url);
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
  const table = await page.evaluate(async (yaws, heads) => {
    const studio = window.__avatarStudio;
    const { FaceLandmarker, FilesetResolver } = await import('/__mp/vision_bundle.mjs');
    const detector = await FaceLandmarker.createFromOptions(
      await FilesetResolver.forVisionTasks('/assets/mediapipe/wasm'),
      { baseOptions: { modelAssetPath: '/assets/mediapipe/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 1, minFaceDetectionConfidence: 0.3 },
    );
    let seed = 7;
    const rand = () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    const gauss = () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand());
    const data = studio.getPhotoFitData();
    const { basePos, idQ, idScales, skinRenderToOrig, skinIndices, mouthSock } = data;
    const n = basePos.length / 3;
    const tris = [];
    for (let i = 0; i < skinIndices.length; i += 3) {
      const [a, b, c] = [skinIndices[i], skinIndices[i + 1], skinIndices[i + 2]];
      if (mouthSock && (mouthSock[a] || mouthSock[b] || mouthSock[c])) continue;
      tris.push([skinRenderToOrig[a], skinRenderToOrig[b], skinRenderToOrig[c]]);
    }
    studio.setLiveAnimation(false);
    studio.applyPreset('nordicStudio');
    studio.setAsymmetry({ asymmetry: 0, eyeHeightAsym: 0, browAsym: 0, noseDeviation: 0, mouthAsym: 0, jawAsym: 0 });
    studio.setSemanticSliders(Object.fromEntries(data.sliderDefs.map((s) => [s.id, 0])));
    await studio.waitForHairReady();
    const W = 640;
    const sums = yaws.map(() => Array.from({ length: 468 }, () => []));
    let missed = 0;
    for (let h = 0; h < heads; h++) {
      const z = Array.from(idScales, () => Math.max(-2, Math.min(2, gauss())) * 0.8);
      studio.setIdentityDetail(z);
      studio.setAppearance({ skinTone: 0.1 + 0.8 * rand(), stubble: 0 });
      studio.setHair({ style: h % 3 ? 'bald' : 'shortTextured', beardStyle: 'none' });
      const pos = Float64Array.from(basePos);
      for (let k = 0; k < z.length; k++) {
        const w = (z[k] * idScales[k]) / 32767;
        for (let i = 0; i < n * 3; i++) pos[i] += w * idQ[k * n * 3 + i];
      }
      for (let y = 0; y < yaws.length; y++) {
        const pose = {
          yaw: ((yaws[y] + 8 * (rand() - 0.5)) * Math.PI) / 180,
          pitch: 0.4 * (rand() - 0.5),
          roll: 0.16 * (rand() - 0.5),
          scale: 1750 + 350 * rand(),
          invD: 0.5 + 1.2 * rand(),
          tx: W / 2 + 20 * (rand() - 0.5),
          ty: W / 2 + 20 * (rand() - 0.5),
        };
        const shot = studio.renderPose(pose, { width: W, height: W }, { height: W });
        const img = new Image();
        img.src = shot.png;
        await img.decode();
        const face = detector.detect(img).faceLandmarks[0];
        if (!face) {
          missed++;
          continue;
        }
        // Project the mesh with the same pinhole model as the fitter.
        const [cy, sy, cx, sx, cz, sz] = [Math.cos(pose.yaw), Math.sin(pose.yaw), Math.cos(pose.pitch), Math.sin(pose.pitch), Math.cos(pose.roll), Math.sin(pose.roll)];
        const R = [cy * cz + sy * sx * sz, cz * sy * sx - cy * sz, cx * sy, cx * sz, cx * cz, -sx, cy * sx * sz - cz * sy, sy * sz + cy * cz * sx, cy * cx];
        const px = new Float64Array(n * 3);
        for (let i = 0; i < n; i++) {
          const a = pos[i * 3];
          const b = pos[i * 3 + 1] - 0.27;
          const c = pos[i * 3 + 2] - 0.05;
          const z3 = R[6] * a + R[7] * b + R[8] * c;
          const s = pose.scale / (1 - z3 * pose.invD);
          px[i * 3] = pose.tx + s * (R[0] * a + R[1] * b + R[2] * c);
          px[i * 3 + 1] = pose.ty - s * (R[3] * a + R[4] * b + R[5] * c);
          px[i * 3 + 2] = z3;
        }
        const cell = 16;
        const cols = W / cell;
        const grid = Array.from({ length: cols * cols }, () => []);
        for (const t of tris) {
          const [a, b, c] = t.map((v) => v * 3);
          // Front faces only (image y points down).
          if ((px[b] - px[a]) * (px[c + 1] - px[a + 1]) - (px[c] - px[a]) * (px[b + 1] - px[a + 1]) >= 0) continue;
          const x0 = Math.max(0, Math.floor(Math.min(px[a], px[b], px[c]) / cell));
          const x1 = Math.min(cols - 1, Math.floor(Math.max(px[a], px[b], px[c]) / cell));
          const y0 = Math.max(0, Math.floor(Math.min(px[a + 1], px[b + 1], px[c + 1]) / cell));
          const y1 = Math.min(cols - 1, Math.floor(Math.max(px[a + 1], px[b + 1], px[c + 1]) / cell));
          for (let v = y0; v <= y1; v++) for (let u = x0; u <= x1; u++) grid[v * cols + u].push(t);
        }
        for (let l = 0; l < 468; l++) {
          const x = face[l].x * W;
          const yy = face[l].y * W;
          const g = grid[Math.floor(yy / cell) * cols + Math.floor(x / cell)] || [];
          let best = -1;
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
        if (hits.length < heads * 0.6) return null;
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
    return { rows, missed };
  }, YAWS, HEADS);
  const { rows, missed } = table;
  const out = { note: 'MediaPipe face point -> GNM vertex and spread in mm, per yaw. From tools/calibrate-landmarks.mjs.', yaws: YAWS, vertex: rows.map((r) => r.map((p) => p?.[0] ?? -1)), spread: rows.map((r) => r.map((p) => p?.[1] ?? 0)) };
  fs.writeFileSync(path.join(ROOT, 'public/assets/face_points.json'), JSON.stringify(out));
  for (let y = 0; y < YAWS.length; y++) {
    const s = out.spread[y].filter((v) => v > 0).sort((a, b) => a - b);
    console.log(`yaw ${YAWS[y]}: ${s.length} points, median ${s[s.length >> 1]} mm, p90 ${s[Math.floor(s.length * 0.9)]} mm`);
  }
  console.log(`missed detections: ${missed}`);
} finally {
  await browser.close();
  server.close();
}
