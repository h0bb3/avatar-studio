#!/usr/bin/env node
/**
 * Headless Chromium WebGL2 Verification Harness for Avatar Studio
 * Serves dist/ on an ephemeral local port, captures screenshots across presets,
 * expressions, close-ups, and 390x844 mobile viewport, and fails loudly on errors.
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT, 'dist');
const OUT_DIR = path.join(ROOT, 'tmp', 'verify');
const CHROMIUM_PATH = '/usr/bin/chromium';

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.wasm': 'application/wasm',
  '.glb': 'model/gltf-binary',
  '.ico': 'image/x-icon',
};

function startStaticServer(dir) {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const rawUrl = (req.url || '/').split('?')[0];
      const relPath = decodeURIComponent(rawUrl === '/' ? '/index.html' : rawUrl);
      const safePath = path.normalize(path.join(dir, relPath));
      if (!safePath.startsWith(dir)) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      fs.readFile(safePath, (err, data) => {
        if (err) {
          res.writeHead(404);
          res.end(`Not found: ${relPath}`);
          return;
        }
        const ext = path.extname(safePath).toLowerCase();
        res.writeHead(200, {
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Cache-Control': 'no-cache',
        });
        res.end(data);
      });
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({ server, port: addr.port, url: `http://127.0.0.1:${addr.port}/` });
    });
  });
}

async function checkCanvasNotBlank(page) {
  return page.evaluate(() => {
    const canvas = document.getElementById('studio-canvas');
    if (!canvas || canvas.width === 0 || canvas.height === 0) {
      return { ok: false, reason: 'Canvas missing or zero size' };
    }
    const probe = document.createElement('canvas');
    probe.width = 64;
    probe.height = 64;
    const ctx = probe.getContext('2d');
    ctx.drawImage(canvas, 0, 0, 64, 64);
    const data = ctx.getImageData(0, 0, 64, 64).data;
    let sum = 0;
    let sumSq = 0;
    let nonZeroAlpha = 0;
    const count = 64 * 64;
    for (let i = 0; i < data.length; i += 4) {
      const luma = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      sum += luma;
      sumSq += luma * luma;
      if (data[i + 3] > 0) nonZeroAlpha++;
    }
    const mean = sum / count;
    const variance = sumSq / count - mean * mean;
    return {
      ok: nonZeroAlpha > count * 0.5 && variance > 6,
      mean: Number(mean.toFixed(2)),
      variance: Number(variance.toFixed(2)),
      width: canvas.width,
      height: canvas.height,
    };
  });
}

async function renderCompositeGrid(page, tiles, title, outPath) {
  const dataUrl = await page.evaluate(
    async ({ tiles, title }) => {
      const tileW = 640;
      const tileH = 480;
      const cols = 2;
      const rows = Math.ceil(tiles.length / cols);
      const out = document.createElement('canvas');
      out.width = tileW * cols;
      out.height = tileH * rows;
      const ctx = out.getContext('2d');
      ctx.fillStyle = '#0e1015';
      ctx.fillRect(0, 0, out.width, out.height);

      for (let i = 0; i < tiles.length; i++) {
        const tile = tiles[i];
        const col = i % cols;
        const row = Math.floor(i / cols);
        const x = col * tileW;
        const y = row * tileH;

        const img = new Image();
        await new Promise((res, rej) => {
          img.onload = res;
          img.onerror = rej;
          img.src = tile.dataUrl;
        });

        // Cover-fit image preserving aspect ratio
        const iw = img.width;
        const ih = img.height;
        const scale = Math.max(tileW / iw, tileH / ih);
        const dw = iw * scale;
        const dh = ih * scale;
        const dx = x + (tileW - dw) / 2;
        const dy = y + (tileH - dh) / 2;

        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, tileW, tileH);
        ctx.clip();
        ctx.drawImage(img, dx, dy, dw, dh);
        ctx.restore();

        // Hairline grid border
        ctx.strokeStyle = 'rgba(255,255,255,0.14)';
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 1, y + 1, tileW - 2, tileH - 2);

        // Label badge
        const padX = 12;
        const text = tile.label;
        ctx.font = '600 16px Inter, system-ui, sans-serif';
        const tw = ctx.measureText(text).width;
        ctx.fillStyle = 'rgba(14, 16, 21, 0.78)';
        ctx.fillRect(x + 12, y + 12, tw + padX * 2, 30);
        ctx.fillStyle = '#f0f2f5';
        ctx.fillText(text, x + 12 + padX, y + 32);
      }

      if (title) {
        ctx.font = '600 13px Inter, system-ui, sans-serif';
        ctx.fillStyle = 'rgba(240,242,245,0.6)';
        ctx.fillText(title, 16, out.height - 14);
      }

      return out.toDataURL('image/png');
    },
    { tiles, title },
  );
  const base64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  fs.writeFileSync(outPath, Buffer.from(base64, 'base64'));
}

async function main() {
  if (!fs.existsSync(DIST_DIR)) {
    throw new Error(`dist/ not found at ${DIST_DIR}. Run "npm run build" first.`);
  }
  fs.mkdirSync(OUT_DIR, { recursive: true });

  const { server, url } = await startStaticServer(DIST_DIR);
  const consoleErrors = [];
  const pageErrors = [];
  const failedRequests = [];
  const screenshots = [];

  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: CHROMIUM_PATH,
      headless: 'new',
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
        '--use-gl=angle',
        '--use-angle=swiftshader-webgl',
        '--enable-webgl',
        '--enable-webgl2',
        '--ignore-gpu-blocklist',
      ],
    });

    const page = await browser.newPage();
    page.setDefaultTimeout(60000);
    await page.setViewport({ width: 1440, height: 900, deviceScaleFactor: 1 });

    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        consoleErrors.push(msg.text());
      }
    });
    page.on('pageerror', (err) => {
      pageErrors.push(err.message || String(err));
    });
    page.on('requestfailed', (req) => {
      failedRequests.push({
        url: req.url(),
        reason: req.failure()?.errorText || 'failed',
      });
    });
    page.on('response', (res) => {
      if (res.status() >= 400) {
        failedRequests.push({ url: res.url(), status: res.status() });
      }
    });

    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(
      () => Boolean(window.__avatarStudio && window.__avatarStudio.isReady()),
      { timeout: 60000 },
    );

    // Freeze autonomous animation for crisp, deterministic screenshots
    await page.evaluate(() => {
      window.__avatarStudio.setLiveAnimation(false);
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('bust', true);
      window.__avatarStudio.renderFrames(4);
    });

    // Small settle delay for CSS transitions (loading overlay fade)
    await new Promise((r) => setTimeout(r, 400));

    const canvasCheck = await checkCanvasNotBlank(page);
    const stats = await page.evaluate(() => window.__avatarStudio.getStats());

    const snap = async (filename) => {
      await page.evaluate(() => window.__avatarStudio.renderFrames(3));
      const fullPath = path.join(OUT_DIR, filename);
      await page.screenshot({ path: fullPath, type: 'png' });
      screenshots.push(fullPath);
      return fullPath;
    };

    // 1. Desktop default
    await page.evaluate(() => {
      window.__avatarStudio.applyPreset('nordicStudio');
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('bust', true);
      window.__avatarStudio.setTab('identity');
    });
    await snap('desktop-default.png');

    // 2. Desktop close-up face
    await page.evaluate(() => {
      window.__avatarStudio.setCamera('face', true);
      window.__avatarStudio.setTab('appearance');
    });
    await snap('desktop-closeup.png');

    // 3. Desktop eyes macro
    await page.evaluate(() => {
      window.__avatarStudio.setCamera('eyes', true);
    });
    await snap('desktop-eyes.png');

    // 4. Desktop jaw open (mouth inspection)
    await page.evaluate(() => {
      window.__avatarStudio.setCamera('mouth', true);
      window.__avatarStudio.setExpressions({ jaw_drop: 0.9 });
      window.__avatarStudio.setTab('expressions');
    });
    await snap('desktop-jaw-open.png');

    // 5. Desktop 2x2 Presets Grid
    const presetSpecs = [
      { id: 'nordicStudio', label: 'Nordic Studio' },
      { id: 'warmEditorial', label: 'Warm Editorial' },
      { id: 'silverSage', label: 'Silver Sage' },
      { id: 'afroTexturedStudio', label: 'Afro-Textured Studio' },
    ];
    const presetTiles = [];
    for (const ps of presetSpecs) {
      const dataUrl = await page.evaluate((id) => {
        window.__avatarStudio.applyPreset(id);
        window.__avatarStudio.setExpressionPreset('neutral');
        window.__avatarStudio.setCamera('bust', true);
        window.__avatarStudio.renderFrames(3);
        return window.__avatarStudio.snapshotDataURL();
      }, ps.id);
      presetTiles.push({ label: ps.label, dataUrl });
    }
    const presetGridPath = path.join(OUT_DIR, 'desktop-presets-grid.png');
    await renderCompositeGrid(page, presetTiles, 'Avatar Studio — Preset Comparison', presetGridPath);
    screenshots.push(presetGridPath);

    // 6. Desktop 2x2 Expressions Grid
    const exprSpecs = [
      { id: 'neutral', label: 'Neutral' },
      { id: 'warmSmile', label: 'Warm Smile' },
      { id: 'surprised', label: 'Surprised' },
      { id: 'angry', label: 'Angry' },
    ];
    const exprTiles = [];
    await page.evaluate(() => {
      window.__avatarStudio.applyPreset('nordicStudio');
      window.__avatarStudio.setCamera('face', true);
    });
    for (const es of exprSpecs) {
      const dataUrl = await page.evaluate((id) => {
        window.__avatarStudio.setExpressionPreset(id);
        window.__avatarStudio.renderFrames(3);
        return window.__avatarStudio.snapshotDataURL();
      }, es.id);
      exprTiles.push({ label: es.label, dataUrl });
    }
    const exprGridPath = path.join(OUT_DIR, 'desktop-expressions-grid.png');
    await renderCompositeGrid(page, exprTiles, 'Avatar Studio — Expression Grid', exprGridPath);
    screenshots.push(exprGridPath);

    // 7. Desktop 3/4 profile
    await page.evaluate(() => {
      window.__avatarStudio.applyPreset('nordicStudio');
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('threeQuarterL', true);
      window.__avatarStudio.setTab('hair');
    });
    await snap('desktop-profile.png');

    // 8. Mobile 390x844
    await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 });
    await page.evaluate(() => {
      window.dispatchEvent(new Event('resize'));
      window.__avatarStudio.setCamera('bust', true);
      window.__avatarStudio.setTab('identity');
    });
    await new Promise((r) => setTimeout(r, 250));
    const mobileOverflow = await page.evaluate(() => ({
      docScrollWidth: document.documentElement.scrollWidth,
      docClientWidth: document.documentElement.clientWidth,
      bodyScrollWidth: document.body.scrollWidth,
      bodyClientWidth: document.body.clientWidth,
      hasOverflow: document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
    }));
    await snap('mobile-390.png');

    const ok =
      canvasCheck.ok &&
      !mobileOverflow.hasOverflow &&
      consoleErrors.length === 0 &&
      pageErrors.length === 0 &&
      failedRequests.length === 0 &&
      (stats.errors?.length || 0) === 0;

    const report = {
      status: ok ? 'PASS' : 'FAIL',
      canvas: canvasCheck,
      stats,
      mobileOverflow,
      errors: {
        console: consoleErrors,
        page: pageErrors,
        network: failedRequests,
        runtime: stats.errors || [],
      },
      screenshots,
    };

    console.log(JSON.stringify(report, null, 2));
    if (!ok) process.exitCode = 1;
  } finally {
    if (browser) await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(JSON.stringify({ status: 'FAIL', fatal: err.message || String(err) }, null, 2));
  process.exit(1);
});
