#!/usr/bin/env node
/**
 * Headless Chromium WebGL2 Verification Harness for Avatar Studio
 * Serves dist/ on an ephemeral local port, captures screenshots across presets,
 * hairstyles, beards, expressions, lip-sync bilabials, eye gaze, macro close-ups,
 * and 390x844 mobile viewport, verifies GLB exports & speech timelines, and
 * fails loudly (exit code 1) on any error or failed programmatic assertion.
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { checkRecipes } from './check-recipes.mjs';
import { checkHairLoading } from './check-hair-loading.mjs';
import { checkEyewear } from './check-eyewear.mjs';
import { checkEars, earsOk } from './check-ears.mjs';
import { checkNormals, normalsOk } from './check-normals.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = process.env.DIST_DIR ? path.resolve(process.env.DIST_DIR) : path.join(ROOT, 'dist');
const OUT_DIR = path.join(ROOT, 'tmp', 'verify');
const CHROMIUM_PATH = '/usr/bin/chromium';

const GLB_MAGIC = 0x46546c67; // "glTF"
const GLB_CHUNK_JSON = 0x4e4f534a; // "JSON"
const GLB_CHUNK_BIN = 0x004e4942; // "BIN\0"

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
      ok: nonZeroAlpha > count * 0.5 && variance > 6 && mean > 5 && mean < 245,
      mean: Number(mean.toFixed(2)),
      variance: Number(variance.toFixed(2)),
      width: canvas.width,
      height: canvas.height,
    };
  });
}

async function computeImageDiff(page, dataUrlA, dataUrlB) {
  return page.evaluate(
    async ({ a, b }) => {
      const load = (src) =>
        new Promise((res, rej) => {
          const img = new Image();
          img.onload = () => res(img);
          img.onerror = rej;
          img.src = src;
        });
      const [imgA, imgB] = await Promise.all([load(a), load(b)]);
      const w = 320;
      const h = 240;
      const cA = document.createElement('canvas');
      const cB = document.createElement('canvas');
      cA.width = cB.width = w;
      cA.height = cB.height = h;
      const ctxA = cA.getContext('2d');
      const ctxB = cB.getContext('2d');
      ctxA.drawImage(imgA, 0, 0, w, h);
      ctxB.drawImage(imgB, 0, 0, w, h);
      const dA = ctxA.getImageData(0, 0, w, h).data;
      const dB = ctxB.getImageData(0, 0, w, h).data;
      let sumAbs = 0;
      let roiAbs = 0;
      let roiCount = 0;
      const n = w * h;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const i = (y * w + x) * 4;
          const diff =
            (Math.abs(dA[i] - dB[i]) +
              Math.abs(dA[i + 1] - dB[i + 1]) +
              Math.abs(dA[i + 2] - dB[i + 2])) /
            3;
          sumAbs += diff;
          if (x >= w * 0.2 && x <= w * 0.8 && y >= h * 0.45 && y <= h * 0.92) {
            roiAbs += diff;
            roiCount++;
          }
        }
      }
      return {
        meanAbsDiff: Number((sumAbs / n).toFixed(4)),
        lowerFaceMeanAbsDiff: Number((roiAbs / Math.max(1, roiCount)).toFixed(4)),
      };
    },
    { a: dataUrlA, b: dataUrlB },
  );
}

async function computeDataUrlLuma(page, dataUrl) {
  return page.evaluate(async (src) => {
    const img = new Image();
    await new Promise((res, rej) => {
      img.onload = res;
      img.onerror = rej;
      img.src = src;
    });
    const w = Math.min(256, img.width || 256);
    const h = Math.min(256, img.height || 256);
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    const ctx = c.getContext('2d');
    ctx.drawImage(img, 0, 0, w, h);
    const d = ctx.getImageData(0, 0, w, h).data;
    let sum = 0;
    const n = w * h;
    for (let i = 0; i < d.length; i += 4) {
      sum += 0.2126 * d[i] + 0.7152 * d[i + 1] + 0.0722 * d[i + 2];
    }
    return Number((sum / Math.max(1, n)).toFixed(2));
  }, dataUrl);
}

async function renderCompositeGrid(page, tiles, title, outPath, cols = 2, tileW = 640, tileH = 480) {
  const dataUrl = await page.evaluate(
    async ({ tiles, title, cols, tileW, tileH }) => {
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

        ctx.strokeStyle = 'rgba(255,255,255,0.14)';
        ctx.lineWidth = 2;
        ctx.strokeRect(x + 1, y + 1, tileW - 2, tileH - 2);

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
        ctx.fillStyle = 'rgba(240,242,245,0.65)';
        ctx.fillText(title, 16, out.height - 14);
      }

      return out.toDataURL('image/png');
    },
    { tiles, title, cols, tileW, tileH },
  );
  const base64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  fs.writeFileSync(outPath, Buffer.from(base64, 'base64'));
}

function parseGLBFromBase64(base64) {
  const buf = Buffer.from(base64, 'base64');
  if (buf.length < 20) {
    throw new Error(`GLB buffer too short: ${buf.length} bytes`);
  }
  const magic = buf.readUInt32LE(0);
  const version = buf.readUInt32LE(4);
  const declaredLen = buf.readUInt32LE(8);
  const jsonLen = buf.readUInt32LE(12);
  const jsonType = buf.readUInt32LE(16);
  if (magic !== GLB_MAGIC) {
    throw new Error(`Invalid GLB magic: 0x${magic.toString(16)} (expected 0x${GLB_MAGIC.toString(16)})`);
  }
  if (version !== 2) {
    throw new Error(`Invalid GLB version: ${version} (expected 2)`);
  }
  if (jsonType !== GLB_CHUNK_JSON) {
    throw new Error(`Invalid GLB JSON chunk type: 0x${jsonType.toString(16)}`);
  }
  const jsonStr = buf.subarray(20, 20 + jsonLen).toString('utf8');
  const gltf = JSON.parse(jsonStr);

  // Locate optional BIN chunk
  const binStart = 20 + jsonLen;
  let binBuf = null;
  if (binStart + 8 <= buf.length) {
    const binLen = buf.readUInt32LE(binStart);
    const binType = buf.readUInt32LE(binStart + 4);
    if (binType === GLB_CHUNK_BIN) {
      binBuf = buf.subarray(binStart + 8, binStart + 8 + binLen);
    }
  }

  return { byteLength: buf.length, declaredLen, magic, version, jsonType, gltf, binBuf };
}

function extractGLBImageDataUrl(parsed, imageIndex) {
  const imgDef = parsed.gltf.images?.[imageIndex];
  if (!imgDef) return null;
  if (typeof imgDef.uri === 'string' && imgDef.uri.startsWith('data:')) {
    return imgDef.uri;
  }
  if (imgDef.bufferView === undefined || !parsed.binBuf) return null;
  const bv = parsed.gltf.bufferViews?.[imgDef.bufferView];
  if (!bv) return null;
  const offset = bv.byteOffset || 0;
  const len = bv.byteLength || 0;
  const bytes = parsed.binBuf.subarray(offset, offset + len);
  const mime = imgDef.mimeType || 'image/png';
  return `data:${mime};base64,${bytes.toString('base64')}`;
}

async function inspectGLBForPreset(page, presetId, hairOverride = null) {
  const exported = await page.evaluate(async ({ id, hair }) => {
    window.__avatarStudio.applyPreset(id);
    window.__avatarStudio.setExpressionPreset('neutral');
    if (hair) window.__avatarStudio.setHair(hair);
    await window.__avatarStudio.waitForHairReady();
    window.__avatarStudio.renderFrames(3);
    return await window.__avatarStudio.exportGLBBytes();
  }, { id: presetId, hair: hairOverride });

  const parsed = parseGLBFromBase64(exported.base64);
  const gltf = parsed.gltf;
  const meshes = gltf.meshes || [];
  const nodes = gltf.nodes || [];
  const images = gltf.images || [];
  const textures = gltf.textures || [];

  // Find skin mesh (GLTFExporter places 'skin' on node.name pointing to gltf.meshes[node.mesh])
  const skinNode =
    nodes.find((n) => String(n.name || '').toLowerCase() === 'skin' && n.mesh !== undefined) ||
    nodes.find((n) => String(n.name || '').toLowerCase().includes('skin') && n.mesh !== undefined);
  const skinMesh =
    (skinNode ? meshes[skinNode.mesh] : null) ||
    meshes.find((m) => String(m.name || '').toLowerCase() === 'skin') ||
    meshes.find((m) => String(m.name || '').toLowerCase().includes('skin'));
  const skinPrim = skinMesh?.primitives?.[0];
  const skinMorphTargets = skinPrim?.targets?.length || 0;

  // Check for duplicate *Soft meshes / nodes
  const softMeshNames = meshes
    .map((m) => m.name || '')
    .filter((n) => n.includes('Soft'));
  const softNodeNames = nodes
    .map((n) => n.name || '')
    .filter((n) => n.includes('Soft'));

  // Determine skin base color image index
  let skinImageIndex = -1;
  if (skinPrim?.material !== undefined) {
    const mat = gltf.materials?.[skinPrim.material];
    const texIdx = mat?.pbrMetallicRoughness?.baseColorTexture?.index;
    if (texIdx !== undefined) {
      const texDef = gltf.textures?.[texIdx];
      if (texDef?.source !== undefined) skinImageIndex = texDef.source;
    }
  }
  if (skinImageIndex < 0 && images.length > 0) skinImageIndex = 0;

  const skinImageDataUrl = skinImageIndex >= 0 ? extractGLBImageDataUrl(parsed, skinImageIndex) : null;
  const skinTextureLuma = skinImageDataUrl
    ? await computeDataUrlLuma(page, skinImageDataUrl)
    : null;

  return {
    presetId,
    skinImageDataUrl,
    byteLength: parsed.byteLength,
    magicHex: `0x${parsed.magic.toString(16)}`,
    version: parsed.version,
    meshCount: meshes.length,
    imageCount: images.length,
    textureCount: textures.length,
    skinMeshFound: Boolean(skinMesh),
    skinMorphTargets,
    softMeshNames,
    softNodeNames,
    skinImageIndex,
    skinTextureLuma,
  };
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
  const assertions = [];

  const assertCheck = (name, passed, details = {}) => {
    assertions.push({ name, passed: Boolean(passed), ...details });
  };

  let browser;
  try {
    browser = await puppeteer.launch({
      executablePath: CHROMIUM_PATH,
      headless: 'new',
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
        // --gpu: the machine's own graphics card (minutes faster), else software rendering
        ...(process.argv.includes('--gpu') ? ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'] : ['--use-gl=angle', '--use-angle=swiftshader-webgl']),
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

    await new Promise((r) => setTimeout(r, 400));

    const canvasCheck = await checkCanvasNotBlank(page);
    assertCheck('canvas_not_blank', canvasCheck.ok, canvasCheck);
    const stats = await page.evaluate(() => window.__avatarStudio.getStats());

    const snap = async (filename) => {
      await page.evaluate(() => window.__avatarStudio.renderFrames(3));
      const fullPath = path.join(OUT_DIR, filename);
      await page.screenshot({ path: fullPath, type: 'png' });
      screenshots.push(fullPath);
      return fullPath;
    };

    // 1. Desktop default
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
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
      const dataUrl = await page.evaluate(async (id) => {
        window.__avatarStudio.applyPreset(id);
        await window.__avatarStudio.waitForHairReady();
        window.__avatarStudio.setExpressionPreset('neutral');
        window.__avatarStudio.setCamera('bust', true);
        window.__avatarStudio.renderFrames(3);
        return window.__avatarStudio.snapshotDataURL();
      }, ps.id);
      presetTiles.push({ label: ps.label, dataUrl });
    }
    const presetGridPath = path.join(OUT_DIR, 'desktop-presets-grid.png');
    await renderCompositeGrid(page, presetTiles, 'Avatar Studio — Preset Comparison', presetGridPath, 2);
    screenshots.push(presetGridPath);

    // 6. Desktop 2x2 Expressions Grid
    const exprSpecs = [
      { id: 'neutral', label: 'Neutral' },
      { id: 'warmSmile', label: 'Warm Smile' },
      { id: 'surprised', label: 'Surprised' },
      { id: 'angry', label: 'Angry' },
    ];
    const exprTiles = [];
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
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
    await renderCompositeGrid(page, exprTiles, 'Avatar Studio — Expression Grid', exprGridPath, 2);
    screenshots.push(exprGridPath);

    // 7. True Profile L + 3/4 + Back views
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('threeQuarterL', true);
      window.__avatarStudio.setTab('hair');
    });
    await snap('desktop-three-quarter.png');

    await page.evaluate(() => {
      window.__avatarStudio.setCamera('profileL', true);
      window.__avatarStudio.setTab('hair');
    });
    await snap('desktop-profile.png');

    await page.evaluate(() => {
      window.__avatarStudio.setCamera('back', true);
      window.__avatarStudio.setTab('hair');
    });
    await snap('desktop-back.png');

    // 7b. Multi-angle Hair Diagnostic Grid (profileL + back for 7 key styles incl. Bob & Medium Wavy)
    const angleStyles = [
      { id: 'shortTextured', label: 'Short Textured' },
      { id: 'sweptBack', label: 'Swept Back' },
      { id: 'classicBob', label: 'Classic Bob' },
      { id: 'mediumWavy', label: 'Medium Wavy' },
      { id: 'longLayered', label: 'Long Layered' },
      { id: 'highBun', label: 'High Bun' },
      { id: 'softWaves', label: 'Soft Waves' },
      { id: 'lowBun', label: 'Low Bun' },
      { id: 'curls', label: 'Natural Curls' },
      { id: 'buzz', label: 'Buzz Cut' },
    ];
    const angleTiles = [];
    let shortTexturedBackUrl = null;
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setHair({ color: '#3a2a20', gray: 0.0, beardStyle: 'none' });
    });
    for (const as of angleStyles) {
      for (const cam of ['profileL', 'back']) {
        const dataUrl = await page.evaluate(async ({ id, camKey }) => {
          window.__avatarStudio.setHair({ style: id });
          await window.__avatarStudio.waitForHairReady();
          window.__avatarStudio.setCamera(camKey, true);
          window.__avatarStudio.renderFrames(3);
          return window.__avatarStudio.snapshotDataURL();
        }, { id: as.id, camKey: cam });
        if (as.id === 'shortTextured' && cam === 'back') shortTexturedBackUrl = dataUrl;
        angleTiles.push({ label: `${as.label} (${cam === 'profileL' ? 'Profile' : 'Back'})`, dataUrl });
      }
    }
    const hairAnglesPath = path.join(OUT_DIR, 'desktop-hair-angles.png');
    await renderCompositeGrid(page, angleTiles, 'Avatar Studio — Hair Profile & Back Audit', hairAnglesPath, 2, 480, 360);
    screenshots.push(hairAnglesPath);

    // Native-resolution Magenta-Scalp Crown Audit on DEFAULT nordicStudio shortTextured (front, profileL, back)
    const magentaAudit = {};
    for (const [camKey, roi] of [
      ['bust', { x0: 0.30, x1: 0.70, y0: 0.10, y1: 0.32 }],
      ['profileL', { x0: 0.30, x1: 0.72, y0: 0.10, y1: 0.36 }],
      ['back', { x0: 0.30, x1: 0.70, y0: 0.12, y1: 0.36 }],
    ]) {
      const pair = await page.evaluate(async (ck) => {
        window.__avatarStudio.applyPreset('nordicStudio');
        await window.__avatarStudio.waitForHairReady();
        window.__avatarStudio.setExpressionPreset('neutral');
        window.__avatarStudio.setCamera(ck, true);
        window.__avatarStudio.setDebugScalpMagenta(false);
        window.__avatarStudio.renderFrames(3);
        const normal = window.__avatarStudio.snapshotDataURL();
        window.__avatarStudio.setDebugScalpMagenta(true);
        window.__avatarStudio.renderFrames(3);
        const mag = window.__avatarStudio.snapshotDataURL();
        window.__avatarStudio.setDebugScalpMagenta(false);
        window.__avatarStudio.renderFrames(1);
        return { normal, mag };
      }, camKey);
      const statsM = await page.evaluate(async ({ normal, mag, r }) => {
        const load = (src) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
        const [iN, iM] = await Promise.all([load(normal), load(mag)]);
        const W = iM.width, H = iM.height;
        const cM = document.createElement('canvas'); cM.width = W; cM.height = H;
        const xM = cM.getContext('2d'); xM.drawImage(iM, 0, 0);
        const dM = xM.getImageData(0, 0, W, H).data;
        const cN = document.createElement('canvas'); cN.width = W; cN.height = H;
        const xN = cN.getContext('2d'); xN.drawImage(iN, 0, 0);
        const dN = xN.getImageData(0, 0, W, H).data;
        let magPx = 0, roiTotal = 0, lumaSum = 0;
        const x0 = Math.floor(W * r.x0), x1 = Math.floor(W * r.x1);
        const y0 = Math.floor(H * r.y0), y1 = Math.floor(H * r.y1);
        for (let y = y0; y < y1; y++) {
          for (let x = x0; x < x1; x++) {
            const i = (y * W + x) * 4;
            roiTotal++;
            const dr = dM[i] - dM[i + 1];
            const db = dM[i + 2] - dM[i + 1];
            const nDiff = Math.abs(dM[i] - dN[i]) + Math.abs(dM[i + 2] - dN[i + 2]);
            if (dr > 90 && db > 90 && nDiff > 60) {
              magPx++;
              lumaSum += 0.2126 * dN[i] + 0.7152 * dN[i + 1] + 0.0722 * dN[i + 2];
            }
          }
        }
        return {
          exposedPixels: magPx,
          roiTotal,
          exposedRatio: Number((magPx / Math.max(1, roiTotal)).toFixed(4)),
          meanExposedLuma: magPx > 0 ? Number((lumaSum / magPx).toFixed(2)) : 0,
          width: W,
          height: H,
        };
      }, { normal: pair.normal, mag: pair.mag, r: roi });
      magentaAudit[camKey] = statsM;
    }
    const maxCrownRatio = Math.max(magentaAudit.bust.exposedRatio, magentaAudit.profileL.exposedRatio, magentaAudit.back.exposedRatio);
    const maxExposedLuma = Math.max(magentaAudit.bust.meanExposedLuma, magentaAudit.profileL.meanExposedLuma, magentaAudit.back.meanExposedLuma);
    // The scalp well inside the hairline must be covered; the hairline itself is thin on purpose and not painted.
    assertCheck('short_textured_crown_coverage', maxCrownRatio < 0.01, { ...magentaAudit, maxCrownRatio, maxExposedLuma });

    // 9. NEW: Desktop 3x3 Hairstyles Grid (ALL 9 hairstyles)
    const hairSpecs = [
      { id: 'bald', label: 'Bald' },
      { id: 'buzz', label: 'Buzz Cut' },
      { id: 'shortTextured', label: 'Short Textured' },
      { id: 'sweptBack', label: 'Swept Back' },
      { id: 'sidePart', label: 'Side Part' },
      { id: 'mediumWavy', label: 'Medium Wavy' },
      { id: 'classicBob', label: 'Classic Bob' },
      { id: 'longLayered', label: 'Long Layered' },
      { id: 'highBun', label: 'High Bun' },
      { id: 'softWaves', label: 'Soft Waves' },
      { id: 'lowBun', label: 'Low Bun' },
      { id: 'curls', label: 'Natural Curls' },
    ];
    const hairTiles = [];
    let highBunCanvas = null;
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('bust', true);
      window.__avatarStudio.setHair({ color: '#3a2a20', gray: 0.0, beardStyle: 'none' });
    });
    for (const hs of hairSpecs) {
      const dataUrl = await page.evaluate(async (id) => {
        window.__avatarStudio.setHair({ style: id });
        await window.__avatarStudio.waitForHairReady();
        window.__avatarStudio.renderFrames(3);
        return window.__avatarStudio.snapshotDataURL();
      }, hs.id);
      if (hs.id === 'highBun') {
        highBunCanvas = await checkCanvasNotBlank(page);
      }
      hairTiles.push({ label: hs.label, dataUrl });
    }
    const hairGridPath = path.join(OUT_DIR, 'desktop-hairstyles-grid.png');
    await renderCompositeGrid(page, hairTiles, 'Avatar Studio — All 9 Hairstyles', hairGridPath, 3, 480, 360);
    screenshots.push(hairGridPath);
    assertCheck('high_bun_canvas_sanity', Boolean(highBunCanvas?.ok), highBunCanvas || {});

    // 10. NEW: Desktop 2x3 Beards Grid (ALL 6 beard styles) + pixel diff(none, stubble)
    const beardSpecs = [
      { id: 'none', label: 'None' },
      { id: 'stubble', label: 'Stubble' },
      { id: 'shortBoxed', label: 'Short Boxed' },
      { id: 'goatee', label: 'Goatee' },
      { id: 'fullBeard', label: 'Full Beard' },
      { id: 'mustache', label: 'Mustache' },
    ];
    const beardTiles = [];
    let beardNoneUrl = null;
    let beardStubbleUrl = null;
    let stubbleStateVal = 0;
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setCamera('face', true);
      window.__avatarStudio.setHair({ style: 'shortTextured', color: '#281d18', beardColor: '#281d18', beardDensity: 0.9 });
    });
    for (const bs of beardSpecs) {
      const res = await page.evaluate((id) => {
        window.__avatarStudio.setHair({ beardStyle: id });
        window.__avatarStudio.renderFrames(3);
        return {
          dataUrl: window.__avatarStudio.snapshotDataURL(),
          stubble: window.__avatarStudio.getAppearanceState?.()?.stubble ?? 0,
        };
      }, bs.id);
      if (bs.id === 'none') beardNoneUrl = res.dataUrl;
      if (bs.id === 'stubble') {
        beardStubbleUrl = res.dataUrl;
        stubbleStateVal = res.stubble;
      }
      beardTiles.push({ label: bs.label, dataUrl: res.dataUrl });
    }
    // Add 3rd row: profileL views of Stubble, Short Boxed & Full Beard
    for (const bs of [
      { id: 'stubble', label: 'Stubble (Profile)' },
      { id: 'shortBoxed', label: 'Short Boxed (Profile)' },
      { id: 'fullBeard', label: 'Full Beard (Profile)' },
    ]) {
      const dataUrl = await page.evaluate((id) => {
        window.__avatarStudio.setCamera('profileL', true);
        window.__avatarStudio.setHair({ beardStyle: id });
        window.__avatarStudio.renderFrames(3);
        return window.__avatarStudio.snapshotDataURL();
      }, bs.id);
      beardTiles.push({ label: bs.label, dataUrl });
    }
    const beardGridPath = path.join(OUT_DIR, 'desktop-beards-grid.png');
    await renderCompositeGrid(page, beardTiles, 'Avatar Studio — All 6 Beard Styles + Profile Row', beardGridPath, 3, 480, 360);
    screenshots.push(beardGridPath);

    const stubbleDiff = await computeImageDiff(page, beardNoneUrl, beardStubbleUrl);
    assertCheck(
      'beard_stubble_pixel_diff',
      stubbleDiff.meanAbsDiff > 0.5,
      { ...stubbleDiff, stubbleStateVal, threshold: 0.5 },
    );

    // 11. NEW: Desktop 2x2 Lip-Sync Bilabial Check (Neutral vs Laugh + "m" on "mama")
    const mamaTimeline = await page.evaluate(() => window.__avatarStudio.getLipSyncTimeline('mama'));
    const bilabialSeg = mamaTimeline?.segments?.find((s) => s.viseme === 'bilabial');
    const bilabialProgress =
      mamaTimeline && mamaTimeline.duration > 0 && bilabialSeg
        ? ((bilabialSeg.start + bilabialSeg.end) * 0.5) / mamaTimeline.duration
        : 0.15;

    const lipsyncTiles = [];
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setHair({ beardStyle: 'none' });
      window.__avatarStudio.setCamera('mouth', true);
    });
    const lipsyncSpecs = [
      { label: 'Neutral — Rest', expr: 'neutral', speaking: false },
      { label: 'Neutral + "m" (mama)', expr: 'neutral', speaking: true },
      { label: 'Laugh — Rest', expr: 'laugh', speaking: false },
      { label: 'Laugh + "m" (mama)', expr: 'laugh', speaking: true },
    ];
    for (const ls of lipsyncSpecs) {
      const dataUrl = await page.evaluate(
        ({ expr, speaking, p }) => {
          window.__avatarStudio.setExpressionPreset(expr);
          if (speaking) {
            window.__avatarStudio.speakText('mama', { useWebSpeech: false });
            window.__avatarStudio.setLipSyncProgress(p);
          } else {
            window.__avatarStudio.setLipSyncProgress(0);
          }
          window.__avatarStudio.renderFrames(3);
          return window.__avatarStudio.snapshotDataURL();
        },
        { expr: ls.expr, speaking: ls.speaking, p: bilabialProgress },
      );
      lipsyncTiles.push({ label: ls.label, dataUrl });
    }
    // Reset lip-sync
    await page.evaluate(() => {
      window.__avatarStudio.setLipSyncProgress(0);
      window.__avatarStudio.setExpressionPreset('neutral');
    });
    const lipsyncGridPath = path.join(OUT_DIR, 'desktop-lipsync-pbm.png');
    await renderCompositeGrid(page, lipsyncTiles, 'Avatar Studio — Lip-Sync Bilabial Check (Neutral vs Laugh)', lipsyncGridPath, 2);
    screenshots.push(lipsyncGridPath);

    // 12. NEW: Programmatic "2026" speech timeline assertion
    const timeline2026 = await page.evaluate(() => window.__avatarStudio.getLipSyncTimeline('2026'));
    assertCheck(
      'speech_timeline_2026_duration',
      Boolean(timeline2026 && timeline2026.duration >= 0.9),
      { duration: Number((timeline2026?.duration ?? 0).toFixed(3)), segments: timeline2026?.segments?.length ?? 0, minDuration: 0.9 },
    );

    // 13. NEW: Desktop 1x2 Gaze Check (+0.9/+0.7 vs -0.9/-0.7) + forward vector assertion
    await page.evaluate(async () => {
      window.__avatarStudio.applyPreset('nordicStudio');
      await window.__avatarStudio.waitForHairReady();
      window.__avatarStudio.setExpressionPreset('neutral');
      window.__avatarStudio.setLiveAnimation(false);
      window.__avatarStudio.setCamera('eyes', true);
    });
    const gazePos = await page.evaluate(() => {
      window.__avatarStudio.setGaze(0.9, 0.7);
      window.__avatarStudio.renderFrames(3);
      return {
        dataUrl: window.__avatarStudio.snapshotDataURL(),
        vectors: window.__avatarStudio.getEyeForwardVectors?.() || null,
      };
    });
    const gazeNeg = await page.evaluate(() => {
      window.__avatarStudio.setGaze(-0.9, -0.7);
      window.__avatarStudio.renderFrames(3);
      return {
        dataUrl: window.__avatarStudio.snapshotDataURL(),
        vectors: window.__avatarStudio.getEyeForwardVectors?.() || null,
      };
    });
    const gazeGridPath = path.join(OUT_DIR, 'desktop-gaze-check.png');
    await renderCompositeGrid(
      page,
      [
        { label: 'Gaze { x: +0.9, y: +0.7 }', dataUrl: gazePos.dataUrl },
        { label: 'Gaze { x: -0.9, y: -0.7 }', dataUrl: gazeNeg.dataUrl },
      ],
      'Avatar Studio — Eye Gaze Sign Convention Check',
      gazeGridPath,
      2,
    );
    screenshots.push(gazeGridPath);

    const posFwd = gazePos.vectors?.left || gazePos.vectors?.leftEyeForward || gazePos.vectors?.leftEye || null;
    const negFwd = gazeNeg.vectors?.left || gazeNeg.vectors?.leftEyeForward || gazeNeg.vectors?.leftEye || null;
    const gx = (v) => (Array.isArray(v) ? v[0] : v?.x);
    const gy = (v) => (Array.isArray(v) ? v[1] : v?.y);
    const gazeSignOk = Boolean(
      posFwd && negFwd &&
      gx(posFwd) > 0.08 && gy(posFwd) > 0.06 &&
      gx(negFwd) < -0.08 && gy(negFwd) < -0.06,
    );
    assertCheck('eye_gaze_sign_convention', gazeSignOk, { posLeftEyeForward: posFwd, negLeftEyeForward: negFwd });

    // 13b. Vertical gaze (Up / Down) for eyelid follow (#3) & iris washout check (#12)
    const gazeUp = await page.evaluate(() => {
      window.__avatarStudio.setGaze(0, 0.85);
      window.__avatarStudio.renderFrames(3);
      return {
        dataUrl: window.__avatarStudio.snapshotDataURL(),
        expr: window.__avatarStudio.getExpressions?.() || null,
      };
    });
    const gazeDown = await page.evaluate(() => {
      window.__avatarStudio.setGaze(0, -0.85);
      window.__avatarStudio.renderFrames(3);
      return {
        dataUrl: window.__avatarStudio.snapshotDataURL(),
        expr: window.__avatarStudio.getExpressions?.() || null,
      };
    });
    const gazeUDPath = path.join(OUT_DIR, 'desktop-gaze-updown.png');
    await renderCompositeGrid(
      page,
      [
        { label: 'Gaze Up { x: 0, y: +0.85 }', dataUrl: gazeUp.dataUrl },
        { label: 'Gaze Down { x: 0, y: -0.85 }', dataUrl: gazeDown.dataUrl },
      ],
      'Avatar Studio — Eyelid Gaze Follow & Iris Depth',
      gazeUDPath,
      2,
    );
    screenshots.push(gazeUDPath);
    const eyelidFollowOk = Boolean(
      gazeUp.expr && gazeDown.expr &&
      gazeUp.expr.eyes_look_up_l > 0.4 &&
      gazeDown.expr.eyes_look_down_l > 0.4,
    );
    assertCheck('eyelid_follows_set_gaze', eyelidFollowOk, {
      upLookUpL: gazeUp.expr?.eyes_look_up_l ?? null,
      downLookDownL: gazeDown.expr?.eyes_look_down_l ?? null,
      upLidRaiserL: gazeUp.expr?.upper_lid_raiser_l ?? null,
    });

    // 13b2. The eyelids, on every start avatar and at the ends of the sliders: closed ones meet without crossing, the edges
    // run on from the nose to the temple without turning back, and every lash grows out of the edge of its own lid
    const lids = await page.evaluate(async () => {
      const s = window.__avatarStudio;
      const shut = (v, more = {}) => ({ eyes_closed_l: v, eyes_closed_r: v, cheek_raiser_l: 0, cheek_raiser_r: 0, ...more });
      const states = { rest: shut(0), half: shut(0.5), shut: shut(1), squint: shut(1, { cheek_raiser_l: 1, cheek_raiser_r: 1 }) };
      const heads = [{}, ...['lidFold', 'eyeSize', 'eyeTilt', 'eyeDepth', 'browRidge'].flatMap((id) => [{ [id]: -1 }, { [id]: 1 }])];
      const worst = { gapMm: 0, crossMm: 0, depthMm: 0, rootMm: 0, backMm: 0, states: 0, met: 0, lashes: 0, broken: 0, lowerOutMm: 9, lowerSteep: 0, pocketMm: 0, cornerMm: [99, 0], cornerOutMm: 0, cornerRed: 0, noseRed: [99, 0], lowerMm: [99, 0] };
      const most = (key, v) => { worst[key] = Math.max(worst[key], v); };
      const range = (key, v) => { worst[key] = [Math.min(worst[key][0], v), Math.max(worst[key][1], v)]; };
      s.setGaze(0, 0);
      for (const preset of ['nordicStudio', 'warmEditorial', 'silverSage', 'eastAsianPortrait', 'afroTexturedStudio', 'androgynousMinimal', 'elin', 'leila', 'amara']) for (const sliders of heads) {
        s.applyPreset(preset);
        s.setSemanticSliders(sliders);
        for (const [name, weights] of Object.entries(states)) {
          s.setExpressions(weights);
          s.renderFrames(2);
          worst.states++;
          const { eyes, lashes } = s.getEyelids();
          const mm = (edge) => edge.map((k) => ({ s: k.s, at: k.at.map((v) => v * 1000) }));
          const lines = eyes.map((e) => ({ upper: mm(e.upper), lower: mm(e.lower) }));
          if (![...lines.flatMap((e) => [...e.upper, ...e.lower]).flatMap((k) => k.at), ...lashes.flatMap((l) => l.at)].every(Number.isFinite)) worst.broken++;
          lines.forEach((eye, e) => {
            const out = e ? -1 : 1;
            for (const edge of [eye.upper, eye.lower]) for (let i = 1; i < edge.length; i++) most('backMm', out * (edge[i - 1].at[0] - edge[i].at[0]));
            if (name === 'shut' || name === 'squint') for (const k of eye.upper) {
              if (k.s < 0.2 || k.s > 0.85) continue;
              const i = eye.lower.findIndex((q, n) => n > 0 && (eye.lower[n - 1].at[0] - k.at[0]) * (q.at[0] - k.at[0]) <= 0);
              if (i < 1) { worst.broken++; continue; }
              const [a, b] = [eye.lower[i - 1].at, eye.lower[i].at], f = (k.at[0] - a[0]) / (b[0] - a[0] || 1);
              const up = k.at[1] - (a[1] + f * (b[1] - a[1]));
              most('gapMm', up); most('crossMm', -up); most('depthMm', Math.abs(k.at[2] - (a[2] + f * (b[2] - a[2]))));
              worst.met++;
            }
          });
          if (name === 'rest') {
            // By the temple the lids meet on the eyeball, 10 to 12 mm from the pupil (8.8 on the smallest eyes) and without red tissue. The lower lid
            // passes 4.5 to 6.2 mm below the pupil, as on photos
            for (const { upper, lower } of eyes) {
              range('cornerMm', Math.max(upper.at(-1).sees.x, lower.at(-1).sees.x));
              range('noseRed', Math.max(...upper.map((k) => k.sees.red))); // the measure does see red where there should be some
              if (!Object.keys(sliders).length) range('lowerMm', -Math.min(...lower.map((k) => k.sees.y)));
              for (const { s: along, sees } of [...upper, ...lower]) {
                if (along > 0.75) most('cornerOutMm', Math.abs(sees.out));
                if (along > 0.4) most('cornerRed', sees.red);
              }
            }
            // The lower lashes stand out from the skin: on people the longest reach 3.3 mm in front of the lid, 10 to 38 degrees below straight ahead
            const mid = lashes.filter((l) => l.lid === 'lower' && l.s > 0.35 && l.s < 0.65).map((l) => ({ out: (l.tip[2] - l.at[2]) * 1000, down: (l.at[1] - l.tip[1]) * 1000 }));
            const half = (list) => list.sort((a, b) => a - b)[list.length >> 1];
            worst.lowerOutMm = Math.min(worst.lowerOutMm, half(mid.map((l) => l.out)));
            // From the crease the skin runs down to the lip of the fold, and from there up or straight out into the skin above
            // it. Where it steps down again, more than a third of what it comes out, there is a black pocket under the brow
            for (const { above } of eyes.flatMap((e) => e.upper)) {
              let r = 3;
              while (r < above.length - 1 && above[r + 1][0] >= above[r][0]) r++;
              while (r < above.length - 1 && above[r + 1][0] < above[r][0]) r++;
              for (let top = -Infinity; r < above.length; r++) {
                const now = above[r][0] + above[r][1] / 3;
                top = Math.max(top, now);
                most('pocketMm', top - now);
              }
            }
            most('lowerSteep', half(mid.map((l) => (Math.atan2(l.down, l.out) * 180) / Math.PI)));
          }
          for (const l of lashes) {
            most('rootMm', Math.min(...lines[l.eye][l.lid].map((k) => Math.hypot(...k.at.map((v, a) => v - l.at[a] * 1000)))));
            worst.lashes++;
          }
        }
      }
      s.applyPreset('nordicStudio');
      s.setExpressions(states.rest);
      s.setExpressionPreset('neutral');
      return worst;
    });
    assertCheck('lids_meet_and_lashes_sit_in_the_edge', !lids.broken && lids.met > 5000 && lids.lashes > 100000
      && lids.gapMm < 0.5 && lids.crossMm < 0.8 && lids.depthMm < 1.5 && lids.backMm < 0.08 && lids.rootMm < 0.9
      && lids.lowerOutMm > 1.7 && lids.lowerSteep < 45 && lids.pocketMm < 0.15
      && lids.cornerMm[0] > 8.5 && lids.cornerMm[1] < 12.8 && lids.cornerOutMm < 0.5 && lids.cornerRed === 0 && lids.noseRed[0] > 0.5
      && lids.lowerMm[0] > 4.5 && lids.lowerMm[1] < 6.2, lids);

    // 13b3. The skin's grain lies evenly on every avatar's own head (in the map, some heads drew it out to three times its
    // length and pores became fur), also when a slider or the asymmetry has changed it and when the lids shut, and wherever
    // the eyes looked meanwhile. And no edge of the face stands out as a corner
    const skin = await page.evaluate(() => {
      const s = window.__avatarStudio, worst = { heads: 0, triangles: 1e9, lidTriangles: 1e9, drawnOut: 0, lidsDrawnOut: 0, turnedAway: 0, gazeMm: 0, cornerMm: 0 };
      const at = (a, i) => [a[i * 3], a[i * 3 + 1], a[i * 3 + 2]], less = (a, b) => a.map((v, k) => (v - b[k]) * 1000);
      const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], most = (key, v) => { worst[key] = Math.max(worst[key], Number.isFinite(v) ? v : Infinity); };
      /** The share of the skin where a round spot of the grain comes out more than `limit` times as long as it is wide. */
      const measure = ({ index, position, normal, grain, grainWay, inner, lids }, wanted, limit) => {
        let area = 0, out = 0, away = 0, triangles = 0;
        const bends = [];
        for (let t = 0; t < index.length; t += 3) {
          const v = [index[t], index[t + 1], index[t + 2]], p = v.map((i) => at(position, i));
          if (v.some((i) => inner[i]) || !wanted(v, p, lids)) continue;
          const g = v.map((i) => at(grain, i)), [gu, gv, pu, pv] = [less(g[1], g[0]), less(g[2], g[0]), less(p[1], p[0]), less(p[2], p[0])];
          const size = Math.sqrt(Math.max(0, dot(pu, pu) * dot(pv, pv) - dot(pu, pv) ** 2)) / 2;
          if (size < 1e-4) continue;
          const l = Math.sqrt(dot(gu, gu)), x = dot(gu, gv) / l, y = Math.sqrt(Math.max(1e-12, dot(gv, gv) - x * x));
          const c = pu.map((q) => q / l), d = pv.map((q, k) => (q - x * c[k]) / y), a = dot(c, c), b = dot(d, d), h = Math.hypot((a - b) / 2, dot(c, d));
          triangles++; area += size;
          if (!(Math.sqrt((a + b) / 2 + h) < limit * Math.sqrt(Math.max(1e-9, (a + b) / 2 - h)))) out += size;
          if (!(v.reduce((sum, i) => sum + dot(at(normal, i), at(grainWay, i)), 0) / 3 > 0.7)) away += size;
          // How far the round skin stands out over the middle of a straight edge
          for (let k = 0; k < 3; k++) {
            const [i, j] = [v[k], v[(k + 1) % 3]], e = less(at(position, j), at(position, i));
            bends.push(Math.abs(dot(e, at(normal, i)) - dot(e, at(normal, j))) / 8);
          }
        }
        bends.sort((a, b) => a - b);
        return { triangles, out: out / area, away: away / area, bend: bends[Math.floor(bends.length * 0.999)] };
      };
      // The face from the chin to the hairline and out to the temples, without the lids; and the lids by themselves
      const isLid = (v, lids) => v.every((i) => i >= lids[0] && i < lids[1]);
      const face = (v, p, lids) => !isLid(v, lids) && p.every(([, y, z]) => z >= 0.05 && y >= 0.19 && y <= 0.36), lid = (v, p, lids) => isLid(v, lids);
      const heads = [...['nordicStudio', 'warmEditorial', 'silverSage', 'eastAsianPortrait', 'afroTexturedStudio', 'androgynousMinimal', 'elin', 'leila', 'amara'].map((p) => [p, {}, 0.35]), ['nordicStudio', { faceWidth: 1, noseLength: 1, eyeSize: 1 }, 1], ['elin', { faceWidth: -1, noseLength: -1, lidFold: 1 }, 0]];
      const shut = (v) => s.setExpressions({ eyes_closed_l: v, eyes_closed_r: v });
      s.setExpressionPreset('neutral');
      for (const [preset, sliders, asymmetry] of heads) {
        const dress = () => { s.applyPreset(preset); s.setSemanticSliders(sliders); s.setAsymmetry({ asymmetry }); shut(0); s.renderFrames(2); };
        s.setGaze(1, -1); dress();
        const aside = s.getSkin().grain.slice();
        s.setGaze(0, 0); dress();
        const open = s.getSkin(), all = measure(open, face, 1.6);
        most('gazeMm', open.grain.reduce((m, v, i) => Math.max(m, Math.abs(v - aside[i])), 0) * 1000);
        shut(1); s.renderFrames(2);
        const lids = measure(s.getSkin(), lid, 2.2);
        worst.heads++; worst.triangles = Math.min(worst.triangles, all.triangles); worst.lidTriangles = Math.min(worst.lidTriangles, lids.triangles);
        most('drawnOut', all.out); most('turnedAway', all.away); most('cornerMm', all.bend); most('lidsDrawnOut', lids.out);
      }
      shut(0);
      s.applyPreset('nordicStudio');
      return worst;
    });
    assertCheck('skin_grain_lies_even_and_the_face_is_round', skin.heads === 11 && skin.triangles > 10000 && skin.lidTriangles > 5000 && skin.drawnOut < 0.02
      && skin.lidsDrawnOut < 0.12 && skin.turnedAway < 0.02 && skin.gazeMm < 0.001 && skin.cornerMm < 0.14, skin);

    // 13b5. The bow of the upper lip and the groove above it: the start avatars differ, the sliders go from next to nothing to clear
    const bow = await page.evaluate(async () => {
      const s = window.__avatarStudio, { lips } = await (await fetch('./assets/semantic_sliders.json')).json();
      const edge = lips.upper.at(-1), mid = (edge.length - 1) / 2, mm = (v) => Number((1000 * v).toFixed(2));
      const [lip, , left, right] = lips.groove.points;
      const measure = () => {
        const p = (s.renderFrames(1), s.getRestingHead()), y = (c) => p[edge[c] * 3 + 1], z = (v) => p[v * 3 + 2];
        const top = (way) => Math.max(...[2, 3, 4].map((c) => y(mid + way * c)));
        return { bow: mm((top(-1) + top(1)) / 2 - y(mid)), lip: mm(z(lip) - (z(left) + z(right)) / 2) };
      };
      const start = ['nordicStudio', 'warmEditorial', 'silverSage', 'eastAsianPortrait', 'afroTexturedStudio', 'androgynousMinimal', 'elin', 'leila', 'amara'].map((id) => { s.applyPreset(id); return measure().bow; });
      s.applyPreset('nordicStudio');
      const ends = [-1, 1].map((v) => { s.setSemanticSliders({ lipBow: v, philtrum: v }); return measure(); });
      s.applyPreset('nordicStudio');
      return { start, ends };
    });
    assertCheck('lips_have_a_bow_and_a_groove', Math.min(...bow.start) > 0.5 && Math.max(...bow.start) < 3 && Math.max(...bow.start) - Math.min(...bow.start) > 0.8
      && bow.ends[0].bow < 0.7 && bow.ends[1].bow > 2 && bow.ends[0].lip - bow.ends[1].lip > 0.8, bow);

    // 13b4. The shadow under the jaw has a soft edge on the neck. Measured on the triangles of the skin it was ragged, with
    // pale spots. A picture with the key light over one without it leaves the light alone, without the skin's own colour
    const jaw = await page.evaluate(async () => {
      const s = window.__avatarStudio, W = 640, H = 480, ragged = {};
      const draw = async () => {
        const img = new Image();
        img.src = s.renderPose({ yaw: -1.05, pitch: 0.05, roll: 0, invD: 1, scale: 3400, tx: 280, ty: 60 }, { width: W, height: H }, { height: H }).png;
        await img.decode();
        const g = new OffscreenCanvas(W, H).getContext('2d');
        g.drawImage(img, 0, 0);
        return g.getImageData(0, 0, W, H).data;
      };
      for (const preset of ['elin', 'warmEditorial']) {
        s.applyPreset(preset);
        s.setHair({ style: 'bald', beardStyle: 'none' });
        s.setAppearance({ poreStrength: 0, moles: 0, freckles: 0, wrinkles: 0, skinRoughness: 0.8 });
        await s.waitForHairReady();
        s.renderFrames(2);
        const lit = await draw();
        s.setStudio({ keyIntensity: 0 });
        const unlit = await draw();
        const skin = (i) => unlit[i * 4] > unlit[i * 4 + 2] + 3, value = (v) => (v / 255) ** 2.2 + 0.004;
        const light = Float32Array.from({ length: W * H }, (_, i) => Math.log(value(lit[i * 4 + 1]) / value(unlit[i * 4 + 1])));
        const soft = (i) => [-W - 1, -W, -W + 1, -1, 0, 1, W - 1, W, W + 1].reduce((sum, d) => sum + light[i + d], 0) / 9;
        // From below the mouth down the neck, away from the outline
        let pixels = 0, edges = 0;
        for (let y = 172; y < 420; y++) for (let x = 152; x < W - 10; x++) {
          const i = y * W + x;
          if (![0, -7, 7, -7 * W, 7 * W].every((d) => skin(i + d))) continue;
          pixels++;
          if (Math.abs(4 * soft(i) - soft(i - 2) - soft(i + 2) - soft(i - 2 * W) - soft(i + 2 * W)) > 0.2) edges++;
        }
        ragged[preset] = { pixels, edges };
      }
      s.setStudio({ lightingPreset: 'studioSoft' });
      s.applyPreset('nordicStudio');
      return ragged;
    });
    assertCheck('jaw_shadow_has_a_soft_edge', Object.values(jaw).every((j) => j.pixels > 50000 && j.edges < 150), jaw);
    const normals = checkNormals();
    assertCheck('evened_normals_do_not_lean', normalsOk(normals), normals);
    const ears = checkEars();
    assertCheck('ears_are_not_folded', earsOk(ears), ears);

    // 13c. Swedish decimal & spaced-thousands expansion assertion
    const svTimeline = await page.evaluate(() =>
      window.__avatarStudio.getLipSyncTimeline?.('Hej 3,14 och 1 000', 1.0, 'sv-SE') || null
    );
    const svExp = String(svTimeline?.expandedText || '');
    assertCheck(
      'swedish_number_expansion',
      svExp.includes('komma ett fyra') && svExp.includes('tusen'),
      { expandedText: svExp },
    );

    // 14. Programmatic GLB export assertions (nordicStudio, afroTexturedStudio, plus buzz vs bald skin diff!)
    await page.evaluate(() => {
      window.__avatarStudio.setGaze(0, 0);
      window.__avatarStudio.setCamera('bust', true);
    });
    const glbNordic = await inspectGLBForPreset(page, 'nordicStudio');
    const glbAfro = await inspectGLBForPreset(page, 'afroTexturedStudio');
    const glbBuzz = await inspectGLBForPreset(page, 'nordicStudio', { style: 'buzz', beardStyle: 'none', color: '#281d18' });
    const glbBald = await inspectGLBForPreset(page, 'nordicStudio', { style: 'bald', beardStyle: 'none', color: '#281d18' });
    const buzzBaldDiff = await page.evaluate(async ({ a, b }) => {
      const load = (src) => new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => res(img);
        img.onerror = rej;
        img.src = src;
      });
      const [iA, iB] = await Promise.all([load(a), load(b)]);
      const W = iA.width || 1024;
      const H = iA.height || 1024;
      const cA = document.createElement('canvas');
      const cB = document.createElement('canvas');
      cA.width = cB.width = W;
      cA.height = cB.height = H;
      const xA = cA.getContext('2d');
      const xB = cB.getContext('2d');
      xA.drawImage(iA, 0, 0, W, H);
      xB.drawImage(iB, 0, 0, W, H);
      const dA = xA.getImageData(0, 0, W, H).data;
      const dB = xB.getImageData(0, 0, W, H).data;
      let changedOver8 = 0;
      let maxDiff = 0;
      for (let i = 0; i < dA.length; i += 4) {
        const dm = Math.max(Math.abs(dA[i] - dB[i]), Math.abs(dA[i + 1] - dB[i + 1]), Math.abs(dA[i + 2] - dB[i + 2]));
        if (dm > maxDiff) maxDiff = dm;
        if (dm > 8) changedOver8++;
      }
      return { changedPixelsOver8: changedOver8, maxChannelDiff: maxDiff };
    }, { a: glbBuzz.skinImageDataUrl, b: glbBald.skinImageDataUrl });
    assertCheck(
      'glb_buzz_differs_from_bald',
      buzzBaldDiff.changedPixelsOver8 > 25000 && buzzBaldDiff.maxChannelDiff > 40,
      buzzBaldDiff,
    );

    for (const g of [glbNordic, glbAfro]) {
      assertCheck(
        `glb_valid_binary_${g.presetId}`,
        g.magicHex === '0x46546c67' && g.version === 2,
        { byteLength: g.byteLength, magicHex: g.magicHex, version: g.version },
      );
      assertCheck(
        `glb_skin_morph_targets_${g.presetId}`,
        g.skinMeshFound && g.skinMorphTargets >= 52,
        { skinMeshFound: g.skinMeshFound, skinMorphTargets: g.skinMorphTargets, minRequired: 52 },
      );
      assertCheck(
        `glb_embedded_images_textures_${g.presetId}`,
        g.imageCount >= 2 && g.textureCount >= 1,
        { imageCount: g.imageCount, textureCount: g.textureCount },
      );
      assertCheck(
        `glb_no_duplicate_soft_meshes_${g.presetId}`,
        g.softMeshNames.length === 0 && g.softNodeNames.length === 0,
        { softMeshNames: g.softMeshNames, softNodeNames: g.softNodeNames },
      );
    }

    const skinLumaComparisonOk =
      glbNordic.skinTextureLuma !== null &&
      glbAfro.skinTextureLuma !== null &&
      glbNordic.skinTextureLuma > glbAfro.skinTextureLuma;
    assertCheck('glb_skin_texture_luminance_order', skinLumaComparisonOk, {
      nordicSkinTextureLuma: glbNordic.skinTextureLuma,
      afroSkinTextureLuma: glbAfro.skinTextureLuma,
    });

    await checkRecipes(page, { assertCheck, snap, outDir: OUT_DIR });
    await checkEyewear(page, { assertCheck });

    // 8. Mobile 390x844 (bust)
    await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 });
    await page.evaluate(() => {
      window.dispatchEvent(new Event('resize'));
      window.__avatarStudio.applyPreset('nordicStudio');
      window.__avatarStudio.setExpressionPreset('neutral');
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
    assertCheck('mobile_390_no_overflow', !mobileOverflow.hasOverflow, mobileOverflow);
    await snap('mobile-390.png');

    // 15. NEW: Mobile 390x844 (eyes framing check)
    await page.evaluate(() => {
      window.__avatarStudio.setCamera('eyes', true);
      window.__avatarStudio.setTab('identity');
    });
    await new Promise((r) => setTimeout(r, 150));
    const mobileEyesOverflow = await page.evaluate(() => ({
      hasOverflow: document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
      docScrollWidth: document.documentElement.scrollWidth,
      docClientWidth: document.documentElement.clientWidth,
    }));
    assertCheck('mobile_390_eyes_no_overflow', !mobileEyesOverflow.hasOverflow, mobileEyesOverflow);
    await snap('mobile-390-eyes.png');

    await checkHairLoading(browser, url, { assertCheck });

    const allAssertionsPassed = assertions.every((a) => a.passed);
    const failedAssertions = assertions.filter((a) => !a.passed);
    const noErrors =
      consoleErrors.length === 0 &&
      pageErrors.length === 0 &&
      failedRequests.length === 0 &&
      (stats.errors?.length || 0) === 0;

    const ok = allAssertionsPassed && noErrors;

    const report = {
      status: ok ? 'PASS' : 'FAIL',
      canvas: canvasCheck,
      stats,
      mobileOverflow,
      assertions,
      failedAssertions,
      glb: {
        nordicStudio: { ...glbNordic, skinImageDataUrl: undefined },
        afroTexturedStudio: { ...glbAfro, skinImageDataUrl: undefined },
      },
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
