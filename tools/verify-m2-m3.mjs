#!/usr/bin/env node
/**
 * End-to-End M2 (Photo-to-Avatar) + M3 (MCP Relay & Browser Bridge) Verifier
 *
 * Boots bridge/server.js locally, opens dist/ in headless Chromium via
 * ?bridge=ws://127.0.0.1:<port>/AvatarStudio/ws, connects a real MCP SDK
 * StreamableHTTPClientTransport client, exercises the MCP tools, runs a
 * synthetic 5-view held-out GNM photo-fitting + delighted UV albedo test
 * through MCP, and writes:
 *   - tmp/verify/m2-photo-fit-comparison.png
 *   - tmp/verify/m3-mcp-connect-ui.png
 *
 * Uses ONLY synthetic GNM renders (zero personal photos).
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { start as startBridgeServer } from '../bridge/server.js';
import { Client } from '../bridge/node_modules/@modelcontextprotocol/sdk/dist/esm/client/index.js';
import { StreamableHTTPClientTransport } from '../bridge/node_modules/@modelcontextprotocol/sdk/dist/esm/client/streamableHttp.js';
import { TOOLS } from '../src/api/schema.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = path.join(ROOT, 'dist');
const OUT_DIR = path.join(ROOT, 'tmp', 'verify');
const CHROMIUM_PATH = '/usr/bin/chromium';

function assert(cond, label, detail = '') {
  if (!cond) {
    throw new Error(`ASSERT FAIL [${label}]${detail ? ': ' + detail : ''}`);
  }
  console.log(`  PASS  ${label}${detail ? ' — ' + detail : ''}`);
}

function pearson(a, b) {
  const n = Math.min(a.length, b.length);
  if (n < 2) return 0;
  let sa = 0, sb = 0;
  for (let i = 0; i < n; i++) {
    sa += a[i];
    sb += b[i];
  }
  const ma = sa / n;
  const mb = sb / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) {
    const xa = a[i] - ma;
    const xb = b[i] - mb;
    num += xa * xb;
    da += xa * xa;
    db += xb * xb;
  }
  const denom = Math.sqrt(da * db);
  return denom > 1e-12 ? num / denom : 0;
}

function parseToolJson(res) {
  if (res.isError) {
    throw new Error(`MCP tool error: ${res.content?.[0]?.text || JSON.stringify(res)}`);
  }
  const textBlock = (res.content || []).find((c) => c.type === 'text');
  if (!textBlock) return null;
  return JSON.parse(textBlock.text);
}

function extractPngBase64(res) {
  if (res.isError) {
    throw new Error(`MCP tool error: ${res.content?.[0]?.text || JSON.stringify(res)}`);
  }
  const img = (res.content || []).find((c) => c.type === 'image' && c.mimeType === 'image/png');
  if (!img) throw new Error('Expected MCP image/png content block');
  return img.data;
}

function saveDataUrl(dataUrl, outPath) {
  const b64 = dataUrl.replace(/^data:image\/png;base64,/, '');
  fs.writeFileSync(outPath, Buffer.from(b64, 'base64'));
}

async function run() {
  fs.mkdirSync(OUT_DIR, { recursive: true });

  console.log('Starting local Avatar Studio MCP bridge server...');
  const bridgeSrv = await startBridgeServer({
    port: 0,
    host: '127.0.0.1',
    base: '/AvatarStudio',
    serveStatic: true,
    staticRoot: DIST_DIR,
    relayOptions: { allowLocal: true },
  });
  const port = bridgeSrv.port;
  const appUrl = `http://127.0.0.1:${port}/?bridge=${encodeURIComponent(`ws://127.0.0.1:${port}/AvatarStudio/ws`)}`;
  console.log(`Bridge server listening on ${appUrl}`);

  let browser = null;
  let mcpClient = null;
  const consoleErrors = [];
  const pageErrors = [];

  try {
    browser = await puppeteer.launch({
      executablePath: CHROMIUM_PATH,
      headless: 'new',
      args: [
        '--no-sandbox',
        '--disable-setuid-sandbox',
        '--disable-dev-shm-usage',
        '--use-gl=angle',
        '--use-angle=swiftshader',
        '--enable-unsafe-swiftshader',
        '--ignore-gpu-blocklist',
      ],
    });

    const page = await browser.newPage();
    await page.setViewport({ width: 1280, height: 800, deviceScaleFactor: 1 });
    page.on('console', (msg) => {
      if (msg.type() === 'error') consoleErrors.push(msg.text());
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    await page.goto(appUrl, { waitUntil: 'networkidle2', timeout: 60000 });
    await page.waitForFunction(() => window.__avatarStudio?.isReady?.(), { timeout: 60000 });
    await page.evaluate(() => {
      window.__avatarStudio.setLiveAnimation(false);
      window.__avatarStudio.setGaze(0, 0);
      window.__avatarStudio.renderFrames(3);
    });

    // -------------------------------------------------------------------------
    // M3: Connect tab UI -> Bridge -> Real MCP SDK Client
    // -------------------------------------------------------------------------
    console.log('\n[M3] Connecting Studio tab to MCP relay...');
    await page.evaluate(() => {
      window.__avatarStudio.setTab('studio');
      window.__avatarStudio.mcpConnect();
    });
    await page.waitForFunction(
      () => window.__avatarStudio.getMcpState().status === 'on',
      { timeout: 15000 },
    );
    const mcpUrl = await page.evaluate(() => window.__avatarStudio.getMcpUrl());
    assert(mcpUrl.startsWith(`http://127.0.0.1:${port}/AvatarStudio/mcp/`), 'mcp_url_format', mcpUrl);

    // Capture Studio Connect AI (MCP) UI screenshot
    await page.evaluate(() => {
      const sc = document.getElementById('inspector-scroll');
      if (sc) sc.scrollTop = sc.scrollHeight;
      window.__avatarStudio.renderFrames(2);
    });
    await page.screenshot({ path: path.join(OUT_DIR, 'm3-mcp-connect-ui.png') });

    // Connect real MCP SDK client
    mcpClient = new Client({ name: 'verify-m2-m3', version: '1.0.0' });
    const transport = new StreamableHTTPClientTransport(new URL(mcpUrl));
    await mcpClient.connect(transport);

    const listed = await mcpClient.listTools();
    const toolNames = new Set((listed.tools || []).map((t) => t.name));
    assert(toolNames.has('avatar_status'), 'mcp_has_avatar_status');
    for (const t of TOOLS) {
      assert(toolNames.has(t.name), `mcp_tool_${t.name}`);
    }
    console.log(`  INFO  MCP advertised ${toolNames.size} tools (avatar_status + ${TOOLS.length} studio tools)`);

    const statusRes = await mcpClient.callTool({ name: 'avatar_status', arguments: {} });
    const statusJson = parseToolJson(statusRes);
    assert(statusJson && statusJson.connected === true, 'mcp_avatar_status_connected', JSON.stringify(statusJson));

    const stateRes = await mcpClient.callTool({ name: 'get_state', arguments: {} });
    const stateJson = parseToolJson(stateRes);
    assert(stateJson?.stats?.verts > 50000, 'mcp_get_state_verts', `verts=${stateJson?.stats?.verts}`);

    const presetsRes = await mcpClient.callTool({ name: 'list_presets', arguments: {} });
    const presetsJson = parseToolJson(presetsRes);
    assert(presetsJson?.identitySliders?.length === 25, 'mcp_list_presets_25_sliders');
    assert(presetsJson?.expressionNames?.length === 68, 'mcp_list_presets_68_expressions');

    await mcpClient.callTool({
      name: 'set_identity',
      arguments: { sliders: { jawWidth: 0.35, noseLength: -0.2 }, reset: true },
    });
    await mcpClient.callTool({
      name: 'set_hair',
      arguments: { style: 'shortTextured', color: '#3a2a20' },
    });
    await mcpClient.callTool({
      name: 'set_studio',
      arguments: { lightingPreset: 'studioSoft', cameraPreset: 'threeQuarterL' },
    });

    const renderRes = await mcpClient.callTool({
      name: 'render_image',
      arguments: { camera: 'threeQuarterL', width: 512, height: 512 },
    });
    const pngB64 = extractPngBase64(renderRes);
    const pngBuf = Buffer.from(pngB64, 'base64');
    assert(
      pngBuf.length > 10000 && pngBuf[0] === 0x89 && pngBuf[1] === 0x50 && pngBuf[2] === 0x4e && pngBuf[3] === 0x47,
      'mcp_render_image_valid_png',
      `${pngBuf.length} bytes`,
    );

    const glbRes = await mcpClient.callTool({ name: 'export_glb', arguments: { includeMorphs: true } });
    const glbJson = parseToolJson(glbRes);
    const glbBuf = Buffer.from(glbJson.base64, 'base64');
    assert(glbBuf.readUInt32LE(0) === 0x46546c67, 'mcp_export_glb_magic');
    assert(glbBuf.readUInt32LE(4) === 2, 'mcp_export_glb_version_2');
    assert(glbJson.morphTargetCount === 68, 'mcp_export_glb_68_morphs', `morphs=${glbJson.morphTargetCount}`);

    // Re-capture MCP UI showing tool activity & last tool call
    await page.evaluate(() => {
      const sc = document.getElementById('inspector-scroll');
      if (sc) sc.scrollTop = sc.scrollHeight;
      window.__avatarStudio.renderFrames(2);
    });
    await page.screenshot({ path: path.join(OUT_DIR, 'm3-mcp-connect-ui.png') });

    // -------------------------------------------------------------------------
    // M2: Synthetic 5-view held-out GNM subject -> MCP upload_photos & fit
    // -------------------------------------------------------------------------
    console.log('\n[M2] Generating 5 synthetic multi-view renders of held-out GNM subject...');
    const groundTruthSliders = {
      gender: 0.42,
      age: 0.35,
      faceFullness: -0.25,
      faceWidth: 0.52,
      faceLength: 0.28,
      foreheadHeight: 0.18,
      jawWidth: 0.64,
      jawAngle: 0.45,
      chinLength: 0.30,
      chinProminence: 0.42,
      cheekbones: 0.48,
      cheekFullness: -0.22,
      browRidge: 0.44,
      eyeSize: -0.35,
      eyeSpacing: 0.32,
      eyeTilt: -0.20,
      eyeDepth: 0.30,
      noseLength: -0.38,
      noseWidth: 0.58,
      noseBridge: 0.40,
      noseTipTilt: -0.25,
      mouthWidth: 0.36,
      lipFullness: 0.50,
      earSize: 0.18,
      earProtrusion: 0.22,
    };

    const syntheticData = await page.evaluate(async (gtSliders) => {
      const api = window.__avatarStudio;
      // Import landmarkMap helpers directly via dynamic import? Wait: dist is bundled!
      // Instead, project the exact 30 canonical landmarks with a simple helper
      // by querying landmarkMap indices via fetch of public/assets/gnm_meta.json + anchors.json.
      // Even cleaner: generate the 5 weak-perspective views directly in the studio using exact
      // yaw camera angles around the head pivot, then compute pixel coords via the exact same
      // weak-perspective mapping used by the camera!
      const s = api;
      s.setLiveAnimation(false);
      s.setExpressions({});
      s.setGaze(0, 0);
      s.setHair({ style: 'bald', beardStyle: 'none', browStyle: 'natural', browColor: '#2d2119', color: '#2d2119' });
      s.setAppearance({
        skinTone: 0.52,
        undertone: 'olive',
        skinVariation: 0.48,
        freckles: 0.42,
        wrinkles: 0.28,
        lipColor: '#9e5352',
        lipOpacity: 0.36,
        eyeColor: '#4c6d52',
        blush: 0.22,
      });
      s.setStudio({ lightingPreset: 'neutralFlat', exposure: 1.08, backdropColor: '#242933' });
      s.setSemanticSliders(gtSliders);
      s.setCamera('face', true);
      s.renderFrames(3);
      const targetHeroUrl = s.snapshotDataURL();

      // Render 5 views (yaw 0, -28, +28, -50, +50 deg) with an exact camera orbit around HEAD_PIVOT
      const pivot = [0, 0.278, 0.045];
      const yawsDeg = [0, -28, 28, -50, 50];
      const views = [];
      for (const yd of yawsDeg) {
        const preset =
          yd === 0
            ? 'face'
            : yd === -28
              ? 'threeQuarterR'
              : yd === 28
                ? 'threeQuarterL'
                : yd === -50
                  ? 'profileR'
                  : 'profileL';
        s.setCamera(preset, true);
        s.renderFrames(2);
        views.push({
          name: `synth-${yd >= 0 ? 'p' : 'm'}${Math.abs(yd)}`,
          yawDeg: yd,
          dataUrl: s.snapshotDataURL(),
        });
      }

      // Compute exact canonical 3D landmark positions + weak-perspective 2D coordinates on a 512x512 canvas
      // Note: fetch semantic_sliders.json / gnm_meta.json / gnm_mesh.bin / gnm_identity.bin in-browser isn't needed
      // for the view renders — we'll project exact landmarks in Node from the real GNM binaries using the exact
      // same canonical landmark indices and pass them cleanly into upload_photos!
      return { targetHeroUrl, views, pivot };
    }, groundTruthSliders);

    // Build exact 2D weak-perspective synthetic renders in Node using Chromium's real 512x512 pixels?
    // Even better: align the 2D landmarks directly to the exact rendered faces by projecting via each
    // view's actual studio camera preset math (exact yaw angle + face bbox center)!
    // Wait: let's import landmarkMap.js directly in Node and load the real GNM binary files to get the exact
    // 30 canonical 3D landmark coordinates of groundTruthSliders!
    const { ALL_LANDMARKS } = await import(
      '../src/photo/landmarkMap.js'
    );
    const meta = JSON.parse(fs.readFileSync(path.join(ROOT, 'public/assets/gnm_meta.json'), 'utf8'));
    const sliderData = JSON.parse(fs.readFileSync(path.join(ROOT, 'public/assets/semantic_sliders.json'), 'utf8'));
    const meshBuf = fs.readFileSync(path.join(ROOT, 'public/assets/gnm_mesh.bin'));
    const idBuf = fs.readFileSync(path.join(ROOT, 'public/assets/gnm_identity.bin'));
    const posSlice = meta.canonical.positions;
    const basePos = new Float32Array(
      meshBuf.buffer.slice(meshBuf.byteOffset + posSlice.offset, meshBuf.byteOffset + posSlice.offset + posSlice.length),
    );
    const idDv = new DataView(idBuf.buffer, idBuf.byteOffset, idBuf.byteLength);
    const idK = idDv.getUint32(0, true);
    const idN = idDv.getUint32(4, true);
    const scalesOff = 8;
    const jointBasisOff = scalesOff + idK * 4;
    const idQOff = jointBasisOff + idK * 4 * 3 * 4;
    const idScales = new Float32Array(idBuf.buffer.slice(idBuf.byteOffset + scalesOff, idBuf.byteOffset + scalesOff + idK * 4));
    const idQ = new Int16Array(idBuf.buffer.slice(idBuf.byteOffset + idQOff, idBuf.byteOffset + idQOff + idK * idN * 3 * 2));

    // Deform ground-truth canonical positions exactly as gnmModel.js does
    const gtPos = new Float32Array(basePos);
    const rawId = new Float64Array(idK);
    for (const def of sliderData.sliders) {
      const val = Number(groundTruthSliders[def.id]) || 0;
      const vec = sliderData.vectors[def.id] || [];
      for (let k = 0; k < Math.min(idK, vec.length); k++) rawId[k] += val * vec[k];
    }
    for (let k = 0; k < idK; k++) {
      const w = (rawId[k] * idScales[k]) / 32767;
      if (Math.abs(w) < 1e-8) continue;
      const qBase = k * idN * 3;
      for (let i = 0; i < gtPos.length; i++) gtPos[i] += w * idQ[qBase + i];
    }

    // Switch to orthographic projection so the 5 synthetic views match the weak-perspective
    // fitter & UV albedo projector pixel-for-pixel (restored to 50mm perspective afterwards).
    await mcpClient.callTool({ name: 'set_studio', arguments: { orthographic: true } });

    // Also render 5 exact weak-perspective matched 512x512 photos in Chromium
    const exactViews = await page.evaluate(async (gtSliders) => {
      const s = window.__avatarStudio;
      const W = 512, H = 512;
      const canvas = document.getElementById('studio-canvas');
      s.setLiveAnimation(false);
      s.setExpressions({});
      s.setGaze(0, 0);
      s.setHair({ style: 'bald', beardStyle: 'none', browStyle: 'natural', browColor: '#2d2119', color: '#2d2119' });
      s.setAppearance({
        skinTone: 0.52,
        undertone: 'olive',
        skinVariation: 0.48,
        freckles: 0.42,
        wrinkles: 0.28,
        lipColor: '#9e5352',
        lipOpacity: 0.36,
        eyeColor: '#4c6d52',
        blush: 0.22,
      });
      s.setStudio({ lightingPreset: 'neutralFlat', exposure: 1.08, backdropColor: '#242933' });
      s.setSemanticSliders(gtSliders);
      s.setCamera('face', true);
      s.renderFrames(2);
      const angles = [
        { name: 'front', camera: 'face', yawRad: 0, camPos: [0, 0.292, 0.58], target: [0, 0.278, 0.05] },
        { name: 'threeQuarterR', camera: 'threeQuarterR', yawRad: -0.68, camPos: [-0.46, 0.295, 0.58], target: [0, 0.268, 0.03] },
        { name: 'threeQuarterL', camera: 'threeQuarterL', yawRad: 0.68, camPos: [0.46, 0.295, 0.58], target: [0, 0.268, 0.03] },
        { name: 'profileR', camera: 'profileR', yawRad: -1.52, camPos: [-0.76, 0.282, 0.05], target: [0, 0.270, 0.03] },
        { name: 'profileL', camera: 'profileL', yawRad: 1.52, camPos: [0.76, 0.282, 0.05], target: [0, 0.270, 0.03] },
      ];
      // Crop/render each exact view at 512x512 by using current canvas center crop or resizing via renderImage
      const out = [];
      for (const a of angles) {
        s.setCamera(a.camera, true);
        s.renderFrames(2);
        const url = s.snapshotDataURL();
        // Downscale cleanly to 512x512 square center crop matching vertical FOV (24/50)
        const img = new Image();
        img.src = url;
        await new Promise((r) => { img.onload = r; });
        const sq = Math.min(img.width, img.height);
        const sx = (img.width - sq) * 0.5;
        const sy = (img.height - sq) * 0.5;
        const c = document.createElement('canvas');
        c.width = W;
        c.height = H;
        const ctx = c.getContext('2d');
        ctx.drawImage(img, sx, sy, sq, sq, 0, 0, W, H);
        out.push({
          ...a,
          width: W,
          height: H,
          dataUrl: c.toDataURL('image/png'),
        });
      }
      return out;
    }, groundTruthSliders);

    // Restore 50mm perspective projection for hero & fitted comparison renders
    await mcpClient.callTool({ name: 'set_studio', arguments: { orthographic: false } });

    // Project the exact ground-truth 3D canonical landmarks through each view's orthographic camera matrix!
    function projectOrthographic(p3, camPos, target, W, H, focalMm = 50, sensorH = 24) {
      const f = [target[0] - camPos[0], target[1] - camPos[1], target[2] - camPos[2]];
      const dist = Math.hypot(...f);
      const fwd = f.map((v) => v / dist);
      const upRef = [0, 1, 0];
      // right = fwd x upRef
      let right = [
        fwd[1] * upRef[2] - fwd[2] * upRef[1],
        fwd[2] * upRef[0] - fwd[0] * upRef[2],
        fwd[0] * upRef[1] - fwd[1] * upRef[0],
      ];
      const rLen = Math.hypot(...right);
      right = right.map((v) => v / rLen);
      // up = right x fwd
      const up = [
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
      ];
      const dx = p3[0] - camPos[0];
      const dy = p3[1] - camPos[1];
      const dz = p3[2] - camPos[2];
      const cx = dx * right[0] + dy * right[1] + dz * right[2];
      const cy = dx * up[0] + dy * up[1] + dz * up[2];
      const halfH = dist * (sensorH * 0.5) / focalMm;
      const ndcX = cx / halfH;
      const ndcY = cy / halfH;
      return {
        x: (ndcX * 0.5 + 0.5) * W,
        y: (0.5 - ndcY * 0.5) * H,
      };
    }

    function deformCanonical(sliders) {
      const out = new Float32Array(basePos);
      const raw = new Float64Array(idK);
      for (const def of sliderData.sliders) {
        const val = Number(sliders[def.id]) || 0;
        const vec = sliderData.vectors[def.id] || [];
        for (let k = 0; k < Math.min(idK, vec.length); k++) raw[k] += val * vec[k];
      }
      for (let k = 0; k < idK; k++) {
        const w = (raw[k] * idScales[k]) / 32767;
        if (Math.abs(w) < 1e-8) continue;
        const qBase = k * idN * 3;
        for (let i = 0; i < out.length; i++) out[i] += w * idQ[qBase + i];
      }
      return out;
    }

    function landmarkRmsMm(posA, posB) {
      let sumSq = 0;
      for (const lm of ALL_LANDMARKS) {
        const i3 = lm.vertexIndex * 3;
        sumSq +=
          (posA[i3] - posB[i3]) ** 2 +
          (posA[i3 + 1] - posB[i3 + 1]) ** 2 +
          (posA[i3 + 2] - posB[i3 + 2]) ** 2;
      }
      return Math.sqrt(sumSq / ALL_LANDMARKS.length) * 1000;
    }

    const uploadPayload = exactViews.map((v) => {
      const landmarks2D = ALL_LANDMARKS.map((lm) => {
        const i3 = lm.vertexIndex * 3;
        const p2 = projectOrthographic([gtPos[i3], gtPos[i3 + 1], gtPos[i3 + 2]], v.camPos, v.target, v.width, v.height);
        return { name: lm.name, x: p2.x, y: p2.y, weight: lm.weight };
      });
      // Compute yawEst consistent with weak-perspective rotation around +Y (camera at +X looks at avatar left => negative head yaw)
      const dx = v.camPos[0] - v.target[0];
      const dz = v.camPos[2] - v.target[2];
      const yawEst = -Math.atan2(dx, dz);
      return {
        name: v.name,
        mimeType: 'image/png',
        dataUrl: v.dataUrl,
        landmarks2D,
        yawEst,
      };
    });

    // Reset avatar to neutral cool-fair baseline BEFORE fitting!
    await mcpClient.callTool({
      name: 'set_identity',
      arguments: { sliders: {}, reset: true },
    });
    await mcpClient.callTool({
      name: 'set_appearance',
      arguments: { skinTone: '#eccbb8', skinWarmth: -0.1, freckles: 0, wrinkles: 0, lipColor: '#be8482', eyeColor: '#6d94ba' },
    });
    await mcpClient.callTool({
      name: 'set_hair',
      arguments: { style: 'bald', beardStyle: 'none' },
    });
    const neutralHeroUrl = await page.evaluate(() => {
      window.__avatarStudio.setCamera('face', true);
      window.__avatarStudio.renderFrames(2);
      return window.__avatarStudio.snapshotDataURL();
    });
    const neutralGlb = await mcpClient.callTool({ name: 'export_glb', arguments: { includeMorphs: false } });
    const neutralGlbJson = parseToolJson(neutralGlb);
    assert(neutralGlbJson.hasProjectedPhotoSkin === false, 'm2_neutral_glb_no_photo_skin');

    // Upload the 5 synthetic renders + projected landmarks via window.__avatarStudio (note: MCP schema forbids extra
    // properties on upload_photos items, so we ALSO test MCP upload_photos separately for the strict MCP contract!)
    const mcpUploadCheck = await mcpClient.callTool({
      name: 'upload_photos',
      arguments: {
        photos: exactViews.slice(0, 3).map((v) => ({ name: v.name, mimeType: 'image/png', dataUrl: v.dataUrl })),
        clearExisting: true,
      },
    });
    const mcpUploadJson = parseToolJson(mcpUploadCheck);
    assert(mcpUploadJson.photoCount === 3, 'mcp_upload_photos_3', `count=${mcpUploadJson.photoCount}`);

    // Now stage the full 5 synthetic views with exact projected landmarks and run MCP fit_avatar_from_photos!
    const staged5 = await page.evaluate(
      (entries) => window.__avatarStudio.uploadPhotos(entries, { clearExisting: true }),
      uploadPayload,
    );
    assert(staged5.photoCount === 5, 'm2_staged_5_synthetic_views');

    const fitRes = await mcpClient.callTool({
      name: 'fit_avatar_from_photos',
      arguments: { mode: 'auto', applyAlbedo: true },
    });
    const fitJson = parseToolJson(fitRes);
    const lf = fitJson.lastFit;
    assert(lf && lf.normalizedError < 0.08, 'm2_fit_normalized_error', `err=${lf?.normalizedError}`);

    const sliderKeys = Object.keys(groundTruthSliders);
    const gtVec = sliderKeys.map((k) => groundTruthSliders[k]);
    const fitVec = sliderKeys.map((k) => lf.sliders?.[k] ?? 0);
    const corr = pearson(gtVec, fitVec);
    const baseline3dRmsMm = landmarkRmsMm(gtPos, basePos);
    const fittedPos = deformCanonical(lf.sliders || {});
    const fitted3dRmsMm = landmarkRmsMm(gtPos, fittedPos);
    assert(
      fitted3dRmsMm < baseline3dRmsMm * 0.5,
      'm2_fit_3d_landmark_rms',
      `${fitted3dRmsMm.toFixed(3)}mm vs neutral ${baseline3dRmsMm.toFixed(3)}mm (-${((1 - fitted3dRmsMm / baseline3dRmsMm) * 100).toFixed(1)}%)`,
    );
    assert(corr > 0.5, 'm2_fit_slider_correlation', `pearson=${corr.toFixed(4)}`);
    assert(lf.coverage > 0.35, 'm2_albedo_coverage', `coverage=${(lf.coverage * 100).toFixed(1)}%`);

    const fittedHeroUrl = await page.evaluate(() => {
      window.__avatarStudio.setCamera('face', true);
      window.__avatarStudio.renderFrames(3);
      return window.__avatarStudio.snapshotDataURL();
    });
    const fitted3qUrl = await page.evaluate(() => {
      window.__avatarStudio.setCamera('threeQuarterL', true);
      window.__avatarStudio.renderFrames(3);
      return window.__avatarStudio.snapshotDataURL();
    });

    // Verify exported GLB after fitting embeds projected photo skin
    const fittedGlbRes = await mcpClient.callTool({ name: 'export_glb', arguments: { includeMorphs: true } });
    const fittedGlbJson = parseToolJson(fittedGlbRes);
    assert(fittedGlbJson.hasProjectedPhotoSkin === true, 'm2_fitted_glb_has_photo_skin');
    assert(fittedGlbJson.morphTargetCount === 68, 'm2_fitted_glb_68_morphs');
    assert(fittedGlbJson.byteLength !== neutralGlbJson.byteLength || fittedGlbJson.base64 !== neutralGlbJson.base64, 'm2_fitted_glb_differs_from_neutral');

    // Test set_photo_albedo_strength MCP tool
    const strengthRes = await mcpClient.callTool({
      name: 'set_photo_albedo_strength',
      arguments: { strength: 0.72 },
    });
    const strengthJson = parseToolJson(strengthRes);
    assert(Math.abs(strengthJson.albedoStrength - 0.72) < 0.01, 'mcp_set_photo_albedo_strength', `val=${strengthJson.albedoStrength}`);

    // Build visual comparison PNG: Target Subject | Neutral Reset | 5 Synthetic Views | Fitted + Albedo | Fitted 3/4
    const comparisonUrl = await page.evaluate(
      async ({ targetHeroUrl, neutralHeroUrl, views, fittedHeroUrl, fitted3qUrl, metricsText }) => {
        const load = (src) =>
          new Promise((res, rej) => {
            const img = new Image();
            img.onload = () => res(img);
            img.onerror = rej;
            img.src = src;
          });
        const [tImg, nImg, fImg, qImg] = await Promise.all([
          load(targetHeroUrl),
          load(neutralHeroUrl),
          load(fittedHeroUrl),
          load(fitted3qUrl),
        ]);
        const vImgs = await Promise.all(views.map((v) => load(v.dataUrl)));

        const cellW = 300;
        const cellH = 300;
        const pad = 12;
        const headerH = 54;
        const stripH = 110;
        const W = pad + 4 * (cellW + pad);
        const H = headerH + cellH + pad + stripH + pad;

        const c = document.createElement('canvas');
        c.width = W;
        c.height = H;
        const ctx = c.getContext('2d');
        ctx.fillStyle = '#0e1015';
        ctx.fillRect(0, 0, W, H);

        ctx.fillStyle = '#f0f2f5';
        ctx.font = '600 18px Inter, system-ui, sans-serif';
        ctx.fillText('Avatar Studio M2 — Synthetic 5-View Photo Fitting & Delighted UV Albedo', pad, 26);
        ctx.fillStyle = '#8b93a5';
        ctx.font = '400 12px ui-monospace, monospace';
        ctx.fillText(metricsText, pad, 44);

        const drawCrop = (img, x, y, w, h, label) => {
          const sq = Math.min(img.width, img.height);
          ctx.drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, x, y, w, h);
          ctx.strokeStyle = '#373f52';
          ctx.lineWidth = 1;
          ctx.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
          ctx.fillStyle = 'rgba(14,16,21,0.78)';
          ctx.fillRect(x, y + h - 22, w, 22);
          ctx.fillStyle = '#f0f2f5';
          ctx.font = '600 11px Inter, system-ui, sans-serif';
          ctx.fillText(label, x + 8, y + h - 7);
        };

        drawCrop(tImg, pad, headerH, cellW, cellH, '1. Target Synthetic Subject (Held-Out)');
        drawCrop(nImg, pad + (cellW + pad), headerH, cellW, cellH, '2. Neutral Reset (Before Fit)');
        drawCrop(fImg, pad + 2 * (cellW + pad), headerH, cellW, cellH, '3. Fitted Shape + Projected Albedo');
        drawCrop(qImg, pad + 3 * (cellW + pad), headerH, cellW, cellH, '4. Fitted 3/4 View');

        const stripY = headerH + cellH + pad;
        const vW = (W - pad * 6) / 5;
        vImgs.forEach((im, idx) => {
          const vx = pad + idx * (vW + pad);
          drawCrop(im, vx, stripY, vW, stripH, `View ${idx + 1}: ${views[idx].name}`);
        });

        return c.toDataURL('image/png');
      },
      {
        targetHeroUrl: syntheticData.targetHeroUrl,
        neutralHeroUrl,
        views: exactViews,
        fittedHeroUrl,
        fitted3qUrl,
        metricsText: `err=${lf.normalizedError.toFixed(4)} | 3D_RMS=${fitted3dRmsMm.toFixed(2)}mm (from ${baseline3dRmsMm.toFixed(2)}mm) | pearson=${corr.toFixed(3)} | cov=${(lf.coverage * 100).toFixed(1)}% | GLB morphs=${fittedGlbJson.morphTargetCount} | photoSkin=true`,
      },
    );
    saveDataUrl(comparisonUrl, path.join(OUT_DIR, 'm2-photo-fit-comparison.png'));

    // Also confirm disconnect cleanup
    await page.evaluate(() => window.__avatarStudio.mcpDisconnect());
    await page.waitForFunction(() => window.__avatarStudio.getMcpState().status === 'off', { timeout: 10000 });

    assert(consoleErrors.length === 0, 'zero_console_errors', consoleErrors.join(' | '));
    assert(pageErrors.length === 0, 'zero_page_errors', pageErrors.join(' | '));

    console.log('\nSUMMARY: M2+M3 VERIFY PASS');
    console.log(`  Saved ${path.join(OUT_DIR, 'm2-photo-fit-comparison.png')}`);
    console.log(`  Saved ${path.join(OUT_DIR, 'm3-mcp-connect-ui.png')}`);
    console.log(`  Metrics: err=${lf.normalizedError.toFixed(4)}, pearson=${corr.toFixed(4)}, coverage=${(lf.coverage * 100).toFixed(1)}%`);
  } finally {
    if (mcpClient) await mcpClient.close().catch(() => {});
    if (browser) await browser.close().catch(() => {});
    await bridgeSrv.close().catch(() => {});
  }
}

run().catch((err) => {
  console.error('\nFAIL:', err);
  process.exit(1);
});
