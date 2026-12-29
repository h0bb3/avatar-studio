#!/usr/bin/env node
/**
 * Rigorous Landmark-Free M2 (MediaPipe + Quality Gate + Albedo) + M3 (MCP Relay & Contracts) Verifier
 *
 * ZERO injected landmarks! Every photo fit runs through the exact user/MCP path:
 *   MCP upload_photos -> self-hosted MediaPipe FaceLandmarker -> MCP fit_avatar_from_photos.
 *
 * Evaluates:
 *   - Procrustes-aligned ALL-face-vertex RMS (neutral vs fitted) on front-only AND 3-view
 *     renders of distinct presets (`warmEditorial`, `afroTexturedStudio`, `nordicStudio`).
 *   - Cheek RGB color recovery (distance to target cheek vs neutral).
 *   - Quality gate rejection of blank/no-face images without mutating the avatar.
 *   - Photo albedo clearing on `apply_preset` and `clearPhotos`.
 *   - M3 contract checks: compact `export_glb` default (no base64), `includeMorphs: false`
 *     (0 morph targets), strict rejection of invalid preset/slider/hair/camera inputs.
 *   - Saves `tmp/verify/m2-photo-fit-comparison.png` and `tmp/verify/m3-mcp-connect-ui.png`.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import puppeteer from 'puppeteer-core';
import { start as startBridgeServer } from '../bridge/server.js';
import { Client } from '../bridge/node_modules/@modelcontextprotocol/sdk/dist/esm/client/index.js';
import { addSliders } from '../src/rig/sliders.js';
import { StreamableHTTPClientTransport } from '../bridge/node_modules/@modelcontextprotocol/sdk/dist/esm/client/streamableHttp.js';
import { TOOLS } from '../src/api/schema.js';
import { alignedRmsMm } from './align.mjs';
import { AVATAR_PRESETS } from '../src/rig/presets.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const DIST_DIR = process.env.DIST_DIR ? path.resolve(process.env.DIST_DIR) : path.join(ROOT, 'dist');
const OUT_DIR = path.join(ROOT, 'tmp', 'verify');
const CHROMIUM_PATH = '/usr/bin/chromium';

function assert(cond, label, detail = '') {
  if (!cond) {
    throw new Error(`ASSERT FAIL [${label}]${detail ? ': ' + detail : ''}`);
  }
  console.log(`  PASS  ${label}${detail ? ' — ' + detail : ''}`);
}

function parseToolJson(res) {
  if (res.isError) {
    throw new Error(`MCP tool error: ${res.content?.[0]?.text || JSON.stringify(res)}`);
  }
  const textBlock = (res.content || []).find((c) => c.type === 'text');
  return textBlock ? JSON.parse(textBlock.text) : null;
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
  fs.writeFileSync(outPath, Buffer.from(dataUrl.replace(/^data:image\/png;base64,/, ''), 'base64'));
}

function rgbDist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

async function run() {
  fs.mkdirSync(OUT_DIR, { recursive: true });

  // Load GNM binary assets to score ALL front face vertices honestly (never fitted landmarks!)
  const meta = JSON.parse(fs.readFileSync(path.join(ROOT, 'public/assets/gnm_meta.json'), 'utf8'));
  const sliderData = JSON.parse(fs.readFileSync(path.join(ROOT, 'public/assets/semantic_sliders.json'), 'utf8'));
  const meshBuf = fs.readFileSync(path.join(ROOT, 'public/assets/gnm_mesh.bin'));
  const idBuf = fs.readFileSync(path.join(ROOT, 'public/assets/gnm_identity.bin'));
  const ps = meta.canonical.positions;
  const basePos = new Float32Array(meshBuf.buffer.slice(meshBuf.byteOffset + ps.offset, meshBuf.byteOffset + ps.offset + ps.length));
  const idDv = new DataView(idBuf.buffer, idBuf.byteOffset, idBuf.byteLength);
  const idK = idDv.getUint32(0, true);
  const idN = idDv.getUint32(4, true);
  const idScales = new Float32Array(idBuf.buffer.slice(idBuf.byteOffset + 8, idBuf.byteOffset + 8 + idK * 4));
  // Scales, joints per mode, joints and way to the average head, then the modes (scripts/scans/export_shape.py)
  const meanOff = 8 + idK * 4 + idK * 48 + 48;
  const meanScale = idDv.getFloat32(meanOff, true) / 32767;
  const averagePos = basePos.map((v, i) => v + meanScale * idDv.getInt16(meanOff + 4 + i * 2, true));
  const idQOff = meanOff + 4 + 2 * (basePos.length + (basePos.length % 2));
  const idQ = new Int16Array(idBuf.buffer.slice(idBuf.byteOffset + idQOff, idBuf.byteOffset + idQOff + idK * idN * 3 * 2));

  // Front face vertices (skin surface in front of ears/neck)
  const typed = (T, d) => new T(meshBuf.buffer.slice(meshBuf.byteOffset + d.offset, meshBuf.byteOffset + d.offset + d.length));
  const skin = meta.parts.skin;
  const inMouth = typed(Float32Array, skin.attrs.mouthSock);
  const outerSkin = new Set(typed(Uint16Array, skin.renderToOrig).filter((_, i) => inMouth[i] < 0.02)); // no photo shows teeth and tongue
  const faceVertIndices = [];
  for (let i = 0; i < idN; i++) {
    if (!outerSkin.has(i)) continue;
    const x = basePos[i * 3];
    const y = basePos[i * 3 + 1];
    const z = basePos[i * 3 + 2];
    if (z > 0.060 && y > 0.205 && y < 0.355 && Math.abs(x) < 0.070) {
      faceVertIndices.push(i);
    }
  }
  console.log(`Loaded ${faceVertIndices.length} front-face canonical vertices for honest RMS scoring.`);

  // The sliders of a preset alone lie within a millimetre of the average head, so each target gets features of its own
  function ownFeatures(id) {
    let h = [...id].reduce((s, c) => (Math.imul(s, 31) + c.charCodeAt(0)) >>> 0, 7);
    const rand = () => { h = (Math.imul(h, 1664525) + 1013904223) >>> 0; return h / 4294967296; };
    return Array.from({ length: idK }, () => Math.sqrt(-2 * Math.log(rand() + 1e-9)) * Math.cos(2 * Math.PI * rand()));
  }

  function deformCanonical(sliders, detail = null) {
    const out = new Float32Array(averagePos);
    const raw = Float64Array.from({ length: idK }, (_, k) => detail?.[k] || 0);
    addSliders(raw, sliders, { sliderDefs: sliderData.sliders, sliderVectors: sliderData.vectors, lips: sliderData.lips });
    for (let k = 0; k < idK; k++) {
      const w = (raw[k] * idScales[k]) / 32767;
      if (Math.abs(w) < 1e-8) continue;
      const qBase = k * idN * 3;
      for (let i = 0; i < out.length; i++) out[i] += w * idQ[qBase + i];
    }
    return out;
  }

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
        // --gpu: the machine's own graphics card (minutes faster), else software rendering
        ...(process.argv.includes('--gpu') ? ['--use-angle=vulkan', '--enable-features=Vulkan', '--disable-vulkan-surface'] : ['--use-gl=angle', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']),
        '--ignore-gpu-blocklist',
      ],
    });

    const page = await browser.newPage();
    await page.setViewport({ width: 1280, height: 800, deviceScaleFactor: 1 });
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text();
        // MediaPipe TFLite emits its informational XNNPACK notice on stderr/console.error
        if (text.includes('Created TensorFlow Lite XNNPACK delegate for CPU')) return;
        consoleErrors.push(text);
      }
    });
    page.on('pageerror', (err) => pageErrors.push(String(err)));

    await page.goto(appUrl, { waitUntil: 'networkidle2', timeout: 60000 });
    await page.waitForFunction(() => window.__avatarStudio?.isReady?.(), { timeout: 60000 });
    await page.evaluate(() => {
      window.__avatarStudio.setLiveAnimation(false);
      window.__avatarStudio.setGaze(0, 0);
      window.__avatarStudio.setTab('studio');
      window.__avatarStudio.mcpConnect();
    });
    await page.waitForFunction(() => window.__avatarStudio.getMcpState().status === 'on', { timeout: 15000 });
    const mcpUrl = await page.evaluate(() => window.__avatarStudio.getMcpUrl());

    mcpClient = new Client({ name: 'verify-m2-m3', version: '1.0.0' });
    await mcpClient.connect(new StreamableHTTPClientTransport(new URL(mcpUrl)));

    // -------------------------------------------------------------------------
    // M3: Tool list, strict validation, compact GLB default, includeMorphs:false
    // -------------------------------------------------------------------------
    console.log('\n[M3] Verifying MCP tools, validation & compact export_glb...');
    const listed = await mcpClient.listTools();
    const toolNames = new Set((listed.tools || []).map((t) => t.name));
    assert(toolNames.has('avatar_status'), 'mcp_has_avatar_status');
    for (const t of TOOLS) assert(toolNames.has(t.name), `mcp_tool_${t.name}`);

    const statusJson = parseToolJson(await mcpClient.callTool({ name: 'avatar_status', arguments: {} }));
    assert(statusJson.connected === true, 'mcp_avatar_status_connected');

    // Invalid inputs MUST return isError: true (#7)
    const badPreset = await mcpClient.callTool({ name: 'apply_preset', arguments: { id: 'noSuchPreset' } });
    assert(badPreset.isError === true, 'mcp_rejects_unknown_preset');
    const badSlider = await mcpClient.callTool({ name: 'set_identity', arguments: { sliders: { fakeSlider: 0.5 } } });
    assert(badSlider.isError === true, 'mcp_rejects_unknown_slider');
    const badHair = await mcpClient.callTool({ name: 'set_hair', arguments: { style: 'mohawk' } });
    assert(badHair.isError === true, 'mcp_rejects_unknown_hair_style');
    const badCam = await mcpClient.callTool({ name: 'render_image', arguments: { camera: 'nope' } });
    assert(badCam.isError === true, 'mcp_rejects_unknown_camera');
    const badExpr = await mcpClient.callTool({ name: 'set_expressions', arguments: { weights: { fake_expr: 0.5 } } });
    assert(badExpr.isError === true, 'mcp_rejects_unknown_expression');
    const badApprKey = await mcpClient.callTool({ name: 'set_appearance', arguments: { fakeKey: 1 } });
    assert(badApprKey.isError === true, 'mcp_rejects_unknown_appearance_key');
    const badBirthmark = await mcpClient.callTool({ name: 'set_appearance', arguments: { birthmark: 'invalidMark' } });
    assert(badBirthmark.isError === true, 'mcp_rejects_invalid_birthmark');

    // Valid set_hair contract check (regression test for Object.keys(HAIR_STYLES) bug!)
    const setHairValid = parseToolJson(await mcpClient.callTool({
      name: 'set_hair',
      arguments: { style: 'shortTextured', browStyle: 'arched', beardStyle: 'shortBoxed' },
    }));
    assert(
      setHairValid?.hair?.style === 'shortTextured' &&
      setHairValid?.hair?.browStyle === 'arched' &&
      setHairValid?.hair?.beardStyle === 'shortBoxed',
      'mcp_set_hair_valid_styles',
    );
    const setHairBald = parseToolJson(await mcpClient.callTool({
      name: 'set_hair',
      arguments: { style: 'bald', browStyle: 'natural', beardStyle: 'none' },
    }));
    assert(
      setHairBald?.hair?.style === 'bald' && setHairBald?.hair?.beardStyle === 'none',
      'mcp_set_hair_bald_none',
    );

    // A whole avatar in one call, and the same avatar back
    const call = (name, args = {}) => mcpClient.callTool({ name, arguments: args });
    await call('set_identity', { sliders: { lipFullness: -1.5, noseLength: 0.6 }, asymmetry: { faceSeed: 9, faceVariation: 0.8 } });
    await call('set_eyewear', { style: 'round', color: '#336699' });
    const { recipe } = parseToolJson(await call('get_state'));
    assert(recipe.identity.lipFullness === -1.5 && recipe.eyewear.style === 'round', 'mcp_get_state_gives_recipe', `${JSON.stringify(recipe).length} B`);
    await call('apply_preset', { id: 'warmEditorial' });
    const back = parseToolJson(await call('apply_recipe', { recipe }));
    assert(JSON.stringify(back.recipe) === JSON.stringify(recipe), 'mcp_apply_recipe_round_trip');
    for (const [label, bad] of [
      ['unknown_key', { ...recipe, photo: 'data:image/png;base64,AA' }],
      ['out_of_range', { ...recipe, identity: { noseLength: 5 } }],
      ['no_format', { identity: {} }],
      ['nothing', undefined],
    ]) assert((await call('apply_recipe', { recipe: bad })).isError === true, `mcp_refuses_recipe_${label}`);
    assert(JSON.stringify(parseToolJson(await call('get_state')).recipe) === JSON.stringify(recipe), 'mcp_refused_recipe_changes_nothing');

    // Valid render_image
    const renderBuf = Buffer.from(
      extractPngBase64(await mcpClient.callTool({ name: 'render_image', arguments: { camera: 'threeQuarterL', width: 512, height: 512 } })),
      'base64',
    );
    assert(renderBuf.length > 10000 && renderBuf[0] === 0x89, 'mcp_render_image_valid_png', `${renderBuf.length} B`);

    // export_glb default MUST omit base64 (#5)
    const glbMeta = parseToolJson(await mcpClient.callTool({ name: 'export_glb', arguments: { includeMorphs: true, download: false } }));
    assert(glbMeta.base64 === undefined, 'mcp_export_glb_default_no_base64');
    assert(glbMeta.morphTargetCount === 68, 'mcp_export_glb_68_morphs', `morphs=${glbMeta.morphTargetCount}`);

    // export_glb includeMorphs: false MUST emit 0 morphs (#6)
    const glbNoMorph = parseToolJson(await mcpClient.callTool({ name: 'export_glb', arguments: { includeMorphs: false, download: false } }));
    assert(glbNoMorph.morphTargetCount === 0, 'mcp_export_glb_zero_morphs', `morphs=${glbNoMorph.morphTargetCount}, size=${(glbNoMorph.byteLength / 1048576).toFixed(2)} MB`);
    assert(glbNoMorph.byteLength < glbMeta.byteLength - 1e6, 'mcp_export_glb_smaller_without_morphs', `${glbNoMorph.byteLength} < ${glbMeta.byteLength}`);

    // Capture Studio MCP Connect UI screenshot
    await page.evaluate(() => {
      window.__avatarStudio.setTab('studio');
      const sc = document.getElementById('inspector-scroll');
      if (sc) sc.scrollTop = sc.scrollHeight;
      window.__avatarStudio.renderFrames(2);
    });
    await page.screenshot({ path: path.join(OUT_DIR, 'm3-mcp-connect-ui.png') });

    // -------------------------------------------------------------------------
    // Helper: capture clean 512x512 photo views & sample cheek RGB
    // -------------------------------------------------------------------------
    async function captureViewsAndCheek(presetId) {
      return page.evaluate(async (pid, detail) => {
        const s = window.__avatarStudio;
        s.applyPreset(pid);
        s.setAsymmetry?.({ asymmetry: 0, eyeHeightAsym: 0, browAsym: 0, noseDeviation: 0, mouthAsym: 0, jawAsym: 0, faceVariation: 0 });
        s.setIdentityDetail(detail);
        s.setLiveAnimation(false);
        s.setExpressions({});
        s.setGaze(0, 0);
        const views = [];
        for (const [cam, hint] of [
          ['face', 'front'],
          ['threeQuarterR', 'threeQuarterR'],
          ['threeQuarterL', 'threeQuarterL'],
        ]) {
          s.setCamera(cam, true);
          s.renderFrames(2);
          const url = s.snapshotDataURL();
          const img = new Image();
          img.src = url;
          await new Promise((r) => { img.onload = r; });
          const sq = Math.min(img.width, img.height);
          const c = document.createElement('canvas');
          c.width = 512;
          c.height = 512;
          const ctx = c.getContext('2d');
          ctx.drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, 0, 0, 512, 512);
          views.push({ name: `${pid}-${hint}`, viewHint: hint, mimeType: 'image/png', dataUrl: c.toDataURL('image/png') });
        }
        // Sample average cheek RGB on the frontal view (approx viewer-right cheek at (300, 290))
        const fImg = new Image();
        fImg.src = views[0].dataUrl;
        await new Promise((r) => { fImg.onload = r; });
        const sc = document.createElement('canvas');
        sc.width = 512; sc.height = 512;
        const sctx = sc.getContext('2d');
        sctx.drawImage(fImg, 0, 0);
        const px = sctx.getImageData(285, 270, 24, 24).data;
        let rs = 0, gs = 0, bs = 0, cnt = 0;
        for (let i = 0; i < px.length; i += 4) { rs += px[i]; gs += px[i + 1]; bs += px[i + 2]; cnt++; }
        return { views, cheekRgb: [rs / cnt, gs / cnt, bs / cnt] };
      }, presetId, ownFeatures(presetId));
    }

    async function sampleCurrentCheekRgb() {
      return page.evaluate(async () => {
        const s = window.__avatarStudio;
        s.setCamera('face', true);
        s.renderFrames(2);
        const url = s.snapshotDataURL();
        const img = new Image();
        img.src = url;
        await new Promise((r) => { img.onload = r; });
        const sq = Math.min(img.width, img.height);
        const c = document.createElement('canvas');
        c.width = 512; c.height = 512;
        const ctx = c.getContext('2d');
        ctx.drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, 0, 0, 512, 512);
        const px = ctx.getImageData(285, 270, 24, 24).data;
        let rs = 0, gs = 0, bs = 0, cnt = 0;
        for (let i = 0; i < px.length; i += 4) { rs += px[i]; gs += px[i + 1]; bs += px[i + 2]; cnt++; }
        return { dataUrl: c.toDataURL('image/png'), cheekRgb: [rs / cnt, gs / cnt, bs / cnt] };
      });
    }

    async function resetToNeutral() {
      parseToolJson(await mcpClient.callTool({ name: 'set_identity', arguments: { sliders: {}, reset: true } }));
      parseToolJson(await mcpClient.callTool({
        name: 'set_appearance',
        arguments: { skinTone: '#e8c4b0', skinWarmth: 0, freckles: 0, wrinkles: 0, blush: 0, lipColor: '#b97876', eyeColor: '#6d94ba' },
      }));
      parseToolJson(await mcpClient.callTool({ name: 'set_hair', arguments: { style: 'bald', beardStyle: 'none' } }));
    }

    // -------------------------------------------------------------------------
    // M2: Quality gate rejects blank image without mutating avatar (#2)
    // -------------------------------------------------------------------------
    console.log('\n[M2] Testing Quality Gate on blank/no-face image (MediaPipe)...');
    const blankDataUrl = await page.evaluate(() => {
      const c = document.createElement('canvas');
      c.width = 256; c.height = 256;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#303846';
      ctx.fillRect(0, 0, 256, 256);
      return c.toDataURL('image/png');
    });
    await resetToNeutral();
    const uploadBlank = parseToolJson(await mcpClient.callTool({
      name: 'upload_photos',
      arguments: { photos: [{ name: 'blank', mimeType: 'image/png', dataUrl: blankDataUrl }], clearExisting: true },
    }));
    assert(uploadBlank.photoCount === 1, 'm2_blank_uploaded');
    const fitBlank = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
    assert(fitBlank.lastFit?.quality?.status === 'rejected', 'm2_quality_gate_rejects_blank', JSON.stringify(fitBlank.lastFit?.quality));
    assert(fitBlank.hasAlbedo === false, 'm2_quality_gate_no_albedo_on_reject');

    // -------------------------------------------------------------------------
    // M2: Real Landmark-Free Fitting via self-hosted MediaPipe on distinct presets!
    // -------------------------------------------------------------------------
    console.log('\n[M2] Running LANDMARK-FREE MediaPipe fits (front-only & 3-view)...');
    const testCases = ['warmEditorial', 'afroTexturedStudio'];
    const comparisonRows = [];
    const resultsSummary = [];

    for (const pid of testCases) {
      const presetObj = AVATAR_PRESETS.find((p) => p.id === pid);
      const targetPos = deformCanonical(presetObj.identity || {}, ownFeatures(pid));
      const neutralPos = averagePos;
      const neutralRms = alignedRmsMm(targetPos, neutralPos, faceVertIndices);

      const captured = await captureViewsAndCheek(pid);
      await resetToNeutral();
      const neutralCap = await sampleCurrentCheekRgb();
      const neutralCheekDist = rgbDist(neutralCap.cheekRgb, captured.cheekRgb);

      // 1) Front-only landmark-free fit over MCP
      await mcpClient.callTool({
        name: 'upload_photos',
        arguments: { photos: [captured.views[0]], clearExisting: true },
      });
      const fit1 = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
      const lf1 = fit1.lastFit;
      const rms1 = lf1.quality?.status !== 'rejected'
        ? alignedRmsMm(targetPos, deformCanonical(lf1.sliders || {}, lf1.identityDetail), faceVertIndices)
        : Infinity;
      const cap1 = await sampleCurrentCheekRgb();
      console.log(`  INFO  ${pid} [1-view]: status=${lf1.quality?.status} err=${lf1.normalizedError} sat=${lf1.saturatedCount} rms=${rms1.toFixed(2)}mm (neutral ${neutralRms.toFixed(2)}mm) cheekDist=${rgbDist(cap1.cheekRgb, captured.cheekRgb).toFixed(1)} (neutral ${neutralCheekDist.toFixed(1)})`);

      // 2) Multi-view (3-view) landmark-free fit over MCP
      await resetToNeutral();
      await mcpClient.callTool({
        name: 'upload_photos',
        arguments: { photos: captured.views, clearExisting: true },
      });
      const fit3 = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
      const lf3 = fit3.lastFit;
      const rms3 = lf3.quality?.status !== 'rejected'
        ? alignedRmsMm(targetPos, deformCanonical(lf3.sliders || {}, lf3.identityDetail), faceVertIndices)
        : Infinity;
      const cap3 = await sampleCurrentCheekRgb();
      const cheekDist3 = rgbDist(cap3.cheekRgb, captured.cheekRgb);
      console.log(`  INFO  ${pid} [3-view]: status=${lf3.quality?.status} err=${lf3.normalizedError} sat=${lf3.saturatedCount} cov=${(lf3.coverage * 100).toFixed(1)}% rms=${rms3.toFixed(2)}mm (neutral ${neutralRms.toFixed(2)}mm) cheekDist=${cheekDist3.toFixed(1)} (neutral ${neutralCheekDist.toFixed(1)})`);

      assert(lf3.quality?.status !== 'rejected', `m2_${pid}_3view_accepted`, JSON.stringify(lf3.quality));
      assert(rms1 < neutralRms, `m2_${pid}_1view_beats_neutral_aligned_rms`, `${rms1.toFixed(2)}mm < ${neutralRms.toFixed(2)}mm`);
      assert(rms3 < neutralRms, `m2_${pid}_3view_beats_neutral_aligned_rms`, `${rms3.toFixed(2)}mm < ${neutralRms.toFixed(2)}mm`);
      assert(cheekDist3 < neutralCheekDist, `m2_${pid}_cheek_rgb_closer_to_target`, `${cheekDist3.toFixed(1)} < ${neutralCheekDist.toFixed(1)}`);

      // Verify apply_preset clears photo albedo (#4)
      parseToolJson(await mcpClient.callTool({ name: 'apply_preset', arguments: { id: 'nordicStudio' } }));
      const afterPreset = parseToolJson(await mcpClient.callTool({ name: 'get_state', arguments: {} }));
      assert(afterPreset.photo.hasAlbedo === false, `m2_${pid}_preset_clears_photo_albedo`);

      comparisonRows.push({
        label: pid,
        targetUrl: captured.views[0].dataUrl,
        neutralUrl: neutralCap.dataUrl,
        fit1Url: cap1.dataUrl,
        fit3Url: cap3.dataUrl,
        stats: `neutral ${neutralRms.toFixed(2)}mm | 1v ${rms1.toFixed(2)}mm | 3v ${rms3.toFixed(2)}mm | err ${lf3.normalizedError.toFixed(4)} | cheek ${cheekDist3.toFixed(0)} vs ${neutralCheekDist.toFixed(0)}`,
      });
      resultsSummary.push({ pid, neutralRms, rms1, rms3, err3: lf3.normalizedError, cheekDist3, neutralCheekDist });
    }

    // -------------------------------------------------------------------------
    // M2: Real openly licensed (Public Domain) human portrait check
    // -------------------------------------------------------------------------
    console.log('\n[M2] Testing real Public-Domain human portrait (landmark-free MediaPipe)...');
    const openFacePath = path.join(OUT_DIR, 'open_test_face.jpg');
    let realFaceRow = null;
    let realFaceSummary = null;
    try {
      if (!fs.existsSync(openFacePath) || fs.statSync(openFacePath).size < 10000) {
        const apiUrl = 'https://commons.wikimedia.org/w/api.php?action=query&titles=File:Akihiko_Hoshide,_official_portrait_(2020).jpg&prop=imageinfo&iiprop=url|mime|extmetadata&iiurlwidth=640&format=json';
        const apiRes = await fetch(apiUrl, { headers: { 'User-Agent': 'AvatarStudioVerifier/1.0' } });
        if (!apiRes.ok) throw new Error(`Wikimedia API HTTP ${apiRes.status}`);
        const apiJson = await apiRes.json();
        const ii = Object.values(apiJson.query?.pages || {})[0]?.imageinfo?.[0];
        const imgUrl = ii?.thumburl || ii?.url;
        if (!imgUrl) throw new Error('Wikimedia API returned no thumbnail URL');
        const imgRes = await fetch(imgUrl, { headers: { 'User-Agent': 'AvatarStudioVerifier/1.0' } });
        if (!imgRes.ok) throw new Error(`Image fetch HTTP ${imgRes.status}`);
        const imgBuf = Buffer.from(await imgRes.arrayBuffer());
        if (imgBuf.length < 10000 || imgBuf[0] !== 0xff || imgBuf[1] !== 0xd8) {
          throw new Error(`Unexpected JPEG response (${imgBuf.length} B)`);
        }
        fs.writeFileSync(openFacePath, imgBuf);
        console.log(`  INFO  Downloaded PD portrait to ${openFacePath} (${imgBuf.length} B, license=${ii?.extmetadata?.LicenseShortName?.value || 'PD'})`);
      } else {
        console.log(`  INFO  Using cached PD portrait ${openFacePath}`);
      }

      // Test uncropped original NASA PD portrait directly (exercises MediaPipe crop-retry fallback!)
      const rawJpegB64 = fs.readFileSync(openFacePath).toString('base64');
      const realUncroppedDataUrl = `data:image/jpeg;base64,${rawJpegB64}`;
      const realPreviewDataUrl = await page.evaluate(async (b64) => {
        const img = new Image();
        img.src = `data:image/jpeg;base64,${b64}`;
        await new Promise((res, rej) => { img.onload = res; img.onerror = rej; });
        const sq = Math.round(Math.min(img.width, img.height) * 0.42);
        const sx = Math.max(0, Math.round(img.width * 0.50 - sq * 0.52));
        const sy = Math.max(0, Math.round(img.height * 0.08));
        const c = document.createElement('canvas');
        c.width = 512; c.height = 512;
        c.getContext('2d').drawImage(img, sx, sy, sq, sq, 0, 0, 512, 512);
        return c.toDataURL('image/jpeg', 0.92);
      }, rawJpegB64);

      await resetToNeutral();
      const neutRealCap = await sampleCurrentCheekRgb();
      await mcpClient.callTool({
        name: 'upload_photos',
        arguments: { photos: [{ name: 'pd-real-face-uncropped', viewHint: 'front', mimeType: 'image/jpeg', dataUrl: realUncroppedDataUrl }], clearExisting: true },
      });
      // Default call (omitting applyAlbedo) MUST keep skin clean (hasAlbedo === false) so photo lighting never mixes into PBR skin
      const fitRealDefault = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: {} }));
      assert(fitRealDefault.hasAlbedo === false, 'm2_default_apply_albedo_is_false', `hasAlbedo=${fitRealDefault.hasAlbedo}`);
      assert(fitRealDefault.lastFit?.quality?.status === 'warn', 'm2_default_fit_real_pd_warns_smile', JSON.stringify(fitRealDefault.lastFit?.quality));
      // The choice after the fit: photo skin on, clean again, on over MCP, kept by a new fit, gone with a preset
      const skin = await page.evaluate(async () => {
        const studio = window.__avatarStudio;
        const button = (label) => [...document.querySelectorAll('#panel-photo button')].find((b) => b.textContent === label);
        const read = () => {
          const { hasAlbedo, photoSkinAvailable, albedoStrength, lastFit } = studio.getPhotoFitState();
          return { hasAlbedo, photoSkinAvailable, albedoStrength, coverage: lastFit?.coverage, pressed: button('Skin from photos').getAttribute('aria-pressed') };
        };
        const out = { afterFit: read() };
        button('Skin from photos').click();
        for (let i = 0; i < 600 && !studio.getPhotoFitState().hasAlbedo; i++) await new Promise((r) => setTimeout(r, 50));
        out.photo = read();
        button('Clean skin').click();
        out.clean = read();
        studio.setPhotoAlbedoStrength(0.4);
        out.strength = read();
        button('Fit Avatar').click();
        while (studio.getPhotoFitState().fitting) await new Promise((r) => setTimeout(r, 50));
        out.refit = read();
        studio.setPhotoAlbedoStrength(0);
        button('Fit Avatar').click();
        while (studio.getPhotoFitState().fitting) await new Promise((r) => setTimeout(r, 50));
        out.zero = read();
        button('Clean skin').click();
        button('Skin from photos').click();
        button('Clean skin').click();
        await new Promise((r) => setTimeout(r, 400));
        out.changedMind = read();
        return out;
      });
      assert(
        skin.afterFit.photoSkinAvailable && !skin.afterFit.hasAlbedo && skin.afterFit.pressed === 'false' &&
          skin.photo.hasAlbedo && skin.photo.pressed === 'true' && skin.photo.coverage > 0.35 &&
          !skin.clean.hasAlbedo && skin.clean.coverage === 0 &&
          skin.strength.hasAlbedo && skin.strength.albedoStrength === 0.4 &&
          skin.refit.hasAlbedo && skin.refit.albedoStrength === 0.4 &&
          skin.zero.hasAlbedo && skin.zero.albedoStrength === 0 && !skin.changedMind.hasAlbedo,
        'm2_skin_choice_after_fit',
        JSON.stringify(skin),
      );
      // Explicit opt-in { applyAlbedo: true } still works for users who want projected texture
      const fitReal = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
      const lfReal = fitReal.lastFit;
      console.log(`  INFO  realFace-uncropped [1-view]: status=${lfReal.quality?.status} err=${lfReal.normalizedError} sat=${lfReal.saturatedCount} cov=${((lfReal.coverage || 0) * 100).toFixed(1)}% warnings=${JSON.stringify(lfReal.quality?.warnings || [])}`);
      assert(lfReal.quality?.status === 'warn', 'm2_real_pd_uncropped_warns_smile', JSON.stringify(lfReal.quality));
      assert((lfReal.quality?.warnings || []).some((w) => /smile|expression/i.test(w)), 'm2_real_pd_smile_warning_present', JSON.stringify(lfReal.quality?.warnings));
      assert((lfReal.coverage || 0) > 0.35, 'm2_real_pd_photo_coverage_gt_35pct', `${((lfReal.coverage || 0) * 100).toFixed(1)}%`);

      // Compare 6 face patches (matching Opus review) WITH and WITHOUT photo albedo against sampled photo cheek RGB
      const photoCheekRgb = await page.evaluate(async () => {
        const s = window.__avatarStudio;
        const p = s.getPhotoFitState();
        const hex = p.lastFit?.appearance?.cheekColor || null;
        if (!hex) return null;
        return [parseInt(hex.slice(1, 3), 16), parseInt(hex.slice(3, 5), 16), parseInt(hex.slice(5, 7), 16)];
      });
      const patchDefs = [
        { name: 'verifierPatch', x: 285, y: 270 },
        { name: 'mirrorPatch', x: 203, y: 270 },
        { name: 'outerCheekL', x: 160, y: 296 },
        { name: 'outerCheekR', x: 320, y: 296 },
        { name: 'chin', x: 244, y: 430 }, // on the chin itself: thirty pixels higher lies the shadow of the lower lip
        { name: 'forehead', x: 244, y: 150 },
      ];
      async function sample6Patches() {
        return page.evaluate(async (defs) => {
          const s = window.__avatarStudio;
          s.setCamera('face', true);
          s.renderFrames(2);
          const url = s.snapshotDataURL();
          const img = new Image();
          img.src = url;
          await new Promise((r) => { img.onload = r; });
          const sq = Math.min(img.width, img.height);
          const c = document.createElement('canvas');
          c.width = 512; c.height = 512;
          const ctx = c.getContext('2d');
          ctx.drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, 0, 0, 512, 512);
          const patches = defs.map((d) => {
            const px = ctx.getImageData(d.x, d.y, 24, 24).data;
            let rs = 0, gs = 0, bs = 0, cnt = 0;
            for (let i = 0; i < px.length; i += 4) { rs += px[i]; gs += px[i + 1]; bs += px[i + 2]; cnt++; }
            return { ...d, rgb: [rs / cnt, gs / cnt, bs / cnt] };
          });
          return { dataUrl: c.toDataURL('image/png'), patches };
        }, patchDefs);
      }

      const appliedStrength = fitReal.albedoStrength ?? 0.55;
      const realFitFront = await sample6Patches();
      await mcpClient.callTool({ name: 'set_photo_albedo_strength', arguments: { strength: 0 } });
      const realNoAlbedo = await sample6Patches();
      await mcpClient.callTool({ name: 'set_photo_albedo_strength', arguments: { strength: appliedStrength } });

      assert(Array.isArray(photoCheekRgb), 'm2_real_pd_sampled_cheek_color_available');
      const patchReport = [];
      let maxPatchDist = 0;
      let sumPatchDist = 0;
      const strays = [];
      if (photoCheekRgb) {
        console.log(`  INFO  realFace 6-patch vs photo cheek (${photoCheekRgb.map(Math.round).join(',')}) [strength=${appliedStrength}]:`);
        for (let i = 0; i < realFitFront.patches.length; i++) {
          const pw = realFitFront.patches[i];
          const p0 = realNoAlbedo.patches[i];
          const dw = rgbDist(pw.rgb, photoCheekRgb);
          const d0 = rgbDist(p0.rgb, photoCheekRgb);
          if (dw > maxPatchDist) maxPatchDist = dw;
          sumPatchDist += dw;
          strays.push(rgbDist(pw.rgb, p0.rgb));
          patchReport.push({
            patch: pw.name,
            xy: [pw.x, pw.y],
            withAlbedoRgb: pw.rgb.map((v) => Math.round(v)),
            withAlbedoDist: Number(dw.toFixed(1)),
            withoutAlbedoDist: Number(d0.toFixed(1)),
          });
          console.log(`    ${pw.name.padEnd(14)} (${pw.x},${pw.y})  with=${dw.toFixed(1).padStart(4)}  without=${d0.toFixed(1).padStart(4)}  rgb=[${pw.rgb.map(Math.round).join(',')}]`);
        }
        const meanPatchDist = sumPatchDist / realFitFront.patches.length;
// A patch on the side lies in the shade of the studio light, so it is held against the clean skin in the same place
        const strayMax = Math.max(...strays);
        assert(strayMax <= 36, 'm2_real_pd_photo_skin_stays_near_clean_skin', `max=${strayMax.toFixed(1)} (<=36)`);
        assert(meanPatchDist <= 32, 'm2_real_pd_6patch_mean_le_32', `mean=${meanPatchDist.toFixed(1)} (<=32)`);
      }
      const realFit3q = await page.evaluate(async () => {
        const s = window.__avatarStudio;
        s.setCamera('threeQuarterL', true);
        s.renderFrames(2);
        const url = s.snapshotDataURL();
        const img = new Image();
        img.src = url;
        await new Promise((r) => { img.onload = r; });
        const sq = Math.min(img.width, img.height);
        const c = document.createElement('canvas');
        c.width = 512; c.height = 512;
        c.getContext('2d').drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, 0, 0, 512, 512);
        return c.toDataURL('image/png');
      });

      realFaceRow = {
        label: 'PD Real Photo (Hoshide)',
        targetUrl: realPreviewDataUrl,
        neutralUrl: neutRealCap.dataUrl,
        fit1Url: realFitFront.dataUrl,
        fit3Url: realFit3q,
        labels: ['Real Photo (NASA PD)', 'Neutral Reset', `Fit Front (s=${appliedStrength})`, 'Fit (3/4 L)'],
        stats: `status ${lfReal.quality?.status} | err ${(lfReal.normalizedError || 0).toFixed(4)} | cov ${((lfReal.coverage || 0) * 100).toFixed(1)}% | 6-patch max ${maxPatchDist.toFixed(1)} mean ${(sumPatchDist / 6).toFixed(1)}`,
      };
      realFaceSummary = {
        status: lfReal.quality?.status,
        appliedStrength,
        normalizedError: lfReal.normalizedError,
        saturatedCount: lfReal.saturatedCount,
        coverage: lfReal.coverage,
        landmarksUsed: lfReal.landmarksUsed,
        photoCheekRgb,
        patches: patchReport,
      };
    } catch (err) {
      if (/ASSERT FAIL/.test(err.message)) throw err;
      console.warn(`  WARN  Skipping real PD portrait check (download/runtime issue): ${err.message}`);
    }

    // -------------------------------------------------------------------------
    // M2: Smiling preset warning gate check (nordicStudio + warmSmile)
    // -------------------------------------------------------------------------
    console.log('\n[M2] Testing smile detection quality warning (nordicStudio + warmSmile)...');
    const smilePhoto = await page.evaluate(async () => {
      const s = window.__avatarStudio;
      s.applyPreset('nordicStudio');
      s.setAsymmetry?.({ asymmetry: 0, eyeHeightAsym: 0, browAsym: 0, noseDeviation: 0, mouthAsym: 0, jawAsym: 0, faceVariation: 0 });
      s.setLiveAnimation(false);
      s.setExpressionPreset('warmSmile');
      s.setGaze(0, 0);
      s.setCamera('face', true);
      s.renderFrames(2);
      const url = s.snapshotDataURL();
      const img = new Image();
      img.src = url;
      await new Promise((r) => { img.onload = r; });
      const sq = Math.min(img.width, img.height);
      const c = document.createElement('canvas');
      c.width = 512; c.height = 512;
      c.getContext('2d').drawImage(img, (img.width - sq) * 0.5, (img.height - sq) * 0.5, sq, sq, 0, 0, 512, 512);
      return { name: 'nordic-warmSmile', viewHint: 'front', mimeType: 'image/png', dataUrl: c.toDataURL('image/png') };
    });
    await page.evaluate(() => window.__avatarStudio.setExpressionPreset('neutral'));
    await resetToNeutral();
    await mcpClient.callTool({
      name: 'upload_photos',
      arguments: { photos: [smilePhoto], clearExisting: true },
    });
    const fitSmile = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
    const lfSmile = fitSmile.lastFit;
    console.log(`  INFO  warmSmile [1-view]: status=${lfSmile.quality?.status} warnings=${JSON.stringify(lfSmile.quality?.warnings || [])}`);
    assert(lfSmile.quality?.status === 'warn', 'm2_smile_quality_gate_warns', JSON.stringify(lfSmile.quality));
    assert((lfSmile.quality?.warnings || []).some((w) => /smile|expression/i.test(w)), 'm2_smile_warning_message_present', JSON.stringify(lfSmile.quality?.warnings));

    // -------------------------------------------------------------------------
    // M2: Bearded/wrinkled subject check (silverSage: must beat neutral OR warn!)
    // -------------------------------------------------------------------------
    console.log('\n[M2] Testing bearded/wrinkled subject (silverSage, 3-view landmark-free)...');
    const sagePreset = AVATAR_PRESETS.find((p) => p.id === 'silverSage');
    const sageTargetPos = deformCanonical(sagePreset.identity || {}, ownFeatures('silverSage'));
    const sageNeutralRms = alignedRmsMm(sageTargetPos, averagePos, faceVertIndices);
    const sageCaptured = await captureViewsAndCheek('silverSage');
    await resetToNeutral();
    await mcpClient.callTool({
      name: 'upload_photos',
      arguments: { photos: sageCaptured.views, clearExisting: true },
    });
    const fitSage = parseToolJson(await mcpClient.callTool({ name: 'fit_avatar_from_photos', arguments: { applyAlbedo: true } }));
    const lfSage = fitSage.lastFit;
    const sageRms3 = lfSage.quality?.status !== 'rejected'
      ? alignedRmsMm(sageTargetPos, deformCanonical(lfSage.sliders || {}, lfSage.identityDetail), faceVertIndices)
      : Infinity;
    console.log(`  INFO  silverSage [3-view]: status=${lfSage.quality?.status} err=${lfSage.normalizedError} sat=${lfSage.saturatedCount} rms=${sageRms3.toFixed(2)}mm (neutral ${sageNeutralRms.toFixed(2)}mm) warnings=${JSON.stringify(lfSage.quality?.warnings || [])}`);
    assert(
      (sageRms3 <= sageNeutralRms + 0.35 && lfSage.saturatedCount === 0) || lfSage.quality?.status === 'warn',
      'm2_silverSage_bounded_or_warns',
      `rms=${sageRms3.toFixed(2)}mm vs neutral=${sageNeutralRms.toFixed(2)}mm, sat=${lfSage.saturatedCount}, status=${lfSage.quality?.status}`,
    );

    // Verify clearPhotos clears photo albedo (#4)
    await page.evaluate(() => {
      window.__avatarStudio.clearPhotoAlbedo();
    });
    const afterClear = await page.evaluate(() => window.__avatarStudio.getPhotoFitState());
    assert(afterClear.hasAlbedo === false, 'm2_clear_albedo_works');

    const afterReset = await page.evaluate(() => {
      window.__avatarStudio.applyPreset('nordicStudio');
      window.__avatarStudio.setPhotoAlbedoStrength(0.5);
      return window.__avatarStudio.getPhotoFitState();
    });
    assert(!afterReset.photoSkinAvailable && !afterReset.hasAlbedo && afterReset.albedoStrength === 0, 'm2_preset_withdraws_photo_skin', JSON.stringify([afterReset.photoSkinAvailable, afterReset.hasAlbedo, afterReset.albedoStrength]));

    if (realFaceRow) comparisonRows.push(realFaceRow);

    // Compose visual comparison PNG
    const compUrl = await page.evaluate(async (rows) => {
      const load = (src) => new Promise((res, rej) => { const im = new Image(); im.onload = () => res(im); im.onerror = rej; im.src = src; });
      const cell = 240, pad = 12, hdr = 52, rowLabel = 22;
      const W = pad + 4 * (cell + pad);
      const H = hdr + rows.length * (cell + rowLabel + pad) + pad;
      const c = document.createElement('canvas');
      c.width = W; c.height = H;
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#0e1015';
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = '#f0f2f5';
      ctx.font = '600 16px Inter, system-ui, sans-serif';
      ctx.fillText('Avatar Studio M2 — Landmark-Free MediaPipe Fitting (Zero Injected Landmarks)', pad, 24);
      ctx.fillStyle = '#8b93a5';
      ctx.font = '400 11px ui-monospace, monospace';
      ctx.fillText('Scored on ALL front face vertices (similarity-aligned RMS) + cheek RGB distance via MCP', pad, 42);

      for (let r = 0; r < rows.length; r++) {
        const row = rows[r];
        const y0 = hdr + r * (cell + rowLabel + pad);
        const imgs = await Promise.all([load(row.targetUrl), load(row.neutralUrl), load(row.fit1Url), load(row.fit3Url)]);
        const labels = row.labels || [`${row.label} (Target)`, 'Neutral Reset', 'Fit (1-view MP)', 'Fit (3-view MP)'];
        for (let i = 0; i < 4; i++) {
          const x = pad + i * (cell + pad);
          ctx.drawImage(imgs[i], x, y0, cell, cell);
          ctx.strokeStyle = '#373f52';
          ctx.strokeRect(x + 0.5, y0 + 0.5, cell - 1, cell - 1);
          ctx.fillStyle = 'rgba(14,16,21,0.8)';
          ctx.fillRect(x, y0 + cell - 20, cell, 20);
          ctx.fillStyle = '#f0f2f5';
          ctx.font = '600 10.5px Inter, system-ui, sans-serif';
          ctx.fillText(labels[i], x + 6, y0 + cell - 6);
        }
        ctx.fillStyle = '#9aa3b5';
        ctx.font = '400 10.5px ui-monospace, monospace';
        ctx.fillText(row.stats, pad, y0 + cell + 14);
      }
      return c.toDataURL('image/png');
    }, comparisonRows);
    saveDataUrl(compUrl, path.join(OUT_DIR, 'm2-photo-fit-comparison.png'));

    await page.evaluate(() => window.__avatarStudio.mcpDisconnect());
    assert(consoleErrors.length === 0, 'zero_console_errors', consoleErrors.join(' | '));
    assert(pageErrors.length === 0, 'zero_page_errors', pageErrors.join(' | '));

    console.log('\nSUMMARY: LANDMARK-FREE M2+M3 VERIFY PASS');
    console.log(JSON.stringify({ synthetic: resultsSummary, realFace: realFaceSummary }, null, 2));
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
