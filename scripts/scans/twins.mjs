// Draws heads of the rig from given cameras in light as even as the scanner's dome, for twins.py:
//   node scripts/scans/twins.mjs spec.json      spec: { w, h, bare, env, side, tiles: [{ detail, look, hair, expr, pos, target, mm, file }] }
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import puppeteer from 'puppeteer-core';
import { build } from 'vite';
import { skinFromControls } from '../../src/render/skinComposer.js';

const spec = JSON.parse(fs.readFileSync(process.argv[2]));
const app = path.resolve('tmp/twins/app');
// The studio with its scene within reach
await build({
  configFile: false, base: './', logLevel: 'error', build: { outDir: app, emptyOutDir: true, target: 'es2022' },
  plugins: [{ name: 'within-reach', enforce: 'pre', transform: (code, id) => (id.endsWith('/src/main.js')
    ? code.replace('window.__avatarStudio = {', 'window.__avatarStudio = { _cam: studioCam, _scene: studioScene.scene, _renderer: studioScene.renderer, _THREE: THREE,') : undefined) }],
});
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css', '.json': 'application/json' };
const server = http.createServer((q, r) => {
  const file = path.join(app, q.url.split('?')[0].replace(/\/$/, '/index.html'));
  if (!file.startsWith(app) || !fs.existsSync(file)) { r.writeHead(404); r.end(); return; }
  r.writeHead(200, { 'Content-Type': TYPES[path.extname(file)] || 'application/octet-stream' }); fs.createReadStream(file).pipe(r);
});
await new Promise((done) => server.listen(0, '127.0.0.1', done));
const standard = JSON.parse(fs.readFileSync('public/assets/skin/skin.json')).controls, names = Object.keys(standard);
for (const t of spec.tiles) {
  const { skin, ...rest } = t.look;
  t.look = { ...skinFromControls(Object.fromEntries(names.map((k, i) => [k, skin[i]])), skin.slice(names.length), standard),
    freckles: 0, ageSpots: 0, moles: 0, blemishes: 0, wrinkles: 0.2, stubble: 0, ...rest };
}

let browser;
try {
  browser = await puppeteer.launch({ executablePath: '/usr/bin/chromium', headless: true,
    args: ['--no-sandbox', '--disable-vulkan-surface', '--use-angle=vulkan', '--enable-features=Vulkan', '--ignore-gpu-blocklist', '--enable-gpu'] });
  const page = await browser.newPage();
  page.on('pageerror', (e) => console.error(e.message));
  await page.setViewport({ width: spec.w + 380, height: spec.h });
  await page.goto(`http://127.0.0.1:${server.address().port}/`, { waitUntil: 'load' });
  await page.waitForFunction(() => window.__avatarStudio?.setHair, { timeout: 20000 });
  for (const t of spec.tiles) {
    const png = await page.evaluate(async (t, { w, h, bare, env, side }) => {
      const s = window.__avatarStudio, THREE = s._THREE, scene = s._scene, renderer = s._renderer, cam = s._cam;
      const { sliders } = await (await fetch('assets/semantic_sliders.json')).json();
      s.setLiveAnimation(false); s.applyPreset('nordicStudio');
      s.setSemanticSliders(Object.fromEntries(sliders.map((x) => [x.id, 0]))); s.setAsymmetry({ asymmetry: 0, faceVariation: 0 });
      s.setIdentityDetail(t.detail); s.setAppearance(t.look); s.setHair({ style: 'bald', beardStyle: 'none', ...t.hair });
      await s.waitForHairReady(); s.setExpressionPreset('neutral'); s.setExpressions(t.expr || {}); s.setGaze(0, 0); s.setCamera('bust', true);
      cam.controls.minDistance = 0.05; cam.persp.position.set(...t.pos); cam.controls.target.set(...t.target);
      cam.controls.dispatchEvent({ type: 'start' }); cam.controls.update();
      const canvas = document.getElementById('studio-canvas'), k = Math.max(w / canvas.width, h / canvas.height);
      cam.persp.zoom = (2 * Math.tan((cam.persp.fov * Math.PI) / 360) * Math.hypot(...t.pos.map((v, i) => v - t.target[i]))) / ((t.mm / 1000) * canvas.height * k / h);
      cam.persp.updateProjectionMatrix();
      // The dome: a little brighter from the front, from above and from one side, and nothing else
      renderer.toneMapping = THREE.NoToneMapping; renderer.toneMappingExposure = 1;
      scene.traverse((o) => { if (o.isLight) o.intensity = 0; if (bare && /^(eyebrows|eyelashes|lashShadow)$/.test(o.name)) o.visible = false; });
      if (!window.dome) {
        const sky = new THREE.Scene();
        sky.add(new THREE.Mesh(new THREE.SphereGeometry(20, 32, 20), new THREE.ShaderMaterial({ side: THREE.BackSide, toneMapped: false,
          vertexShader: 'varying vec3 d; void main() { d = normalize(position); gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
          fragmentShader: `varying vec3 d; void main() { gl_FragColor = vec4(vec3(1.0, 0.985, 0.96) * (0.75 + 0.45 * smoothstep(-0.4, 0.9, d.z) + 0.30 * d.y + ${side.toFixed(3)} * d.x), 1.0); }` })));
        window.dome = new THREE.PMREMGenerator(renderer).fromScene(sky, 0, 0.1, 100).texture;
      }
      scene.environment = window.dome; scene.environmentIntensity = env;
      s.renderFrames(4);
      if (canvas.getContext('webgl2').isContextLost()) throw Error('WebGL context lost');
      const o = document.createElement('canvas'); o.width = w; o.height = h;
      o.getContext('2d').drawImage(canvas, (w - canvas.width * k) / 2, (h - canvas.height * k) / 2, canvas.width * k, canvas.height * k);
      return o.toDataURL('image/png').split(',')[1];
    }, t, spec);
    fs.writeFileSync(t.file, Buffer.from(png, 'base64'));
  }
} finally {
  await browser?.close();
  server.close();
}
