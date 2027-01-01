/** Checks avatar recipes in an open studio (used by verify.mjs): there and back, by file and by list, on desktop and phone. */
import fs from 'node:fs';
import path from 'node:path';
import { TOOLS } from '../src/api/schema.js';
import { findProblem } from '../src/api/validate.js';

// Something in every part, so that a setting left out of the recipes shows
const CHANGES = `
  s.setSemanticSliders({ jawWidth: 0.7, noseLength: 0.6, lipFullness: -1.4, lipBow: 0.6, philtrum: -0.4, lidFold: -0.8, age: 0.5 });
  s.setIdentityDetail(Array.from({ length: 64 }, (_, k) => Math.sin(k * 1.7)));
  s.setAsymmetry({ faceSeed: 44, faceVariation: 0.9, mouthAsym: 0.5 });
  s.setAppearance({ skinTone: 0.55, freckles: 0.6, wrinkles: 0.5, eyeColor: '#33aa66', eyeCenterColor: '#aa7733', lipOpacity: 0.5, lipColor: '#aa3355', eyeliner: 0.4,
    skinDetail: Array.from({ length: 29 }, (_, k) => Math.cos(k)), skinMarks: [{ x: 0.03, y: 0.25, z: 0.118, radius: 0.0025, color: '#2b1912', opacity: 0.85 }], collarColor: '#552222' });
  s.setHair({ style: 'mediumWavy', color: '#884422', gray: 0.3, density: 1.2, browStyle: 'thick', browColor: '#442211', browShape: [-2, 0, 1], browSpacing: -0.6, beardStyle: 'goatee', beardColor: '#663311' });
  s.setEyewear({ style: 'classic', color: '#224488', metalness: 0.2, height: 0.2 });
  s.setStudio({ lightingPreset: 'rembrandt' });
  s.setStudio({ backdropColor: '#334455', exposure: 1.3, keyElevation: 2, envIntensity: 0.9 });
  s.setExpressionPreset('laugh');`;

export async function checkRecipes(page, { assertCheck, snap, outDir }) {
  const dir = path.join(outDir, 'recipes');
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
  const cdp = await page.createCDPSession();
  await cdp.send('Browser.setDownloadBehavior', { behavior: 'allow', downloadPath: dir });

  const picture = () => page.evaluate(async () => {
    const s = window.__avatarStudio;
    await s.waitForHairReady();
    s.setCamera('bust', true);
    s.renderFrames(3);
    return s.snapshotDataURL();
  });
  // Mean difference in levels of 255
  const difference = (a, b) => page.evaluate(async (urls) => {
    const [x, y] = await Promise.all(urls.map(async (url) => {
      const image = new Image();
      image.src = url;
      await image.decode();
      const c = new OffscreenCanvas(image.width, image.height).getContext('2d');
      c.drawImage(image, 0, 0);
      return c.getImageData(0, 0, image.width, image.height).data;
    }));
    let sum = 0;
    for (let i = 0; i < x.length; i++) sum += Math.abs(x[i] - y[i]);
    return Number((sum / x.length).toFixed(4));
  }, [a, b]);
  const recipe = () => page.evaluate(() => JSON.stringify(window.__avatarStudio.getRecipe('Prov Åsa')));
  const click = (label) => page.evaluate((text) => {
    [...document.querySelectorAll('#panel-studio button')].find((b) => b.textContent === text || b.getAttribute('aria-label') === text).click();
  }, label);
  const toast = async (text) => {
    await page.waitForFunction((t) => [...document.querySelectorAll('.toast')].some((n) => n.textContent.includes(t)), { timeout: 15000 }, text);
    return page.evaluate(() => { const all = [...document.querySelectorAll('.toast')]; const said = all.at(-1).textContent; all.forEach((n) => n.remove()); return said; });
  };

  await page.evaluate(() => {
    localStorage.removeItem('avatar-studio.recipes.v1');
    window.__avatarStudio.setLiveAnimation(false);
  });

  // Everything changed: saved, exported, another preset, imported and loaded
  await page.evaluate(`{ const s = window.__avatarStudio; s.applyPreset('silverSage'); ${CHANGES} s.setTab('studio'); }`);
  const [before, pictureBefore] = [await recipe(), await picture()];
  await page.type('#panel-studio .text-input', 'Prov Åsa');
  await click('Save');
  await toast('Saved "Prov Åsa"');
  await click('Export JSON');
  await toast('Exported');
  const file = path.join(dir, 'avatar-recipe-prov-åsa.json');
  for (let i = 0; i < 50 && !fs.existsSync(file); i++) await new Promise((r) => setTimeout(r, 100));
  const text = fs.readFileSync(file, 'utf8');
  assertCheck('recipe_file_is_settings_only', JSON.stringify(JSON.parse(text)) === before && !/data:|https?:|blob:/.test(text), { bytes: text.length });

  const other = () => page.evaluate(() => { window.__avatarStudio.applyPreset('eastAsianPortrait'); window.__avatarStudio.setExpressionPreset('neutral'); });
  await other();
  const pictureOther = await picture();
  const upload = async (name) => (await page.$('#panel-studio input[type=file]')).uploadFile(path.join(dir, name));
  await upload(path.basename(file));
  await toast('Loaded "Prov Åsa"');
  const byFile = { same: (await recipe()) === before, difference: await difference(pictureBefore, await picture()), fromOther: await difference(pictureBefore, pictureOther) };
  assertCheck('recipe_import_brings_avatar_back', byFile.same && byFile.difference < 0.05 && byFile.fromOther > 5, byFile);

  await other();
  await click('Load');
  await toast('Loaded "Prov Åsa"');
  const byList = { same: (await recipe()) === before, difference: await difference(pictureBefore, await picture()) };
  assertCheck('recipe_load_brings_avatar_back', byList.same && byList.difference < 0.05, byList);
  await snap('desktop-recipes.png');

  // Bad files say what is wrong and change nothing
  const good = JSON.parse(text);
  const bad = {
    'broken.json': ['{"format": ', 'not a JSON file'],
    'other.json': ['{"version":1,"expressions":[]}', 'not an avatar recipe'],
    'newer.json': [JSON.stringify({ ...good, version: 99 }), 'newer version'],
    'unknown.json': [JSON.stringify({ ...good, hair: { ...good.hair, wig: 1 } }), '"hair.wig"'],
    'range.json': [JSON.stringify({ ...good, appearance: { skinTone: 7 } }), '"appearance.skinTone"'],
    'text.json': [JSON.stringify({ ...good, studio: { exposure: '1' } }), '"studio.exposure"'],
    'photo.json': [JSON.stringify({ ...good, photo: 'data:image/png;base64,AAAA' }), '"photo"'],
    'proto.json': ['{"format":"avatar-studio-recipe","version":1,"identity":{"__proto__":{"a":1}}}', '__proto__'],
  };
  const said = {};
  for (const [name, [content, expected]] of Object.entries(bad)) {
    fs.writeFileSync(path.join(dir, name), content);
    await upload(name);
    said[name] = await toast(expected).catch(() => null);
  }
  assertCheck('recipe_bad_files_refused', Object.values(said).every(Boolean) && (await recipe()) === before, { said });

  // A recipe of version 1 still loads: more numbers of detail (the last says it keeps its mouth), and the gender slider on today's scale
  fs.writeFileSync(path.join(dir, 'old.json'), JSON.stringify({ format: good.format, version: 1, name: 'Old', identity: { gender: -0.3 }, identityDetail: Array(64).fill(0.1) }));
  await upload('old.json');
  await toast('Loaded "Old"');
  const old = JSON.parse(await recipe());
  assertCheck('recipe_of_version_1_loads', old.version === 4 && old.identity.gender === -0.6 && old.identityDetail?.length === 71 && old.identityDetail[67] === 0 && old.identityDetail[70] === 1,
    { version: old.version, gender: old.identity.gender, detail: old.identityDetail?.length });

  // One of version 2 with a fitted face: what its age slider did to the shape is in the detail now
  fs.writeFileSync(path.join(dir, 'aged.json'), JSON.stringify({ format: good.format, version: 2, name: 'Aged', identity: { age: -0.5 }, identityDetail: Array(68).fill(0) }));
  await upload('aged.json');
  await toast('Loaded "Aged"');
  const aged = JSON.parse(await recipe());
  const moved = Math.hypot(...(aged.identityDetail ?? [0]));
  assertCheck('recipe_of_version_2_keeps_a_fitted_face', aged.version === 4 && !aged.identity.age && moved > 1.8 && moved < 2.3, { age: aged.identity.age, moved: Number(moved.toFixed(2)) });

  // One of version 3: a fitted face keeps the mouth it had, any other gets a bow. And a client that checks an old recipe
  // against the tool's own schema before it sends it must not find fault with it
  const fitted = { format: good.format, version: 3, name: 'Fitted', identity: { gender: 1 }, identityDetail: Array(68).fill(0.1) };
  const mouths = await page.evaluate(async (fitted) => {
    const s = window.__avatarStudio, detail = [];
    for (const recipe of [fitted, { ...fitted, identityDetail: undefined }]) {
      await s.applyRecipe(JSON.parse(JSON.stringify(recipe)));
      detail.push(s.getRecipe('x').identityDetail ?? null);
    }
    return detail;
  }, fitted);
  const tool = TOOLS.find((t) => t.name === 'apply_recipe').inputSchema;
  const fault = (version, length) => findProblem(tool, { recipe: { ...fitted, version, identityDetail: Array(length).fill(0.1) } });
  const faults = [fault(1, 64), fault(2, 68), fault(3, 68)];
  assertCheck('recipe_of_version_3_keeps_a_fitted_mouth', mouths[0]?.length === 71 && mouths[0][70] === 1 && mouths[1] === null && faults.every((f) => f === null) && fault(1, 63) && fault(4, 72), { last: mouths[0]?.at(-1), faults });

  // A file without a name takes that of the file, which may be too long for one
  const { name: _, ...unnamed } = good;
  fs.writeFileSync(path.join(dir, `${'a'.repeat(80)}.json`), JSON.stringify(unnamed));
  await upload(`${'a'.repeat(80)}.json`);
  await toast('Loaded');
  await page.waitForFunction(() => document.querySelector('#panel-studio .text-input').value.startsWith('aaa'), { timeout: 5000 });
  const long = await page.evaluate(async () => {
    const name = document.querySelector('#panel-studio .text-input').value;
    window.__avatarStudio.setAppearance({ skinSeed: 1234567 });
    const seed = window.__avatarStudio.getRecipe(name).appearance.skinSeed;
    return { length: name.length, seed, reads: await window.__avatarStudio.applyRecipe(window.__avatarStudio.getRecipe('b'.repeat(90))) };
  });
  assertCheck('recipe_can_always_be_read_again', long.length === 60 && long.seed === 1234567 && long.reads, long);

  // Every preset looks the same after a trip through its recipe
  const presets = await page.evaluate(() => window.__avatarStudio.getStats().availablePresets);
  const trips = {};
  for (const id of presets) {
    await page.evaluate((p) => { window.__avatarStudio.applyPreset(p); window.__avatarStudio.setExpressionPreset('neutral'); }, id);
    const [saved, first] = [await recipe(), await picture()];
    await page.evaluate(async (json, p) => {
      window.__avatarStudio.applyPreset(p === 'silverSage' ? 'warmEditorial' : 'silverSage');
      await window.__avatarStudio.applyRecipe(json);
    }, saved, id);
    trips[id] = (await recipe()) === saved ? await difference(first, await picture()) : 'settings differ';
  }
  assertCheck('recipe_presets_round_trip', Object.values(trips).every((d) => d < 0.05), { trips });

  // A phone, with a long name; saving over a name and deleting ask first
  await page.setViewport({ width: 390, height: 844, deviceScaleFactor: 2 });
  await page.evaluate(() => {
    window.dispatchEvent(new Event('resize'));
    const input = document.querySelector('#panel-studio .text-input');
    input.value = 'En lång avatarprovnamnsträng utan slut i sidled och ännu mer';
  });
  await click('Save');
  await toast('Saved');
  await click('Save');
  const replaceAsks = await page.evaluate(() => [...document.querySelectorAll('#panel-studio button')].some((b) => b.textContent === 'Replace?'));
  // Loading another avatar takes the question back
  await click('Load');
  await toast('Loaded');
  const backToSave = await page.evaluate(() => ![...document.querySelectorAll('#panel-studio button')].some((b) => b.textContent === 'Replace?'));
  await click('Save');
  await click('Replace?');
  await toast('Updated');
  const phone = await page.evaluate(() => {
    const names = [...document.querySelectorAll('#panel-studio .saved-item')].map((n) => n.firstChild.textContent);
    const { scrollWidth, clientWidth } = document.getElementById('inspector-scroll');
    return { names, overflow: Math.max(document.documentElement.scrollWidth - 390, scrollWidth - clientWidth) };
  });
  assertCheck('recipe_mobile_390_no_overflow', replaceAsks && backToSave && phone.names.length === 2 && phone.overflow <= 0, phone);
  await snap('mobile-390-recipes.png');
  // A held Enter asks, and does not answer
  await page.focus('#panel-studio [aria-label="Delete Prov Åsa"]');
  for (let i = 0; i < 4; i++) await page.keyboard.down('Enter');
  await page.keyboard.up('Enter');
  const asked = await page.evaluate(() => document.querySelectorAll('#panel-studio .saved-item').length);
  await click('Delete Prov Åsa');
  const left = await page.evaluate(() => JSON.parse(localStorage.getItem('avatar-studio.recipes.v1')).recipes.length);
  assertCheck('recipe_delete_asks_first', asked === 2 && left === 1, { asked, left });
  await page.evaluate(() => localStorage.removeItem('avatar-studio.recipes.v1'));
}
