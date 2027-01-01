/** Checks what happens when the files of a hairstyle are slow, missing or broken (used by verify.mjs). Opens a page of its own. */
export async function checkHairLoading(browser, url, { assertCheck }) {
  const page = await browser.newPage();
  try {
    await page.setViewport({ width: 900, height: 700 });
    await page.evaluateOnNewDocument(() => {
      const real = window.fetch, held = {};
      const faults = window.__faults = { 'mustache-rim.bin': 'hold', 'buzz-rim.bin': 'hold', 'curls.bin': 'hold', 'fullBeard-rim.bin': 'hold', 'goatee-rim.bin': 'missing', 'sidePart-rim.bin': 'hold', 'highBun-rim.bin': 'hold', 'lowBun-rim.bin': 'hold' };
      window.fetch = async (...args) => {
        const file = String(args[0]).split('/').pop();
        if (faults[file] === 'hold') await (held[file] ??= Promise.withResolvers()).promise;
        const fault = faults[file];
        if (fault === 'missing') return new Response('', { status: 404 });
        const response = await real(...args);
        if (!fault) return response;
        const bytes = await response.arrayBuffer();
        if (fault === 'pointless') new DataView(bytes).setUint32(8, 0, true); // hairs of no points
        return new Response(fault === 'cut' ? bytes.slice(0, 100) : bytes);
      };
      window.__release = (file, next) => { faults[file] = next; held[file]?.resolve(); };
    });
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => window.__avatarStudio?.setHair, { timeout: 120000 });
    const seen = await page.evaluate(async () => {
      const s = window.__avatarStudio, out = {};
      const pause = (ms) => new Promise((done) => setTimeout(done, ms));
      const within = (promise, ms) => Promise.race([promise, pause(ms).then(() => 'waits')]);
      const missing = async (what) => { for (let i = 0; i < 150 && s.getMissingHair() !== what; i++) await pause(50); return s.getMissingHair(); };
      const toast = async (button) => {
        document.querySelectorAll('.toast').forEach((t) => t.remove());
        [...document.querySelectorAll('button')].find((b) => b.textContent.trim() === button).click();
        for (let i = 0; i < 100; i++) {
          await pause(100);
          const text = [...document.querySelectorAll('.toast')].map((t) => t.textContent).find((t) => /failed|saved|Exported/.test(t));
          if (text) return text;
        }
        return null;
      };
      s.setLiveAnimation(false);

      // Another hairstyle is asked for while the beard loads
      s.setHair({ style: 'bald', beardStyle: 'mustache' });
      const both = s.waitForHairReady();
      await pause(50);
      s.setHair({ style: 'buzz' });
      window.__release('mustache-rim.bin');
      out.onlyHairMissing = await missing('the hairstyle "buzz"');
      out.hairStillLoads = await within(both, 500);
      window.__release('buzz-rim.bin');
      out.bothAreHere = [await within(both, 20000), s.getMissingHair()];

      // A style nobody wants any more is not waited for
      s.setHair({ style: 'curls' });
      const left = s.waitForHairReady();
      await pause(50);
      s.setHair({ style: 'buzz' });
      out.leftBehind = await within(left, 3000);

      // The beard before stays on the face while the next one loads
      const pixels = async (open = 0.8) => {
        s.setExpressions({ jaw_drop: open });
        s.setCamera('mouth', true);
        s.renderFrames(3);
        const image = new Image();
        image.src = s.snapshotDataURL();
        await image.decode();
        const c = new OffscreenCanvas(image.width, image.height).getContext('2d');
        c.drawImage(image, 0, 0);
        s.setExpressions({ jaw_drop: 0 });
        s.renderFrames(2);
        return c.getImageData(0, 0, image.width, image.height).data;
      };
      s.setAppearance({ stubble: 0.9 }); // the same shade on the skin under both
      s.setHair({ beardStyle: 'shortBoxed' });
      out.beard = await within(s.waitForHairReady(), 20000);
      const before = await pixels(), still = await pixels();
      s.setHair({ beardStyle: 'fullBeard' });
      s.renderFrames(2);
      const during = await pixels();
      const apart = (a, b) => a.reduce((sum, v, i) => sum + Math.abs(v - b[i]), 0) / a.length;
      out.beardLeftBehind = [apart(before, still), apart(before, during), apart(before, await pixels(0))];
      window.__release('fullBeard-rim.bin');
      out.nextBeard = await within(s.waitForHairReady(), 20000);

      // No picture and no model with the wrong beard
      s.setHair({ beardStyle: 'goatee' });
      out.missing = await within(s.waitForHairReady(), 20000);
      s.setTab('studio');
      out.toasts = [await toast('Snapshot PNG'), await toast('Export GLB')];

      // The beard comes on a second try, while the hairstyle still loads
      window.__release('goatee-rim.bin');
      s.setHair({ style: 'sidePart' });
      const late = s.waitForHairReady();
      out.beardCame = await missing('the hairstyle "sidePart"');
      window.__release('sidePart-rim.bin');
      out.late = await within(late, 20000);

      window.__release('curls.bin');
      // A broken file leaves nothing behind. All else is loaded first, or what comes in the background is counted too
      for (const { id } of (await (await fetch('./assets/hair/manifest.json')).json()).hair) {
        if (['highBun', 'lowBun'].includes(id)) continue;
        s.setHair({ style: id });
        if ((await within(s.waitForHairReady(), 10000)) !== true) out.notLoaded = id;
      }
      const { verts } = s.getStats();
      out.broken = [];
      for (const [style, fault] of [['highBun', 'cut'], ['lowBun', 'pointless']]) {
        window.__release(`${style}-rim.bin`, fault);
        s.setHair({ style });
        out.broken.push(await within(s.waitForHairReady(), 20000), s.getStats().verts - verts);
      }
      return out;
    });
    const ok = seen.onlyHairMissing === 'the hairstyle "buzz"' && seen.hairStillLoads === 'waits' && seen.bothAreHere[0] === true && seen.bothAreHere[1] === 'the hair'
      && seen.leftBehind === true && seen.beard === true && seen.beardLeftBehind[1] < 0.05 && seen.beardLeftBehind[2] > 1 && seen.nextBeard === true
      && seen.missing === false && seen.toasts.every((t) => t?.includes('failed: the beard "goatee" could not be loaded'))
      && seen.beardCame === 'the hairstyle "sidePart"' && seen.late === true && !seen.notLoaded && String(seen.broken) === 'false,0,false,0';
    assertCheck('slow_missing_and_broken_hair_files', ok, seen);
  } finally {
    await page.close();
  }
}
