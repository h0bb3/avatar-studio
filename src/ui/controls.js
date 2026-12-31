/**
 * Avatar Studio — Docked 5-Tab Inspector UI
 * Clean MetaHuman Creator / CoreCAD style controls with live sync.
 */

import { RECIPE_NAME } from '../api/schema.js';

const FITZPATRICK_TONES = [
  { id: 'I', label: 'I', name: 'Fair Porcelain', value: 0.10, hex: '#f2d3be', undertone: 'cool' },
  { id: 'II', label: 'II', name: 'Light Ivory', value: 0.24, hex: '#e7c1a5', undertone: 'neutral' },
  { id: 'III', label: 'III', name: 'Medium Sand', value: 0.40, hex: '#d3a581', undertone: 'warm' },
  { id: 'IV', label: 'IV', name: 'Golden Olive', value: 0.56, hex: '#b6835c', undertone: 'olive' },
  { id: 'V', label: 'V', name: 'Rich Bronze', value: 0.74, hex: '#895b3c', undertone: 'warm' },
  { id: 'VI', label: 'VI', name: 'Deep Espresso', value: 0.90, hex: '#543522', undertone: 'neutral' },
];

const UNDERTONES = [
  { id: 'warm', label: 'Warm' },
  { id: 'neutral', label: 'Neutral' },
  { id: 'cool', label: 'Cool' },
  { id: 'olive', label: 'Olive' },
];

const EYE_SWATCHES = [
  { label: 'Ice Blue', hex: '#7ba7c9' },
  { label: 'Steel Blue', hex: '#54738e' },
  { label: 'Slate Gray', hex: '#6e7c85' },
  { label: 'Emerald', hex: '#4f7c61' },
  { label: 'Hazel', hex: '#7c6f46' },
  { label: 'Amber', hex: '#9e6b34' },
  { label: 'Warm Brown', hex: '#5d3e28' },
  { label: 'Espresso', hex: '#2f1e14' },
];

const LIP_SWATCHES = [
  { label: 'Natural Rose', hex: '#b56e6b' },
  { label: 'Soft Nude', hex: '#a9746b' },
  { label: 'Coral Peach', hex: '#c76e5e' },
  { label: 'Berry', hex: '#873f52' },
  { label: 'Classic Red', hex: '#9e2f38' },
  { label: 'Plum', hex: '#693445' },
];

const COLLAR_SWATCHES = [
  { label: 'Obsidian', hex: '#1d2028' },
  { label: 'Charcoal', hex: '#30343e' },
  { label: 'Slate', hex: '#3e4756' },
  { label: 'Espresso', hex: '#382c26' },
  { label: 'Navy', hex: '#202b3d' },
  { label: 'Ivory', hex: '#c8c3ba' },
];

const BACKDROP_SWATCHES = [
  { label: 'Void', hex: '#0e1015' },
  { label: 'Studio Slate', hex: '#1a1f29' },
  { label: 'Graphite', hex: '#272a30' },
  { label: 'Warm Charcoal', hex: '#25201c' },
  { label: 'Deep Teal', hex: '#142228' },
  { label: 'Soft Paper', hex: '#b8bcc4' },
];

const IDENTITY_CATEGORY_ORDER = [
  'Identity',
  'Head',
  'Jaw & Chin',
  'Cheeks',
  'Brows & Eyes',
  'Nose',
  'Mouth',
  'Ears',
];

const DEFAULT_LIPSYNC_TEXT =
  'Perhaps my best moment involves moving beyond simple problems.';

const CAMERA_LABELS = [
  { key: 'bust', label: 'Bust' },
  { key: 'face', label: 'Face' },
  { key: 'eyes', label: 'Eyes' },
  { key: 'mouth', label: 'Mouth' },
  { key: 'threeQuarter', label: '3/4' },
  { key: 'profile', label: 'Profile' },
  { key: 'back', label: 'Back' },
];

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'style' && typeof v === 'object') {
      for (const [sk, sv] of Object.entries(v)) {
        if (sk.startsWith('--')) node.style.setProperty(sk, String(sv));
        else node.style[sk] = sv;
      }
    }
    else if (k.startsWith('on') && typeof v === 'function') {
      node.addEventListener(k.slice(2).toLowerCase(), v);
    } else if (v === true) node.setAttribute(k, '');
    else node.setAttribute(k, String(v));
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.appendChild(typeof child === 'string' ? document.createTextNode(child) : child);
  }
  return node;
}

function normalizeEntries(source) {
  if (!source) return [];
  if (Array.isArray(source)) {
    return source.map((item, i) => {
      if (typeof item === 'string') return { id: item, label: humanize(item) };
      return {
        ...item,
        id: item.id ?? item.key ?? item.name ?? String(i),
        label: item.label ?? item.name ?? humanize(item.id ?? String(i)),
      };
    });
  }
  return Object.entries(source).map(([key, val]) => {
    if (typeof val === 'string') return { id: key, label: humanize(key), hex: val };
    return {
      ...val,
      id: val.id ?? key,
      label: val.label ?? val.name ?? humanize(key),
    };
  });
}

function humanize(id) {
  return String(id || '')
    .replace(/[_-]+/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')
    .replace(/\b\w/g, (m) => m.toUpperCase());
}

function normalizeHex(val, fallback = '#888888') {
  if (!val) return fallback;
  const s = String(val).trim();
  if (/^#[0-9a-fA-F]{6}$/.test(s)) return s.toLowerCase();
  if (/^#[0-9a-fA-F]{3}$/.test(s)) {
    return (
      '#' +
      s[1] + s[1] +
      s[2] + s[2] +
      s[3] + s[3]
    ).toLowerCase();
  }
  return fallback;
}

function updateRangeVisual(input, min, max, value, bipolar) {
  const span = max - min || 1;
  const pct = Math.max(0, Math.min(100, ((value - min) / span) * 100));
  input.style.setProperty('--pct', `${pct.toFixed(2)}%`);
  if (bipolar) {
    const zeroPct = Math.max(0, Math.min(100, ((0 - min) / span) * 100));
    input.style.setProperty('--bi-start', `${Math.min(zeroPct, pct).toFixed(2)}%`);
    input.style.setProperty('--bi-end', `${Math.max(zeroPct, pct).toFixed(2)}%`);
  }
}

function createSliderControl({
  label,
  min = 0,
  max = 1,
  step = 0.01,
  value = 0,
  defaultValue = 0,
  bipolar = false,
  minLabel = '',
  maxLabel = '',
  format = null,
  onInput = () => {},
}) {
  const fmt =
    format ||
    ((v) => {
      if (bipolar) return (v > 0.0005 ? '+' : '') + v.toFixed(2);
      return v.toFixed(2);
    });

  const valEl = el('span', { class: 'slider-val' }, fmt(value));
  const input = el('input', {
    type: 'range',
    class: `studio-range${bipolar ? ' is-bipolar' : ''}`,
    min: String(min),
    max: String(max),
    step: String(step),
    value: String(value),
    'aria-label': label,
  });

  const labelEl = el('span', { class: 'slider-label', title: 'Double-click to reset' }, label);

  const applyValue = (num, fire) => {
    const clamped = Math.max(min, Math.min(max, Number.isFinite(num) ? num : defaultValue));
    input.value = String(clamped);
    valEl.textContent = fmt(clamped);
    updateRangeVisual(input, min, max, clamped, bipolar);
    if (fire) onInput(clamped);
  };

  input.addEventListener('input', () => {
    const num = parseFloat(input.value);
    valEl.textContent = fmt(num);
    updateRangeVisual(input, min, max, num, bipolar);
    onInput(num);
  });

  const reset = () => applyValue(defaultValue, true);
  input.addEventListener('dblclick', reset);
  labelEl.addEventListener('dblclick', reset);

  const trackWrap = el(
    'div',
    { class: 'slider-track-wrap' },
    bipolar ? el('span', { class: 'slider-center-tick', 'aria-hidden': 'true' }) : null,
    input,
  );

  const endpoints =
    minLabel || maxLabel
      ? el('div', { class: 'slider-endpoints' }, el('span', {}, minLabel), el('span', {}, maxLabel))
      : null;

  const root = el(
    'div',
    { class: 'slider-control' },
    el('div', { class: 'slider-head' }, labelEl, valEl),
    trackWrap,
    endpoints,
  );

  updateRangeVisual(input, min, max, value, bipolar);

  return {
    root,
    input,
    setValue(v) {
      applyValue(Number(v), false);
    },
    getValue() {
      return parseFloat(input.value);
    },
  };
}

function createToggleRow(label, checked, onChange) {
  const input = el('input', { type: 'checkbox' });
  input.checked = Boolean(checked);
  input.addEventListener('change', () => onChange(input.checked));
  const root = el('label', { class: 'toggle-row' }, el('span', {}, label), input);
  return {
    root,
    input,
    setChecked(v) {
      input.checked = Boolean(v);
    },
  };
}

function createColorPickerRow({ label, value, onChange, extraNode = null }) {
  const hex = normalizeHex(value, '#888888');
  const hexEl = el('span', { class: 'color-hex' }, hex);
  const input = el('input', {
    type: 'color',
    class: 'color-input',
    value: hex,
    'aria-label': label,
  });
  input.addEventListener('input', () => {
    const h = normalizeHex(input.value, hex);
    hexEl.textContent = h;
    onChange(h);
  });
  const root = el(
    'div',
    { class: 'color-row' },
    el('span', { class: 'color-row-label' }, label),
    el('div', { class: 'color-picker-wrap' }, extraNode, hexEl, input),
  );
  return {
    root,
    setValue(v) {
      const h = normalizeHex(v, hex);
      input.value = h;
      hexEl.textContent = h;
    },
  };
}

function createSwatchBar(swatches, onPick) {
  const buttons = new Map();
  const root = el('div', { class: 'swatch-row' });
  for (const s of swatches) {
    const hex = normalizeHex(s.hex || s.color || s.value, '#888888');
    const btn = el('button', {
      type: 'button',
      class: 'swatch',
      title: s.label || s.name || hex,
      'aria-label': s.label || s.name || hex,
      style: { '--swatch': hex },
      onClick: () => onPick(hex, s),
    });
    buttons.set(hex, btn);
    root.appendChild(btn);
  }
  return {
    root,
    setActive(hex) {
      const target = normalizeHex(hex, '');
      for (const [k, btn] of buttons.entries()) {
        btn.classList.toggle('is-active', k === target);
      }
    },
  };
}

function createSection(title, headerRight = null, ...children) {
  return el(
    'div',
    { class: 'section-card' },
    el('div', { class: 'section-header' }, el('h3', { class: 'section-title' }, title), headerRight),
    ...children,
  );
}

export function createStudioUI({
  avatars = [],
  sliders = [],
  expressionNames = [],
  expressionCategories = {},
  expressionLabels = {},
  expressionPresets = [],
  hairStyles = [],
  hairColors = [],
  browStyles = [],
  beardStyles = [],
  eyewearStyles = {},
  lightingPresets = [],
  expressionStore,
  recipeStore,
  initialState,
  callbacks,
}) {
  const appShell = document.getElementById('app-shell');
  const sheetHandle = document.getElementById('sheet-handle');
  const tabBtns = Array.from(document.querySelectorAll('.tab-btn'));
  const panels = {
    identity: document.getElementById('panel-identity'),
    appearance: document.getElementById('panel-appearance'),
    hair: document.getElementById('panel-hair'),
    expressions: document.getElementById('panel-expressions'),
    photo: document.getElementById('panel-photo'),
    studio: document.getElementById('panel-studio'),
  };
  const camPills = Array.from(document.querySelectorAll('.cam-pill'));
  const fpsBadge = document.getElementById('fps-badge');
  const hudSpeaking = document.getElementById('hud-speaking');
  const hudSpeakingLabel = document.getElementById('hud-speaking-label');
  const hudMcp = document.getElementById('hud-mcp');
  const hudMcpLabel = document.getElementById('hud-mcp-label');
  const toastContainer = document.getElementById('toast-container');

  // Registries for live state sync
  const identityPresetCards = new Map();
  const semanticControls = new Map();
  const asymmetryControls = {};
  const appearanceControls = {};
  const hairControls = {};
  const eyewearControls = {};
  const exprPresetChips = new Map();
  const exprSliderControls = new Map();
  const lightingPresetCards = new Map();
  const studioControls = {};
  const studioCameraChips = new Map();
  const focalButtons = new Map();
  const photoUI = {};
  const mcpUI = {};

  let activeTab = 'identity';
  let currentHairHex = normalizeHex(initialState?.hair?.color, '#2e221b');

  // Toast helper
  function toast(message, kind = 'info') {
    const node = el('div', { class: `toast${kind === 'warn' ? ' is-warn' : kind === 'error' ? ' is-error' : ''}` }, message);
    toastContainer.appendChild(node);
    window.setTimeout(() => {
      node.style.opacity = '0';
      node.style.transition = 'opacity 180ms ease';
      window.setTimeout(() => node.remove(), 200);
    }, 2400);
  }

  // Mobile sheet height toggle
  if (sheetHandle && appShell) {
    sheetHandle.addEventListener('click', () => {
      const expanded = appShell.classList.toggle('is-sheet-expanded');
      sheetHandle.setAttribute('aria-expanded', String(expanded));
      window.setTimeout(() => window.dispatchEvent(new Event('resize')), 240);
    });
  }

  // Tab switching
  function setTab(tabName) {
    const name = panels[tabName] ? tabName : 'identity';
    activeTab = name;
    for (const btn of tabBtns) {
      const active = btn.dataset.tab === name;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-selected', String(active));
    }
    for (const [k, panel] of Object.entries(panels)) {
      const active = k === name;
      panel.classList.toggle('is-active', active);
      panel.hidden = !active;
    }
    const scrollEl = document.getElementById('inspector-scroll');
    if (scrollEl) scrollEl.scrollTop = 0;
  }

  for (const btn of tabBtns) {
    btn.addEventListener('click', () => setTab(btn.dataset.tab));
  }

  // Floating camera pill bar
  for (const pill of camPills) {
    pill.addEventListener('click', () => {
      const key = pill.dataset.cameraKey;
      callbacks.onCameraPreset(key);
    });
  }

  // =========================================================================
  // TAB 1: IDENTITY
  // =========================================================================
  function buildIdentityPanel() {
    const panel = panels.identity;
    const presetList = normalizeEntries(avatars);

    const presetGrid = el('div', { class: 'preset-grid' });
    for (const p of presetList) {
      const dotColor = p.hair?.color || p.appearance?.hairColor || '#6ea8fe';
      const card = el(
        'button',
        {
          type: 'button',
          class: 'preset-card',
          onClick: () => callbacks.onApplyPreset(p.id),
        },
        el(
          'div',
          { class: 'preset-card-top' },
          el('span', { class: 'preset-dot', style: { background: dotColor } }),
          el('span', { class: 'preset-name' }, p.name || p.label),
        ),
        el('span', { class: 'preset-tagline' }, p.tagline || ''),
      );
      identityPresetCards.set(p.id, card);
      presetGrid.appendChild(card);
    }

    const actionRow = el(
      'div',
      { class: 'btn-row' },
      el('button', { type: 'button', class: 'btn btn--sm', onClick: () => callbacks.onResetIdentity() }, 'Reset Identity'),
      el('button', { type: 'button', class: 'btn btn--sm', onClick: () => callbacks.onRandomizeIdentity() }, 'Randomize'),
    );

    panel.appendChild(createSection('Starter Avatars', null, presetGrid, actionRow));

    // Group the semantic sliders by category
    const byCat = new Map();
    for (const s of sliders) {
      const cat = s.category || 'Features';
      if (!byCat.has(cat)) byCat.set(cat, []);
      byCat.get(cat).push(s);
    }

    const orderedCats = [
      ...IDENTITY_CATEGORY_ORDER.filter((c) => byCat.has(c)),
      ...[...byCat.keys()].filter((c) => !IDENTITY_CATEGORY_ORDER.includes(c)),
    ];

    const sculptorChildren = [];
    orderedCats.forEach((cat, idx) => {
      if (idx > 0) sculptorChildren.push(el('div', { class: 'group-divider' }, cat));
      else sculptorChildren.push(el('div', { class: 'section-subtitle' }, `${cat} — double-click any slider to reset`));
      for (const s of byCat.get(cat)) {
        const min = Number.isFinite(s.min) ? s.min : -1;
        const max = Number.isFinite(s.max) ? s.max : 1;
        const def = Number.isFinite(s.default) ? s.default : 0;
        const ctrl = createSliderControl({
          label: s.label || humanize(s.id),
          min,
          max,
          step: 0.01,
          value: initialState?.identity?.[s.id] ?? def,
          defaultValue: def,
          bipolar: min < 0 && max > 0,
          minLabel: s.minLabel || '',
          maxLabel: s.maxLabel || '',
          onInput: (val) => callbacks.onSemanticSlider(s.id, val),
        });
        semanticControls.set(s.id, ctrl);
        sculptorChildren.push(ctrl.root);
      }
    });

    panel.appendChild(createSection(`Sculpt Identity (${sliders.length})`, null, ...sculptorChildren));

    // Natural Facial Asymmetry
    const as = initialState?.asymmetry || {};
    const addAsymSlider = (key, label, opts = {}) => {
      const ctrl = createSliderControl({
        label,
        min: opts.min ?? -1,
        max: opts.max ?? 1,
        step: 0.01,
        value: as[key] ?? opts.defaultValue ?? 0,
        defaultValue: opts.defaultValue ?? 0,
        bipolar: opts.bipolar ?? true,
        onInput: (val) => callbacks.onAsymmetryChange?.({ [key]: val }),
      });
      asymmetryControls[key] = ctrl;
      return ctrl.root;
    };
    const randAsymBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        onClick: () => callbacks.onRandomizeAsymmetry?.(),
      },
      'Shuffle',
    );
    panel.appendChild(
      createSection(
        'Own Features',
        randAsymBtn,
        addAsymSlider('faceVariation', 'Face Variation', { min: 0, max: 1.2, bipolar: false }),
        addAsymSlider('asymmetry', 'Overall Asymmetry', { min: 0, max: 1, defaultValue: 0.14, bipolar: false }),
        addAsymSlider('eyeHeightAsym', 'Eye Height L/R'),
        addAsymSlider('browAsym', 'Brow Arch L/R'),
        addAsymSlider('noseDeviation', 'Nose Bridge Drift'),
        addAsymSlider('mouthAsym', 'Mouth Corner L/R'),
        addAsymSlider('jawAsym', 'Jaw Line L/R'),
      ),
    );
  }

  // =========================================================================
  // TAB 2: APPEARANCE
  // =========================================================================
  function buildAppearancePanel() {
    const panel = panels.appearance;
    const ap = initialState?.appearance || {};

    // Fitzpatrick ramp buttons
    const rampRow = el('div', { class: 'swatch-row' });
    const rampBtns = new Map();
    for (const f of FITZPATRICK_TONES) {
      const btn = el(
        'button',
        {
          type: 'button',
          class: 'swatch--ramp',
          title: `Fitzpatrick ${f.id} — ${f.name}`,
          style: { background: f.hex },
          onClick: () => {
            callbacks.onAppearanceChange({
              skinTone: f.value,
              undertone: f.undertone,
            });
          },
        },
        f.label,
      );
      rampBtns.set(f.id, { btn, value: f.value });
      rampRow.appendChild(btn);
    }
    appearanceControls.rampBtns = rampBtns;

    // Undertone selector
    const undertoneSeg = el('div', { class: 'segmented' });
    const undertoneBtns = new Map();
    for (const u of UNDERTONES) {
      const btn = el(
        'button',
        {
          type: 'button',
          class: 'seg-btn',
          onClick: () => callbacks.onAppearanceChange({ undertone: u.id }),
        },
        u.label,
      );
      undertoneBtns.set(u.id, btn);
      undertoneSeg.appendChild(btn);
    }
    appearanceControls.undertoneBtns = undertoneBtns;

    const addApSlider = (key, label, opts = {}) => {
      const ctrl = createSliderControl({
        label,
        min: opts.min ?? 0,
        max: opts.max ?? 1,
        step: opts.step ?? 0.01,
        value: ap[key] ?? opts.defaultValue ?? 0,
        defaultValue: opts.defaultValue ?? 0,
        bipolar: opts.bipolar ?? false,
        format: opts.format,
        onInput: (val) => callbacks.onAppearanceChange({ [key]: val }),
      });
      appearanceControls[key] = ctrl;
      return ctrl.root;
    };

    panel.appendChild(
      createSection(
        'Skin',
        null,
        rampRow,
        addApSlider('skinTone', 'Skin Tone (Fitzpatrick I–VI)', { defaultValue: 0.3 }),
        el('div', { class: 'color-row-label' }, 'Undertone'),
        undertoneSeg,
        addApSlider('skinWarmth', 'Warmth', { min: -1, bipolar: true }),
        addApSlider('skinVariation', 'Individual Variation', { defaultValue: 0.6 }),
        addApSlider('mottling', 'Uneven Tone', { defaultValue: 1, max: 2 }),
        addApSlider('freckles', 'Freckles'),
        addApSlider('poreStrength', 'Pores', { defaultValue: 0.35 }),
        addApSlider('skinRoughness', 'Roughness', { defaultValue: 0.48 }),
        addApSlider('sssStrength', 'Subsurface Glow (SSS)', { defaultValue: 0.65 }),
        addApSlider('wrinkles', 'Wrinkles'),
      ),
    );

    // Complexion, Birthmarks & Skin Marks
    const BIRTHMARK_TYPES = [
      { id: 'none', label: 'None' },
      { id: 'cafeAuLait', label: 'Café' },
      { id: 'portWine', label: 'Port' },
      { id: 'cheekPatch', label: 'Cheek' },
      { id: 'foreheadMark', label: 'Brow' },
    ];
    const bmSeg = el('div', { class: 'segmented' });
    const bmBtns = new Map();
    for (const bm of BIRTHMARK_TYPES) {
      const btn = el(
        'button',
        {
          type: 'button',
          class: 'seg-btn',
          onClick: () => callbacks.onAppearanceChange({ birthmark: bm.id }),
        },
        bm.label,
      );
      bmBtns.set(bm.id, btn);
      bmSeg.appendChild(btn);
    }
    appearanceControls.birthmarkBtns = bmBtns;

    const shuffleSeedBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm btn--ghost',
        onClick: () => callbacks.onAppearanceChange({ skinSeed: Number((Math.random() * 50 + 0.5).toFixed(2)) }),
      },
      'New Seed',
    );
    const addMoleBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm',
        onClick: () => {
          const cur = Array.isArray(appearanceControls._marks) ? [...appearanceControls._marks] : [];
          if (cur.length >= 8) {
            toast('Max 8 custom marks', 'warn');
            return;
          }
          const side = Math.random() < 0.5 ? -1 : 1;
          cur.push({
            x: Number((side * (0.018 + Math.random() * 0.042)).toFixed(4)),
            y: Number((0.215 + Math.random() * 0.115).toFixed(4)),
            z: 0.118,
            radius: Number((0.0012 + Math.random() * 0.0018).toFixed(4)),
            color: '#2b1912',
            opacity: 0.85,
          });
          appearanceControls._marks = cur;
          callbacks.onAppearanceChange({ skinMarks: cur });
          toast(`Added custom mark (${cur.length}/8)`);
        },
      },
      'Add Beauty Mark',
    );
    const clearMarksBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm',
        onClick: () => {
          appearanceControls._marks = [];
          callbacks.onAppearanceChange({ skinMarks: [] });
          toast('Cleared custom marks');
        },
      },
      'Clear Marks',
    );
    appearanceControls._marks = Array.isArray(ap.skinMarks) ? [...ap.skinMarks] : [];

    panel.appendChild(
      createSection(
        'Complexion & Marks',
        shuffleSeedBtn,
        addApSlider('skinRedness', 'Redness', { defaultValue: 0.3 }),
        addApSlider('underEyeShadow', 'Under-Eye Shadow', { defaultValue: 0.35 }),
        addApSlider('beardShadow', 'Beard Shadow', { defaultValue: 0.3 }),
        addApSlider('lipDarkness', 'Lip Depth', { min: -1, bipolar: true }),
        addApSlider('lipRedness', 'Lip Redness', { min: -1, bipolar: true }),
        addApSlider('moles', 'Moles'),
        addApSlider('blemishes', 'Blemishes'),
        addApSlider('ageSpots', 'Age / Sun Spots', { defaultValue: 0.0 }),
        el('div', { class: 'color-row-label' }, 'Birthmark'),
        bmSeg,
        addApSlider('birthmarkStrength', 'Birthmark Strength', { defaultValue: 0.0 }),
        el('div', { class: 'btn-row' }, addMoleBtn, clearMarksBtn),
      ),
    );

    panel.appendChild(
      createSection(
        'Teeth',
        null,
        addApSlider('teethShade', 'White to Yellow', { defaultValue: 0.4 }),
        addApSlider('teethCrooked', 'Crooked', { defaultValue: 0.3 }),
        addApSlider('teethSize', 'Size', { min: -1, bipolar: true }),
      ),
    );

    // Eyes
    const eyeSwatches = createSwatchBar(EYE_SWATCHES, (hex) => {
      callbacks.onAppearanceChange({ eyeColor: hex });
    });
    const eyePicker = createColorPickerRow({
      label: 'Iris Color',
      value: ap.eyeColor || '#54738e',
      onChange: (hex) => callbacks.onAppearanceChange({ eyeColor: hex }),
    });
    appearanceControls.eyeSwatches = eyeSwatches;
    appearanceControls.eyeColor = eyePicker;

    const browTintPicker = createColorPickerRow({
      label: 'Brow Tint',
      value: ap.browColor || initialState?.hair?.browColor || currentHairHex,
      onChange: (hex) => {
        callbacks.onAppearanceChange({ browColor: hex });
        callbacks.onHairChange({ browColor: hex });
      },
    });
    appearanceControls.browColor = browTintPicker;

    panel.appendChild(
      createSection(
        'Eyes',
        null,
        eyeSwatches.root,
        eyePicker.root,
        addApSlider('limbalRing', 'Limbal Ring', { defaultValue: 0.55 }),
        addApSlider('pupilSize', 'Pupil Size', { min: 0.15, max: 0.75, defaultValue: 0.35 }),
        browTintPicker.root,
      ),
    );

    // Makeup
    const lipSwatches = createSwatchBar(LIP_SWATCHES, (hex) => {
      callbacks.onAppearanceChange({ lipColor: hex });
    });
    const lipPicker = createColorPickerRow({
      label: 'Lip Color',
      value: ap.lipColor || '#b56e6b',
      onChange: (hex) => callbacks.onAppearanceChange({ lipColor: hex }),
    });
    const blushPicker = createColorPickerRow({
      label: 'Blush Color',
      value: ap.blushColor || '#c97872',
      onChange: (hex) => callbacks.onAppearanceChange({ blushColor: hex }),
    });
    const eyeshadowPicker = createColorPickerRow({
      label: 'Eyeshadow Color',
      value: ap.eyeshadowColor || '#5c4b51',
      onChange: (hex) => callbacks.onAppearanceChange({ eyeshadowColor: hex }),
    });
    appearanceControls.lipSwatches = lipSwatches;
    appearanceControls.lipColor = lipPicker;
    appearanceControls.blushColor = blushPicker;
    appearanceControls.eyeshadowColor = eyeshadowPicker;

    panel.appendChild(
      createSection(
        'Makeup',
        null,
        lipSwatches.root,
        lipPicker.root,
        addApSlider('lipOpacity', 'Lipstick'),
        addApSlider('lipGloss', 'Lip Gloss', { defaultValue: 0.12 }),
        el('div', { class: 'group-divider' }, 'Cheeks & Lids'),
        blushPicker.root,
        addApSlider('blush', 'Blush Intensity'),
        eyeshadowPicker.root,
        addApSlider('eyeshadow', 'Eyeshadow Intensity'),
        addApSlider('eyeliner', 'Eyeliner'),
      ),
    );

    // Stubble & Bust Collar
    const stubblePicker = createColorPickerRow({
      label: 'Stubble Color',
      value: ap.stubbleColor || currentHairHex,
      onChange: (hex) => callbacks.onAppearanceChange({ stubbleColor: hex }),
    });
    const collarSwatches = createSwatchBar(COLLAR_SWATCHES, (hex) => {
      callbacks.onAppearanceChange({ collarColor: hex });
    });
    const collarPicker = createColorPickerRow({
      label: 'Collar Color',
      value: ap.collarColor || '#1d2028',
      onChange: (hex) => callbacks.onAppearanceChange({ collarColor: hex }),
    });
    appearanceControls.stubbleColor = stubblePicker;
    appearanceControls.collarSwatches = collarSwatches;
    appearanceControls.collarColor = collarPicker;

    panel.appendChild(
      createSection(
        'Stubble & Bust Collar',
        null,
        addApSlider('stubble', 'Stubble Intensity', { defaultValue: 0.0 }),
        stubblePicker.root,
        el('div', { class: 'group-divider' }, 'Studio Drapery'),
        collarSwatches.root,
        collarPicker.root,
      ),
    );
  }

  // =========================================================================
  // TAB 3: HAIR & BEARD
  // =========================================================================
  function buildHairPanel() {
    const panel = panels.hair;
    const h = initialState?.hair || {};

    const hStyles = normalizeEntries(hairStyles);
    const hStyleGrid = el('div', { class: 'chip-grid' });
    const hStyleChips = new Map();
    for (const s of hStyles) {
      const chip = el(
        'button',
        {
          type: 'button',
          class: 'chip',
          onClick: () => callbacks.onHairChange({ style: s.id }),
        },
        s.label,
      );
      hStyleChips.set(s.id, chip);
      hStyleGrid.appendChild(chip);
    }
    hairControls.styleChips = hStyleChips;

    const hColors = normalizeEntries(hairColors);
    const hColorSwatches = createSwatchBar(
      hColors.map((c) => ({ label: c.label, hex: c.hex || c.color || c.value || '#3b2b22' })),
      (hex) => callbacks.onHairChange({ color: hex }),
    );
    const hColorPicker = createColorPickerRow({
      label: 'Hair Color',
      value: h.color || '#2e221b',
      onChange: (hex) => callbacks.onHairChange({ color: hex }),
    });
    hairControls.colorSwatches = hColorSwatches;
    hairControls.colorPicker = hColorPicker;

    const addHairSlider = (key, label, opts = {}) => {
      const ctrl = createSliderControl({
        label,
        min: opts.min ?? 0,
        max: opts.max ?? 1,
        step: 0.01,
        value: h[key] ?? opts.defaultValue ?? 0,
        defaultValue: opts.defaultValue ?? 0,
        onInput: (val) => callbacks.onHairChange({ [key]: val }),
      });
      hairControls[key] = ctrl;
      return ctrl.root;
    };

    panel.appendChild(
      createSection(
        'Scalp Hair',
        null,
        hStyleGrid,
        hColorSwatches.root,
        hColorPicker.root,
        addHairSlider('density', 'Density', { min: 0.4, max: 1.4, defaultValue: 1.0 }),
        addHairSlider('gray', 'Graying', { defaultValue: 0.0 }),
      ),
    );

    // Eyebrows & Lashes
    const bStyles = normalizeEntries(browStyles);
    const browGrid = el('div', { class: 'chip-grid' });
    const browChips = new Map();
    for (const s of bStyles) {
      const chip = el(
        'button',
        {
          type: 'button',
          class: 'chip',
          onClick: () => callbacks.onHairChange({ browStyle: s.id }),
        },
        s.label,
      );
      browChips.set(s.id, chip);
      browGrid.appendChild(chip);
    }
    hairControls.browChips = browChips;

    const matchBrowBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--ghost btn--sm',
        onClick: () => {
          callbacks.onHairChange({ browColor: currentHairHex });
          callbacks.onAppearanceChange({ browColor: currentHairHex });
        },
      },
      'Match',
    );
    const browPicker = createColorPickerRow({
      label: 'Brow Color',
      value: h.browColor || h.color || '#2e221b',
      extraNode: matchBrowBtn,
      onChange: (hex) => {
        callbacks.onHairChange({ browColor: hex });
        callbacks.onAppearanceChange({ browColor: hex });
      },
    });
    hairControls.browColor = browPicker;

    panel.appendChild(
      createSection(
        'Eyebrows',
        null,
        browGrid,
        browPicker.root,
        addHairSlider('browThickness', 'Brow Thickness', { min: 0.5, max: 1.6, defaultValue: 1.0 }),
        addHairSlider('browSpacing', 'Brow Spacing (left: unibrow)', { min: -1, max: 1, defaultValue: 0 }),
        addHairSlider('lashLength', 'Lash Length', { min: 0.2, max: 1.5, defaultValue: 1.0 }),
      ),
    );

    // Beard & Mustache
    const bdStyles = normalizeEntries(beardStyles);
    const beardGrid = el('div', { class: 'chip-grid' });
    const beardChips = new Map();
    for (const s of bdStyles) {
      const chip = el(
        'button',
        {
          type: 'button',
          class: 'chip',
          'aria-pressed': 'false',
          onClick: () => callbacks.onHairChange({ beardStyle: s.id }),
        },
        s.label,
      );
      beardChips.set(s.id, chip);
      beardGrid.appendChild(chip);
    }
    hairControls.beardChips = beardChips;

    const matchBeardBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--ghost btn--sm',
        onClick: () => callbacks.onHairChange({ beardColor: currentHairHex }),
      },
      'Match',
    );
    const beardPicker = createColorPickerRow({
      label: 'Beard Color',
      value: h.beardColor || h.color || '#2e221b',
      extraNode: matchBeardBtn,
      onChange: (hex) => callbacks.onHairChange({ beardColor: hex }),
    });
    hairControls.beardColor = beardPicker;

    panel.appendChild(
      createSection(
        'Beard & Mustache',
        null,
        beardGrid,
        beardPicker.root,
        addHairSlider('beardDensity', 'Beard Density', { min: 0, max: 1, defaultValue: 0.85 }),
      ),
    );
  }

  // =========================================================================
  // TAB 4: EXPRESSIONS
  // =========================================================================
  let savedListEl = null;
  let lipSyncDot = null;
  let lipSyncLabel = null;
  let lipSyncViseme = null;
  let micBtn = null;
  let stopLipBtn = null;
  let liveToggles = {};

  function renderSavedExpressions() {
    if (!savedListEl || !expressionStore) return;
    savedListEl.innerHTML = '';
    const list = expressionStore.list() || [];
    if (list.length === 0) {
      savedListEl.appendChild(
        el('div', { class: 'section-subtitle' }, 'No saved expressions yet. Pose the face and click Save.'),
      );
      return;
    }
    for (const item of list) {
      const id = item.id || item.name;
      const row = el(
        'div',
        { class: 'saved-item' },
        el(
          'button',
          {
            type: 'button',
            class: 'saved-item-name',
            title: 'Apply expression',
            onClick: () => {
              callbacks.onApplyCustomExpression(item);
              toast(`Applied "${item.name}"`);
            },
          },
          item.name,
        ),
        el(
          'button',
          {
            type: 'button',
            class: 'btn btn--ghost btn--sm',
            onClick: () => {
              callbacks.onApplyCustomExpression(item);
              toast(`Applied "${item.name}"`);
            },
          },
          'Apply',
        ),
        el(
          'button',
          {
            type: 'button',
            class: 'btn btn--ghost btn--sm',
            style: { color: 'var(--danger)' },
            title: 'Delete',
            onClick: () => {
              expressionStore.remove(id);
              renderSavedExpressions();
            },
          },
          '×',
        ),
      );
      savedListEl.appendChild(row);
    }
  }

  function buildEyewearSection(panel) {
    const e0 = initialState?.eyewear || {};
    const grid = el('div', { class: 'chip-grid' });
    const chips = new Map();
    for (const s of normalizeEntries(eyewearStyles)) {
      const chip = el('button', { type: 'button', class: 'chip', onClick: () => callbacks.onEyewearChange({ style: s.id }) }, s.label);
      chips.set(s.id, chip);
      grid.appendChild(chip);
    }
    const color = createColorPickerRow({ label: 'Frame Color', value: e0.color || '#8a6a3a', onChange: (hex) => callbacks.onEyewearChange({ color: hex }) });
    const slider = (id, label, min, max, defaultValue) => {
      const row = createSliderControl({ label, min, max, step: 0.01, value: e0[id] ?? defaultValue, defaultValue, onInput: (v) => callbacks.onEyewearChange({ [id]: v }) });
      eyewearControls[id] = row;
      return row.root;
    };
    Object.assign(eyewearControls, { chips, color });
    panel.appendChild(createSection('Eyewear', null, grid, color.root,
      slider('metalness', 'Metal', 0, 1, 1),
      slider('size', 'Lens Size', 0.7, 1.3, 1),
      slider('lensHeight', 'Lens Height', 0.6, 1.5, 1),
      slider('thickness', 'Frame Thickness', 0.5, 2.5, 1),
      slider('height', 'Height on Nose', -1, 1, 0),
      slider('lensOpacity', 'Lens Tint', 0, 0.95, 0.06)));
  }

  function syncEyewear(e = {}) {
    for (const [id, chip] of eyewearControls.chips?.entries() || []) {
      chip.classList.toggle('is-active', id === e.style);
      chip.setAttribute('aria-pressed', String(id === e.style));
    }
    if (e.color) eyewearControls.color?.setValue(e.color);
    for (const k of ['metalness', 'size', 'lensHeight', 'thickness', 'height', 'lensOpacity']) eyewearControls[k]?.setValue(e[k]);
  }

  function buildExpressionsPanel() {
    const panel = panels.expressions;

    // 1. Expression Presets
    const presetList = normalizeEntries(expressionPresets);
    const exprGrid = el('div', { class: 'chip-grid' });
    for (const ep of presetList) {
      const chip = el(
        'button',
        {
          type: 'button',
          class: 'chip',
          onClick: () => callbacks.onExpressionPreset(ep.id),
        },
        ep.label,
      );
      exprPresetChips.set(ep.id, chip);
      exprGrid.appendChild(chip);
    }
    panel.appendChild(
      createSection(
        'Expression Presets',
        el(
          'button',
          { type: 'button', class: 'btn btn--ghost btn--sm', onClick: () => callbacks.onResetExpressions() },
          'Reset',
        ),
        exprGrid,
      ),
    );

    // 2. Custom Expression Saver
    const saveInput = el('input', {
      type: 'text',
      class: 'text-input',
      placeholder: 'Expression name…',
      maxlength: '48',
    });
    const saveBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--primary btn--sm',
        onClick: () => {
          const name = saveInput.value.trim();
          if (!name) {
            toast('Enter a name first', 'warn');
            saveInput.focus();
            return;
          }
          callbacks.onSaveExpression(name);
          saveInput.value = '';
          renderSavedExpressions();
          toast(`Saved "${name}"`);
        },
      },
      'Save',
    );
    saveInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') saveBtn.click();
    });

    savedListEl = el('div', { class: 'saved-list' });
    const importInput = el('input', {
      type: 'file',
      accept: 'application/json,.json',
      hidden: true,
    });
    importInput.addEventListener('change', async () => {
      const file = importInput.files?.[0];
      if (!file || !expressionStore) return;
      try {
        const text = await file.text();
        expressionStore.importJSON(text);
        renderSavedExpressions();
        toast('Imported expressions');
      } catch (err) {
        toast(`Import failed: ${err.message}`, 'error');
      } finally {
        importInput.value = '';
      }
    });

    panel.appendChild(
      createSection(
        'Saved Expressions',
        null,
        el('div', { class: 'inline-form' }, saveInput, saveBtn),
        savedListEl,
        el(
          'div',
          { class: 'btn-row' },
          el(
            'button',
            {
              type: 'button',
              class: 'btn btn--sm',
              onClick: () => {
                if (!expressionStore) return;
                const json = expressionStore.exportJSON();
                const blob = new Blob([json], { type: 'application/json' });
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'avatar-studio-expressions.json';
                a.click();
                URL.revokeObjectURL(url);
                toast('Exported expressions JSON');
              },
            },
            'Export JSON',
          ),
          el(
            'button',
            {
              type: 'button',
              class: 'btn btn--sm',
              onClick: () => importInput.click(),
            },
            'Import JSON',
          ),
          importInput,
        ),
      ),
    );
    renderSavedExpressions();

    // 3. Autonomous Life
    const opts = initialState?.animation || {
      enabled: true,
      blinks: true,
      saccades: true,
      breathing: true,
    };
    liveToggles.enabled = createToggleRow('Autonomous Life', opts.enabled, (v) =>
      callbacks.onAnimationToggle({ enabled: v }),
    );
    liveToggles.blinks = createToggleRow('Blinking', opts.blinks ?? opts.blink ?? true, (v) =>
      callbacks.onAnimationToggle({ blinks: v }),
    );
    liveToggles.saccades = createToggleRow('Eye Saccades', opts.saccades, (v) =>
      callbacks.onAnimationToggle({ saccades: v }),
    );
    liveToggles.breathing = createToggleRow('Breathing & Sway', opts.breathing, (v) =>
      callbacks.onAnimationToggle({ breathing: v }),
    );

    panel.appendChild(
      createSection(
        'Live Animation',
        el(
          'button',
          { type: 'button', class: 'btn btn--sm', onClick: () => callbacks.onBlinkNow() },
          'Blink Now',
        ),
        liveToggles.enabled.root,
        liveToggles.blinks.root,
        liveToggles.saccades.root,
        liveToggles.breathing.root,
      ),
    );

    // 4. Lip-Sync Studio
    const textArea = el('textarea', {
      class: 'text-area',
      rows: '3',
      'aria-label': 'Lip-sync speech text',
    });
    textArea.value = DEFAULT_LIPSYNC_TEXT;

    const audioInput = el('input', {
      type: 'file',
      accept: 'audio/*,.wav,.mp3,.ogg,.m4a,.webm',
      hidden: true,
    });
    audioInput.addEventListener('change', () => {
      const file = audioInput.files?.[0];
      if (!file) return;
      callbacks.onPlayAudioFile(file);
      audioInput.value = '';
    });

    const speakBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--amber',
        onClick: () => {
          const text = textArea.value.trim();
          if (!text) return;
          callbacks.onSpeakText(text);
        },
      },
      'Speak',
    );
    stopLipBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn',
        onClick: () => callbacks.onStopLipSync(),
      },
      'Stop',
    );
    micBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm',
        onClick: () => callbacks.onToggleMic(),
      },
      'Microphone',
    );

    lipSyncDot = el('span', { class: 'status-dot' });
    lipSyncLabel = el('span', {}, 'Idle');
    lipSyncViseme = el('span', { class: 'viseme-badge' }, 'REST');

    panel.appendChild(
      createSection(
        'Lip-Sync Studio',
        null,
        textArea,
        el('div', { class: 'btn-row' }, speakBtn, stopLipBtn),
        el(
          'div',
          { class: 'btn-row' },
          el('button', { type: 'button', class: 'btn btn--sm', onClick: () => audioInput.click() }, 'Upload Audio'),
          micBtn,
          audioInput,
        ),
        el(
          'div',
          { class: 'lipsync-status' },
          el('div', { class: 'lipsync-status-left' }, lipSyncDot, lipSyncLabel),
          lipSyncViseme,
        ),
      ),
    );

    // 5. Collapsible 68 OpenXR Blendshapes
    const filterInput = el('input', {
      type: 'text',
      class: 'text-input',
      placeholder: 'Filter blendshapes…',
      'aria-label': 'Filter OpenXR blendshapes',
    });

    const resetAllBtn = el(
      'button',
      { type: 'button', class: 'btn btn--sm', onClick: () => callbacks.onResetExpressions() },
      'Reset All 68',
    );

    const shapesContainer = el('div', { style: { display: 'flex', flexDirection: 'column', gap: '8px' } });
    const shapeRows = []; // { name, label, catHeader, root }
    const catHeaders = new Map();

    // Organize by EXPRESSION_CATEGORIES (supports Array<{id,label,items}> or Record<cat, string[]>)
    const used = new Set();
    const groups = [];
    if (Array.isArray(expressionCategories)) {
      for (const cat of expressionCategories) {
        if (!cat || !Array.isArray(cat.items)) continue;
        const valid = cat.items
          .map((item) => (typeof item === 'string' ? { key: item, label: expressionLabels[item] || humanize(item) } : item))
          .filter((item) => item && item.key && expressionNames.includes(item.key));
        if (valid.length) {
          groups.push([cat.label || humanize(cat.id), valid]);
          valid.forEach((it) => used.add(it.key));
        }
      }
    } else {
      for (const [catName, names] of Object.entries(expressionCategories || {})) {
        if (!Array.isArray(names)) continue;
        const valid = names
          .filter((n) => expressionNames.includes(n))
          .map((n) => ({ key: n, label: expressionLabels[n] || humanize(n) }));
        if (valid.length) {
          groups.push([catName, valid]);
          valid.forEach((it) => used.add(it.key));
        }
      }
    }
    const leftovers = expressionNames
      .filter((n) => !used.has(n))
      .map((n) => ({ key: n, label: expressionLabels[n] || humanize(n) }));
    if (leftovers.length) groups.push(['Other', leftovers]);

    for (const [catName, items] of groups) {
      const header = el('div', { class: 'group-divider' }, `${catName} (${items.length})`);
      catHeaders.set(catName, header);
      shapesContainer.appendChild(header);
      for (const item of items) {
        const name = item.key;
        const label = item.label || expressionLabels[name] || humanize(name);
        const ctrl = createSliderControl({
          label,
          min: 0,
          max: 1,
          step: 0.01,
          value: initialState?.expressions?.[name] ?? 0,
          defaultValue: 0,
          onInput: (val) => callbacks.onExpressionSlider(name, val),
        });
        exprSliderControls.set(name, ctrl);
        shapesContainer.appendChild(ctrl.root);
        shapeRows.push({ name, label, catName, root: ctrl.root });
      }
    }

    filterInput.addEventListener('input', () => {
      const q = filterInput.value.trim().toLowerCase();
      const visibleCats = new Set();
      for (const row of shapeRows) {
        const match = !q || row.name.toLowerCase().includes(q) || row.label.toLowerCase().includes(q);
        row.root.hidden = !match;
        if (match) visibleCats.add(row.catName);
      }
      for (const [catName, header] of catHeaders.entries()) {
        header.hidden = !visibleCats.has(catName);
      }
    });

    const collapse = el(
      'details',
      { class: 'section-collapse' },
      el('summary', {}, `${expressionNames.length || 68} OpenXR Blendshapes`),
      el('div', { class: 'collapse-body' }, el('div', { class: 'inline-form' }, filterInput, resetAllBtn), shapesContainer),
    );
    panel.appendChild(collapse);
  }

  // =========================================================================
  // TAB 5: PHOTO (M2 Multi-Photo Fitting & Albedo Projection)
  // =========================================================================
  function buildPhotoPanel() {
    const panel = panels.photo;
    if (!panel) return;

    const fileInput = el('input', {
      type: 'file',
      accept: 'image/jpeg,image/png,image/webp,image/*',
      multiple: true,
      hidden: true,
    });

    const handleFiles = (fileList) => {
      const files = Array.from(fileList || []).filter((f) => f && f.type.startsWith('image/'));
      if (!files.length) return;
      callbacks.onAddPhotoFiles?.(files);
    };

    fileInput.addEventListener('change', () => {
      handleFiles(fileInput.files);
      fileInput.value = '';
    });

    const dropzone = el(
      'div',
      {
        class: 'photo-dropzone',
        role: 'button',
        tabindex: '0',
        onClick: () => fileInput.click(),
        onKeydown: (e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            fileInput.click();
          }
        },
      },
      el('strong', {}, 'Upload 3–10 Face Photos'),
      el('span', {}, 'Front and 3/4 views · neutral expression recommended'),
    );

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('is-dragover');
    });
    dropzone.addEventListener('dragleave', () => {
      dropzone.classList.remove('is-dragover');
    });
    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('is-dragover');
      handleFiles(e.dataTransfer?.files);
    });

    const thumbGrid = el('div', { class: 'photo-thumb-grid', hidden: true });
    const countLabel = el('span', { class: 'hud-meta' }, '0 / 10');

    const fitBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--primary',
        disabled: true,
        onClick: () => callbacks.onFitPhotos?.(),
      },
      'Fit Avatar',
    );
    const clearPhotosBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm',
        disabled: true,
        onClick: () => callbacks.onClearPhotos?.(),
      },
      'Clear Photos',
    );

    panel.appendChild(
      createSection(
        'Reference Photos',
        countLabel,
        dropzone,
        fileInput,
        thumbGrid,
        el('div', { class: 'btn-row' }, fitBtn, clearPhotosBtn),
      ),
    );

    // The choice comes after the fit, when both skins can be compared on the face
    const skinBtn = (label, on) => el(
      'button',
      { type: 'button', class: 'seg-btn', onClick: () => callbacks.onPhotoSkin?.(on) },
      label,
    );
    const cleanSkinBtn = skinBtn('Clean skin', false);
    const photoSkinBtn = skinBtn('Skin from photos', true);
    const skinNote = el('p', { class: 'section-subtitle' });
    const blendCtrl = createSliderControl({
      label: 'Photo skin amount',
      min: 0,
      max: 1,
      step: 0.01,
      value: 0,
      defaultValue: 0.85,
      onInput: (val) => callbacks.onPhotoAlbedoStrength?.(val),
    });
    const skinChoice = createSection(
      'Choose the Skin',
      null,
      el('div', { class: 'segmented segmented--choice', role: 'group', 'aria-label': 'Skin' }, cleanSkinBtn, photoSkinBtn),
      skinNote,
      blendCtrl.root,
    );
    skinChoice.hidden = true;
    panel.appendChild(skinChoice);

    const statusText = el('p', { class: 'section-subtitle' }, 'Fits 3D shape & clean PBR skin tone without mixing photo lighting. Connect an AI agent (Studio tab) to refine details from photos.');
    const metricsGrid = el(
      'div',
      { class: 'fit-metrics', hidden: true },
      el('div', { class: 'fit-metric' }, el('span', { class: 'fit-metric-label' }, 'Error'), el('span', { class: 'fit-metric-val', id: 'fit-m-err' }, '—')),
      el('div', { class: 'fit-metric' }, el('span', { class: 'fit-metric-label' }, 'Coverage'), el('span', { class: 'fit-metric-val', id: 'fit-m-cov' }, '—')),
      el('div', { class: 'fit-metric' }, el('span', { class: 'fit-metric-label' }, 'Views'), el('span', { class: 'fit-metric-val', id: 'fit-m-views' }, '—')),
      el('div', { class: 'fit-metric' }, el('span', { class: 'fit-metric-label' }, 'Landmarks'), el('span', { class: 'fit-metric-val', id: 'fit-m-lms' }, '—')),
    );

    panel.appendChild(
      createSection(
        'Fit Result',
        null,
        metricsGrid,
        statusText,
      ),
    );

    panel.appendChild(
      el(
        'div',
        { class: 'license-note' },
        el('strong', {}, 'Privacy & Local Processing'),
        document.createElement('br'),
        'Self-hosted MediaPipe Face Landmarker, shape optimization, and UV albedo projection run locally in your browser. Uploaded photos stay in memory and are never saved. If Connect AI (MCP) is enabled, photo-derived payloads sent via upload_photos, render_image, or export_glb pass transiently through the relay (not stored).',
      ),
    );

    photoUI.thumbGrid = thumbGrid;
    photoUI.countLabel = countLabel;
    photoUI.fitBtn = fitBtn;
    photoUI.clearPhotosBtn = clearPhotosBtn;
    Object.assign(photoUI, { skinChoice, cleanSkinBtn, photoSkinBtn, skinNote, blendCtrl });
    photoUI.statusText = statusText;
    photoUI.metricsGrid = metricsGrid;
  }

  // =========================================================================
  // TAB 6: STUDIO
  // =========================================================================
  function buildRecipeSection(panel) {
    const nameInput = el('input', { type: 'text', class: 'text-input', placeholder: 'Avatar name…', maxlength: RECIPE_NAME, 'aria-label': 'Avatar name' });
    const list = el('div', { class: 'saved-list saved-list--scroll' });
    const button = (label, onClick, cls = '') => el('button', { type: 'button', class: `btn btn--sm ${cls}`, onClick }, label);
    const named = (action) => () => {
      const name = nameInput.value.trim();
      if (name) return action(name);
      toast('Enter a name first', 'warn');
      nameInput.focus();
    };
    // Whatever goes wrong is shown, and the avatar stays as it was
    const guarded = (what, action) => async (...args) => {
      try {
        await action(...args);
      } catch (err) {
        toast(`${what} failed: ${err.message}`, 'error');
      }
    };
    // What cannot be undone takes two taps: the first turns the button into a question
    const askFirst = (btn, question, action) => {
      if (btn.dataset.label) {
        reset(btn);
        action();
        return;
      }
      btn.dataset.label = btn.textContent;
      btn.textContent = question;
      btn.classList.add('btn--danger');
      window.setTimeout(reset, 3000, btn);
    };
    const reset = (btn) => {
      if (!btn.dataset.label) return;
      btn.textContent = btn.dataset.label;
      delete btn.dataset.label;
      btn.classList.remove('btn--danger');
    };
    const setName = (name) => {
      nameInput.value = name;
      reset(saveBtn); // the question was about the old name
    };
    const load = guarded('Load', async (recipe) => {
      reset(saveBtn); // the avatar changes at once, the name when its hair is here
      await callbacks.onLoadRecipe(recipe);
      setName(recipe.name);
    });

    function render() {
      const recipes = recipeStore.list();
      list.replaceChildren(...recipes.map((recipe) => {
        const remove = button('Delete', guarded('Delete', () => askFirst(remove, 'Sure?', () => {
          recipeStore.remove(recipe.name);
          render();
        })), 'btn--ghost');
        remove.setAttribute('aria-label', `Delete ${recipe.name}`);
        return el('div', { class: 'saved-item' },
          el('button', { type: 'button', class: 'saved-item-name', title: `Load ${recipe.name}`, onClick: () => load(recipe) }, recipe.name),
          button('Load', () => load(recipe)),
          remove);
      }));
      if (!recipes.length) list.append(el('div', { class: 'section-subtitle' }, 'No saved avatars yet.'));
    }

    const saveBtn = button('Save', guarded('Save', named((name) => {
      const save = () => {
        callbacks.onSaveRecipe(name);
        render();
      };
      if (recipeStore.get(name)) askFirst(saveBtn, 'Replace?', save);
      else save();
    })), 'btn--primary');
    nameInput.addEventListener('input', () => reset(saveBtn));
    nameInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.repeat) saveBtn.click();
    });
    window.addEventListener('storage', render); // saved in another tab

    const fileInput = el('input', { type: 'file', accept: 'application/json,.json', hidden: true, 'aria-label': 'Avatar recipe file' });
    fileInput.addEventListener('change', guarded('Import', async () => {
      const file = fileInput.files[0];
      if (!file) return;
      reset(saveBtn);
      const text = await file.text();
      fileInput.value = '';
      await callbacks.onLoadRecipe(text);
      setName(JSON.parse(text).name || file.name.replace(/\.json$/i, '').slice(0, RECIPE_NAME));
    }));

    const section = createSection('Avatar Recipes', null,
      el('div', { class: 'inline-form' }, nameInput, saveBtn),
      list,
      el('div', { class: 'btn-row' },
        button('Export JSON', guarded('Export', named(callbacks.onExportRecipe))),
        button('Import JSON', () => fileInput.click()),
        fileInput),
      el('p', { class: 'section-subtitle' }, 'Save keeps the avatar in this browser. A recipe holds settings only: face, skin, hair, glasses, light and expression. Photos, and skin taken from them, are never in it, but the settings of a face fitted to photos still describe that face.'));
    section.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && e.repeat) e.preventDefault(); // a held key must not answer a question
    });
    panel.appendChild(section);
    render();
  }

  function buildStudioPanel() {
    const panel = panels.studio;
    const st = initialState?.studio || {};
    buildRecipeSection(panel);

    // Lighting Presets
    const lPresets = normalizeEntries(lightingPresets);
    const lGrid = el('div', { class: 'preset-grid' });
    for (const lp of lPresets) {
      const dotHex = lp.keyColor || lp.accent || '#e6a961';
      const card = el(
        'button',
        {
          type: 'button',
          class: 'preset-card',
          onClick: () => callbacks.onLightingPreset(lp.id),
        },
        el(
          'div',
          { class: 'preset-card-top' },
          el('span', { class: 'preset-dot', style: { background: dotHex } }),
          el('span', { class: 'preset-name' }, lp.label),
        ),
        lp.description ? el('span', { class: 'preset-tagline' }, lp.description) : null,
      );
      lightingPresetCards.set(lp.id, card);
      lGrid.appendChild(card);
    }

    const addStudioSlider = (key, label, opts = {}) => {
      const ctrl = createSliderControl({
        label,
        min: opts.min ?? 0,
        max: opts.max ?? 1,
        step: opts.step ?? 0.01,
        value: st[key] ?? opts.defaultValue ?? 0,
        defaultValue: opts.defaultValue ?? 0,
        bipolar: opts.bipolar ?? false,
        format: opts.format,
        onInput: (val) => callbacks.onStudioChange({ [key]: val }),
      });
      studioControls[key] = ctrl;
      return ctrl.root;
    };

    const backdropSwatches = createSwatchBar(BACKDROP_SWATCHES, (hex) => {
      callbacks.onStudioChange({ backdropColor: hex });
    });
    const backdropPicker = createColorPickerRow({
      label: 'Backdrop',
      value: st.backdropColor || st.backdrop || '#1d222b',
      onChange: (hex) => callbacks.onStudioChange({ backdropColor: hex }),
    });
    studioControls.backdropSwatches = backdropSwatches;
    studioControls.backdropPicker = backdropPicker;

    panel.appendChild(
      createSection(
        'Lighting & Backdrop',
        null,
        lGrid,
        addStudioSlider('keyAzimuth', 'Key Azimuth', {
          min: -180,
          max: 180,
          step: 1,
          bipolar: true,
          defaultValue: 32,
          format: (v) => `${Math.round(v)}°`,
        }),
        addStudioSlider('keyElevation', 'Key Elevation', {
          min: -10,
          max: 80,
          step: 1,
          defaultValue: 26,
          format: (v) => `${Math.round(v)}°`,
        }),
        addStudioSlider('keyIntensity', 'Key Intensity', { min: 0, max: 5, step: 0.05, defaultValue: 2.6 }),
        addStudioSlider('rimIntensity', 'Rim Intensity', { min: 0, max: 5, step: 0.05, defaultValue: 1.4 }),
        addStudioSlider('fillIntensity', 'Fill Intensity', { min: 0, max: 3, step: 0.05, defaultValue: 0.8 }),
        addStudioSlider('exposure', 'Exposure', { min: 0.4, max: 2.2, step: 0.02, defaultValue: 1.05 }),
        el('div', { class: 'group-divider' }, 'Backdrop'),
        backdropSwatches.root,
        backdropPicker.root,
      ),
    );

    // Camera section
    const camChipGrid = el('div', { class: 'chip-grid' });
    for (const c of CAMERA_LABELS) {
      const chip = el(
        'button',
        {
          type: 'button',
          class: 'chip',
          onClick: () => callbacks.onCameraPreset(c.key),
        },
        c.label,
      );
      studioCameraChips.set(c.key, chip);
      camChipGrid.appendChild(chip);
    }

    const focalSeg = el('div', { class: 'segmented' });
    for (const mm of [35, 50, 85]) {
      const btn = el(
        'button',
        {
          type: 'button',
          class: 'seg-btn',
          onClick: () => callbacks.onFocalLength(mm),
        },
        `${mm} mm`,
      );
      focalButtons.set(mm, btn);
      focalSeg.appendChild(btn);
    }

    const orthoToggle = createToggleRow('Orthographic Camera', false, (flag) =>
      callbacks.onOrthographic(flag),
    );
    studioControls.orthoToggle = orthoToggle;

    panel.appendChild(
      createSection(
        'Camera',
        null,
        camChipGrid,
        el('div', { class: 'color-row-label' }, 'Focal Length'),
        focalSeg,
        orthoToggle.root,
      ),
    );

    // Export
    panel.appendChild(
      createSection(
        'Export',
        null,
        el(
          'div',
          { class: 'btn-row' },
          el(
            'button',
            { type: 'button', class: 'btn btn--primary', onClick: () => callbacks.onSnapshotPNG() },
            'Snapshot PNG',
          ),
          el(
            'button',
            { type: 'button', class: 'btn', onClick: () => callbacks.onExportGLB() },
            'Export GLB',
          ),
        ),
        el('p', { class: 'section-subtitle' }, 'GLB exports the sculpted bust mesh together with active hair, brows, lashes, and beard.'),
      ),
    );

    // Connect AI (MCP)
    const mcpDot = el('span', { class: 'mcp-status-dot' });
    const mcpStatusText = el('span', {}, 'Disconnected');
    const mcpToggleBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--primary btn--sm',
        onClick: () => callbacks.onMcpToggle?.(),
      },
      'Connect',
    );
    const mcpUrlInput = el('input', {
      type: 'text',
      class: 'mcp-url-input',
      readonly: true,
      value: '',
      'aria-label': 'MCP endpoint URL',
    });
    const mcpCopyBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--sm',
        onClick: async () => {
          const val = mcpUrlInput.value;
          if (!val) return;
          try {
            await navigator.clipboard.writeText(val);
            toast('Copied MCP URL');
          } catch {
            mcpUrlInput.select();
            toast('Select URL to copy', 'warn');
          }
        },
      },
      'Copy',
    );
    const mcpRotateBtn = el(
      'button',
      {
        type: 'button',
        class: 'btn btn--ghost btn--sm',
        onClick: () => callbacks.onMcpRotate?.(),
      },
      'New URL',
    );
    const mcpLastTool = el('div', { class: 'mcp-meta' }, 'No tool calls yet.');

    panel.appendChild(
      createSection(
        'Connect AI (MCP)',
        el('div', { style: { display: 'flex', alignItems: 'center', gap: '6px' } }, mcpDot, mcpStatusText),
        el('div', { class: 'mcp-url-row' }, mcpUrlInput, mcpCopyBtn),
        el('div', { class: 'btn-row' }, mcpToggleBtn, mcpRotateBtn),
        mcpLastTool,
        el('p', { class: 'section-subtitle' }, 'Gives an MCP client direct control of this browser tab via wss://vibedit.app/AvatarStudio/ws. Room code stays in memory only on shared origins. When enabled, tool payloads (including upload_photos, render_image, export_glb) pass transiently through the relay without being stored.'),
      ),
    );

    mcpUI.dot = mcpDot;
    mcpUI.statusText = mcpStatusText;
    mcpUI.toggleBtn = mcpToggleBtn;
    mcpUI.urlInput = mcpUrlInput;
    mcpUI.lastTool = mcpLastTool;

    // License Note
    panel.appendChild(
      el(
        'div',
        { class: 'license-note' },
        el('strong', {}, 'Google GNM OpenXR Head v4 · Apache 2.0'),
        document.createElement('br'),
        'Parametric 3D head mesh, PCA identity basis, and 68 OpenXR blendshapes run 100% locally in your browser via WebGL2.',
      ),
    );
  }

  // =========================================================================
  // Sync Helpers
  // =========================================================================
  function syncIdentity(sliderMap = {}, activePresetId = null) {
    for (const [id, ctrl] of semanticControls.entries()) {
      if (sliderMap[id] !== undefined) ctrl.setValue(sliderMap[id]);
    }
    for (const [id, card] of identityPresetCards.entries()) {
      card.classList.toggle('is-active', id === activePresetId);
    }
  }

  function syncAppearance(ap = {}) {
    const toneKeys = [
      'skinTone', 'skinVariation', 'mottling', 'freckles', 'poreStrength',
      'skinRoughness', 'sssStrength', 'wrinkles',
      'skinWarmth', 'beardShadow', 'lipDarkness', 'lipRedness', 'skinRedness', 'underEyeShadow', 'moles', 'blemishes', 'ageSpots', 'birthmarkStrength',
      'limbalRing', 'pupilSize',
      'lipOpacity', 'lipGloss', 'blush', 'eyeshadow', 'eyeliner',
      'stubble', 'teethShade', 'teethCrooked', 'teethSize',
    ];
    for (const k of toneKeys) {
      if (ap[k] !== undefined && appearanceControls[k]) {
        appearanceControls[k].setValue(ap[k]);
      }
    }
    if (ap.birthmark && appearanceControls.birthmarkBtns) {
      for (const [id, btn] of appearanceControls.birthmarkBtns.entries()) {
        btn.classList.toggle('is-active', id === ap.birthmark);
      }
    }
    if (Array.isArray(ap.skinMarks)) {
      appearanceControls._marks = [...ap.skinMarks];
    }
    if (ap.skinTone !== undefined && appearanceControls.rampBtns) {
      let bestId = null;
      let bestDist = Infinity;
      for (const [id, entry] of appearanceControls.rampBtns.entries()) {
        const d = Math.abs(entry.value - ap.skinTone);
        if (d < bestDist) {
          bestDist = d;
          bestId = id;
        }
      }
      for (const [id, entry] of appearanceControls.rampBtns.entries()) {
        entry.btn.classList.toggle('is-active', id === bestId && bestDist < 0.12);
      }
    }
    if (ap.undertone && appearanceControls.undertoneBtns) {
      for (const [id, btn] of appearanceControls.undertoneBtns.entries()) {
        btn.classList.toggle('is-active', id === ap.undertone);
      }
    }
    if (ap.eyeColor) {
      appearanceControls.eyeColor?.setValue(ap.eyeColor);
      appearanceControls.eyeSwatches?.setActive(ap.eyeColor);
    }
    if (ap.browColor) appearanceControls.browColor?.setValue(ap.browColor);
    if (ap.lipColor) {
      appearanceControls.lipColor?.setValue(ap.lipColor);
      appearanceControls.lipSwatches?.setActive(ap.lipColor);
    }
    if (ap.blushColor) appearanceControls.blushColor?.setValue(ap.blushColor);
    if (ap.eyeshadowColor) appearanceControls.eyeshadowColor?.setValue(ap.eyeshadowColor);
    if (ap.stubbleColor) appearanceControls.stubbleColor?.setValue(ap.stubbleColor);
    if (ap.collarColor) {
      appearanceControls.collarColor?.setValue(ap.collarColor);
      appearanceControls.collarSwatches?.setActive(ap.collarColor);
    }
  }

  function syncAsymmetry(as = {}) {
    for (const k of ['faceVariation', 'asymmetry', 'eyeHeightAsym', 'browAsym', 'noseDeviation', 'mouthAsym', 'jawAsym']) {
      if (as[k] !== undefined && asymmetryControls[k]) {
        asymmetryControls[k].setValue(as[k]);
      }
    }
  }

  function syncHair(h = {}) {
    if (h.style !== undefined && hairControls.styleChips) {
      for (const [id, chip] of hairControls.styleChips.entries()) {
        const active = id === h.style;
        chip.classList.toggle('is-active', active);
        chip.setAttribute('aria-pressed', String(active));
      }
    }
    if (h.color !== undefined) {
      currentHairHex = normalizeHex(h.color, currentHairHex);
      hairControls.colorPicker?.setValue(currentHairHex);
      hairControls.colorSwatches?.setActive(currentHairHex);
    }
    for (const k of ['density', 'gray', 'browThickness', 'browSpacing', 'lashLength', 'beardDensity']) {
      if (h[k] !== undefined && hairControls[k]) hairControls[k].setValue(h[k]);
    }
    if (h.browStyle !== undefined && hairControls.browChips) {
      for (const [id, chip] of hairControls.browChips.entries()) {
        const active = id === h.browStyle;
        chip.classList.toggle('is-active', active);
        chip.setAttribute('aria-pressed', String(active));
      }
    }
    if (h.browColor !== undefined) hairControls.browColor?.setValue(h.browColor);
    if (h.beardStyle !== undefined && hairControls.beardChips) {
      const targetBeard = h.beardStyle || 'none';
      for (const [id, chip] of hairControls.beardChips.entries()) {
        const active = id === targetBeard;
        chip.classList.toggle('is-active', active);
        chip.setAttribute('aria-pressed', String(active));
      }
    }
    if (h.beardColor !== undefined) hairControls.beardColor?.setValue(h.beardColor);
  }

  function syncExpressions(exprMap = {}, activePresetId = null) {
    for (const [name, ctrl] of exprSliderControls.entries()) {
      ctrl.setValue(exprMap[name] ?? 0);
    }
    for (const [id, chip] of exprPresetChips.entries()) {
      chip.classList.toggle('is-active', id === activePresetId);
    }
  }

  function syncStudio(st = {}, camState = null) {
    for (const k of ['keyAzimuth', 'keyElevation', 'keyIntensity', 'rimIntensity', 'fillIntensity', 'exposure']) {
      if (st[k] !== undefined && studioControls[k]) studioControls[k].setValue(st[k]);
    }
    const bg = st.backdropColor || st.backdrop;
    if (bg) {
      studioControls.backdropPicker?.setValue(bg);
      studioControls.backdropSwatches?.setActive(bg);
    }
    if (st.lightingPreset !== undefined) {
      for (const [id, card] of lightingPresetCards.entries()) {
        card.classList.toggle('is-active', id === st.lightingPreset);
      }
    }
    if (camState) {
      if (camState.preset) syncCameraPreset(camState.preset);
      if (camState.focalLength !== undefined) {
        const rounded = Math.round(camState.focalLength);
        for (const [mm, btn] of focalButtons.entries()) {
          btn.classList.toggle('is-active', Math.abs(rounded - mm) <= 5);
        }
      }
      const isOrtho = camState.orthographic ?? (camState.mode === 'orthographic');
      if (isOrtho !== undefined) {
        studioControls.orthoToggle?.setChecked(isOrtho);
      }
    }
  }

  function syncCameraPreset(canonicalKey) {
    for (const pill of camPills) {
      pill.classList.toggle('is-active', pill.dataset.cameraKey === canonicalKey);
    }
    for (const [key, chip] of studioCameraChips.entries()) {
      chip.classList.toggle('is-active', key === canonicalKey);
    }
  }

  function syncAnimationOptions(opts = {}) {
    for (const k of ['enabled', 'blinks', 'saccades', 'breathing']) {
      if (opts[k] !== undefined && liveToggles[k]) liveToggles[k].setChecked(opts[k]);
    }
  }

  function updateLipSyncStatus({ active = false, mode = 'idle', viseme = 'rest' } = {}) {
    if (lipSyncDot) lipSyncDot.classList.toggle('is-active', Boolean(active));
    if (lipSyncLabel) {
      const modeMap = {
        idle: 'Idle',
        tts: 'Speaking (TTS)',
        text: 'Speaking (Text)',
        audio: 'Playing Audio',
        mic: 'Microphone Live',
      };
      lipSyncLabel.textContent = active ? (modeMap[mode] || 'Active') : 'Idle';
    }
    if (lipSyncViseme) {
      const vLabels = {
        rest: 'REST',
        bilabial: 'P/B/M',
        labiodental: 'F/V',
        rounded: 'OO/W',
        wide: 'EE',
        open: 'AA',
        alveolar: 'T/D/L',
        sibilant: 'S/Z',
        velar: 'K/G',
      };
      const key = String(viseme || 'rest').toLowerCase();
      lipSyncViseme.textContent = vLabels[key] || key.toUpperCase();
    }
    if (micBtn) {
      const micOn = active && mode === 'mic';
      micBtn.classList.toggle('is-active', micOn);
      micBtn.textContent = micOn ? 'Stop Mic' : 'Microphone';
    }
    if (hudSpeaking) {
      hudSpeaking.hidden = !active;
      if (hudSpeakingLabel) hudSpeakingLabel.textContent = mode === 'mic' ? 'MIC' : 'SPEAK';
    }
  }

  function syncPhoto(ps = {}) {
    if (!photoUI.thumbGrid) return;
    const photos = ps.photos || [];
    photoUI.countLabel.textContent = `${photos.length} / 10`;
    photoUI.fitBtn.disabled = photos.length === 0 || Boolean(ps.fitting);
    photoUI.fitBtn.textContent = ps.fitting ? 'Fitting…' : 'Fit Avatar';
    photoUI.clearPhotosBtn.disabled = photos.length === 0 || Boolean(ps.fitting);

    photoUI.thumbGrid.innerHTML = '';
    photoUI.thumbGrid.hidden = photos.length === 0;
    photos.forEach((p, idx) => {
      const thumb = el(
        'div',
        { class: 'photo-thumb' },
        el('img', { src: p.dataUrl, alt: p.name || `Photo ${idx + 1}` }),
        el(
          'button',
          {
            type: 'button',
            class: 'photo-thumb-remove',
            title: 'Remove photo',
            'aria-label': `Remove ${p.name || `photo ${idx + 1}`}`,
            onClick: () => callbacks.onRemovePhoto?.(p.id ?? idx),
          },
          '×',
        ),
        el('span', { class: 'photo-thumb-label' }, p.name || `#${idx + 1}`),
      );
      photoUI.thumbGrid.appendChild(thumb);
    });

    const hasAlbedo = Boolean(ps.hasAlbedo);
    const offerSkin = Boolean(ps.photoSkinAvailable) || hasAlbedo;
    const changed = offerSkin && (photoUI.skinChoice.hidden || photoUI.blendCtrl.root.hidden === hasAlbedo);
    photoUI.skinChoice.hidden = !offerSkin;
    for (const [btn, on] of [[photoUI.cleanSkinBtn, !hasAlbedo], [photoUI.photoSkinBtn, hasAlbedo]]) {
      btn.classList.toggle('is-active', on);
      btn.setAttribute('aria-pressed', String(on));
      btn.disabled = Boolean(ps.fitting);
    }
    photoUI.photoSkinBtn.disabled ||= !ps.photoSkinAvailable;
    photoUI.blendCtrl.root.hidden = !hasAlbedo;
    photoUI.skinNote.textContent = hasAlbedo
      ? 'If light or shadows from the photos show on the face, lower the amount or go back to clean skin.'
      : 'Skin from photos looks more like the person, but light and shadows in the photos can come along. Pick glasses and hairstyle first.';
    if (changed) photoUI.skinChoice.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
    if (ps.albedoStrength !== undefined) {
      photoUI.blendCtrl.setValue(ps.albedoStrength);
    }

    if (ps.lastFit) {
      const f = ps.lastFit;
      photoUI.metricsGrid.hidden = false;
      const errEl = document.getElementById('fit-m-err');
      const covEl = document.getElementById('fit-m-cov');
      const viewsEl = document.getElementById('fit-m-views');
      const lmsEl = document.getElementById('fit-m-lms');
      if (errEl) errEl.textContent = Number.isFinite(f.normalizedError) ? f.normalizedError.toFixed(4) : '—';
      if (covEl) covEl.textContent = Number.isFinite(f.coverage) ? `${Math.round(f.coverage * 100)}%` : '—';
      if (viewsEl) viewsEl.textContent = String(f.acceptedCount ?? f.photoCount ?? photos.length);
      if (lmsEl) lmsEl.textContent = String(f.landmarksUsed ?? '—');
      const q = f.quality;
      if (q?.status === 'rejected') {
        photoUI.statusText.textContent = `Fit rejected: ${(q.warnings || ['Low confidence']).join(' ')}`;
      } else if (q?.status === 'warn') {
        photoUI.statusText.textContent = `Fit applied with warnings: ${(q.warnings || []).join(' ')}`;
      } else {
        photoUI.statusText.textContent = `Fit complete (${f.iterations ?? '?'} iters).`;
      }
    } else if (ps.statusMessage) {
      photoUI.metricsGrid.hidden = true;
      photoUI.statusText.textContent = ps.statusMessage;
    } else {
      photoUI.metricsGrid.hidden = true;
      photoUI.statusText.textContent = 'Add 3–10 photos and click Fit Avatar. Photos stay in browser memory only.';
    }
  }

  function syncMcp(ms = {}) {
    if (!mcpUI.dot) return;
    const status = ms.status || 'off';
    mcpUI.dot.classList.remove('is-on', 'is-connecting', 'is-error');
    if (status === 'on') mcpUI.dot.classList.add('is-on');
    else if (status === 'connecting') mcpUI.dot.classList.add('is-connecting');
    else if (status === 'error') mcpUI.dot.classList.add('is-error');

    const labels = {
      off: 'Disconnected',
      connecting: 'Connecting…',
      on: ms.busy > 0 ? `Running ${ms.running || 'tool'}…` : 'Connected',
      error: 'Retrying…',
    };
    mcpUI.statusText.textContent = labels[status] || status;
    mcpUI.toggleBtn.textContent = ms.wanted || status === 'on' || status === 'connecting' ? 'Disconnect' : 'Connect';
    mcpUI.urlInput.value = ms.address || '';
    if (ms.last) {
      mcpUI.lastTool.textContent = `Last: ${ms.last.name} (${ms.last.ok ? 'ok' : 'error'}, ${ms.last.ms} ms) · ${ms.calls} total`;
    } else {
      mcpUI.lastTool.textContent = ms.note || 'No tool calls yet.';
    }
    if (hudMcp) {
      hudMcp.hidden = status !== 'on';
      hudMcp.classList.toggle('is-busy', (ms.busy || 0) > 0);
      if (hudMcpLabel) {
        hudMcpLabel.textContent = ms.busy > 0 ? 'MCP•' : 'MCP';
      }
    }
  }

  function setFps(fps) {
    if (fpsBadge) fpsBadge.textContent = `${Math.round(fps)} FPS`;
  }

  // Build all 6 tabs
  buildIdentityPanel();
  buildAppearancePanel();
  buildHairPanel();
  buildEyewearSection(panels.hair);
  buildExpressionsPanel();
  buildPhotoPanel();
  buildStudioPanel();

  if (initialState) {
    syncIdentity(initialState.identity, initialState.presetId);
    if (initialState.asymmetry) syncAsymmetry(initialState.asymmetry);
    syncAppearance(initialState.appearance);
    syncHair(initialState.hair);
    syncEyewear(initialState.eyewear);
    syncExpressions(initialState.expressions, initialState.expressionPresetId);
    syncStudio(initialState.studio, initialState.cameraState);
    syncAnimationOptions(initialState.animation);
    if (initialState.photo) syncPhoto(initialState.photo);
    if (initialState.mcp) syncMcp(initialState.mcp);
  }

  return {
    setTab,
    getActiveTab: () => activeTab,
    syncIdentity,
    syncAsymmetry,
    syncAppearance,
    syncHair,
    syncEyewear,
    syncExpressions,
    syncStudio,
    syncCameraPreset,
    syncAnimationOptions,
    syncPhoto,
    syncMcp,
    refreshSavedExpressions: renderSavedExpressions,
    updateLipSyncStatus,
    setFps,
    toast,
  };
}
