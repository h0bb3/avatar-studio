/**
 * Persistent user-created expression store.
 *
 * Safely wraps `localStorage` with an automatic in-memory fallback when storage
 * is unavailable (Node.js, private browsing, quota limits). Built-in presets
 * live in `blendshapeMap.js`, so this store starts clean with zero clutter.
 */

function clamp01(v) {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function sanitizeExpressions(input) {
  /** @type {Record<string, number>} */
  const out = {};
  if (!input || typeof input !== 'object') return out;
  for (const [key, value] of Object.entries(input)) {
    if (typeof key !== 'string' || !key) continue;
    const num = Number(value);
    if (!Number.isFinite(num)) continue;
    const clamped = clamp01(num);
    if (clamped > 0.0001) {
      out[key] = Math.round(clamped * 10000) / 10000;
    }
  }
  return out;
}

function cloneEntry(entry) {
  return {
    id: entry.id,
    name: entry.name,
    expressions: { ...entry.expressions },
    createdAt: entry.createdAt,
    updatedAt: entry.updatedAt,
  };
}

function generateId(existing) {
  const used = new Set(existing.map((e) => e.id));
  let attempt = 0;
  while (attempt < 1000) {
    const id = `expr_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
    if (!used.has(id)) return id;
    attempt += 1;
  }
  return `expr_${Date.now()}_${existing.length}`;
}

function getStorage() {
  try {
    if (typeof window !== 'undefined' && window.localStorage) {
      const testKey = '__avatar_studio_storage_test__';
      window.localStorage.setItem(testKey, '1');
      window.localStorage.removeItem(testKey);
      return window.localStorage;
    }
  } catch {
    // Fallback to in-memory store
  }
  return null;
}

/**
 * Create a persistent custom expression store.
 * @param {string} [storageKey='avatar-studio.expressions.v1']
 */
export function createExpressionStore(storageKey = 'avatar-studio.expressions.v1') {
  const storage = getStorage();
  /** @type {Array<{ id: string, name: string, expressions: Record<string, number>, createdAt: string, updatedAt: string }>} */
  let entries = load();

  function load() {
    if (!storage) return [];
    try {
      const raw = storage.getItem(storageKey);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      const list = Array.isArray(parsed) ? parsed : Array.isArray(parsed?.expressions) ? parsed.expressions : [];
      return list
        .filter((item) => item && typeof item.name === 'string' && item.expressions && typeof item.expressions === 'object')
        .map((item, idx) => ({
          id: typeof item.id === 'string' && item.id ? item.id : `expr_loaded_${idx}`,
          name: item.name.trim() || 'Untitled',
          expressions: sanitizeExpressions(item.expressions),
          createdAt: typeof item.createdAt === 'string' ? item.createdAt : new Date().toISOString(),
          updatedAt: typeof item.updatedAt === 'string' ? item.updatedAt : new Date().toISOString(),
        }));
    } catch {
      return [];
    }
  }

  function persist() {
    if (!storage) return;
    try {
      storage.setItem(storageKey, JSON.stringify({ version: 1, expressions: entries }));
    } catch {
      // Ignore quota / security errors; in-memory state remains valid
    }
  }

  return {
    list() {
      return entries.map(cloneEntry);
    },

    get(id) {
      const found = entries.find((e) => e.id === id);
      return found ? cloneEntry(found) : null;
    },

    save(name, expressions) {
      const cleanName = String(name ?? '').trim();
      if (!cleanName) {
        throw new Error('Expression name cannot be empty.');
      }
      const now = new Date().toISOString();
      const entry = {
        id: generateId(entries),
        name: cleanName,
        expressions: sanitizeExpressions(expressions),
        createdAt: now,
        updatedAt: now,
      };
      entries.push(entry);
      persist();
      return cloneEntry(entry);
    },

    remove(id) {
      const idx = entries.findIndex((e) => e.id === id);
      if (idx === -1) return false;
      entries.splice(idx, 1);
      persist();
      return true;
    },

    rename(id, newName) {
      const cleanName = String(newName ?? '').trim();
      if (!cleanName) {
        throw new Error('Expression name cannot be empty.');
      }
      const found = entries.find((e) => e.id === id);
      if (!found) return null;
      found.name = cleanName;
      found.updatedAt = new Date().toISOString();
      persist();
      return cloneEntry(found);
    },

    exportJSON() {
      return JSON.stringify(
        {
          version: 1,
          exportedAt: new Date().toISOString(),
          expressions: entries.map(cloneEntry),
        },
        null,
        2,
      );
    },

    importJSON(jsonStr, opts = {}) {
      const { replace = false } = opts;
      let parsed;
      try {
        parsed = JSON.parse(String(jsonStr));
      } catch {
        throw new Error('Invalid JSON format for expressions import.');
      }

      const incoming = Array.isArray(parsed)
        ? parsed
        : Array.isArray(parsed?.expressions)
          ? parsed.expressions
          : null;

      if (!incoming) {
        throw new Error('Expected a JSON array or an object with an "expressions" array.');
      }

      const base = replace ? [] : [...entries];
      const added = [];
      const now = new Date().toISOString();

      for (const rawItem of incoming) {
        if (!rawItem || typeof rawItem !== 'object') continue;
        const name = String(rawItem.name ?? '').trim();
        if (!name) continue;
        const id =
          typeof rawItem.id === 'string' && rawItem.id && !base.some((e) => e.id === rawItem.id)
            ? rawItem.id
            : generateId(base);
        const entry = {
          id,
          name,
          expressions: sanitizeExpressions(rawItem.expressions),
          createdAt: typeof rawItem.createdAt === 'string' ? rawItem.createdAt : now,
          updatedAt: now,
        };
        base.push(entry);
        added.push(cloneEntry(entry));
      }

      entries = base;
      persist();
      return {
        imported: added.length,
        items: added,
      };
    },
  };
}
